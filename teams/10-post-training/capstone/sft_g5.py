"""SFT on Team 5's LanguageModel through the G10 adapter: full | lora | dt | markers, with the bench's loss contract.

    python capstone/sft_g5.py --adapter-config <run_folder adapter yaml> --train rows.jsonl --eval rows.jsonl \
        --method full --steps 200 --lr 3e-4 --device mps --heldout heldout.jsonl --heldout-sources src.jsonl --out DIR

What is reused unchanged
- loss: `sft/bench/train.py` (`collate`, `plan_microbatches`, `accumulate` -> `sft/train_probe.py` contract: logit t
  predicts token t+1, supervised only where loss_mask[t+1] == 1, sum NLL / global target count, FP32 CE);
- LoRA: the bench's `LoRALinear` / `merge_lora`; DT: `dt/mask.py` (`convert`, Wanda prior, regulariser, schedule, bake);
- the step-1 stored-weight writeback check (`writeback_check`), `lr_at` (warmup + cosine);
- forgetting: Team 5's own `week2.evaluation.evaluate` on Team 5's `DocumentWindows` (same bpb as the pre-training run);
- chat format: `chat-format/render.py` parses every generation (the bench's `judge` taxonomy, on native ids).

What differs from the Hugging Face bench, because the model differs
- The model is G5's `LanguageModel` (KE2 byte-code input projection, dense untied head). `G5ForBench` gives it the two
  calls the bench loss needs (`.model(...).last_hidden_state`, `.lm_head`). G5 attention has no padding mask, so batches
  are right-padded only (causal attention never reads the padding of a real position).
- There are no per-token input embedding rows (KE2 projects each token's byte code through one shared matrix), so the
  marker-row control can only train output-head rows: `--marker-rows` trains `head.weight` rows of the nine G10 markers.
- LoRA targets are G5's child names (q, k, v, o, gate, up, down: attention and every routed and shared expert).
- DT targets are `dt/mask.py` `g5_*` sets (anchored names; the Hugging Face `gate_proj` substring finds nothing here).
- The saved model is a G5 state dict (safetensors), reloaded into a fresh LanguageModel for the parity check.
- Router weights stay frozen in every method, `full` included (G10's frozen-router recipe, rl-loop/router.py), so full,
  LoRA and DT compare on the same footing. `--train-router` (full only) is the explicit opt-in to train them; the router
  checksum is checked after training either way, and the frozen-weight SHA-256 covers `full` whenever routers are frozen.
- `--log-routing` (default off) records each layer's routing on the first `--routing-rows` eval rows before and after
  training through rl-loop/routing.py's MoE pre-hook (G5 calls its router weight functionally, so a hook on `.router`
  never fires) and reports set_flip / soft_tv / load_tv per layer.

Every result from a G10 rehearsal checkpoint is mechanics and relative comparison at small width, never a quality claim.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
from torch import no_grad

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
sys.path.insert(0, str(TEAM10 / "rl-loop"))
sys.path.insert(0, str(HERE))
import exposure_guard  # noqa: E402  rl-loop/exposure_guard.py
import exposure_artifact  # noqa: E402  rl-loop/exposure_artifact.py
from sft_limits import MAX_FILE_BYTES, MAX_RECORD_BYTES, MAX_RETAINED_TOKENS, SHARD_ROUTE, stream_sha256  # noqa: E402


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)  # never cache a half-loaded module: the next call would get it without its names
        raise
    return mod


bench = _load("g10_bench_train_for_g5", TEAM10 / "sft" / "bench" / "train.py")
dtmask = bench.dtmask
probe = bench.probe
render = _load("g10_render_for_g5_sft", TEAM10 / "chat-format" / "render.py")
gen_diag = _load("g10_bench_gen_diagnostics", TEAM10 / "sft" / "bench" / "gen_diagnostics.py")
launch = _load("g10_capstone_launch", HERE / "g5_launch.py")
MARKER_NAMES = ("im_start", "tool_call", "tool_result", "im_end", "endoftext", "think", "think_end",
                "tool_call_end", "tool_result_end")
G5_LORA_TARGETS = ("q", "k", "v", "o", "gate", "up", "down")


class _Hidden:
    def __init__(self, h):
        self.last_hidden_state = h


class _Out:
    def __init__(self, logits):
        self.logits = logits


class _Body(nn.Module):
    """`.model(input_ids, attention_mask)` for the bench loss. Holds no parameters of its own."""

    def __init__(self, owner):
        super().__init__()
        object.__setattr__(self, "_owner", owner)  # not a registered submodule: parameters are counted once

    def forward(self, input_ids, attention_mask=None):
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        return _Hidden(self._owner.lm.hidden(input_ids, valid))


class _ValidHead:
    """The G5 head with its padded-only output columns cut (the same rule as the RL native protocol's restrict): a call returns
    logits[..., :valid]; every other attribute is the head's own."""

    def __init__(self, head, valid_vocab: int):
        self._head, self._valid = head, int(valid_vocab)

    def __call__(self, h, correction=None):
        out = self._head(h) if correction is None else self._head(h, correction)     # a head with a dropped correction is given the one shared by every chunk
        return out[..., :self._valid]

    @property
    def physical_vocab(self):
        """The padded output width the head computes per position (the logits are cut to the valid vocabulary only afterwards)."""
        v = getattr(self._head, "out_features", None)
        return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None

    def __getattr__(self, name):
        return getattr(self._head, name)


class _ValidLM:
    """Team 5's language model as `week2.evaluation.evaluate` calls it (`hidden`, `head`, eval/train), with the head's padded-only columns cut."""

    def __init__(self, lm, valid_vocab: int):
        self._lm = lm
        self.head = _ValidHead(lm.head, valid_vocab)

    def hidden(self, *args, **kwargs):
        return self._lm.hidden(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._lm, name)


class G5ForBench(nn.Module):
    """G5 LanguageModel with the Hugging Face-like calls the bench loss and DT calibration use. Right padding only."""

    def __init__(self, lm: nn.Module, valid_vocab: int | None = None):
        super().__init__()
        self.lm = lm
        self.valid_vocab = valid_vocab      # native route (V3-PT-001): the head's padded-only columns are not tokens: cut before every loss
        object.__setattr__(self, "model", _Body(self))

    @property
    def lm_head(self):
        return self.lm.head if self.valid_vocab is None else _ValidHead(self.lm.head, self.valid_vocab)

    def forward(self, input_ids, attention_mask=None):
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if bool((valid[:, 1:] & ~valid[:, :-1]).any()):
            raise ValueError("G5 attention has no padding mask: right padding only")
        out = _Out(self.lm(input_ids, valid))
        if self.valid_vocab is not None:
            out = _Out(out.logits[..., :self.valid_vocab])
        return out


# ---------------------------------------------------------------- methods


def apply_method(lm: nn.Module, method: str, args) -> dict:
    if method == "full":
        import router as g10_router  # noqa: PLC0415  rl-loop/router.py
        train_router = bool(getattr(args, "train_router", False))
        for p in lm.parameters():
            p.requires_grad_(True)
        # the adapter froze the routers; full FT keeps them frozen unless --train-router asks (raises on no router)
        frozen = [] if train_router else g10_router.freeze_router(lm)
        return {"method": "full", "train_router": train_router, "frozen_router_params": frozen,
                "trainable": sum(p.numel() for p in lm.parameters() if p.requires_grad)}
    if method == "markers":
        for p in lm.parameters():
            p.requires_grad_(False)
        return {"method": "markers", "trainable": 0, "note": "CONTROL: only the nine marker rows of the output head train"}
    if method == "lora":
        for p in lm.parameters():
            p.requires_grad_(False)
        gen = torch.Generator().manual_seed(args.seed)
        wrapped = []
        for name, module in list(lm.named_modules()):
            if name.endswith(".router") or name == "head" or name.startswith("head."):
                continue  # the output head (dense or KE2/KAS, with any inner Linears) is never LoRA-wrapped
            for child_name, child in list(module.named_children()):
                if child_name in G5_LORA_TARGETS and isinstance(child, nn.Linear):
                    setattr(module, child_name, bench.LoRALinear(child, args.lora_r, args.lora_alpha, gen))
                    wrapped.append(f"{name}.{child_name}")
        return {"method": "lora", "r": args.lora_r, "alpha": args.lora_alpha, "targets": list(G5_LORA_TARGETS),
                "wrapped_modules": len(wrapped), "trainable": sum(p.numel() for p in lm.parameters() if p.requires_grad)}
    if method == "dt":
        names = dtmask.convert(lm, dtmask.TARGET_SETS[args.dt_targets], args.dt_alpha_start, args.dt_alpha_end,
                               args.steps, seed=args.seed)
        return {"method": "dt", "targets": args.dt_targets, "target_patterns": list(dtmask.TARGET_SETS[args.dt_targets]),
                "masked_layers": len(names), "trainable": sum(p.numel() for p in lm.parameters() if p.requires_grad),
                "alpha": [args.dt_alpha_start, args.dt_alpha_end], "lambda": args.dt_lambda, "eta": args.dt_eta}
    raise ValueError(method)


@contextmanager  # decorator without a dot: pr-guard reads '+@a.b' as an email
def block_recompute(lm: nn.Module, enabled: bool = True):
    """Activation recompute on Team 5's blocks: while open, a block in training mode with gradients on keeps no
    activations and runs its forward again in backward (torch.utils.checkpoint, non-reentrant). Team 5's code is not
    changed; each block's own `forward` is wrapped and restored on exit. Yields the number of blocks wrapped.

    The re-run forward adds again to MoE's train-mode load counts (`_balance_load`, and `expert_load` if a caller
    started it). G10's trainers call neither start_expert_load() nor update_router_bias(), and clear the counts after
    training; router_bias itself is not touched."""
    if not enabled:
        yield 0
        return
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    def wrap(block, forward):
        def run(*a, **kw):
            if block.training and torch.is_grad_enabled():
                return checkpoint(forward, *a, use_reentrant=False, **kw)
            return forward(*a, **kw)
        return run

    blocks = list(lm.blocks)
    try:
        for block in blocks:
            block.forward = wrap(block, block.forward)  # instance attribute over the class method
        yield len(blocks)
    finally:
        for block in blocks:
            block.__dict__.pop("forward", None)


def enable_head_rows(lm: nn.Module, ids: list[int]) -> nn.Parameter:
    """Train only rows `ids` of the output head's per-token matrix (dense `head.weight` or KE2/KAS `head.tok_u`,
    resolved by team5_adapter.head_access, which raises on a head of unknown kind)."""
    import team5_adapter as ta  # noqa: PLC0415  rl-loop/team5_adapter.py

    try:
        info = ta.head_access(lm)
    except ta.ArtifactError as e:
        raise ValueError(f"--marker-rows: {e}") from None
    w = info["per_token"]
    if max(ids) >= w.shape[0]:
        raise ValueError(f"--marker-rows: marker id {max(ids)} outside {info['per_token_name']} rows {w.shape[0]}")
    rowmask = torch.zeros(w.shape[0], 1, dtype=w.dtype, device=w.device)
    rowmask[ids] = 1
    w.requires_grad_(True)
    w.register_hook(lambda g, m=rowmask: g * m)
    return w


# ---------------------------------------------------------------- evaluation


def _tool_calls_valid(calls: list) -> bool:
    """Every call has the canonical payload: an object with a non-empty name and object arguments (render.py's own rule)."""
    try:
        for c in calls:
            render._canonical_call(c)
    except render.RenderError:
        return False
    return True


def judge(bundle, prompt_ids: list[int], gen_ids: list[int]) -> dict:
    """The bench's format judge on native ids: decode through the KE2 raw table, parse with render.py."""
    im_end = bundle.special["tokens"]["end_of_turn"]["id"]
    eos = bundle.special["tokens"]["end_of_sequence"]["id"]
    head = f"{render.T['im_start']}assistant\n"
    prompt_text = bundle.completion_bytes(prompt_ids).decode("utf-8", errors="replace")
    if not prompt_text.endswith(head):
        raise RuntimeError("prompt does not end with the assistant header")
    n_prompt = len(render.parse(prompt_text[: -len(head)] + render.T["endoftext"])["messages"])
    stop = next((i for i, t in enumerate(gen_ids) if t in (im_end, eos)), None)
    closed = stop is not None and gen_ids[stop] == im_end
    body = gen_ids[: stop + 1] if stop is not None else gen_ids
    marker_ids = {bundle.artifacts.tokenizer.token_to_id(render.T[n]): n for n in MARKER_NAMES}
    rec = {"gen_tokens": len(body), "closed_im_end": closed, "stopped_eos_first": stop is not None and gen_ids[stop] == eos,
           "hit_budget": stop is None, "markers_emitted": sorted({marker_ids[t] for t in body if t in marker_ids}),
           "valid": False, "has_think": False, "content": None, "tool_calls": 0, "tool_call_valid": None, "visible_response": False}
    gen_text = bundle.completion_bytes(body).decode("utf-8", errors="replace")
    if not closed:
        rec["reason"] = "no_im_end" if stop is None else "eos_before_im_end"
    else:
        try:
            msgs = render.parse(prompt_text + gen_text + "\n" + render.T["endoftext"])["messages"]
        except render.RenderError as exc:
            rec["reason"] = "parse_error: " + str(exc).split(" at offset")[0][:60]
            if "tool call" in str(exc):
                rec["tool_call_valid"] = False
        else:
            last = msgs[-1]
            if len(msgs) != n_prompt + 1 or last.get("role") != "assistant":
                rec["reason"] = "wrong_turn_structure"
            else:
                # Separate facts: message structure (above), tool-call payload validity, visible-answer presence. Task success is
                # never decided here: a well-formed call is not a correct one.
                calls = last.get("tool_calls") or []
                visible = bool(last.get("content"))
                rec.update(tool_calls=len(calls), visible_response=visible, has_think="think" in last)
                if calls:
                    rec["tool_call_valid"] = _tool_calls_valid(calls)
                if calls and not rec["tool_call_valid"]:
                    rec["reason"] = "bad_tool_call"
                elif not calls and not visible:
                    rec["reason"] = "empty_assistant"
                else:
                    rec.update(valid=True, reason="ok" if visible else "ok_tool_call")
            rec["content"] = last.get("content")
    rec["text"] = gen_text
    rec["rep_loop"] = gen_diag.tail_repetition_loop(rec["content"] if rec["content"] is not None else gen_text)["is_loop"]
    return rec


def generate_and_judge(bundle, rows: list[dict], max_new: int, limit: int,
                       seconds: float = 0.0) -> tuple[dict, list[dict]]:
    """Greedy, one prompt at a time, through the G10 KV-cached decoder (Team 5's model itself has no cache).
    `seconds` > 0: no new prompt is started after that long; `per_row` keeps flags only (no text), in row-id order."""
    prompts = sorted(rows, key=lambda r: r["id"])[:limit]
    recs, t0, gen_tokens, stopped = [], time.perf_counter(), 0, False
    kv = bundle.kv_cache
    bundle.kv_cache = True  # rl-loop/g5_decode.py: same tokens as the re-forward path (test_team5_adapter parity test)
    for r in prompts:
        if seconds and time.perf_counter() - t0 > seconds:
            stopped = True
            break
        prompt = r["input_ids"][: r["prompt_len"]]
        mn = min(max_new, bundle.spec["block_size"] - len(prompt))
        if mn <= 0:
            continue
        seq, cmask, _ = bundle.sample(prompt, 1, mn, 0.0, None)
        gen = seq[0, len(prompt):][cmask[0]].tolist()
        rec = judge(bundle, prompt, gen)
        rec["row_id"] = r["id"]
        gen_tokens += rec["gen_tokens"]
        recs.append(rec)
    bundle.kv_cache = kv
    return summarize_judgements(recs, max_new, time.perf_counter() - t0, seconds, stopped), recs


def summarize_judgements(recs: list[dict], max_new: int, secs: float, seconds: float, stopped: bool) -> dict:
    """The generation summary. format_validity is message structure only; tool-call schema validity and visible-answer presence are reported
    on their own, and task success is None because nothing here scores a call's meaning."""
    gen_tokens = sum(x["gen_tokens"] for x in recs)
    n = max(len(recs), 1)
    reasons: dict[str, int] = {}
    markers: dict[str, int] = {}
    for x in recs:
        reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
        for m in x["markers_emitted"]:
            markers[m] = markers.get(m, 0) + 1
    with_calls = [x for x in recs if x.get("tool_call_valid") is not None]
    return {"prompts": len(recs), "format_validity": sum(x["valid"] for x in recs) / n,
            "tool_call_rate": sum(x.get("tool_calls", 0) > 0 or x.get("tool_call_valid") is False for x in recs) / n,
            "tool_call_validity": (sum(bool(x["tool_call_valid"]) for x in with_calls) / len(with_calls)) if with_calls else None,
            "visible_response_rate": sum(bool(x.get("visible_response")) for x in recs) / n, "task_success": None,
            "closed_im_end": sum(x["closed_im_end"] for x in recs) / n, "hit_budget": sum(x["hit_budget"] for x in recs) / n,
            **gen_diag.loop_summary(recs), "rows_emitting_marker": markers, "mean_gen_tokens": gen_tokens / n, "reasons": dict(sorted(reasons.items())),
            "decoding": "greedy, KV cache (g5_decode)", "max_new": max_new, "seconds": round(secs, 1),
            "gen_tokens_per_s": round(gen_tokens / max(secs, 1e-9), 1), "budget_seconds": seconds,
            "stopped_at_budget": stopped, "per_row": [[x["row_id"], int(bool(x["valid"])), int(bool(x["closed_im_end"])),
                                                   int(bool(x["hit_budget"])), int(x["gen_tokens"])] for x in recs]}


def eval_loss(wrapper: G5ForBench, rows: list[dict], device: str, micro_tokens: int) -> dict:
    """Teacher-forced masked NLL per supervised token on rows (the training loss, no gradient)."""
    total, count = 0.0, 0
    with torch.no_grad():
        for g in bench.plan_microbatches(rows, micro_tokens):
            b = bench.collate(g, 0)
            b = probe.Batch(*(t.to(device) for t in (b.input_ids, b.attention_mask, b.labels, b.kinds)))
            s, n = bench.target_nll_sum(wrapper, b)
            total += float(s)
            count += n
    return {"nll_per_target": total / max(count, 1), "targets": count, "rows": len(rows)}


class _NativeArtifacts:
    """Team 5's Artifacts as `DocumentWindows` reads them (byte lengths, pad and bos ids, identity), with `encode` replaced by the run's native
    encoder: the held-out text becomes the ids the pretraining and SFT rows use, not the tokenizer JSON's. Nothing is normalised here, so
    DocumentWindows' byte-conservation check refuses a text the native ids do not reproduce. Its identity names the dictionary, the encoder and the
    segmentation, so another codec never reuses a cached window file."""
    normalize_input = False

    def __init__(self, artifacts, native):
        self._artifacts, self._native = artifacts, native

    def encode(self, text: str) -> list[int]:
        return self._native.encode(text)

    def identity(self) -> dict:
        return {**self._artifacts.identity(), "native_encoder": {**dict(self._native.pins), "valid_vocab_size": self._native.valid_vocab_size,
                                                                 "segmentation": "NativeProtocol.encode (ChatSplicer plain text, no normalisation)"}}

    def __getattr__(self, name):
        return getattr(self._artifacts, name)


def native_artifacts(artifacts, native):
    """`artifacts` for the held-out windows: itself on the legacy route, the native-encoded view when a native protocol is attached."""
    return artifacts if native is None else _NativeArtifacts(artifacts, native)


def forgetting_bpb(bundle, heldout: Path, sources: Path | None, device: str, max_batch_tokens: int) -> dict:
    """Team 5's own evaluate() on Team 5's DocumentWindows: the pre-training held-out bpb, same code as train_week2."""
    if max_batch_tokens < 1:
        raise ValueError("max_batch_tokens must be at least 1; there is no default")
    g5 = sys.modules["week2.evaluation"] if "week2.evaluation" in sys.modules else __import__("week2.evaluation").evaluation
    data = sys.modules["week2.data"] if "week2.data" in sys.modules else __import__("week2.data").data
    if device == "mps":
        launch.install_mps_double_patch()
    native = getattr(bundle, "native", None)
    val = data.DocumentWindows(heldout, native_artifacts(bundle.artifacts, native), bundle.spec["block_size"], require_ids=False,
                               sources_path=sources)
    t0 = time.perf_counter()
    # native route: the padded-only head columns are not tokens, here as in the SFT loss
    model = bundle.model if native is None else _ValidLM(bundle.model, native.valid_vocab_size)
    res = g5.evaluate(model, val, 1, torch.device(device), contextlib.nullcontext, max_batch_tokens=max_batch_tokens)
    keep = {k: v for k, v in res.items() if k in ("val/bpb", "val/three_group_bpb") or k.startswith("val/groups/")
            or (k.startswith("val/slices/") and k.endswith("/bpb"))}
    keep["seconds"] = round(time.perf_counter() - t0, 1)
    return keep


# positions whose logits exist at once in the mask diagnostic: one chunk is a few [positions, vocabulary] float32 tensors, so the diagnostic's
# peak is set by this number and the head width, never by rows x length (4 rows of 2048 at the final head width would be 39 GiB per tensor)
MASK_CHECK_POSITIONS = 64


def mask_checks(wrapper: G5ForBench, rows: list[dict], device: str, bundle) -> dict:
    """On real rows: (1) every unsupervised shifted position has label IGNORE and every supervised one the next id;
    (2) the training loss equals the sum of per-position NLL over loss_mask==1 targets;
    (3) the loss is invariant to the logits at masked positions (noise there leaves it bit-identical), and perturbing the supervised logits
    does change it (the control that shows the check can fail).
    The head is applied to MASK_CHECK_POSITIONS positions at a time on the hidden states, so no [rows, positions, vocabulary] tensor exists."""
    out = {"rows": len(rows)}
    b = bench.collate(rows, 0)
    lab, ids, m = b.labels, b.input_ids, b.attention_mask
    want = torch.full_like(lab, probe.IGNORE)
    for i, r in enumerate(rows):
        n = len(r["input_ids"])
        for t in range(n - 1):
            if r["loss_mask"][t + 1] == 1:
                want[i, t] = r["input_ids"][t + 1]
    out["labels_match_mask"] = bool(torch.equal(lab, want))
    db = probe.Batch(*(t.to(device) for t in (b.input_ids, b.attention_mask, b.labels, b.kinds)))
    cap = int(MASK_CHECK_POSITIONS)
    gen = torch.Generator(device=device).manual_seed(0)      # not the global generator: the diagnostic must not move the training stream
    train_nll = manual = clean = noisy_sum = pert_sum = 0.0
    n_sup = 0
    with torch.no_grad():
        hidden = wrapper.model(db.input_ids, db.attention_mask).last_hidden_state[:, :-1, :]
        valid = db.attention_mask[:, 1:] == 1
        flat_h, flat_t, flat_l = hidden[valid], db.input_ids[:, 1:][valid], db.labels[valid]
        for a in range(0, flat_h.shape[0], cap):
            logits = wrapper.lm_head(flat_h[a:a + cap]).float()
            tgt, lbl = flat_t[a:a + cap], flat_l[a:a + cap]
            sup = lbl != probe.IGNORE
            s_c, n_c = probe.masked_nll_sum(logits[None], lbl[None])
            per = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
            train_nll += float(s_c)
            n_sup += n_c
            manual += float(per[sup].sum())
            clean += float(s_c)
            noisy = logits.clone()
            noisy[~sup] += torch.randn(int((~sup).sum()), logits.shape[-1], generator=gen, device=logits.device) * 10
            noisy_sum += float(probe.masked_nll_sum(noisy[None], lbl[None])[0])
            noisy = logits.clone()
            noisy[sup] += torch.randn(int(sup.sum()), logits.shape[-1], generator=gen, device=logits.device) * 10
            pert_sum += float(probe.masked_nll_sum(noisy[None], lbl[None])[0])
            del logits, per, noisy
    out["loss_equals_manual_masked_sum"] = abs(train_nll - manual) <= 1e-3 * max(1.0, abs(manual))
    out["loss_invariant_to_masked_logits"] = noisy_sum == clean
    out["supervised_perturbation_changes_loss"] = bool(n_sup) and pert_sum != clean
    out["logits_positions_per_chunk"] = cap
    out["supervised_targets"], out["context_positions"] = int(n_sup), int(((m[:, 1:] == 1) & (lab == probe.IGNORE)).sum())
    im_end = bundle.special["tokens"]["end_of_turn"]["id"]
    out["im_end_targets_supervised"] = int(((lab == im_end)).sum())
    out["assistant_header_supervised"] = any(r["loss_mask"][r["prompt_len"] - 1] == 1 for r in rows)
    return out


# ---------------------------------------------------------------- main


@no_grad()  # undotted: pr-guard reads '+@a.b' as an email
def marker_lift_stats(lm: nn.Module, rows: list[dict], marker_id: int, device: str, max_rows: int = 32,
                      mid_per_row: int = 32) -> dict:
    """log p(marker) at its supervised target positions (loss_mask 1; scored from the final hidden state one position
    earlier), eval mode, the first `max_rows` rows that have such a target. Also RMS(h) there and, on a KAS V2 head
    (`head.tok_c`), the marker rows' lift budget: z = h @ tok_c.T is what `head.tok_u[marker]` is multiplied by, so AdamW at
    lr moves that logit by at most lr * sum|z_i| per step (`sum_abs_z`, mean over positions), and by at most
    lr * sum_i |mean_p z_i| when one step must serve every position (`sum_abs_mean_z`). work/adp-2026-11-24/PREREG_marker_lr.md.
    `mid_logprob`: log p(marker) at MID-reply supervised positions of the same rows (loss_mask 1, token not the marker; up
    to `mid_per_row` evenly spaced per row), and `end_minus_mid`: the selectivity reached. The marker rows alone cannot
    tell a turn end from mid-reply (they see only z); the method has to supply that through h."""
    was = lm.training
    lm.eval()
    tok_c = getattr(getattr(lm, "head", None), "tok_c", None)
    lps, hs, mids, used = [], [], [], 0
    for r in rows:
        if used >= max_rows:
            break
        ids, mask = r["input_ids"], r["loss_mask"]
        pos = [t for t in range(1, len(ids)) if ids[t] == marker_id and mask[t]]
        if not pos:
            continue
        x = torch.tensor([ids], device=device)
        h = lm.hidden(x, torch.ones_like(x, dtype=torch.bool))[0]
        hp = h[torch.tensor([t - 1 for t in pos], device=device)]
        lps.append(torch.log_softmax(lm.head(hp).float(), -1)[:, marker_id].double().cpu())
        mid = [t for t in range(1, len(ids)) if mask[t] and ids[t] != marker_id]
        if mid:
            mid = [mid[int(j * len(mid) / min(mid_per_row, len(mid)))] for j in range(min(mid_per_row, len(mid)))]
            hm = h[torch.tensor([t - 1 for t in mid], device=device)]
            mids.append(torch.log_softmax(lm.head(hm).float(), -1)[:, marker_id].double().cpu())
        hs.append(hp.float().cpu())
        used += 1
    lm.train(was)
    if not hs:
        return {"marker_id": marker_id, "rows": 0, "positions": 0}
    lp, h = torch.cat(lps), torch.cat(hs)
    out = {"marker_id": marker_id, "rows": used, "positions": int(lp.numel()), "mean_logprob": float(lp.mean()),
           "rms_h": float(h.pow(2).mean().sqrt())}
    if mids:
        mlp = torch.cat(mids)
        out.update(mid_positions=int(mlp.numel()), mid_logprob=float(mlp.mean()),
                   end_minus_mid=float(lp.mean() - mlp.mean()))
    if isinstance(tok_c, torch.Tensor):
        z = h @ tok_c.detach().float().cpu().t()
        out.update(sum_abs_z=float(z.abs().sum(-1).mean()), sum_abs_mean_z=float(z.mean(0).abs().sum()), rank=int(z.shape[1]))
    return out


# work/adp-2026-11-24/PREREG_marker_lr.md, Amendment A1: the marker rows must cover 1.3 x (prior floor 18.79 + 3.0) nats.
MARKER_DEFICIT_NATS = 18.79 + 3.0
MARKER_MARGIN = 1.3


def marker_budget(marker_lr: float, multipliers: list[float], stats: dict) -> dict | None:
    """The lift the marker rows could reach on the logged run: marker_lr x S x sum|z| x c, with S the sum of the completed
    steps' schedule multipliers and c = sum|mean z| / sum|z| at im_end's targets (before training). `under_margin` says
    the frozen arms' chat column is budget-limited, not method-limited. None without a KAS head (no z)."""
    if not stats or not stats.get("sum_abs_z"):
        return None
    S = float(sum(multipliers))
    c = stats["sum_abs_mean_z"] / stats["sum_abs_z"]
    budget = marker_lr * S * stats["sum_abs_z"] * c
    need = MARKER_MARGIN * MARKER_DEFICIT_NATS
    return {"marker_lr": marker_lr, "steps": len(multipliers), "S": S, "sum_abs_z": stats["sum_abs_z"], "coherence": c,
            "budget_nats": budget, "required_nats": need, "under_margin": budget < need,
            "flag": "marker budget under the preregistered margin" if budget < need else None}


def read_rows(path: Path, split: str, native=None, require_split: bool = False) -> list[dict]:
    """Rows of a file, all of one split. With a native protocol (the bundle's codec pins and valid vocabulary) every row must be a valid
    sft-record-v1 record of exactly that dictionary and encoder with ids below the valid vocabulary (PT-010 validator), else the run
    stops before training; without one, a native record is refused (a legacy bundle's embedding does not match its ids)."""
    rows = []
    with open(path, encoding="utf-8") as f:                 # a stream: no second copy of the whole file as one string and one list of lines
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) > MAX_ROWS_PER_FILE:
                    raise SystemExit(f"{path}: more than {MAX_ROWS_PER_FILE} rows: this consumer holds a file's rows in memory (a bounded pilot); "
                                     "a larger source needs shard files with an index and a bounded shuffle, which is not wired here")
    if require_split and any("split" not in r for r in rows):
        raise SystemExit(f"{path}: the receipt binds no role to this file, so every row must name its own split ({split!r}); "
                         f"{sum('split' not in r for r in rows)} rows do not")
    schema = [r.get("schema") == NATIVE_SCHEMA for r in rows]
    # a native record has no `split` of its own: the file named by --train/--eval is the membership. A split it does carry must agree.
    bad = [r["id"] for r, is_native in zip(rows, schema) if (r.get("split") != split if not (native is not None and is_native) else r.get("split", split) != split)]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} rows are not split={split!r}, e.g. {bad[:2]}")
    if native is None:
        if any(schema):
            raise SystemExit(f"{path}: {sum(schema)} rows are sft-record-v1 records but the adapter config has no `native` block: "
                             "the model would train on ids its embedding was not built for")
        return rows
    if not all(schema):
        raise SystemExit(f"{path}: {len(rows) - sum(schema)} rows are not sft-record-v1 records (legacy re-tokenised rows) but the adapter "
                         "config is native, e.g. " + str([r["id"] for r, ok in zip(rows, schema) if not ok][:2]))
    nc = _native_codec_module()
    expect = {**native.pins, "vocab_size": native.valid_vocab_size}
    for r in rows:
        try:
            nc.validate_record(r, expect_codec=expect)
        except ValueError as exc:
            raise SystemExit(f"{path}: row {r.get('id')}: {exc}") from None
        _derive_prompt_len(r, path)
    return rows


def _derive_prompt_len(r: dict, path) -> int:
    """The generation prefix of a validated native record: it ends where its first trained turn's body begins (the mask is exactly the bodies of the
    trained turns, so that is also the index of the first 1). Set on the row. A prompt_len the record carries is not sealed by its content hash:
    it is checked against the derivation and refused when they differ, never trusted. A record with no trained turn has no target."""
    trained = [t for t in r["turns"] if t["train"]]
    if not trained:
        raise SystemExit(f"{path}: row {r.get('id')}: no trained assistant turn, so no supervised target")
    first = trained[0]["body"]
    if r["loss_mask"][first] != 1 or (first and r["loss_mask"][first - 1] == 1):
        raise SystemExit(f"{path}: row {r.get('id')}: the loss mask does not start at the first trained turn's body ({first})")
    if "prompt_len" in r and r["prompt_len"] != first:
        raise SystemExit(f"{path}: row {r.get('id')}: prompt_len {r['prompt_len']!r} is not the {first} its turn table and mask give")
    r["prompt_len"] = first
    return first


def preflight_rows(path: Path, split: str, require_split: bool = False) -> tuple[int, int]:
    """Before the model is built: the file is inside the byte limit and every native row of it is inside the record limit, is a self-consistent
    sft-record-v1 record with a derivable generation prefix (codec pins are checked once the bundle's protocol exists), and the rows and tokens
    this consumer would hold are inside the pilot envelope. Legacy rows are left to read_rows. Returns (native rows, tokens) seen."""
    nc, seen, tokens = None, 0, 0
    size = Path(path).stat().st_size
    if size > MAX_FILE_BYTES:
        raise SystemExit(f"{path}: {size} bytes is over the {MAX_FILE_BYTES}-byte limit of this bounded pilot; {SHARD_ROUTE}")
    with open(path, "rb") as f:
        for raw in f:
            if not raw.strip():
                continue
            if len(raw) > MAX_RECORD_BYTES:
                raise SystemExit(f"{path}: a record of {len(raw)} bytes is over the {MAX_RECORD_BYTES}-byte record limit")
            r = json.loads(raw)
            if "split" in r and r["split"] != split:
                raise SystemExit(f"{path}: row {r.get('id')} is not split={split!r} (it names {r['split']!r}); this file is given as the {split!r} role")
            if require_split and "split" not in r:
                raise SystemExit(f"{path}: the receipt binds no role to this file, so row {r.get('id')} must name its own split ({split!r})")
            if r.get("schema") != NATIVE_SCHEMA:
                continue
            nc = nc or _native_codec_module()
            try:
                nc.validate_record(r)
            except ValueError as exc:
                raise SystemExit(f"{path}: row {r.get('id')}: {exc}") from None
            _derive_prompt_len(r, path)
            seen += 1
            tokens += len(r["input_ids"])
            if seen > MAX_ROWS_PER_FILE:
                raise SystemExit(f"{path}: more than {MAX_ROWS_PER_FILE} rows: this consumer holds a file's rows in memory (a bounded pilot); {SHARD_ROUTE}")
            if tokens > MAX_RETAINED_TOKENS:
                raise SystemExit(f"{path}: more than {MAX_RETAINED_TOKENS} tokens: this consumer holds every row in memory (a bounded pilot); {SHARD_ROUTE}")
    return seen, tokens


NATIVE_SCHEMA = "sft-record-v1"
MAX_ROWS_PER_FILE = 100_000     # pilot size: the rows of a file are held in memory (see sft_slice_v1.MAX_SLICE_ROWS)
# bytes and tokens bound the pilot as rows do (sft_limits.py: the measured envelope shared with the receipt writer)


def _native_codec_module():
    p = str(HERE.parent / "sft")
    if p not in sys.path:
        sys.path.insert(0, p)
    import native_route  # noqa: PLC0415
    return native_route.native_codec_module()


ROLES = ("train", "eval")


def bind_roles(path: Path, files: dict) -> dict:
    """The roles of a slice receipt checked against the files the run was given, before any model is built: each file is the one the receipt names
    for exactly that role, the same artifact is never in both roles (same path, same bytes, or two directories sharing a basename), and the content
    hash matches. A native-files receipt must bind every file to a role; an older receipt without a binding is usable only when every row names its
    own split (`split_bound` False tells the row readers to require it). Returns what was validated, including the digests, so they are hashed once."""
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    entries, kind = rec.get("files") or {}, rec.get("kind")
    unknown = sorted(set(files) - set(ROLES))
    if unknown:
        raise SystemExit(f"{path}: role {unknown[0]!r} is not one of {ROLES}")
    names = {role: Path(f).name for role, f in files.items()}
    if len({Path(f).resolve() for f in files.values()}) != len(files):
        raise SystemExit(f"{path}: the same file is given in both roles ({names}): a file cannot be the training and the evaluation population")
    if len(set(names.values())) != len(names):
        raise SystemExit(f"{path}: ambiguous basenames {names}: a receipt names its files by basename, so two roles cannot share one")
    digests = {role: stream_sha256(f) for role, f in files.items()}
    if len(set(digests.values())) != len(digests):
        raise SystemExit(f"{path}: the same content is given in both roles ({names}): a file cannot be the training and the evaluation population")
    bound = {}
    for role, file in files.items():
        name = names[role]
        want = (entries.get(name) or {})
        if digests[role] != want.get("sha256"):
            raise SystemExit(f"{file}: sha256 {digests[role]} is not the one the slice receipt names for {name} ({want.get('sha256')})")
        split = want.get("split")
        if kind == "native-files" and split not in ROLES:
            raise SystemExit(f"{path}: the receipt binds no valid role to {name} (split {split!r}); regenerate it with the native-files writer")
        if split is not None and split not in ROLES:
            raise SystemExit(f"{path}: the receipt binds {name} to role {split!r}, which is not one of {ROLES}")
        if split is not None and split != role:
            raise SystemExit(f"{path}: the receipt binds {name} to the {split!r} role but it was given as the {role!r} role: the roles are swapped or mistaken")
        if "roles" in rec and rec["roles"].get(role) != name:
            raise SystemExit(f"{path}: the receipt names {rec['roles'].get(role)!r} for the {role!r} role, not {name}")
        bound[role] = {"file": name, "sha256": digests[role], "role": role, "split_bound": split is not None}
    if kind == "native-files" and (not isinstance(rec.get("roles"), dict) or set(rec["roles"]) != set(files)):
        raise SystemExit(f"{path}: a native-files receipt must name the file of each role ({sorted(files)}) in `roles`; regenerate it")
    return bound


def check_receipt(path: Path, native, block_size: int, files: dict, bound: dict | None = None) -> dict:
    """The slice receipt (slice.json) the rows came with: its route, codec pins and length profile must be this run's, each row file must be the
    bytes it names, and each must be bound to the role it is given as (`bind_roles`, run earlier by the trainer so a swap fails before the model is
    built). Returns what the consumer saw (the consumer receipt, which the resume identity includes), role bindings among it. Raises SystemExit."""
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    if native is None or rec.get("route") != "native":
        raise SystemExit(f"{path}: the slice receipt route is {rec.get('route')!r}; a receipt needs a native slice and a native adapter config")
    for key, want in native.pins.items():
        if (rec.get("codec") or {}).get(key) != want:
            raise SystemExit(f"{path}: slice codec {key} {(rec.get('codec') or {}).get(key)} is not this run's {want}")
    if not isinstance(rec.get("max_tokens"), int) or rec["max_tokens"] > block_size:
        raise SystemExit(f"{path}: slice length profile {rec.get('max_tokens')} is above the model's block size {block_size}")
    bound = bound or bind_roles(path, files)
    seen = {role: {"file": b["file"], "sha256": b["sha256"], "role": b["role"]} for role, b in bound.items()}
    return {"slice_receipt_sha256": stream_sha256(path), "max_tokens": rec["max_tokens"],
            "firewall_record_sha256": rec.get("firewall_record_sha256"), "codec": rec["codec"], "files": seen,
            "roles": {role: b["file"] for role, b in bound.items()}}


def routing_probe(lm: nn.Module, rows: list[dict], device: str, micro_tokens: int) -> torch.Tensor | None:
    """Dense routing weights [L, N, E] of Team 5's MoE layers on `rows` (eval mode, no gradient, real tokens only),
    read by rl-loop/routing.py's MoE pre-hook. None for a model without G5 MoE layers."""
    import routing  # noqa: PLC0415  rl-loop/routing.py
    n_layers = len(routing.g5_moe_modules(lm))
    if not n_layers:
        return None
    was = lm.training
    lm.eval()
    masks = []
    try:
        with torch.no_grad(), routing.record(lm) as store:
            for g in bench.plan_microbatches(rows, micro_tokens):
                b = bench.collate(g, 0)
                valid = b.attention_mask.to(device).bool()
                lm(b.input_ids.to(device), valid)
                masks.append(valid.reshape(-1).cpu())
    finally:
        lm.train(was)
    return routing.stack_layers(store, n_layers)[:, torch.cat(masks)]


def sort_header_metadata(path: Path) -> None:
    """safetensors writes the metadata keys in an order that changes from save to save, so equal tensors gave different
    file hashes. Rewrite the header with those keys sorted; its length and the tensor data stay as they are."""
    with open(path, "r+b") as f:
        n = int.from_bytes(f.read(8), "little")
        raw = f.read(n)
        head = json.loads(raw)
        head["__metadata__"] = dict(sorted(head["__metadata__"].items()))
        new = json.dumps(head, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(new) != len(raw.rstrip(b" ")):
            raise RuntimeError(f"{path}: rewriting the safetensors header would change its length")
        f.seek(8)
        f.write(new.ljust(n))


def save_state(lm: nn.Module, path: Path, meta: dict) -> str:
    from safetensors.torch import save_file

    sd = {k: v.detach().cpu().contiguous() for k, v in lm.state_dict().items()}
    save_file(sd, str(path), metadata={k: str(v) for k, v in meta.items()})
    sort_header_metadata(path)  # same tensors and metadata -> same sha256, e.g. a resumed and an unbroken run
    return hashlib.sha256(path.read_bytes()).hexdigest()


# arguments that only say where outputs go or how often to log and save: they may differ between a run and its resume
_RESUME_FREE = ("out", "log_every", "save_every", "max_train_seconds", "optim_state_out", "keep_weights_dir",
                "keep_run_id", "team7_ckpt_remote", "team7_run_id", "team7_local_root", "team7_export_path",
                "team7_allow_unchecked_env", "exposure_budget",
                "slice_receipt")  # the receipt is bound by its own hash (consumer_receipt), and a run without one keeps its old key


# on the native route these name files whose bytes are bound by their own hash in the key (training rows, evaluation rows, held-out text and
# its source map), so moving byte-identical files does not change the run; the legacy route keeps its key as it was
_NATIVE_PATH_ARGS = ("train", "eval", "heldout", "heldout_sources")


def _file_sha(path) -> str | None:
    return stream_sha256(path) if path else None


def resume_key(args, spec: dict, base_model: nn.Module, native=None, receipt: dict | None = None) -> str:
    """What a resumed run must share with the run that saved the state: the arguments, the training rows, the model
    spec and every tensor of the base checkpoint (`base_model` before a method is applied). On the native route also the validated slice receipt
    (its content digest and what it admitted: codec, length profile, firewall record, files) and the bytes of every evaluation input that shapes the
    report, so an admission, length profile or evaluation population that changed at an unchanged path is a different run."""
    h = hashlib.sha256()
    for name, t in sorted(base_model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    free = _RESUME_FREE + (_NATIVE_PATH_ARGS if native is not None else ())
    return json.dumps({"args": {k: str(v) for k, v in sorted(vars(args).items()) if k not in free},
                       "train_sha256": stream_sha256(args.train),
                       "spec": spec, "base_state_sha256": h.hexdigest(),
                       **({"native": native.identity(), "receipt": receipt,
                           "eval_sha256": _file_sha(getattr(args, "eval", None)), "heldout_sha256": _file_sha(getattr(args, "heldout", None)),
                           "heldout_sources_sha256": _file_sha(getattr(args, "heldout_sources", None))} if native is not None else {}),
                       **({"exposure": _EXPOSURE.identity()} if _EXPOSURE is not None else {})}, sort_keys=True, default=str)


_EXPOSURE = None   # the run's ExposureGuard (--exposure-budget, V3-PK-005); None = the budget is off


def run(args) -> dict:
    global _EXPOSURE
    tokenizer_sha = os.environ.get("TOKENIZER_SHA")
    block = json.loads(args.exposure_budget.read_text(encoding="utf-8")) if getattr(args, "exposure_budget", None) else None
    _EXPOSURE = exposure_guard.from_config(block, Path(args.out).name, paid_launch=getattr(args, "paid_launch", False))
    try:
        return _train(args)
    except BaseException as exc:    # a failed update frees its hold and rolls the ledger back to the last checkpoint; the attempt stays spent
        if _EXPOSURE is not None:
            _EXPOSURE.fail_quietly(exc)   # a failing ledger must not hide the error that is propagating
        raise
    finally:  # a Team 7 run may name its tokenizer in the environment: leave the caller's as it was
        _EXPOSURE = None
        if tokenizer_sha is None:
            os.environ.pop("TOKENIZER_SHA", None)
        else:
            os.environ["TOKENIZER_SHA"] = tokenizer_sha


def _train(args) -> dict:
    import team5_adapter as ta

    if args.team7_ckpt_remote:
        _refuse_more_than_one_process()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    bound = bind_roles(args.slice_receipt, {"train": args.train, "eval": args.eval}) if getattr(args, "slice_receipt", None) else None
    held = 0
    for path, split in ((args.train, "train"), (args.eval, "eval")):      # cheap row checks first: a bad file must not trigger a model load
        held += preflight_rows(path, split, bool(bound) and not bound[split]["split_bound"])[1]
        if held > MAX_RETAINED_TOKENS:
            raise SystemExit(f"{path}: the train and eval rows together are more than {MAX_RETAINED_TOKENS} tokens: this consumer holds every row in "
                             f"memory (a bounded pilot); {SHARD_ROUTE}")
    result = ta.build(args.adapter_config, device=device)
    bundle = result.require_bundle()
    lm = bundle.model
    save_every = getattr(args, "save_every", 0)
    native = getattr(bundle, "native", None)
    wrapper = G5ForBench(lm, None if native is None else native.valid_vocab_size)
    if native is not None and not getattr(args, "slice_receipt", None):
        raise SystemExit("native rows need --slice-receipt (the slice.json the rows came with): without it nothing binds their codec, length "
                         "profile and file bytes to this run")
    need = {role: bool(bound) and not bound[role]["split_bound"] for role in ROLES}
    train_rows = read_rows(args.train, "train", native, need["train"])
    eval_rows = read_rows(args.eval, "eval", native, need["eval"])
    receipt = None
    if getattr(args, "slice_receipt", None):
        receipt = check_receipt(args.slice_receipt, native, bundle.spec["block_size"], {"train": args.train, "eval": args.eval}, bound)
    # the inputs are validated first (the receipt's codec, length profile and file hashes), then they are part of the key; still before any forward
    run_key = resume_key(args, bundle.spec, lm, native, receipt) if save_every else None
    over = [r["id"] for r in train_rows + eval_rows if len(r["input_ids"]) > bundle.spec["block_size"]]
    if over and not args.drop_over_block:
        raise SystemExit(f"{len(over)} rows exceed block_size {bundle.spec['block_size']}; re-render with --max-tokens")
    if over:  # counted, never truncated
        cap = bundle.spec["block_size"]
        train_rows = [r for r in train_rows if len(r["input_ids"]) <= cap]
        eval_rows = [r for r in eval_rows if len(r["input_ids"]) <= cap]
        if not train_rows or not eval_rows:
            raise SystemExit(f"no rows fit block_size {cap}")
    if args.team7_ckpt_remote:
        for split, rows in (("train", train_rows), ("eval", eval_rows)):  # Team 7's probe reads the first row of each
            if len(rows[0]["input_ids"]) < 2:
                _refuse(f"the first {split} row ({rows[0]['id']}) has fewer than 2 tokens: Team 7's probe loss on it "
                        "would test nothing")
        tokenizer = (getattr(bundle, "manifest", None) or {}).get("tokenizer", {}).get("sha256")
        if tokenizer:  # Team 7 compares it on restore; unset, both sides would say "unknown"
            os.environ["TOKENIZER_SHA"] = os.environ.get("TOKENIZER_SHA") or tokenizer
    report = {"schema": "g10-capstone-sft/1", "args": {k: str(v) for k, v in vars(args).items()},
              "adapter_status": result.status, "model_spec": bundle.spec, "train_rows": len(train_rows),
              "rows_dropped_over_block": len(over),
              "eval_rows": len(eval_rows), "route": "legacy-tokenizer" if native is None else "native",
              **({"native": native.identity()} if native is not None else {}), **({"consumer_receipt": receipt} if receipt else {}),
              "hardware": bench.hardware_label(device), "torch": torch.__version__}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lm.eval()
    report["mask_checks"] = mask_checks(wrapper, sorted(train_rows, key=lambda r: r["id"])[:4], device, bundle)
    pre, pre_recs = None, []
    if not args.no_before:  # --no-before: another arm of the same job already measured this base model
        pre = {"eval_loss": eval_loss(wrapper, eval_rows, device, args.micro_tokens)}
        if args.heldout:
            pre["forgetting"] = forgetting_bpb(
                bundle, args.heldout, args.heldout_sources, device, args.eval_batch_tokens
            )
        pre["generation"], pre_recs = generate_and_judge(bundle, eval_rows, args.gen_max_new, args.gen_limit,
                                                         args.gen_seconds)
        if args.rl_tasks and args.rl_ids:
            import day_one_probe  # noqa: PLC0415
            pre["rl_screen"] = day_one_probe.rl_screen_bundle(bundle, args.rl_tasks, args.rl_ids, args.rl_k,
                                                              args.rl_max_new, device, args.rl_limit,
                                                              args.rl_seconds)
    report["before"] = pre
    routing_rows = sorted(eval_rows, key=lambda r: r["id"])[: args.routing_rows] if args.log_routing else []
    routing_before = routing_probe(lm, routing_rows, device, args.micro_tokens) if routing_rows else None
    marker_ids = [bundle.artifacts.tokenizer.token_to_id(render.T[n]) for n in MARKER_NAMES]
    if args.train_router and args.method != "full":
        raise SystemExit("--train-router applies to --method full only (LoRA, DT and markers never train the router)")
    method_info = apply_method(lm, args.method, args)
    marker_param = enable_head_rows(lm, marker_ids) if args.marker_rows else None
    if args.method == "markers" and marker_param is None:
        raise SystemExit("--method markers needs --marker-rows")
    if marker_param is not None:
        if args.method == "full":
            raise SystemExit("--marker-rows is a control for frozen methods; full FT already trains the head")
        if args.wd != 0:
            raise SystemExit("--marker-rows needs --wd 0")
        method_info["hybrid"] = {"head_rows": marker_ids, "marker_lr": args.marker_lr}
    if args.method == "dt":
        rng = random.Random(10_000 + args.seed)
        calib = [train_rows[i] for i in rng.sample(range(len(train_rows)), min(args.dt_calib_rows, len(train_rows)))]
        cb = [bench.collate(g, 0) for g in bench.plan_microbatches(calib, args.micro_tokens)]
        scores = dtmask.wanda_scores(wrapper, ({"input_ids": b.input_ids, "attention_mask": b.attention_mask}
                                               for b in cb), device)
        # scores are keyed by the wrapper's module names ("lm.blocks..."), so the prior is applied through it too
        method_info["wanda_prior"] = dtmask.apply_wanda_prior(wrapper, scores, args.dt_eta, args.dt_prior_strength,
                                                              unseen=args.dt_unseen)
        method_info["wanda_layers_without_tokens"] = len(dtmask.masked_layers(wrapper)) - len(scores)
        method_info["deletion_at_init"] = dtmask.deletion_stats(lm)
        method_info["unseen_at_init"] = dtmask.unseen_report(lm, method_info["wanda_prior"]["unseen_layer_names"])
        method_info["band_at_init"] = dtmask.band_stats(lm)
    report["method"] = method_info
    im_end_id = bundle.special["tokens"]["end_of_turn"]["id"]
    report["im_end_at_targets"] = {"before": marker_lift_stats(lm, eval_rows, im_end_id, device)}
    router_frozen = not (args.method == "full" and args.train_router)
    # full FT with frozen routers still has frozen tensors (the routers, every buffer): hash them like the other methods
    frozen_before = bench.frozen_sha256(lm, marker_ids if marker_param is not None else None) if router_frozen else None
    import router as g10_router  # noqa: PLC0415  rl-loop/router.py
    if router_frozen:
        g10_router.assert_router_frozen(lm)  # mechanically, before the optimizer sees a parameter
    router_before = g10_router.router_checksum(lm)
    bias_before = g10_router.router_bias_checksum(lm)  # every method, full FT included: the bias is a buffer
    params = [p for p in lm.parameters() if p.requires_grad]
    import hybrid_optim as ho  # noqa: PLC0415  capstone/hybrid_optim.py
    opt_kind = getattr(args, "optimizer", "adamw")
    opt = ho.build_optimizer(
        lm.named_parameters(),
        kind=opt_kind,
        lr=args.lr,
        muon_lr=getattr(args, "muon_lr", 6e-3),
        wd=args.wd,
        betas=(0.9, 0.95),
        eps=1e-8,
        marker_param=marker_param,
        marker_lr=args.marker_lr if marker_param is not None else None,
        dt_gate_optim=getattr(args, "dt_gate_optim", "adamw"),
        skip_zero_grad_muon=True,
    )
    if args.method == "dt":
        watch_name, layer0 = dtmask.masked_layers(lm)[0]
        watch_name, watch = watch_name + ".gate", layer0.gate
    elif args.method == "lora":
        watch_name, watch = "blocks.0.attn.q.lora_B", lm.blocks[0].attn.q.lora_B
    elif args.method == "markers":
        watch_name, watch = f"{ta.head_access(lm)['per_token_name']} (marker rows)", marker_param
    else:
        watch_name, watch = "blocks.0.attn.q.weight", lm.blocks[0].attn.q.weight
    lm.train()
    rng = random.Random(args.seed)
    order: list[int] = []
    log = []
    on_cuda = str(device).startswith("cuda")
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    # --save-every: resumable state (a crash or a killed session continues from the last save, bit-identical on CPU).
    # Loaded here, after every "before" measurement and checksum was taken on the untrained model. With
    # --team7-ckpt-remote the state goes through Team 7's Checkpointer, otherwise into <out>/train_state.pt.
    ckpt = out / "train_state.pt"
    start_step, prior_s, prior_peak = 0, 0.0, 0
    t0 = 0.0  # set below, once a resume has told us how long the earlier sessions trained

    def trainer_state(done: int) -> dict:
        """What a resume needs beyond the model, the optimizer and the global random generators."""
        st = {"step": done, "optim_seconds": opt.optim_seconds, "optim_steps": opt.steps, "rng": rng.getstate(),
              "order": list(order), "log": list(log), "elapsed_s": time.perf_counter() - t0,
              "peak_bytes": max(prior_peak, torch.cuda.max_memory_allocated(device)) if on_cuda else 0}
        if args.method == "dt":
            st["dt_steps"] = [layer.current_step for _, layer in dtmask.masked_layers(lm)]
        if "writeback_step1" in report:
            st["writeback_step1"] = report["writeback_step1"]
        if _EXPOSURE is not None:   # V9-PT-001: capture is PURE. The ledger checkpoint is prepared once per save request (prepare_exposure), and this state names it
            st["exposure"] = _EXPOSURE.state()
        return st

    def prepare_exposure(done: int) -> None:
        """One ledger checkpoint per explicit model save, made BEFORE the state is captured so that the state names it (V9-PT-001)."""
        if _EXPOSURE is not None:
            _EXPOSURE.checkpoint(f"state{done}")

    def apply_trainer_state(st: dict) -> None:
        if args.method == "dt":  # each mask's schedule position sets alpha and is not a tensor of the model's state
            for (_, layer), n in zip(dtmask.masked_layers(lm), st["dt_steps"], strict=True):
                layer.current_step = n
        opt.optim_seconds, opt.steps = st["optim_seconds"], st["optim_steps"]  # plain AdamW states carry neither
        rng.setstate(st["rng"])
        order[:], log[:] = st["order"], st["log"]
        if _EXPOSURE is not None:
            _EXPOSURE.restore(st.get("exposure"))
        if "writeback_step1" in st:
            report["writeback_step1"] = st["writeback_step1"]

    team7 = None
    resumed = None
    if save_every and args.team7_ckpt_remote:
        if ckpt.exists():
            raise SystemExit(f"{ckpt} holds a local resume state, not one of Team 7's Checkpointer; resume it without "
                             "--team7-ckpt-remote, or delete it")
        team7 = _Team7Resume(args, out, lm, opt, run_key, train_rows, device, trainer_state, apply_trainer_state,
                             frozen_keys=[n for n, _ in g10_router.router_params(lm)] if router_frozen else [])
        resumed = team7.restore()
    elif save_every and ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        if st["key"] != run_key:
            raise SystemExit(f"{ckpt} belongs to a different run; delete it or change --out")
        lm.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["opt"])
        apply_trainer_state(st)
        random.setstate(st["py_random"])
        torch.set_rng_state(st["torch_rng"])
        if on_cuda:
            torch.cuda.set_rng_state(st["cuda_rng"], device)
        resumed = st
    if resumed is None and _EXPOSURE is not None:
        _EXPOSURE.restore(None)    # V6-PK-007: no saved state: the model is the origin; work completed but never saved leaves the accepted lineage
    if resumed is not None:
        start_step, prior_s, prior_peak = resumed["step"], resumed["elapsed_s"], resumed["peak_bytes"]
        report["resumed_from_step"] = start_step
        print(json.dumps({"resumed_from_step": start_step}), flush=True)
    t0 = time.perf_counter() - prior_s  # elapsed time counts the earlier sessions' training
    # --max-train-seconds counts the earlier sessions too. Under Team 7's supervisor it is the limit of one session:
    # exit 75 starts the same command again, which would otherwise stop after one update every time.
    cap_t0 = time.perf_counter() if team7 is not None else t0
    with block_recompute(lm, getattr(args, "grad_checkpointing", False)) as recompute_blocks:
        report["grad_checkpointing_blocks"] = recompute_blocks
        longest = max((len(r["input_ids"]) for r in train_rows), default=0)
        for step in range(start_step, args.steps):
            if _EXPOSURE is not None:   # hold the update's allowance before the batch is drawn or anything is dispatched
                try:
                    _EXPOSURE.reserve(step + 1, args.batch * longest)
                except exposure_guard.ExposureRefused as exc:
                    report["stopped_early"] = {"exposure_refused": str(exc), "after_step": step}
                    print(json.dumps({"stopped_early": report["stopped_early"]}), flush=True)
                    break
            if len(order) < args.batch:
                perm = list(range(len(train_rows)))
                rng.shuffle(perm)
                order += perm
            take, order = order[: args.batch], order[args.batch:]
            mbs = [bench.collate(g, 0) for g in bench.plan_microbatches([train_rows[i] for i in take], args.micro_tokens)]
            lr = bench.lr_at(step, args)
            opt.scale_lr(lr / args.lr if args.lr > 0 else 1.0)
            opt.zero_grad(set_to_none=True)
            loss, count = bench.accumulate(wrapper, mbs, device)
            if not math.isfinite(loss):  # before clip and before opt.step: weights and optimizer state stay untouched
                raise SystemExit(f"non-finite loss at step {step + 1}")
            reg_val = None
            if args.method == "dt" and args.dt_lambda > 0:
                reg_val = dtmask.regulariser_backward_(lm, dtmask.lambda_at(step, args.steps, args.dt_lambda))
                if not math.isfinite(reg_val):
                    raise SystemExit(f"non-finite DT regulariser at step {step + 1}")
            try:
                gn = torch.nn.utils.clip_grad_norm_(params, args.clip, error_if_nonfinite=True)
            except RuntimeError as exc:
                raise SystemExit(f"non-finite gradient norm at step {step + 1}: {exc}") from exc
            sel = (lambda t: t[marker_ids]) if args.method == "markers" else (lambda t: t)
            if step == 0:
                p0, g0 = sel(watch.detach()).clone(), sel(watch.grad.detach()).clone()
            opt.step(sync_fn=lambda: bench.sync(device))
            if args.method == "dt":
                dtmask.step_all(lm)
            if step == 0 and opt_kind == "adamw":
                wlr = lr * args.marker_lr / args.lr if args.method == "markers" else lr
                report["writeback_step1"] = {"tensor": watch_name, "storage_dtype": str(watch.dtype), "lr": wlr,
                                             **bench.writeback_check(p0.cpu(), g0.cpu(), sel(watch.detach()).cpu(), wlr,
                                                                     args.wd, 1e-8)}
            if _EXPOSURE is not None:   # what the update really processed: the real (non-padding) tokens of its batch
                real = sum(len(train_rows[i]["input_ids"]) for i in take)
                _EXPOSURE.record(processed=real, supervised=int(count))
            rec = {"step": step + 1, "loss": loss, "targets": count, "lr": lr, "grad_norm": float(gn)}
            if reg_val is not None:
                rec["reg"] = reg_val
            if (step + 1) % args.log_every == 0 or step == 0 or step + 1 == args.steps:
                bench.sync(device)
                rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
                print(json.dumps(rec), flush=True)
            log.append(rec)
            capped = bool(args.max_train_seconds) and step + 1 < args.steps \
                and time.perf_counter() - cap_t0 > args.max_train_seconds
            if save_every and step + 1 < args.steps and (capped or (step + 1) % save_every == 0):
                bench.sync(device)
                prepare_exposure(step + 1)
                if team7 is not None:
                    team7.save(step + 1, "time_cap" if capped else "interval", sum(r["targets"] for r in log))
                else:
                    extra = {"cuda_rng": torch.cuda.get_rng_state(device)} if on_cuda else {}
                    tmp = ckpt.with_suffix(".pt.tmp")
                    torch.save({"key": run_key, "model": lm.state_dict(), "opt": opt.state_dict(),
                                "py_random": random.getstate(), "torch_rng": torch.get_rng_state(),
                                **trainer_state(step + 1), **extra}, tmp)
                    os.replace(tmp, ckpt)
                    if _EXPOSURE is not None:   # V9-PT-001: the local file is durable now: its ledger checkpoint becomes the accepted parent
                        _EXPOSURE.confirm()
            if capped:
                report["stopped_early"] = {"after_step": step + 1, "cap_seconds": args.max_train_seconds}
                if team7 is not None:  # committed, not finished: Team 7's "run me again"
                    report["stopped_early"]["exit_code"] = team7.ckpt.EXIT_RETRY
                print(json.dumps({"stopped_early": report["stopped_early"]}), flush=True)
                break
    bench.sync(device)
    train_elapsed = time.perf_counter() - t0
    if team7 is not None:
        report["team7_resume"] = team7.finish()
    report["train_peak_memory_bytes"] = max(prior_peak, torch.cuda.max_memory_allocated(device)) if on_cuda else None
    report["train_seconds"] = round(train_elapsed, 1)
    report["optimizer"] = opt.summary(train_elapsed)
    if getattr(args, "optim_state_out", None):
        args.optim_state_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(opt.state_dict(), args.optim_state_out)
        report["optimizer"]["state_file"] = str(args.optim_state_out)
    lm.eval()
    g10_router.clear_router_bias_load(lm)  # train-mode load counts: only update_router_bias() reads them; G10 never calls it
    bias_after = g10_router.router_bias_checksum(lm)
    # pass False also when the arm's config says a bias exists but no router_bias buffer is found (job BNP)
    report["router_bias_unchanged"] = g10_router.router_bias_record(lm, bias_before, bias_after, bundle.spec)
    router_after = g10_router.router_checksum(lm)
    report["router_weights"] = {"frozen": router_frozen, "train_router": bool(args.train_router),
                                "before": router_before, "after": router_after, "unchanged": router_after == router_before,
                                "pass": router_after == router_before if router_frozen else True}
    if frozen_before is not None:
        after = bench.frozen_sha256(lm, marker_ids if marker_param is not None else None)
        report["frozen_weights_unchanged"] = {"before": frozen_before, "after": after, "pass": after == frozen_before}
    if router_frozen and router_after != router_before:
        (out / "sft_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        raise SystemExit("router weights changed although they are frozen (router checksum differs); report written")
    if args.method == "dt":
        method_info["deletion_final"] = dtmask.deletion_stats(lm)
        method_info["unseen_final"] = dtmask.unseen_report(lm, method_info["wanda_prior"]["unseen_layer_names"])
        keep = dtmask.bake(lm)  # {param name: bool keep mask}; RL after this SFT holds these entries at zero
        blob, meta = dtmask.pack_masks(keep)
        (out / "dt_keep_masks.bin").write_bytes(blob)
        (out / "dt_keep_masks.bin.json").write_text(json.dumps(meta))
        method_info["keep_masks"] = {"file": "dt_keep_masks.bin", "layers": meta["layers"], "bits": meta["bits"],
                                     "sha256": hashlib.sha256(blob).hexdigest(),
                                     "deleted_final": sum(int((~m).sum()) for m in keep.values())}
    if args.method == "lora":
        bench.merge_lora(lm)
    if routing_before is not None:  # the model as saved (LoRA merged, DT baked) vs the base, same probe tokens
        import routing  # noqa: PLC0415  rl-loop/routing.py
        routing_after = routing_probe(lm, routing_rows, device, args.micro_tokens)
        report["routing_shift"] = {"probe_rows": len(routing_rows), "router_frozen": router_frozen,
                                   **routing.routing_shift(routing_before, routing_after)}
    report["im_end_at_targets"]["after"] = marker_lift_stats(lm, eval_rows, im_end_id, device)
    if marker_param is not None:
        report["marker_budget"] = marker_budget(args.marker_lr, [r["lr"] / args.lr for r in log],
                                                report["im_end_at_targets"]["before"])
    post = {"eval_loss": eval_loss(wrapper, eval_rows, device, args.micro_tokens)}
    if args.heldout:
        post["forgetting"] = forgetting_bpb(
            bundle, args.heldout, args.heldout_sources, device, args.eval_batch_tokens
        )
    post["generation"], post_recs = generate_and_judge(bundle, eval_rows, args.gen_max_new, args.gen_limit,
                                                         args.gen_seconds)
    if args.rl_tasks and args.rl_ids:  # does SFT give the RL prompts any signal? base vs trained, same prompts
        import day_one_probe  # noqa: PLC0415
        post["rl_screen"] = day_one_probe.rl_screen_bundle(bundle, args.rl_tasks, args.rl_ids, args.rl_k,
                                                           args.rl_max_new, device, args.rl_limit,
                                                              args.rl_seconds)
    report["after"] = post
    # save as a plain G5 state dict and reload into a fresh LanguageModel
    final_ref = None
    if _EXPOSURE is not None:   # V10-PT-002: one final snapshot reference, prepared after the last update. It is confirmed only once the exact model file is on disk
        _EXPOSURE.checkpoint("final")
        final_ref = _EXPOSURE.state()
        report["final_exposure_ref"] = {k: final_ref[k] for k in ("checkpoint", "ledger_id")}
    transform = {"method": args.method, "lora_merged": args.method == "lora", "dt_baked": args.method == "dt",
                 "keep_masks_sha256": method_info.get("keep_masks", {}).get("sha256")}
    native_identity = native.identity() if native is not None else None

    def bind_final(artifact: Path, kind: str, digest: str, **publication) -> None:
        """Write the versioned sidecar that ties `digest` to the final snapshot reference (no sidecar when the budget is off)."""
        if final_ref is not None:
            exposure_artifact.write(artifact, kind, digest, final_ref, transform={**transform, **publication}, native=native_identity,
                                    steps=len(log))

    sha = save_state(lm, out / "model.safetensors", {"g10": "capstone sft " + args.method,
                                                       "adapter_status": result.status})
    bind_final(out / "model.safetensors", "plain_safetensors", sha)
    if _EXPOSURE is not None:   # the model file and its reference are both on disk: this snapshot is the accepted parent
        _EXPOSURE.confirm()
    from safetensors.torch import load_file

    fresh = type(lm)(bundle.spec, bundle.artifacts.bytes, bundle.artifacts.lengths)
    fresh.load_state_dict(load_file(str(out / "model.safetensors")), strict=True)
    fresh.to(device).eval()
    probe_ids = torch.tensor([eval_rows[0]["input_ids"][:64]], device=device)
    v = torch.ones_like(probe_ids, dtype=torch.bool)
    with torch.no_grad():
        diff = float((fresh(probe_ids, v) - lm(probe_ids, v)).abs().max())
    report["reload_parity"] = {"state_sha256": sha, "logits_max_abs_diff": diff, "pass": diff == 0.0}
    if args.team7_ckpt_remote:
        def _t7_probe(m):
            with torch.no_grad():
                logits = m(probe_ids, v).float()
                return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                                         probe_ids[:, 1:].reshape(-1))

        t7_local = args.team7_local_root or (out / "_team7_local")
        t7_export = args.team7_export_path or (out / "team7_exported_model.safetensors")
        t7_run_id = args.team7_run_id or out.name
        report["team7_checkpoint"] = save_and_export_team7(
            lm,
            opt,
            model_factory=lambda: type(lm)(bundle.spec, bundle.artifacts.bytes, bundle.artifacts.lengths).to(device).eval(),
            probe_fn=_t7_probe,
            step=len(log),
            tokens=sum(r["targets"] for r in log),
            run_id=t7_run_id,
            local_root=t7_local,
            remote_root=args.team7_ckpt_remote,
            export_path=t7_export,
            seed=args.seed,
            reason=f"sft_{args.method}",
        )
        t7 = report["team7_checkpoint"]
        bind_final(Path(t7["export_path"]), "team7_final_export", t7["export_sha256"],
                   team7={"run_id": t7["run_id"], "step": t7["step"], "remote_url": t7["remote_url"]})
    if args.keep_weights_dir:  # default off: save this arm's plain weights as a Team 7 run folder for Team 9's reader
        import keep_weights  # noqa: PLC0415
        report["kept_weights"] = keep_weights.save_run_folder(lm, args.keep_weights_dir, args.keep_run_id, step=len(log),
                                                              probe_fn=keep_weights.team5_probe)
        kept = report["kept_weights"]
        bind_final(Path(kept["run_dir"]), "kept_run_folder", kept["manifest_sha256"], state_digest=kept.get("state_digest"), step=kept["step"])
    report["log"] = log
    if log:
        report["first_loss"], report["last_loss"] = log[0]["loss"], log[-1]["loss"]
    if _EXPOSURE is not None:
        report["exposure"] = _EXPOSURE.summary()
    (out / "sft_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    priv = out / "generations.jsonl"
    with priv.open("w", encoding="utf-8") as f:
        for when, recs in (("before", pre_recs), ("after", post_recs)):
            for x in recs:
                f.write(json.dumps({"when": when, **x}) + "\n")
    if save_every and "stopped_early" not in report:  # finished, saved and checked: the resume state is no longer needed
        ckpt.unlink(missing_ok=True)
    return report


class _SftLoaderState:
    """Minimal loader state for Team 7 Checkpointer.save on single-process G10 SFT runs."""

    def __init__(self, step: int, rows_seen: int):
        self._step = int(step)
        self._rows_seen = int(rows_seen)

    def state_dict(self) -> dict:
        return {"step": self._step, "rows_seen": self._rows_seen}

    def load_state_dict(self, state: dict) -> None:
        if set(state) != {"step", "rows_seen"}:
            raise ValueError("not the loader state of a finished SFT run's final commit")
        self._step, self._rows_seen = int(state["step"]), int(state["rows_seen"])

    def next_batch_id(self) -> int:
        return self._step

    def add_skip(self, n: int) -> None:
        raise _load_team7_ckpt().CheckpointError(
            f"skip is not supported for a G10 SFT final commit (asked to skip {n} batch(es)): it is an export record")


def _refuse(why: str):
    """Stop with Team 7's "a person must look" exit code."""
    print(why, file=sys.stderr, flush=True)
    raise SystemExit(_load_team7_ckpt().EXIT_FATAL)


def _refuse_more_than_one_process() -> None:
    """The loader slot holds one process's position, and Team 7's manifest then marks it as the same on every rank, so
    a restore at another world size would not be blocked."""
    sizes = {name: int(os.environ.get(name) or 1) for name in ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS")}
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        sizes["torch.distributed"] = torch.distributed.get_world_size()
    many = {k: v for k, v in sizes.items() if v > 1}
    if many:
        _refuse(f"sft_g5.py with --team7-ckpt-remote runs as one process only, not {many}")


def _model_code_files(lm: nn.Module) -> list[Path]:
    """The files whose change can change the model's numbers: every .py file beside the model's own file (Team 5's head
    and layer modules), and the files that define the classes of its modules. Read from disk and from the model, not
    from what this process happens to have imported, so a later session finds the same list."""
    model_file = Path(sys.modules[type(lm).__module__].__file__).resolve()
    files = {model_file, *model_file.parent.glob("*.py")}
    for module in lm.modules():
        f = getattr(sys.modules.get(type(module).__module__), "__file__", None)
        if f and not {"site-packages", "dist-packages"} & set(Path(f).parts):
            files.add(Path(f).resolve())
    return sorted(files)


def _torch_reads_absent_optim_state() -> bool:
    """Whether this torch can load an optimizer state in which one parameter has none (2.14.1 does, 2.7.1 raises)."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_optimizer_state_dict

    def build():
        m = nn.ParameterList([nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))])
        return m, torch.optim.AdamW(m.parameters())

    m, o = build()
    m[0].sum().backward()
    o.step()  # the second parameter gets no gradient, so no state
    state = get_state_dict(m, o)[1]
    try:
        set_optimizer_state_dict(*build(), state, options=StateDictOptions(strict=False))
    except KeyError:
        return False
    return True


def _trainer_identity(st: dict) -> str:
    """The hash of what the next update depends on, taken from a captured trainer state (all of it but elapsed time and peak memory).

    The guard's confirmed parent is left out. It names the live ledger's last published save, which moves on after this snapshot is
    published, so it is not a property of the snapshot. The snapshot's own checkpoint, ledger id and budget declaration stay in."""
    live = {k: v for k, v in st.items() if k not in ("elapsed_s", "peak_bytes")}
    if isinstance(live.get("exposure"), dict):
        live["exposure"] = {k: v for k, v in live["exposure"].items() if k != "parent"}
    return hashlib.sha256(json.dumps(live, sort_keys=True).encode()).hexdigest()


def _never_updated(optim) -> int:
    """Parameters without state in an optimizer that holds state for others (an expert idle under Muon)."""
    if not optim.state:
        return 0
    return sum(1 for g in optim.param_groups for p in g["params"] if p.requires_grad and not optim.state.get(p))


class _Team7Resume:
    """The --save-every state through Team 7's Checkpointer (teams/07-infrastructure/ckpt), run id <run id>.resume.

    Team 7 saves and proves the model, the optimizer(s) and the Python, NumPy, torch and CUDA random states. The rest
    of what a resume needs goes into its data-loader slot (ckpt/loader_contract.py), which this class fills: it is
    checksummed and committed with the tensors, a state from another run is refused there, and next_batch_id() lets
    Team 7's restore check that it was applied. One process, no skip, no next(). Refusals and failed checks end with
    Team 7's exit code 78; a commit that may succeed on a retry, and a time-capped session, with 75. Training resumes
    from these commits only: the final commit under <run id> is an export record."""

    def __init__(self, args, out: Path, lm: nn.Module, opt, run_key: str, rows: list, device: str, capture, apply,
                 frozen_keys: list):
        self.ckpt = _load_team7_ckpt()
        self.run_id = (args.team7_run_id or out.name) + ".resume"
        self.lm, self.rows, self.batch = lm, rows, args.batch
        self.capture, self.apply = capture, apply
        self.manifest = hashlib.sha256(run_key.encode()).hexdigest()
        # Team 5 hands its optimizer pair to the Checkpointer the same way (train_week2.py)
        self.optims = tuple(o for _, o in opt.named) if len(opt.named) > 1 else opt.named[0][1]
        local_root = Path(args.team7_local_root or (out / "_team7_local"))
        local_root.mkdir(parents=True, exist_ok=True)
        probe_ids = torch.tensor([rows[0]["input_ids"][:64]], device=device)
        valid = torch.ones_like(probe_ids, dtype=torch.bool)

        def probe(m):
            training = m.training
            m.eval()  # no dropout and no routing load counts, so the probe neither draws nor writes anything
            try:
                with torch.no_grad():
                    logits = m(probe_ids, valid).float()
                    return float(nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                                             probe_ids[:, 1:].reshape(-1)))
            finally:
                m.train(training)

        self.probe = probe
        import router as g10_router  # noqa: PLC0415  rl-loop/router.py

        code = [Path(__file__), HERE / "hybrid_optim.py", Path(bench.__file__), Path(dtmask.__file__),
                Path(g10_router.__file__), TEAM10 / "rl-loop" / "team5_adapter.py", *_model_code_files(lm)]
        self.unchecked = [name for name in ("IMAGE_DIGEST", "TOKENIZER_SHA") if not os.environ.get(name)]
        if self.unchecked and not getattr(args, "team7_allow_unchecked_env", False):
            # TSAI on #1151: unset, Team 7's restore compares "unknown" with "unknown", so a resume on another image
            # or tokenizer would pass. Refused before anything is committed; tests opt out explicitly.
            _refuse(f"{' and '.join(self.unchecked)} unset: Team 7's restore would compare \"unknown\" with "
                    "\"unknown\". Set it, or pass --team7-allow-unchecked-env (tests only)")
        if self.unchecked:
            print(f"{' and '.join(self.unchecked)} unset (--team7-allow-unchecked-env): Team 7's restore compares "
                  "\"unknown\" with \"unknown\" there. Tests only", file=sys.stderr, flush=True)
        self.ck = self.ckpt.Checkpointer(
            run_id=self.run_id, local_root=str(local_root), remote_root=str(args.team7_ckpt_remote), seed=args.seed,
            config_path=str(args.adapter_config), verify_mode="full", frozen_keys=tuple(frozen_keys),
            code_paths=tuple(sorted({str(c.resolve()) for c in code})))
        self.saved_steps: list[int] = []
        self._ledger_ck: dict[int, str] = {}
        self._step, self._loaded = 0, None  # the update the loader state belongs to; the state a restore applied

    # ---- Team 7's loader contract
    def state_dict(self) -> dict:
        st = self.capture(self._step)
        version, words, gauss = st["rng"]
        return {"manifest": self.manifest, **st, "rng": [version, list(words), gauss]}

    def load_state_dict(self, state: dict) -> None:
        if state.get("manifest") != self.manifest:
            raise ValueError(f"the checkpoint of run id {self.run_id} belongs to a different run; use another "
                             "--team7-run-id or --out")
        version, words, gauss = state["rng"]
        st = {**state, "rng": (version, tuple(words), gauss)}
        self.apply(st)
        self._step, self._loaded = st["step"], st

    def next_batch_id(self) -> dict:
        """The next update's rows, found on copies of the order and its generator, and a hash of the live trainer
        state (all of it but elapsed time and peak memory). Team 7 compares both after a restore, so a state that was
        loaded but not applied is refused."""
        st = self.capture(self._step)
        trainer = _trainer_identity(st)  # before the order grows
        rng = random.Random()
        rng.setstate(st["rng"])
        order = st["order"]
        if len(order) < self.batch:
            perm = list(range(len(self.rows)))
            rng.shuffle(perm)
            order += perm
        text = json.dumps([self.rows[i] for i in order[: self.batch]], sort_keys=True)
        return {"position": self._step, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "trainer_sha256": trainer}

    def add_skip(self, n: int) -> None:
        raise self.ckpt.CheckpointError(f"skip is not supported for a G10 SFT resume (asked to skip {n} batch(es)): "
                                        "restore without a skip")

    # ---- the trainer's three calls
    def _stop(self, code: int, why: str):
        print(why, file=sys.stderr, flush=True)
        raise SystemExit(code)

    def restore(self) -> dict | None:
        """The trainer state of the newest good commit, or None when nothing was committed."""
        try:
            info = self.ck.restore(self.lm, self.optims, self, self.probe)
        except self.ckpt.CheckpointError as e:
            hint = "" if os.environ.get("V5_EVENTS_DIR") else \
                ". Team 7 records which check failed in its restore.failed events: set V5_EVENTS_DIR to keep them"
            self._stop(self.ckpt.EXIT_FATAL, f"Team 7 resume refused ({type(e).__name__}): {e}{hint}")
        return None if info is None else self._loaded

    def _check_commit(self) -> None:
        if not self.ck.wait():
            self._stop(self.ckpt.EXIT_FATAL if self.ck.fenced else self.ckpt.EXIT_RETRY,
                       f"Team 7 commit failed for run id {self.run_id} at step {self.saved_steps[-1]}")
        if _EXPOSURE is not None and self.saved_steps and _EXPOSURE.prepared():   # V9-PT-001: the commit is acknowledged: confirm the newest save's ledger checkpoint
            ck = self._ledger_ck.get(self.saved_steps[-1])
            if ck is not None and ck in _EXPOSURE.prepared():
                _EXPOSURE.confirm(ck)

    def save(self, step: int, reason: str, tokens: int) -> None:
        self._check_commit()  # the previous upload runs in the background: stop if it did not commit
        idle = sum(_never_updated(o) for o in (self.optims if isinstance(self.optims, tuple) else (self.optims,)))
        if idle and not _torch_reads_absent_optim_state():
            self._stop(self.ckpt.EXIT_FATAL,
                       f"Team 7 save refused at step {step}: {idle} parameter(s) were never updated, and torch "
                       f"{torch.__version__} cannot load such an optimizer state, so the commit could not be restored. "
                       "Use a newer torch (2.14.1 loads it), or --save-every without --team7-ckpt-remote")
        self._step = step
        try:
            saved = self.ck.save(step=step, model=self.lm, optim=self.optims, loader=self, probe_fn=self.probe,
                                 tokens=tokens, reason=reason)
        except self.ckpt.CheckpointError as e:
            self._stop(self.ckpt.EXIT_FATAL, f"Team 7 save refused at step {step} ({type(e).__name__}): {e}")
        if saved:
            self.saved_steps.append(step)
            if _EXPOSURE is not None and _EXPOSURE.prepared():
                self._ledger_ck[step] = _EXPOSURE.prepared()[-1]   # the ledger checkpoint this save carries; confirmed once the commit is acknowledged
        elif reason == "time_cap":  # stopping here would lose the work since the last commit
            self._stop(self.ckpt.EXIT_FATAL, f"Team 7 skipped the save at the time cap (step {step}, local disk short): "
                                             "the work since the last commit is not saved")
        else:  # Team 7 skips a save when the local disk is short; training goes on
            print(json.dumps({"team7_save_skipped": step}), flush=True)

    def finish(self) -> dict:
        self._check_commit()
        return {"run_id": self.run_id, "remote_url": self.ck.remote_url, "saved_steps": self.saved_steps,
                "unchecked_env": self.unchecked}


def _load_team7_ckpt():
    """Load teams/07-infrastructure/ckpt/ckpt.py from the repo root without touching Team 7 files."""
    ckpt_file = TEAM10.parent / "07-infrastructure" / "ckpt" / "ckpt.py"
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Team 7 checkpointer not found at {ckpt_file}")
    return _load("g10_team7_ckpt", ckpt_file)


def _unwrap_torch_optim(optim):
    """Unwrap single-optimizer HybridOptimizer to its inner torch.optim.Optimizer for Team 7 DCP."""
    if hasattr(optim, "named") and not isinstance(optim, torch.optim.Optimizer):
        return optim.named[0][1] if len(optim.named) == 1 else None
    return optim


def _optim_matches_model(lm: nn.Module, optim) -> bool:
    optim = _unwrap_torch_optim(optim)
    if optim is None or not isinstance(optim, torch.optim.Optimizer):
        return False
    model_ids = {id(p) for p in lm.parameters()}
    opt_ids = {id(p) for g in optim.param_groups for p in g["params"]}
    return bool(opt_ids) and opt_ids.issubset(model_ids)


def save_and_export_team7(
    lm: nn.Module,
    optim,
    *,
    model_factory,
    probe_fn,
    step: int,
    tokens: int,
    run_id: str,
    local_root: Path,
    remote_root: str | Path,
    export_path: Path,
    seed: int = 1,
    reason: str = "sft_final",
    code_paths: tuple[str, ...] = (),
) -> dict:
    """Commit a single-process G10 SFT checkpoint through Team 7 Checkpointer and export verified safetensors."""
    ckpt = _load_team7_ckpt()
    raw_opt = _unwrap_torch_optim(optim)
    save_opt = raw_opt if _optim_matches_model(lm, raw_opt) else torch.optim.SGD(lm.parameters(), lr=0.0)
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    ck = ckpt.Checkpointer(
        run_id=run_id,
        local_root=str(local_root),
        remote_root=str(remote_root),
        seed=seed,
        verify_mode="full",
        code_paths=code_paths or (str(Path(__file__).resolve()),),
    )
    loader = _SftLoaderState(step=step, rows_seen=tokens)
    saved = ck.save(step=step, model=lm, optim=save_opt, loader=loader, probe_fn=probe_fn,
                    tokens=tokens, reason=reason)
    if not saved:
        raise RuntimeError("Team 7 Checkpointer.save skipped saving (insufficient disk headroom)")
    if not ck.wait():
        raise RuntimeError(f"Team 7 Checkpointer upload/commit failed for run_id={run_id} step={step}")
    exp = ckpt.export_safetensors(
        remote_run=ck.remote_url,
        model_factory=model_factory,
        probe_fn=probe_fn,
        out_path=str(export_path),
        step=step,
    )
    return {
        "run_id": run_id,
        "step": exp["step"],
        "remote_url": ck.remote_url,
        "export_path": str(export_path),
        "export_sha256": hashlib.sha256(export_path.read_bytes()).hexdigest(),
        "probe_bits": exp["probe_bits"],
        "used_live_optim": save_opt is optim,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter-config", type=Path, required=True)
    p.add_argument("--slice-receipt", type=Path,
                   help="native route: the slice.json the rows came with; its codec pins, length profile and file hashes must be this run's")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--method", choices=("full", "lora", "dt", "markers"), required=True)
    p.add_argument("--marker-rows", action="store_true")
    p.add_argument("--train-router", action="store_true",
                   help="full only: also train the MoE router weights (default: frozen, as in LoRA and DT)")
    p.add_argument("--log-routing", action="store_true",
                   help="record per-layer routing on the eval probe before and after training (default off)")
    p.add_argument("--routing-rows", type=int, default=8, help="eval rows (first by id) for --log-routing")
    p.add_argument("--drop-over-block", action="store_true", help="drop (count, never cut) rows longer than the model")
    p.add_argument("--marker-lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=16, help="rows per optimizer step")
    p.add_argument("--micro-tokens", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--optimizer", default="adamw", choices=("adamw", "hybrid_muon"),
                   help="optimizer: adamw (default for dry run 2 parity) or shape-based hybrid_muon (TSAI 28 Nov)")
    p.add_argument("--muon-lr", type=float, default=6e-3, help="Muon peak lr when --optimizer hybrid_muon")
    p.add_argument("--dt-gate-optim", default="adamw", choices=("shape", "adamw"),
                   help="for DT under hybrid_muon: shape routes 2D gates to Muon; adamw keeps gates on AdamW")
    p.add_argument("--optim-state-out", type=Path, default=None,
                   help="optional path to save full optimizer state_dict (including Muon momentum buffers)")
    p.add_argument("--grad-checkpointing", action="store_true",
                   help="recompute each block's activations in backward (less memory, more time); default off")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--dt-targets", default="g5_mlp", choices=sorted(k for k in dtmask.TARGET_SETS if k.startswith("g5_")))
    p.add_argument("--dt-alpha-start", type=float, default=100.0)
    p.add_argument("--dt-alpha-end", type=float, default=1000.0)
    p.add_argument("--dt-lambda", type=float, default=1e-5)
    p.add_argument("--dt-eta", type=float, default=0.05)
    p.add_argument("--dt-prior-strength", type=float, default=3.0)
    p.add_argument("--dt-unseen", default="official", choices=("official", "keep"),
                   help="uncalibrated layer logits: official = no prior, keep = shift up to reduce initial deletion")
    p.add_argument("--dt-calib-rows", type=int, default=64)
    p.add_argument("--rl-tasks", type=Path, help="RL data v1 stdio task file: screen before and after SFT")
    p.add_argument("--rl-ids", type=Path)
    p.add_argument("--rl-k", type=int, default=8)
    p.add_argument("--rl-max-new", type=int, default=512)
    p.add_argument("--rl-limit", type=int, default=0, help="screen at most this many RL prompts (0 = all)")
    p.add_argument("--rl-seconds", type=float, default=0.0, help="time budget per RL screen; no new prompt after it (0 = off)")
    p.add_argument("--gen-seconds", type=float, default=0.0, help="time budget per greedy format screen (0 = off)")
    p.add_argument("--no-before", action="store_true",
                   help="skip the base-model evaluation (eval loss, forgetting, generation, RL screen) before training")
    p.add_argument("--max-train-seconds", type=float, default=0.0,
                   help="stop training after this long (0 = off); a resumed run counts the earlier sessions. With "
                        "--save-every and --team7-ckpt-remote it is the limit of one session, which then exits 75")
    p.add_argument("--paid-launch", action="store_true", help="V5-PK-004: a paid run: refuse to start without --exposure-budget (also AXIOM_PAID_LAUNCH=1)")
    p.add_argument("--exposure-budget", type=Path, default=None,
                   help="JSON {ledger_path, cap, contract, stage, source, language[, stage_caps]}: pass every update through the global exposure budget "
                        "(registry/exposure_ledger.py). Off by default; the declaration joins the resume key when on.")
    p.add_argument("--save-every", type=int, default=0,
                   help="write resumable state every N updates (and at a --max-train-seconds stop) and resume from it "
                        "(0 = off): in <out>/train_state.pt, or with --team7-ckpt-remote through Team 7's Checkpointer")
    p.add_argument("--heldout", type=Path)
    p.add_argument("--heldout-sources", type=Path)
    p.add_argument(
        "--eval-batch-tokens",
        type=int,
        help="Token budget for Team 5 evaluate() when --heldout is set (required with --heldout; no default)",
    )
    p.add_argument("--gen-limit", type=int, default=32)
    p.add_argument("--gen-max-new", type=int, default=48)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--team7-ckpt-remote", type=str, default=None,
                   help="optional Team 7 Checkpointer remote root (dir or s3://...); saves DCP checkpoint and exports verified "
                        "safetensors. With --save-every the resume states are committed there too, as run id "
                        "<run id>.resume, instead of <out>/train_state.pt. One process only; no skip")
    p.add_argument("--team7-allow-unchecked-env", action="store_true",
                   help="tests only: let a --team7-ckpt-remote resume run with IMAGE_DIGEST or TOKENIZER_SHA unset "
                        "(by default the run is refused, since Team 7 would compare unknown with unknown)")
    p.add_argument("--team7-run-id", type=str, default=None, help="run_id for Team 7 Checkpointer (default: --out folder name)")
    p.add_argument("--team7-local-root", type=Path, default=None, help="local staging dir for Team 7 Checkpointer")
    p.add_argument("--team7-export-path", type=Path, default=None, help="output path for Team 7 export_safetensors")
    p.add_argument("--keep-weights-dir", type=Path,
                   help="default off: also save the final plain weights as a Team 7 run folder <dir>/<keep-run-id>")
    p.add_argument("--keep-run-id", "--keep-weights-id", dest="keep_run_id", default="g10-sft",
                   help="run id (folder name) of the kept weights; --keep-weights-id is the spelling dryrun2_dt_compare.py passes")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.heldout is not None:
        if a.eval_batch_tokens is None or a.eval_batch_tokens < 1:
            p.error("--eval-batch-tokens is required with --heldout and must be at least 1; there is no default")
    elif a.eval_batch_tokens is not None and a.eval_batch_tokens < 1:
        p.error("--eval-batch-tokens must be at least 1; there is no default")
    return a


def main(argv=None) -> int:
    report = run(parse_args(argv))
    return report.get("stopped_early", {}).get("exit_code", 0)


if __name__ == "__main__":
    raise SystemExit(main())
