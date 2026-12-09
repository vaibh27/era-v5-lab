"""Rollout samplers: k completions for each prompt of a step, all at once.

Every sampler returns one Rollout per prompt, in the same shape the trainer already uses:
    seq         [k, P + max_new]  the prompt (no padding) followed by the completion, padded at the end
    cmask       [k, max_new]      True for completion tokens up to and including EOS
    rollout_lp  [k, max_new] or None   log-probability of each sampled token under the sampler (vLLM only)

Samplers (config `train.sampler`):
    policy     the old path: one generate per prompt (Team 5's model has no padding mask, so it needs this)
    g5_batch   Team 5's model: all prompts x k in one KV-cached decode (g5_decode.sample_many: left padding, per-row
               positions, padding masked in our attention), in chunks of at most `max_rows` rows
    hf_batch   one left-padded model.generate over all prompts x k (Hugging Face models)
    vllm       a vLLM engine in the same process and on the same GPU; after each optimiser step the trainer
               pushes the trainable weights into it with sync(). Only the trainable tensors move (attention only:
               about 0.5 GB in bf16 for OLMoE-1B-7B), not the full 13.8 GB.

Why rollout_lp matters: vLLM's kernels differ from the training forward, so the sampler's distribution is not
exactly the trained policy (reported K3 KL between engines: 1e-3 to 1e-1 for MoE models, research/g10_gpu/
q3_rollouts.md). The trainer logs that gap and can correct for it with truncated importance sampling.
vLLM reports logprobs of the raw model distribution, which equals the sampling distribution only at
temperature 1 with top_p 1 and no top_k, so use those settings when the correction is on.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Iterable

import torch

import grpo
from policy import neutral_generate_kwargs
from rl_guards import RolloutIntegrityError, finish_rollout


@dataclass
class Rollout:
    seq: torch.Tensor
    cmask: torch.Tensor
    rollout_lp: torch.Tensor | None = None
    reasons: list | None = None   # per row: why the completion ended (rl_guards.finish_rollout): stop or length


def stop_set(stop) -> tuple:
    """The declared stop set as a tuple of ids: None -> (), one id -> (id,), several -> all of them."""
    if stop is None:
        return ()
    if isinstance(stop, (list, tuple, set, frozenset)):
        return tuple(int(s) for s in stop)
    return (int(stop),)


def policy_stops(policy) -> tuple:
    """Every id at which this policy's sampler stops: policy.stop_ids when the policy declares several (Team 5's
    end_of_turn AND end_of_sequence), else its single eos_id. Reason accounting must use the same set the sampler used."""
    declared = getattr(policy, "stop_ids", None)
    return stop_set(declared if declared else policy.eos_id)


def tag_reasons(rolls: list, prompts, eos_id, max_new: int) -> list:
    """Store the termination reason of every completion on its Rollout (RL-10). A row that sampled a stop id ends
    with reason 'stop'; one that used all max_new ids without it ends with 'length'. eos_id is the whole declared stop
    set: None, one id, or several ids."""
    stops = stop_set(eos_id)
    for r, p in zip(rolls, prompts):
        plen = len(p)
        r.reasons = [finish_rollout(row[plen:][m].tolist(), stop_ids=stops, max_new=max_new)["reason"]
                     for row, m in zip(r.seq, r.cmask)]
    return rolls


def completion_mask(comp: torch.Tensor, eos_id: int | None) -> torch.Tensor:
    """True up to and including the first EOS of each row; everything after it is False."""
    if eos_id is None:
        return torch.ones_like(comp, dtype=torch.bool)
    is_eos = (comp == eos_id).long()
    return ~((torch.cumsum(is_eos, 1) - is_eos) > 0)


def completion_length_stats(rollouts: list[Rollout], max_new: int, eos_id=None) -> dict:
    """Completion lengths (real tokens per row, EOS included) over every row of every rollout: n, mean, median, p95
    (linear interpolation, numpy's default), and at_cap_share, the share of rows that used all max_new tokens without
    ending. A row whose EOS lands exactly on the last slot ended, so it is not at the cap; with eos_id None nothing
    can end and every full row counts (same rule as train.length_stats). Vectorised over rows; one host transfer."""
    if not rollouts:
        return {"n": 0, "mean_tokens": 0.0, "median_tokens": 0.0, "p95_tokens": 0.0, "at_cap_share": 0.0}
    cm = torch.cat([r.cmask for r in rollouts]).bool()
    comp = torch.cat([r.seq[:, r.seq.shape[1] - r.cmask.shape[1]:] for r in rollouts])
    lens = cm.sum(1)
    hit = lens == max_new
    stops = stop_set(eos_id)             # every declared stop id: a row that ends on any of them ended (V3-PT-008)
    if stops:
        last = comp.gather(1, (lens.clamp_min(1) - 1)[:, None]).squeeze(1)
        hit = hit & ~torch.isin(last, torch.tensor(stops, dtype=last.dtype, device=last.device))
    x = grpo.f64(lens)
    q = torch.quantile(x, torch.tensor([0.5, 0.95], dtype=x.dtype, device=x.device))
    mean, med, p95, cap = torch.stack([x.mean(), q[0], q[1], grpo.f64(hit).mean()]).tolist()
    return {"n": int(lens.numel()), "mean_tokens": mean, "median_tokens": med, "p95_tokens": p95, "at_cap_share": cap}


class PolicySampler:
    """One generate call per prompt (works for every model kind)."""

    def __init__(self, policy):
        self.policy = policy

    def sample(self, prompts, k, max_new, temperature, generator=None) -> list[Rollout]:
        return tag_reasons([Rollout(*self.policy.sample(p, k, max_new, temperature, generator)) for p in prompts],
                           prompts, policy_stops(self.policy), max_new)


class G5BatchSampler:
    """All prompts x k in one decode through policy.sample_many (Team 5's model, g5_decode.sample_many). Prompts are
    taken in chunks of at most max_rows rows (KV cache and the [rows, vocab] logits grow with rows)."""

    def __init__(self, policy, max_rows: int = 128):
        if max_rows < 1:
            raise ValueError("sampler_max_rows must be at least 1")
        self.policy = policy
        self.max_rows = max_rows

    def sample(self, prompts, k, max_new, temperature, generator=None) -> list[Rollout]:
        per = max(1, self.max_rows // k)
        out = []
        for i in range(0, len(prompts), per):
            out += [Rollout(s, m) for s, m in self.policy.sample_many(prompts[i:i + per], k, max_new, temperature, generator)]
        return tag_reasons(out, prompts, policy_stops(self.policy), max_new)


class HFBatchSampler:
    """All prompts x k in one left-padded model.generate. Hugging Face models only (they take a padding mask)."""

    def __init__(self, policy, pad_id: int | None = None, max_rows: int | None = None):
        if max_rows is not None and max_rows < 1:
            raise ValueError("sampler_max_rows must be at least 1")
        self.policy = policy
        self.pad_id = pad_id if pad_id is not None else (policy.eos_id if policy.eos_id is not None else 0)
        self.max_rows = max_rows  # None: every row in one generate (the historical behaviour)

    def sample(self, prompts, k, max_new, temperature, generator=None) -> list[Rollout]:
        """max_rows caps the rows of one generate (KV cache memory); each chunk draws its own seed from `generator`,
        so a chunked call samples differently from an unchunked one."""
        if self.max_rows is None or len(prompts) * k <= self.max_rows:
            return self._sample(prompts, k, max_new, temperature, generator)
        per = max(1, self.max_rows // k)
        out = []
        for i in range(0, len(prompts), per):
            out += self._sample(prompts[i:i + per], k, max_new, temperature, generator)
        return out

    @torch.no_grad()
    def _sample(self, prompts, k, max_new, temperature, generator=None) -> list[Rollout]:
        pol, dev, pad = self.policy, self.policy.device, self.pad_id
        if generator is not None:  # generate() has no generator argument; seed torch from ours
            torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
        width = max(len(p) for p in prompts)
        rows, masks = [], []
        for p in prompts:
            for _ in range(k):
                rows.append([pad] * (width - len(p)) + list(p))
                masks.append([0] * (width - len(p)) + [1] * len(p))
        ids = torch.tensor(rows, dtype=torch.long, device=dev)
        attn = torch.tensor(masks, dtype=torch.long, device=dev)
        was_training = pol.model.training
        pol.model.eval()
        with pol.autocast(), pol.decode_context():
            out = pol.model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=max_new,
                                     use_cache=True,  # config.json may say false (policy.pin_experts_for_decode)
                                     min_new_tokens=max_new if pol.eos_id is None else 0,
                                     eos_token_id=pol.eos_id, pad_token_id=pad,
                                     **neutral_generate_kwargs(temperature))
        pol.model.train(was_training)
        comp = out[:, width:]
        if comp.shape[1] < max_new:
            comp = torch.cat([comp, torch.full((comp.shape[0], max_new - comp.shape[1]), pad, device=dev)], 1)
        cmask = completion_mask(comp, pol.eos_id)
        result = []
        for i, p in enumerate(prompts):
            c, m = comp[i * k:(i + 1) * k], cmask[i * k:(i + 1) * k]
            prompt = torch.tensor([list(p)] * k, dtype=torch.long, device=dev)
            result.append(Rollout(torch.cat([prompt, c], 1), m))
        return tag_reasons(result, prompts, policy_stops(pol), max_new)


class VLLMSampler:
    """A vLLM engine colocated with the trainer (same process, same GPU).

    Create it BEFORE loading the training model: vLLM reserves `gpu_memory_utilization` of the GPU at start.
    """

    def __init__(self, model_path: str, gpu_memory_utilization: float = 0.3, max_model_len: int = 4096,
                 seed: int = 0, enable_sleep_mode: bool = False, dtype: str = "bfloat16", enforce_eager: bool = False):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # keep the engine in this process (weight sync)
        from vllm import LLM  # noqa: PLC0415  (GPU-only dependency)
        self.llm = LLM(model=model_path, dtype=dtype, gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, seed=seed, enable_sleep_mode=enable_sleep_mode,
                       enforce_eager=enforce_eager)
        self.sleep_mode = enable_sleep_mode
        self.max_model_len = int(max_model_len)
        self.eos_id: int | None = None
        self.pad_id = 0
        self.device = "cuda"
        self.sync_path: str | None = None  # which weight-loading route worked (recorded in the run summary)

    def bind(self, eos_id: int | None, pad_id: int | None, device: str) -> "VLLMSampler":
        self.eos_id, self.device = eos_id, device
        self.pad_id = pad_id if pad_id is not None else (eos_id if eos_id is not None else 0)
        return self

    @torch.no_grad()
    def sample(self, prompts, k, max_new, temperature, generator=None) -> list[Rollout]:
        """k completions per prompt from the engine. The stop id (policy.eos_id, e.g. <|im_end|>) is passed to the engine as
        stop_token_ids; with no stop id the engine's default EOS is switched off. Everything the engine returns is checked against
        what was asked (prompt count and order, k completions each, one finite log-probability per sampled id, no empty
        completion): a violation raises RolloutIntegrityError for the whole call, nothing is padded or truncated. The action
        extent ends at the first stop id (kept once); ids returned after it are not actions."""
        from vllm import SamplingParams  # noqa: PLC0415
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator)) if generator is not None else None
        stop = [] if self.eos_id is None else [int(self.eos_id)]
        # One explicit stop set: the configured stop id and nothing else. The engine's own default EOS is switched off
        # (ignore_eos) so that it cannot end a completion outside the declared contract; stop_token_ids still stop.
        sp = SamplingParams(n=k, max_tokens=max_new, temperature=temperature, top_p=1.0, logprobs=0, seed=seed,
                            stop_token_ids=stop, ignore_eos=True, detokenize=False)
        outs = list(self.llm.generate([{"prompt_token_ids": list(p)} for p in prompts], sp, use_tqdm=False))
        if len(outs) != len(prompts):
            raise RolloutIntegrityError(f"engine returned {len(outs)} results for {len(prompts)} prompts")
        result, backend_reasons = [], []
        for pi, (p, o) in enumerate(zip(prompts, outs)):
            echoed = getattr(o, "prompt_token_ids", None)
            if echoed is not None and list(echoed) != list(p):
                raise RolloutIntegrityError(f"result {pi} is for another prompt than the request (results reordered or substituted)")
            if len(o.outputs) != k:
                raise RolloutIntegrityError(f"prompt {pi}: engine returned {len(o.outputs)} completions, {k} were requested")
            comp = torch.full((k, max_new), self.pad_id, dtype=torch.long)
            lp = torch.zeros(k, max_new)
            cmask = torch.zeros(k, max_new, dtype=torch.bool)
            row_reasons = []
            for j, c in enumerate(o.outputs):
                ids = [int(t) for t in c.token_ids]
                if not ids:
                    raise RolloutIntegrityError(f"prompt {pi} completion {j}: empty output")
                if len(ids) > max_new:
                    raise RolloutIntegrityError(f"prompt {pi} completion {j}: {len(ids)} ids exceed max_new {max_new}")
                lps = c.logprobs
                if lps is None or len(lps) != len(ids):
                    raise RolloutIntegrityError(f"prompt {pi} completion {j}: {None if lps is None else len(lps)} log-probabilities "
                                                f"for {len(ids)} sampled ids")
                vals = []
                for t, (tok, d) in enumerate(zip(ids, lps)):
                    if tok not in d:
                        raise RolloutIntegrityError(f"prompt {pi} completion {j} position {t}: no log-probability entry for sampled id {tok}")
                    v = float(d[tok].logprob)
                    if not math.isfinite(v):
                        raise RolloutIntegrityError(f"prompt {pi} completion {j} position {t}: non-finite log-probability {v}")
                    vals.append(v)
                row_reasons.append(self._backend_reason(pi, j, c, ids, stop, max_new, len(p)))
                n = len(ids)
                if stop and stop[0] in ids:
                    n = ids.index(stop[0]) + 1                       # the stop id once; later ids are not actions
                comp[j, :n] = torch.tensor(ids[:n], dtype=torch.long)
                cmask[j, :n] = True
                lp[j, :n] = torch.tensor(vals[:n])
            prompt = torch.tensor([list(p)] * k, dtype=torch.long)
            result.append(Rollout(torch.cat([prompt, comp], 1).to(self.device), cmask.to(self.device),
                                  lp.to(self.device)))
            backend_reasons.append(row_reasons)
        tag_reasons(result, prompts, self.eos_id, max_new)
        for r, br in zip(result, backend_reasons):  # the validated backend reason must agree with the id-derived one
            for j, (mine, theirs) in enumerate(zip(r.reasons, br)):
                if theirs == "context":  # a genuine context-limit cut: its own declared reason, not "length"
                    r.reasons[j] = "context"
                elif mine != theirs:
                    raise RolloutIntegrityError(f"completion {j}: backend reason {theirs!r} but the sampled ids say {mine!r}")
        return result

    def _backend_reason(self, pi, j, c, ids, stop, max_new, prompt_len) -> str:
        """Validate the engine's own termination report against the declared stop set and return 'stop', 'length' or
        'context'. Anything else (abort, error, a missing report, an id outside the stop set, a short output with no
        reason) is an infrastructure failure of the whole call."""
        fin = getattr(c, "finish_reason", None)
        where = f"prompt {pi} completion {j}"
        if fin == "stop":
            if not stop or stop[0] not in ids or getattr(c, "stop_reason", stop[0]) not in (None, stop[0]):
                raise RolloutIntegrityError(f"{where}: engine stopped on {getattr(c, 'stop_reason', None)!r} without the declared stop id "
                                            f"in {stop}")
            return "stop"
        if fin == "length":
            if stop and stop[0] in ids:
                raise RolloutIntegrityError(f"{where}: engine reports length although the stop id {stop[0]} was sampled")
            if len(ids) == max_new:
                return "length"
            if getattr(self, "max_model_len", 0) and prompt_len + len(ids) >= self.max_model_len:
                return "context"
            raise RolloutIntegrityError(f"{where}: {len(ids)} ids under max_new {max_new} with finish_reason length and no "
                                        f"context limit reached (short unexplained output)")
        raise RolloutIntegrityError(f"{where}: engine finish_reason {fin!r} (abort, error or missing); not a sampled outcome")

    def _load(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        def load_on_worker(worker, w):  # runs inside the vLLM worker (same process here)
            worker.model_runner.model.load_weights(weights=w)
            return True

        try:
            self.llm.collective_rpc(load_on_worker, args=(weights,))
            self.sync_path = "collective_rpc"
            return
        except Exception as first:  # noqa: BLE001  (fall back to the attribute route TRL uses)
            engine = self.llm.llm_engine
            for chain in (("model_executor", "driver_worker", "worker", "model_runner", "model"),
                          ("model_executor", "driver_worker", "model_runner", "model"),
                          ("engine_core", "engine_core", "model_executor", "driver_worker", "worker", "model_runner",
                           "model")):
                obj = engine
                try:
                    for a in chain:
                        obj = getattr(obj, a)
                except AttributeError:
                    continue
                obj.load_weights(weights=weights)
                self.sync_path = ".".join(chain)
                return
            raise RuntimeError(f"could not reach the vLLM model to load weights: {first!r}") from first

    @torch.no_grad()
    def sync(self, named_params: Iterable[tuple[str, torch.Tensor]]) -> int:
        """Push weights (Hugging Face names) into vLLM and drop its prefix cache. Returns the bytes sent."""
        weights = [(n, p.detach().to(torch.bfloat16).contiguous()) for n, p in named_params]
        self._load(weights)
        self.llm.reset_prefix_cache()  # cached KV from the old weights must not be reused
        return sum(w.numel() * w.element_size() for _, w in weights)

    def sleep(self) -> None:
        if self.sleep_mode:
            self.llm.sleep(level=1)

    def wake_up(self) -> None:
        if self.sleep_mode:
            self.llm.wake_up()


def make_sampler(kind: str, policy, vllm: VLLMSampler | None = None, pad_id: int | None = None,
                 max_rows: int | None = 128):
    if kind == "policy":
        return PolicySampler(policy)
    if kind == "g5_batch":
        if not hasattr(policy, "sample_many"):
            raise ValueError("sampler g5_batch needs a policy with sample_many (Team 5's adapter policy)")
        return G5BatchSampler(policy, 128 if max_rows is None else max_rows)
    if kind == "hf_batch":
        return HFBatchSampler(policy, pad_id, max_rows)
    if kind == "vllm":
        if vllm is None:
            raise ValueError("sampler vllm needs a VLLMSampler created before the model")
        return vllm.bind(policy.eos_id, pad_id, policy.device)
    raise ValueError(f"unknown sampler {kind!r}; choose policy, g5_batch, hf_batch or vllm")
