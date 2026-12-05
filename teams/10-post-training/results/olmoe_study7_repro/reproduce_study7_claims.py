#!/usr/bin/env python3
"""Re-run the four public-model Study 7 measurements without exporting dataset text."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent.parent
REPO_ROOT = TEAM.parent.parent

MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
MODEL_REV = "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e"
MODEL_HASHES = {
    "model-00001-of-00003.safetensors": "61874210ca7c360f43f8c622cecc12441083d40190eae3b56bc9d6e1c0a30c1e",
    "model-00002-of-00003.safetensors": "c523a43b8a17269d5fab33395048a83633f4d1d89c1958570cea738e2bbe80c9",
    "model-00003-of-00003.safetensors": "97ae01e3519c52e63a018bca96ab17a89c4cd5cab1c6d742efed0fa5c0e2bb17",
}
DATA = "google-research-datasets/mbpp"
DATA_REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
DATA_HASHES = {
    "train": "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae",
    "test": "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77",
}
SCOPE = (
    "#1072 public-model method study. allenai/OLMoE-1B-7B-0125-Instruct@b89a7c4b, "
    "MBPP full@4bb6404f official train-only RL pool and test-only held-out. "
    "No MBPP item enters capstone data pools, templates or SFT/RL sets. "
    "Results apply to this public checkpoint and run setting."
)
CLAIMS = {
    1: "Stage 0d gradient rotation",
    2: "Stage 0c decode and teacher-forced routing",
    3: "Arm S at 5e-6",
    4: "RS2 held-out truncation at 5e-5",
}
ARMS = {
    "V": ("objective_v1", 0.2, None),
    "D": ("dr_grpo", 0.2, 2.0),
    "S": ("gspo", 0.0004, None),
}


@dataclass(frozen=True)
class RunShape:
    tier: str
    micro_rows: int
    chunk_rows: int
    steps: int
    prompts_per_step: int
    k: int
    max_new: int
    diagnostic_prompts: int

    @property
    def trainable(self):
        return r"\.self_attn\." if self.tier == "A" else r"\.self_attn\.(q_proj|v_proj)\."


SHAPES = {
    "L": RunShape("L", 4, 16, 8, 16, 8, 192, 24),
    "A": RunShape("A", 8, 64, 8, 16, 8, 192, 24),
    "dry": RunShape("dry", 2, 8, 2, 4, 4, 4, 4),
}


def claims_arg(text: str) -> tuple[int, ...]:
    if not text or any(x not in {"1", "2", "3", "4"} for x in text.split(",")):
        raise argparse.ArgumentTypeError("use a comma-separated subset of 1,2,3,4")
    claims = tuple(int(x) for x in text.split(","))
    if len(set(claims)) != len(claims):
        raise argparse.ArgumentTypeError("claim numbers must be unique")
    return tuple(sorted(claims))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    tiers = parser.add_mutually_exclusive_group()
    tiers.add_argument("--tier", choices=SHAPES, help="defaults to L or A based on visible CUDA memory")
    tiers.add_argument("--dry", dest="tier", action="store_const", const="dry", help="tiny synthetic CPU smoke")
    parser.add_argument("--claims", type=claims_arg, default=(1, 2, 3, 4))
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args(argv)


def runtime(tier):
    import torch

    if tier == "dry":
        torch.set_num_threads(1)
        return SHAPES["dry"], "cpu", {"device": "CPU", "architecture": platform.machine(), "threads": 1}
    if not sys.platform.startswith("linux") or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one CUDA GPU on Linux, or use --dry for CPU verification.")
    gpu = torch.cuda.get_device_properties(0)
    # CUDA exposes slightly less than the nominal capacity of 24/40 GB cards.
    gib = gpu.total_memory / 2**30
    if gib < 22 or gpu.major < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The reproduction requires a nominal 24 GB or larger CUDA GPU with native BF16.")
    tier = tier or ("A" if gib >= 37 else "L")
    if tier == "A" and gib < 37:
        raise RuntimeError("Tier A requires a nominal 40 GB or larger GPU. Use --tier L.")
    return SHAPES[tier], "cuda", {
        "device": "CUDA", "compute_capability": f"{gpu.major}.{gpu.minor}", "memory_gib": round(gib, 2),
        "multiprocessors": gpu.multi_processor_count, "cuda": torch.version.cuda,
    }


def verify_sha256(path: Path, expected: str):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}")


def fetch_weights():
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(
        MODEL, revision=MODEL_REV, token=False,
        allow_patterns=["*.json", "*.jinja", "*.txt", *MODEL_HASHES],
    ))
    for name, expected in MODEL_HASHES.items():
        verify_sha256(path / name, expected)
    index = json.loads((path / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(MODEL_HASHES):
        raise RuntimeError("Weight index must name exactly the three verified shards.")
    return path


def ordered_rows(split, rows, heldout_ids=None):
    start, stop = (601, 975) if split == "train" else (11, 511)
    by_id = {row["task_id"]: row for row in rows}
    if len(rows) != stop - start or by_id.keys() != set(range(start, stop)):
        raise RuntimeError(f"Unexpected MBPP {split} split IDs.")
    if split == "train":
        return [by_id[i] for i in range(start, stop)]
    if len(heldout_ids) != 256 or len(set(heldout_ids)) != 256 or not set(heldout_ids) <= by_id.keys():
        raise RuntimeError("The Study 7 holdout must contain exactly 256 distinct test IDs.")
    return [by_id[i] for i in heldout_ids]


def fetch_data(include_test):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as parquet

    def load(split):
        path = Path(hf_hub_download(
            DATA, f"full/{split}-00000-of-00001.parquet", revision=DATA_REV, repo_type="dataset", token=False,
        ))
        verify_sha256(path, DATA_HASHES[split])
        return parquet.read_table(path, columns=["task_id", "text", "test_list", "test_setup_code"]).to_pylist()

    train_rows = ordered_rows("train", load("train"))
    if not include_test:
        return train_rows, []
    heldout_ids = [int(i) for i in (HERE / "heldout_ids.txt").read_text().split()]
    return train_rows, ordered_rows("test", load("test"), heldout_ids)


class SyntheticTask:
    """Tiny token fixtures for the CPU smoke. No text generation or reference downloads."""

    train = [[1, 3, i] for i in range(4, 12)]
    heldout = [[2, i] for i in range(4, 8)]

    def rewards(self, prompts, completions, heldout):
        return [(float(bool(ids) and ids[0] % 2 == 0), "synthetic") for ids in completions]


def build_policy(weights, shape, device, seed):
    import torch
    import train
    from policy import hf_policy, use_fp32_master

    torch.manual_seed(seed)
    if shape.tier == "dry":
        from transformers import OlmoeConfig, OlmoeForCausalLM

        config = OlmoeConfig(
            vocab_size=16, hidden_size=32, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=4, num_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
            eos_token_id=15, pad_token_id=0,
        )
        policy, tokenizer = hf_policy(OlmoeForCausalLM(config), 15, device), None
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            weights, dtype=torch.bfloat16, experts_implementation="grouped_mm", local_files_only=True,
            trust_remote_code=False, use_safetensors=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
        policy = hf_policy(model, tokenizer.eos_token_id, device)
        if not (model.config.num_experts == 64 and model.config.num_experts_per_tok == 8
                and model.config.num_hidden_layers == 16 and tokenizer.eos_token_id is not None):
            raise RuntimeError("Unexpected OLMoE routing dimensions or missing EOS.")
    # Stage 0c uses KV cache for decode and a full forward without KV cache for teacher forcing.
    policy._forward = lambda m, ids, mask: m(input_ids=ids, attention_mask=mask.long(), use_cache=False).logits
    train.set_trainable(policy.model, [shape.trainable])
    use_fp32_master(policy)
    policy.model.eval()
    return policy, tokenizer


class StudySampler:
    def __init__(self, policy, tokenizer, shape):
        from rollout import HFBatchSampler

        self.policy = policy
        self.real = HFBatchSampler(policy, None if tokenizer is None else tokenizer.pad_token_id)
        self.shape = shape

    def sample(self, prompts, k, gen, capture_lp=False, routing=False):
        per = max(1, self.shape.chunk_rows // k)
        rolls = []
        for i in range(0, len(prompts), per):
            part = prompts[i:i + per]
            if capture_lp:
                rolls.extend(self.capture(part, k, gen, routing))
            else:
                rolls.extend(self.real.sample(part, k, self.shape.max_new, 1.0, gen))
        return rolls

    def capture(self, prompts, k, gen, routing):
        # Same generate hook and causal alignment as S7Overlay.sample_capture.
        import torch
        from transformers import LogitsProcessorList
        from s7_capture import LPCapture, RouterCapture

        model = self.policy.model
        original = model.generate
        logprobs = LPCapture()
        capture = RouterCapture(model, len(prompts) * k) if routing else None
        box = {}

        def generate(**kwargs):
            kwargs["logits_processor"] = LogitsProcessorList([logprobs])
            if capture is None:
                result = original(**kwargs)
            else:
                with capture:
                    result = original(**kwargs)
            width = kwargs["input_ids"].shape[1]
            n = result.shape[1] - width
            box["lp"] = torch.nn.functional.pad(logprobs.finish(result, width, n), (0, self.shape.max_new - n))
            if capture is not None:
                box["ids"], box["weights"] = capture.finish(n, self.shape.max_new)
            return result

        with patch.object(model, "generate", generate):
            rolls = self.real.sample(prompts, k, self.shape.max_new, 1.0, gen)
        for i, roll in enumerate(rolls):
            rows = slice(i * k, (i + 1) * k)
            roll.rollout_lp = torch.where(roll.cmask, box["lp"][rows], 0.0)
            if routing:
                if box["ids"] is None:
                    raise RuntimeError("No decode routing captured.")
                roll.dec_ids, roll.dec_w = box["ids"][:, rows], box["weights"][:, rows]
        return rolls

    def check_fidelity(self, prompt):
        import torch

        model = self.policy.model
        original = model.generate
        observed = []
        loaded = model.config._experts_implementation

        def record(_module, _args, kwargs):
            observed.append((kwargs["input_ids"].shape[-1], model.config._experts_implementation))

        def generate(**kwargs):
            out = original(**kwargs, output_logits=True, output_scores=True, return_dict_in_generate=True)
            if len(out.scores) != len(out.logits) or not all(
                torch.equal(scores, logits) for scores, logits in zip(out.scores, out.logits)
            ):
                raise RuntimeError("The decode sampler transformed the logits.")
            return out.sequences

        devices = [torch.cuda.current_device()] if str(self.policy.device) == "cuda" else []
        handle = model.model.register_forward_pre_hook(record, with_kwargs=True)
        try:
            with torch.random.fork_rng(devices=devices), patch.object(model, "generate", generate):
                self.real.sample([prompt], self.shape.k, min(32, self.shape.max_new), 1.0, None)
        finally:
            handle.remove()
        if observed != [(len(prompt), loaded)] + [(1, loaded)] * (len(observed) - 1):
            raise RuntimeError("Decode did not use the expected KV-cache and fixed experts implementation.")


def reward_rows(task, prompts, rolls, heldout=False):
    # Transfer each rollout in batch, then extract variable-length rows using its completion mask on CPU.
    completions = []
    for prompt, roll in zip(prompts, rolls, strict=True):
        rows = roll.seq[:, len(prompt):].cpu()
        lengths = roll.cmask.sum(-1).cpu().tolist()
        completions.extend(row[:length].tolist() for row, length in zip(rows, lengths, strict=True))
    expanded = [prompt for prompt, roll in zip(prompts, rolls) for _ in range(roll.seq.shape[0])]
    return task.rewards(expanded, completions, heldout)


def routing_metrics(policy, prompts, rolls, micro):
    import torch
    import train
    from s7_capture import compare, tf_forward

    engine = []
    floors = {"identical_repeat": [], "reversed_half_micro": []}
    count = 4 + 2 * policy.model.config.num_hidden_layers

    def compare_forwards(a, a_ids, a_w, b, b_ids, b_w, mask):
        delta = torch.where(mask, a.double() - b.double(), 0.0)
        ratio = delta.exp()
        top1_flips, set_flips = compare(a_ids, a_w, b_ids, b_w, mask)
        return torch.cat([
            torch.stack([mask.sum(), delta.abs().sum(), (ratio - 1 - delta).sum(),
                         ((ratio < 0.8) | (ratio > 1.2)).sum()]),
            top1_flips, set_flips, delta.abs().max().reshape(1),
        ])

    for i, (prompt, roll) in enumerate(zip(prompts, rolls, strict=True)):
        plen = len(prompt)
        old, _, ids, weights = tf_forward(policy, roll.seq, plen, micro, routing=True)
        if i == 0:
            with torch.no_grad():
                if not torch.equal(old, train.chunked_logprobs(policy, roll.seq, plen, micro)):
                    raise RuntimeError("Capture and trainer teacher-forced log-probs differ.")
        engine.append(compare_forwards(old, ids, weights, roll.rollout_lp, roll.dec_ids, roll.dec_w, roll.cmask))
        reverse = torch.arange(roll.seq.shape[0] - 1, -1, -1, device=roll.seq.device)
        for name, size, order in (("identical_repeat", micro, None), ("reversed_half_micro", micro // 2, reverse)):
            lp, _, other_ids, other_weights = tf_forward(policy, roll.seq, plen, size, routing=True, row_order=order)
            floors[name].append(compare_forwards(lp, other_ids, other_weights, old, ids, weights, roll.cmask))

    def summarize(values):
        stacked = torch.stack(values)
        totals = stacked[:, :count].sum(0).tolist()
        n, absolute, k3, outside = totals[:4]
        layers = (count - 4) // 2
        return {
            "tokens": int(n), "mean_abs_logprob_gap": absolute / n, "k3": k3 / n, "outside_band_share": outside / n,
            "top1_flip_share_by_layer": [x / n for x in totals[4:4 + layers]],
            "topk_set_flip_share_by_layer": [x / n for x in totals[4 + layers:]],
            "max_abs_logprob_gap": float(stacked[:, -1].max()),
        }

    result = summarize(engine)
    controls = {name: summarize(values) for name, values in floors.items()}
    gap = result["mean_abs_logprob_gap"]
    return {
        "rollouts": sum(roll.seq.shape[0] for roll in rolls),
        "decode_vs_teacher_forced": result,
        **controls,
        "reversed_half_micro_share_of_gap": controls["reversed_half_micro"]["mean_abs_logprob_gap"] / gap if gap else 0.0,
        "gap_fraction_defined": gap > 0,
        "experts_per_token": policy.model.config.num_experts_per_tok,
    }


def gradient_metrics(policy, prompts, rolls, rewards, shape):
    import torch
    import grpo
    import train

    k = shape.k
    model = policy.model
    params = [p for p in model.parameters() if p.requires_grad]
    mixed = []
    with torch.no_grad():
        for i, (prompt, roll) in enumerate(zip(prompts, rolls, strict=True)):
            scores = torch.tensor(rewards[i * k:(i + 1) * k])
            if torch.all(scores == scores[0]):
                continue
            old = train.chunked_logprobs(policy, roll.seq, len(prompt), shape.micro_rows)
            mixed.append((len(prompt), roll, scores, old))
    if not mixed:
        raise RuntimeError("Stage 0d has no mixed reward groups.")
    tokens = int(torch.stack([roll.cmask.sum() for _, roll, _, _ in mixed]).sum())

    def backward(algo, mask_enabled=True, use_tis=False):
        model.zero_grad(set_to_none=True)
        counters = []
        for plen, roll, scores, old in mixed:
            adv = grpo.advantages(scores, algo).to(roll.seq.device)
            if algo == "objective_v1":
                _, stats = train.backward_objective_v1(
                    policy, (roll.seq, roll.cmask, adv, roll.rollout_lp, None, plen, None),
                    0.2, tokens, shape.micro_rows,
                )
                if mask_enabled:
                    counters.append(stats["tokens"] - stats["inside"])
            else:
                weights = grpo.tis_weights(old, roll.rollout_lp, roll.cmask, algo, 2.0) if use_tis else None
                if weights is not None:
                    valid = torch.where(roll.cmask, weights.double(), 0.0)
                    counters.append(torch.stack([valid.sum(), valid.square().sum()]))
                train.backward_group(
                    policy, (roll.seq, roll.cmask, adv, old, None, plen, weights),
                    algo, 0.2, 0.0, len(mixed), shape.micro_rows,
                )
        return torch.stack(counters).sum(0) if counters else None

    def save_grads():
        return [p.grad.detach().to("cpu", copy=True) for p in params]

    def cosine(saved):
        # Accumulate in FP64 per parameter. Only one full reference gradient lives on the host.
        dot = x2 = y2 = 0.0
        for a, p in zip(saved, params, strict=True):
            x, y = a.flatten().double(), p.grad.detach().cpu().flatten().double()
            dot += float(x @ y)
            x2 += float(x @ x)
            y2 += float(y @ y)
        if x2 == 0.0 or y2 == 0.0:
            raise RuntimeError("A zero Stage 0d gradient has no defined direction.")
        return dot / (x2 * y2) ** 0.5

    model.train()
    try:
        masked = int(backward("objective_v1"))
        saved = save_grads()
        with patch.object(grpo, "trust_region_mask", lambda ratio, eps: torch.ones_like(ratio, dtype=torch.bool)):
            backward("objective_v1", mask_enabled=False)
        cos_mask = cosine(saved)
        del saved
        sum_w, sum_w2 = backward("dr_grpo", use_tis=True).tolist()
        saved = save_grads()
        backward("dr_grpo")
        cos_tis = cosine(saved)
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()
    return {
        "mixed_groups": len(mixed), "tokens": tokens, "masked_tokens": masked, "masked_fraction": masked / tokens,
        "cos_V_mask_V_all": cos_mask, "cos_D_tis_D_none": cos_tis, "tis_clip": 2.0,
        "rESS": sum_w ** 2 / (tokens * sum_w2),
    }


def seq_ratio(new, old, mask):
    import torch

    # Study 7 analysis used FP64 differences before averaging over real completion tokens.
    lengths = mask.sum(-1)
    log_ratio = torch.where(mask, new.detach().double() - old.double(), 0.0).sum(-1)
    return (log_ratio / lengths.clamp_min(1)).exp(), lengths > 0


def train_arm(policy, sampler, task, shape, seed, arm, lr, measure_clip=False):
    import torch
    import grpo
    import train

    algo, eps, tis = ARMS[arm]
    params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rng = random.Random(seed)
    order = list(range(len(task.train)))
    engine, binding, norms = [], [], []
    kept_groups = 0
    original_loss = grpo.policy_loss

    for step in range(shape.steps):
        rng.shuffle(order)
        prompts = [task.train[i] for i in order[:shape.prompts_per_step]]
        rolls = sampler.sample(prompts, shape.k, gen, capture_lp=True)
        scored = reward_rows(task, prompts, rolls)
        groups = []
        with torch.no_grad():
            for i, (prompt, roll) in enumerate(zip(prompts, rolls, strict=True)):
                rewards = torch.tensor([r for r, _ in scored[i * shape.k:(i + 1) * shape.k]])
                adv = grpo.advantages(rewards, algo)
                if adv is None:
                    continue
                old = train.chunked_logprobs(policy, roll.seq, len(prompt), shape.micro_rows)
                adv = adv.to(roll.seq.device)
                isw = grpo.tis_weights(old, roll.rollout_lp, roll.cmask, algo, tis) if tis is not None else None
                if measure_clip:
                    ratio, valid = seq_ratio(old, roll.rollout_lp, roll.cmask)
                    engine.append(torch.stack([((ratio - 1).abs() > eps) & valid, valid]).sum(-1))
                denom = roll.rollout_lp if arm == "V" else old
                groups.append((roll.seq, roll.cmask, adv, denom, None, len(prompt), isw))
        if not groups:
            continue
        kept_groups += len(groups)
        n_tokens = int(torch.stack([group[1].sum() for group in groups]).sum()) if arm == "V" else None
        policy.model.train()
        epoch_norms = []

        def record_binding(new, old, adv, mask, *args, **kwargs):
            ratio, valid = seq_ratio(new, old, mask)
            bound = ((ratio > 1 + eps) & (adv > 0)) | ((ratio < 1 - eps) & (adv < 0))
            binding.append(torch.stack([bound & valid, valid]).sum(-1))
            return original_loss(new, old, adv, mask, *args, **kwargs)

        for epoch in range(2):
            optimizer.zero_grad()
            if arm == "V":
                bad = []
                for group in groups:
                    _, stats = train.backward_objective_v1(policy, group, eps, n_tokens, shape.micro_rows)
                    bad.append(stats["nonfinite"])
                if int(torch.stack(bad).sum()):
                    raise RuntimeError("Nonfinite objective_v1 ratios on completion tokens.")
            else:
                loss = record_binding if measure_clip and epoch == 1 else original_loss
                with patch.object(grpo, "policy_loss", loss):
                    for group in groups:
                        train.backward_group(policy, group, algo, eps, 0.0, len(groups), shape.micro_rows)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if measure_clip:
                epoch_norms.append(float(norm))
        if measure_clip:
            norms.append(epoch_norms)
        # The reference leaves the model in training mode between steps. HFBatchSampler temporarily uses eval.
        print(f"Arm {arm} lr={lr:g} update {step + 1}/{shape.steps}: {len(groups)} mixed groups", flush=True)

    optimizer.zero_grad(set_to_none=True)
    policy.model.eval()
    if not kept_groups:
        raise RuntimeError(f"Arm {arm} had no mixed reward groups across its updates.")
    if not measure_clip:
        return gen, {"mixed_groups": kept_groups}
    engine_hits, engine_n = torch.stack(engine).sum(0).tolist()
    clip_hits, clip_n = torch.stack(binding).sum(0).tolist()
    g1, g2 = zip(*norms)
    if engine_n != clip_n or not engine_n or mean(g1) == 0.0:
        raise RuntimeError("Missing or inconsistent Arm S sequence or gradient measurements.")
    return gen, {
        "lr": lr, "ppo_epochs": 2, "clip_eps": eps, "mixed_groups": kept_groups, "sequences": engine_n,
        "epoch1_engine_outside_share": engine_hits / engine_n, "epoch2_sign_aware_binding_share": clip_hits / clip_n,
        "epoch1_mean_grad_norm": mean(g1), "epoch2_mean_grad_norm": mean(g2),
        "g2_over_g1": mean(g2) / mean(g1), "updated_steps": len(norms),
    }


def evaluate(policy, sampler, task, shape, gen):
    import torch

    cut, tokens, scores, buckets = 0, 0, [], Counter()
    # Same decode batch boundaries as one full sampler call, with bounded lifetime of the completion tensors.
    per = shape.chunk_rows // 2
    for i in range(0, len(task.heldout), per):
        prompts = task.heldout[i:i + per]
        rolls = sampler.sample(prompts, 2, gen)
        lengths = torch.stack([roll.cmask.sum(-1) for roll in rolls])
        last = torch.stack([roll.seq[:, -shape.max_new:][:, -1] for roll in rolls])
        n_cut, n_tokens = torch.stack([
            ((lengths == shape.max_new) & (last != policy.eos_id)).sum(), lengths.sum(),
        ]).tolist()
        cut += n_cut
        tokens += n_tokens
        for reward, bucket in reward_rows(task, prompts, rolls, heldout=True):
            scores.append(reward)
            buckets[bucket] += 1
    return {
        "problems": len(task.heldout), "draws": len(scores), "truncated": cut, "truncation_share": cut / len(scores),
        "mean_tok": tokens / len(scores), "pass_at_1": mean(scores), "failure_buckets": dict(sorted(buckets.items())),
    }


def run(args):
    import torch
    import transformers
    from packaging.version import Version

    if Version(torch.__version__) < Version("2.10") or transformers.__version__ != "5.22.1":
        raise RuntimeError("Use torch>=2.10 and transformers==5.22.1.")
    shape, device, hardware = runtime(args.tier)
    dry = shape.tier == "dry"
    sys.path.insert(0, str(TEAM / "rl-loop"))
    if dry:
        weights, rows = None, None
    else:
        print("Verifying pinned model and MBPP shards", flush=True)
        weights, rows = fetch_weights(), fetch_data(4 in args.claims)

    def build():
        policy, tokenizer = build_policy(weights, shape, device, args.seed)
        if dry:
            task = SyntheticTask()
        else:
            from mbpp_task import MbppTask

            task = MbppTask(tokenizer, *rows)
        return policy, StudySampler(policy, tokenizer, shape), task

    result = {}
    if 1 in args.claims or 2 in args.claims:
        print("Stage 0c: base-weight rollouts", flush=True)
        policy, sampler, task = build()
        sampler.check_fidelity(task.train[0])
        prompts = task.train[:shape.diagnostic_prompts]
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 5)
        rolls = sampler.sample(prompts, shape.k, gen, capture_lp=True, routing=2 in args.claims)
        if 1 in args.claims:
            print("Stage 0d: one-batch gradient probes", flush=True)
            rewards = [reward for reward, _ in reward_rows(task, prompts, rolls)]
            result["1"] = gradient_metrics(policy, prompts, rolls, rewards, shape)
        if 2 in args.claims:
            result["2"] = routing_metrics(policy, prompts, rolls, shape.micro_rows)
        del policy, sampler, rolls, task
    if 3 in args.claims:
        policy, sampler, task = build()
        _, result["3"] = train_arm(policy, sampler, task, shape, args.seed, "S", 5e-6, measure_clip=True)
        del policy, sampler, task
    if 4 in args.claims:
        policy, sampler, task = build()
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        base = evaluate(policy, sampler, task, shape, gen)
        del policy, sampler, task
        arms = {}
        for arm in ("V", "S", "D"):
            policy, sampler, task = build()
            # Reference arms used a cached step-0 evaluation without advancing the training stream.
            gen, metrics = train_arm(policy, sampler, task, shape, args.seed, arm, 5e-5)
            arms[arm] = {"algo": ARMS[arm][0], **metrics, **evaluate(policy, sampler, task, shape, gen)}
            del policy, sampler, task
        result["4"] = {"lr": 5e-5, "ppo_epochs": 2, "base": base, "arms": arms}
    result = {str(claim): result[str(claim)] for claim in args.claims}
    if not dry:
        hardware["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        hardware["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    return shape, hardware, result, {"torch": torch.__version__, "transformers": transformers.__version__}


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True).strip()


def report(args, argv, shape, hardware, results, versions):
    script = HERE.relative_to(REPO_ROOT) / Path(__file__).name
    return {
        "scope": SCOPE,
        "mode": "synthetic CPU smoke" if shape.tier == "dry" else "public-model reproduction measurements",
        "command": shlex.join(["python", str(script), *argv]),
        "git_commit": git("rev-parse", "HEAD"),
        "source_dirty": bool(git("status", "--porcelain", "--", str(script.parent), str(TEAM.relative_to(REPO_ROOT) / "rl-loop"))),
        "seed": args.seed,
        "hardware": hardware,
        "versions": versions,
        "configuration": {**vars(shape), "trainable": shape.trainable, "temperature": 1.0, "eval_k": 2},
        "model_revision": MODEL_REV if shape.tier != "dry" else None,
        "verified_weight_shards": len(MODEL_HASHES) if shape.tier != "dry" else 0,
        "dataset_revision": DATA_REV if shape.tier != "dry" else None,
        "claims": results,
    }


def write_reports(summary):
    json_text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    meta = {name: value for name, value in summary.items() if name not in ("scope", "claims")}
    lines = ["# Study 7 reproduction", "", f"> {summary['scope']}", "", "## Run", "",
             "| Field | Value |", "|---|---|"]
    for key, value in meta.items():
        lines.append(f"| {key} | {json.dumps(value, sort_keys=True).replace('|', '&#124;')} |")
    for number, metrics in summary["claims"].items():
        lines.extend(["", f"## Claim {number} - {CLAIMS[int(number)]}", "", "```json",
                      json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False), "```"])
    for name, content in (("claims_summary.json", json_text), ("claims_summary.md", "\n".join(lines))):
        path = Path(name)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content + "\n", encoding="utf-8")
        tmp.replace(path)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    sys.dont_write_bytecode = True
    if args.tier != "dry":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    shape, hardware, results, versions = run(args)
    write_reports(report(args, argv, shape, hardware, results, versions))
    print(f"Completed tier {shape.tier}, seed {args.seed}, claims {','.join(results)}.")
    print("Wrote claims_summary.json and claims_summary.md.")


if __name__ == "__main__":
    main()
