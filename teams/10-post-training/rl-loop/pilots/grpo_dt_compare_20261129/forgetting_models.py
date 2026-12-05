"""Build the four fp32 model folders the forgetting check scores (base, full, lora, dt) from the base model and the
step-40 states (CPU, no network). The states hold weights only, no text; they are not in the repo.

    python forgetting_models.py --base <Qwen2.5-0.5B folder> --run <run folder> --out <dir> --dt-deleted <n>

- base: the base model, upcast to fp32.
- full: the trainer's fp32 master weights at step 40 (the sampler got their bf16 cast).
- lora: W + (alpha / r) B A in fp32, the function the trainer computes (the sampler got a bf16 merge of it).
- dt: W * 1[gate logit > 0] on every gate_proj weight, the hard mask the sampler got.

Then, per arm, from the repo root (the qwen3 profile makes the evaluator accept Qwen's tokenizer):

    G10_SURROGATE_PROFILE=qwen3 python teams/10-post-training/sft/bench/evaluate.py --model <dir>/<arm> \
        --metrics forget --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
        --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
        --dtype float32 --token-budget 2048 --device cpu --out forget_<arm>.json

In the committed reports the `model` field (a local folder path) is replaced by a neutral label; the scored folder is
identified by `model_safetensors_sha256`, which the hashes this script prints must match (report.py checks it).
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def trainable(run: Path, arm: str, step: int = 40) -> dict:
    return torch.load(run / arm / "state" / f"state.step{step:06d}.pt", map_location="cpu", weights_only=False,
                      mmap=True)["trainable"]


def save(model, base: Path, out: Path) -> str:
    model.save_pretrained(out, safe_serialization=True)
    for f in TOKENIZER_FILES:
        shutil.copy(base / f, out / f)
    return hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="the base model folder")
    ap.add_argument("--run", type=Path, required=True, help="the run folder with full/, lora/ and dt/ state folders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lora-scale", type=float, default=2.0, help="alpha / r (the run: 8 / 4)")
    ap.add_argument("--dt-deleted", type=int, required=True, help="the DT arm's final deleted count (its summary), checked")
    a = ap.parse_args(argv)

    def fresh():
        return AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)

    base = fresh()
    w0 = {n: p.detach().clone() for n, p in base.named_parameters()}
    print(f"base: {save(base, a.base, a.out / 'base')}")
    del base

    m, t = fresh(), trainable(a.run, "full")
    params = dict(m.named_parameters())
    if set(t) != set(params):
        raise ValueError("full: the state's names are not the model's parameters")
    mx, changed = 0.0, 0
    with torch.no_grad():
        for n, p in params.items():
            if t[n].dtype != torch.float32 or t[n].shape != p.shape:
                raise ValueError(f"full: {n} is {t[n].dtype} {tuple(t[n].shape)}")
            d = (t[n] - w0[n]).abs()
            mx, changed = max(mx, float(d.max())), changed + int((d > 0).sum())
            p.copy_(t[n])
    total = sum(p.numel() for p in params.values())
    print(f"full: {len(t)} tensors, {total:,} weights; {changed:,} differ from the base ({100 * changed / total:.3f}%),"
          f" max |change| {mx:.2e} | {save(m, a.base, a.out / 'full')}")
    del m, t

    m, t = fresh(), trainable(a.run, "lora")
    params = dict(m.named_parameters())
    mods = sorted({k[:-len(".lora_A")] for k in t if k.endswith(".lora_A")})
    with torch.no_grad():
        for x in mods:
            delta = a.lora_scale * (t[x + ".lora_B"].float() @ t[x + ".lora_A"].float())
            params[x + ".weight"].copy_(w0[x + ".weight"] + delta)
    print(f"lora: {len(mods)} layers merged as W + {a.lora_scale} B A in fp32 | {save(m, a.base, a.out / 'lora')}")
    del m, t

    m, t = fresh(), trainable(a.run, "dt")
    params = dict(m.named_parameters())
    deleted = targeted = 0
    with torch.no_grad():
        for k, g in t.items():
            if not k.endswith(".mlp.gate_proj.gate"):
                raise ValueError(f"dt: unexpected tensor {k}")
            keep = g > 0
            deleted, targeted = deleted + int((~keep).sum()), targeted + g.numel()
            params[k[:-len(".gate")] + ".weight"].mul_(keep.to(torch.float32))
    if deleted != a.dt_deleted:
        raise ValueError(f"dt: {deleted:,} deleted, the run reports {a.dt_deleted:,}")
    print(f"dt: {len(t)} gate_proj masks, {deleted:,} of {targeted:,} weights deleted | {save(m, a.base, a.out / 'dt')}")


if __name__ == "__main__":
    main()
