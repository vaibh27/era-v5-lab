"""How much of a trained update survives the cast to bf16, from the saved states (CPU).

    python lora_bf16_retention.py --base <Qwen2.5-0.5B folder> --state <run>/lora/state/state.step000040.pt [...]
    python lora_bf16_retention.py --base <Qwen2.5-0.5B folder> --full-state <run>/full/state/state.step000040.pt

LoRA: the sampler gets W + (alpha / r) B A cast to bf16 (rollout.VLLMSampler.sync), and W is already on the bf16 grid,
so an update far below W's rounding step rounds back to W. For each state this prints the share of merged entries
that differ from W, and retained = <got, delta> / |delta|^2 over the wrapped layers (got = bf16(W + delta) - W), the
same measure train.lora_sync_retained logs per step (W is on the bf16 grid here, a bf16 checkpoint).

Full FT (--full-state): the trainer keeps fp32 master weights, and both its bf16-autocast matmuls and the sampler use
their bf16 cast. The same measure with delta = master - W and got = bf16(master) - W, by kind of tensor.

The states hold weights only, no text; they are not in the repo (see results/grpo_full_lora_dt_compare.md).
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file


def measure(base: dict, trainable: dict, scale: float) -> dict:
    mods = sorted({n[:-len(".lora_A")] for n in trainable if n.endswith(".lora_A")})
    num = den = 0.0
    changed = total = 0
    rel = []
    b_sq = b_n = 0.0
    for m in mods:
        b = trainable[m + ".lora_B"].float()
        b_sq, b_n = b_sq + float((b * b).sum()), b_n + b.numel()
        w = base[m + ".weight"].to(torch.bfloat16)
        delta = scale * (trainable[m + ".lora_B"].float() @ trainable[m + ".lora_A"].float())
        merged = (w.float() + delta).to(torch.bfloat16)
        got = merged.float() - w.float()
        num += float((got * delta).sum())
        den += float((delta * delta).sum())
        changed += int((merged != w).sum())
        total += w.numel()
        rel.append(float(delta.norm() / w.float().norm()))
    rel.sort()
    return {"layers": len(mods), "changed": changed / total, "retained": num / den, "rel_median": rel[len(rel) // 2],
            "delta_norm": den ** 0.5, "b_rms": (b_sq / b_n) ** 0.5}


def kind(name: str) -> str:
    if name.endswith("embed_tokens.weight"):
        return "embeddings"
    if "norm" in name:
        return "norms"
    return "biases" if name.endswith(".bias") else "linear weights"


def measure_full(base: dict, master: dict, chunk: int = 1 << 22) -> dict:
    """{kind: (tensors, values, changed share, retained, |delta|)} for delta = master - W, got = bf16(master) - W.
    Works through each tensor in chunks of `chunk` values, so the 136M-value embedding stays small in memory."""
    acc = {}
    for n, m in master.items():
        a = acc.setdefault(kind(n), [0, 0, 0, 0.0, 0.0])
        a[0] += 1
        w_all, m_all = base[n].reshape(-1), m.reshape(-1)
        for i in range(0, w_all.numel(), chunk):
            w = w_all[i:i + chunk].to(torch.bfloat16).float()
            mc = m_all[i:i + chunk]
            delta = mc.float() - w
            got = mc.to(torch.bfloat16).float() - w
            a[1] += w.numel()
            a[2] += int((got != 0).sum())
            a[3] += float(torch.dot(got.double(), delta.double()))
            a[4] += float(torch.dot(delta.double(), delta.double()))
    tot = [sum(a[i] for a in acc.values()) for i in range(5)]
    return {k: (a[0], a[1], a[2] / a[1], a[3] / a[4] if a[4] else None, a[4] ** 0.5)
            for k, a in [*acc.items(), ("all", tot)]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="the base model folder (model.safetensors)")
    ap.add_argument("--state", type=Path, nargs="*", default=[], help="LoRA states")
    ap.add_argument("--full-state", type=Path, nargs="*", default=[], help="full fine-tuning states")
    ap.add_argument("--scale", type=float, default=2.0, help="alpha / r (the run: 8 / 4)")
    a = ap.parse_args(argv)
    base = load_file(str(a.base / "model.safetensors"))
    for f in a.state:
        st = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
        r = measure(base, st["trainable"], a.scale)
        print(f"{f.name} (step {st.get('step')}): {r['layers']} wrapped layers; merged entries that differ from W in"
              f" bf16 {100 * r['changed']:.1f}%; retained {r['retained']:.2f}; |delta|/|W| median {r['rel_median']:.2e};"
              f" |delta| {r['delta_norm']:.3f}; B rms {r['b_rms']:.2e}")
    for f in a.full_state:
        st = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
        print(f"full FT {f.name} (step {st.get('step')}): the bf16 cast of the fp32 master weights against W")
        for k, (n, v, c, r, norm) in measure_full(base, st["trainable"]).items():
            print(f"  {k}: {n} tensors, {v:,} values; entries that differ from W {100 * c:.1f}%; retained"
                  f" {'n/a' if r is None else f'{r:.2f}'}; |delta| {norm:.3f}")


if __name__ == "__main__":
    main()
