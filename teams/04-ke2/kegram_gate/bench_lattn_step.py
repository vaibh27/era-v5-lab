"""T04 R1: layer-attention (lattn) time per step on one device (GPU when available; CPU for a dry check).

Block k's layer attention reads k earlier deltas, so its cost grows with depth. `--block k` times one block (default: the deepest,
the worst case); `--all-blocks` times blocks 1..L-1 and sums them, which is what one model step pays. Forward and backward, no
parameters. Reports the hardware type only (GPU memory class).

    python teams/04-ke2/kegram_gate/bench_lattn_step.py --device cuda --dtype bf16 --d-model <width> --n-layer <depth> --n-heads <heads> --batch <rows> --seq <length> --warmup <w> --steps <s> --all-blocks
    python teams/04-ke2/kegram_gate/bench_lattn_step.py --device cpu --dtype fp32 --d-model 256 --n-layer 8 --n-heads 1 --batch 1 --seq 128 --warmup 1 --steps 2   # dry check

Every stage value and timer setting is a required flag, with no default in the code (TSAI's rule, 6 Dec); the report lists the
values used.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kegram_gate import PIN_INFO, resolve_source, sha256_file
from lattn_gate import load_lattn


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", required=True, choices=["fp32", "bf16"])
    ap.add_argument("--d-model", type=int, required=True)
    ap.add_argument("--n-layer", type=int, required=True)
    ap.add_argument("--n-heads", type=int, required=True)
    ap.add_argument("--block", type=int, default=-1, help="block index k; -1 = deepest (n_layer - 1)")
    ap.add_argument("--all-blocks", action="store_true", help="time blocks 1..n_layer-1 and sum")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--warmup", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-name", action="store_true", help="also print the GPU product name (off by default: hardware type only)")
    ap.add_argument("--json", default=None)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    want = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    if want == "cuda" and not torch.cuda.is_available():
        print("needs GPU run: CUDA is not available here")
        return 2
    dev = torch.device(want)
    root, kind = resolve_source(a.review)
    lattn, _ = load_lattn(root)
    mod = lattn.LayerAttention(a.n_layer, a.n_heads)
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    g = torch.Generator().manual_seed(a.seed)
    B, T, d = a.batch, a.seq, a.d_model
    x = torch.randn(B, T, d, generator=g).to(dev, dt)
    y = torch.randn(B, T, d, generator=g).to(dev, dt)
    r = torch.randn(B, T, d, generator=g).to(dev, dt)
    all_deltas = [(torch.randn(B, T, d, generator=g) * 0.3).to(dev, dt) for _ in range(a.n_layer - 1)]

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def step(k):
        xs, ys = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        ds = [t.clone().requires_grad_(True) for t in all_deltas[:k]]
        (mod(ys, xs, ds).float() * r.float()).sum().backward()

    def timed(k):
        for _ in range(a.warmup):
            step(k)
        ts = []
        for _ in range(a.steps):
            sync()
            t0 = time.perf_counter()
            step(k)
            sync()
            ts.append((time.perf_counter() - t0) * 1000)
        return statistics.median(ts)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    blocks = list(range(1, a.n_layer)) if a.all_blocks else [a.n_layer - 1 if a.block < 0 else a.block]
    per_block = {k: timed(k) for k in blocks}
    if dev.type == "cuda":
        hardware = f"cuda gpu, {torch.cuda.get_device_properties(dev).total_memory / 2**30:.0f} GiB"
        if a.device_name:
            hardware += f" ({torch.cuda.get_device_name(dev)})"
    else:
        hardware = f"cpu, {torch.get_num_threads()} threads"
    sha = sha256_file(root / "v5" / "model" / "lattn.py")
    rep = {"hardware_type": hardware, "torch": torch.__version__, "dtype": a.dtype, "source": kind, "lattn_sha256": sha,
           "matches_pin": sha == PIN_INFO["files"].get("v5/model/lattn.py"),
           "config": {"d_model": d, "n_layer": a.n_layer, "n_heads": a.n_heads, "batch": B, "seq": T, "tokens": B * T,
                      "seed": a.seed},
           "ms_per_block_median": per_block, "ms_per_step_sum_over_timed_blocks": sum(per_block.values()),
           "blocks_timed": blocks, "scope": "layer attention only (forward and backward); the block's own compute is not included",
           "warmup": a.warmup, "steps": a.steps}
    if dev.type == "cuda":
        rep["peak_memory_mib"] = torch.cuda.max_memory_allocated(dev) / 2**20
    print(json.dumps(rep, indent=1, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
