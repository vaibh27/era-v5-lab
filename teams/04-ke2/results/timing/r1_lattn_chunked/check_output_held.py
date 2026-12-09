#!/usr/bin/env python3
"""Why the unchunked arm's peak is one block output above #1526's: the timer holds the block output through the backward.

bench_lattn_chunked.py's step binds the block output to a name (it can return it for parity), so the output stays alive
until the backward ends. #1321's step, (mod(...).float() * r.float()).sum().backward(), does not bind it, so autograd
frees it during the backward. This runs one block both ways on the same inputs and prints each peak, and the size of
one [rows, seq, width] tensor. In the model, a block's output is the next block's input, so it stays alive anyway.

    python -B teams/04-ke2/results/timing/r1_lattn_chunked/check_output_held.py --review <review checkout> \
        --d-model <W> --n-layer <L> --batch <B> --seq <T> --block <k>

Every value is required (TSAI, 6 Dec). bf16, one head, per-slice norm off, seed 0, on the GPU, as in the R1 run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))  # teams/04-ke2/src

from timing import bench_lattn_chunked as bench  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--d-model", "--n-layer", "--batch", "--seq", "--block"):
        ap.add_argument(name, type=int, required=True)
    ap.add_argument("--review", required=True)
    a = ap.parse_args(argv)
    b = bench.Bench(bench.parse([
        "time", "--review", a.review, "--device", "cuda", "--dtype", "bf16", "--d-model", str(a.d_model),
        "--n-layer", str(a.n_layer), "--batch", str(a.batch), "--seq", str(a.seq), "--n-heads", "1",
        "--per-slice-norm", "off", "--seed", "0", "--arm", "unchunked", "--block", str(a.block), "--warmup", "0",
        "--steps", "1", "--json", "unused.json"]))
    b.use("unchunked")

    def held(k):  # the timer's step
        b.step(k)

    def unbound(k):  # #1321's step
        xs, ys = b.x.clone().requires_grad_(True), b.y.clone().requires_grad_(True)
        ds = [t.clone().requires_grad_(True) for t in b.deltas[:k]]
        (b.mod(ys, xs, ds).float() * b.r.float()).sum().backward()

    for name, step in (("held (bench_lattn_chunked)", held), ("not bound (#1321)", unbound)) * 2:
        step(a.block)  # once to warm up, then measure
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        step(a.block)
        torch.cuda.synchronize()
        print(f"block {a.block}, output {name}: peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB allocated")
    print(f"one [{a.batch}, {a.seq}, {a.d_model}] bf16 tensor: {a.batch * a.seq * a.d_model * 2 / 2**20:.0f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
