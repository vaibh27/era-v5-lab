"""Matched batch-vs-row-loop ESRL selection with fixed Gaussian noise."""

import argparse
import json
from statistics import median
import time

import torch

from esrl import ANCHORED, esrl_select


def benchmark(device="cpu"):
    generator = torch.Generator(device=device).manual_seed(7777)
    logits = torch.randn(2048, 60, device=device, generator=generator)
    noise = torch.randn(2048, 8, device=device, generator=generator)

    def batched():
        return esrl_select(logits, 4, False, ANCHORED, noise=noise)

    def row_loop():
        values = (esrl_select(row, 4, False, ANCHORED, noise=eps)
                  for row, eps in zip(logits.split(1), noise.split(1), strict=True))
        return tuple(torch.cat(column) for column in zip(*values, strict=True))

    for x, y in zip(batched(), row_loop(), strict=True):
        if x.dtype.is_floating_point:
            torch.testing.assert_close(x, y, atol=2e-7, rtol=1e-6)
        else:
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def synchronize():
        if logits.is_cuda:
            torch.cuda.synchronize(logits.device)

    samples = {"vectorized": [], "loop": []}
    for _ in range(5):
        for label, run in (("vectorized", batched), ("loop", row_loop)):
            synchronize()
            start = time.perf_counter()
            run()
            synchronize()
            samples[label].append((time.perf_counter() - start) * 1000)
    return {"hardware": "one cloud GPU" if logits.is_cuda else "CPU", "shape": [2048, 60], "dtype": "float32",
            "cpu_threads": torch.get_num_threads(), "repeats": 5,
            **{f"{label}_median_ms": median(rows) for label, rows in samples.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(benchmark(args.device), sort_keys=True))
