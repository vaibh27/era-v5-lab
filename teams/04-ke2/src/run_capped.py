"""Run a GPU timing script with PyTorch's CUDA allocator capped at a fraction of device memory.

Why: on a Windows GPU, CUDA can place allocations that do not fit in GPU memory into shared system memory instead of
failing, and PyTorch's caching allocator keeps freed blocks reserved between steps. A timer that steps through shapes of
different sizes (bench_lattn_step.py --all-blocks) can then reserve the whole card and spill. Every step after that runs
from system memory and is many times slower, and nothing reports it. With the cap, the allocator frees its cache at the
limit, and a shape that truly does not fit raises out-of-memory instead of spilling.

Usage (from the lab root):
    python -B teams/04-ke2/src/run_capped.py [--fraction 0.9] <script.py> [script arguments...]

The script runs as __main__ with its own arguments. Its stdout is untouched. One line goes to stderr: the cap and the peak
allocated and reserved memory.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import torch


def main(argv: list[str]) -> int:
    fraction = 0.9
    if argv[:1] == ["--fraction"]:
        fraction, argv = float(argv[1]), argv[2:]
    if not argv:
        raise SystemExit("usage: run_capped.py [--fraction F] <script.py> [args...]")
    if not 0.0 < fraction <= 1.0:
        raise SystemExit("--fraction must be in (0, 1]")
    if not torch.cuda.is_available():
        raise SystemExit("needs GPU run: CUDA is unavailable in this environment")
    torch.cuda.set_per_process_memory_fraction(fraction)
    script = argv[0]
    sys.argv = list(argv)
    sys.path.insert(0, str(Path(script).resolve().parent))
    code = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if exc.code is not None and not isinstance(exc.code, int):
            print(exc.code, file=sys.stderr)
    except torch.OutOfMemoryError:
        print(f"run_capped: out of memory under the {fraction:.0%} cap (this shape does not fit)", file=sys.stderr)
        code = 3
    gib = 2**30
    print(
        "run_capped "
        + json.dumps(
            {
                "cap_fraction": fraction,
                "device_total_gib": round(torch.cuda.get_device_properties(0).total_memory / gib, 2),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 2),
            }
        ),
        file=sys.stderr,
    )
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
