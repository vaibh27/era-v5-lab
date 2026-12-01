"""Would fold_liger pass with its weight gradient accumulated in fp32? An exactness test, not a timing (Team 4, 1 Dec).

check_liger_beta_cause.py traces fold_liger's gate miss to one line of Team 6's vendored Liger
(teams/06-performance/kernels/triton_liger.py): grad_weight = torch.zeros_like(weight) is bf16 for a bf16 weight, and
each token chunk's addmm adds into it in place. This script loads that file's source, changes only the weight-gradient
accumulator, and runs the result through check_team6_arms.py's referee at TSAI's shape as a new arm,
fold_liger_fp32_grad:

  grad_weight = torch.zeros_like(weight, dtype=torch.float32)       (was: the weight's dtype)
  torch.addmm(..., out_dtype=torch.float32, out=grad_weight)        (was: the same addmm into the bf16 buffer)

Each chunk is still one bf16 GEMM with fp32 accumulation, now adding into an fp32 buffer in its epilogue; only the sum
over chunks moves to fp32. Team 6's file is not changed. Whether to change it, and what it costs in time and memory
(the V x d buffer in fp32 instead of bf16: 1 GiB more at d 4096, 192 MiB at d 768), is Team 6's call and measurement.

  python teams/04-ke2/handoff/kas_v2_speed/check_liger_fp32_grad.py --widths 768,4096 --tokens 8192 \
         --out results/liger_fp32_grad_n8192_init.json       # Team 6's arms from the vendored bench (vendor/)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LIGER = "teams/06-performance/kernels/triton_liger.py"
OLD_ALLOC = "grad_weight = torch.zeros_like(weight) if weight.requires_grad else None"
NEW_ALLOC = "grad_weight = torch.zeros_like(weight, dtype=torch.float32) if weight.requires_grad else None"
OLD_ADD = """            torch.addmm(
                input=grad_weight,
                mat1=logits_chunk.t().to(_input_chunk.dtype),
                mat2=_input_chunk,
                out=grad_weight,
                alpha=1.0,
                beta=1.0,
            )"""
NEW_ADD = """            torch.addmm(
                input=grad_weight,
                mat1=logits_chunk.t().to(_input_chunk.dtype),
                mat2=_input_chunk,
                out_dtype=torch.float32,
                out=grad_weight,
                alpha=1.0,
                beta=1.0,
            )"""


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def patched_liger(lab: Path):
    """Team 6's vendored Liger with the weight gradient accumulated in fp32; refuses if the two lines are not found."""
    src = (lab / LIGER).read_text(encoding="utf-8")
    for old in (OLD_ALLOC, OLD_ADD):
        if src.count(old) != 1:
            raise SystemExit(f"{LIGER} changed: the line to patch is not there once ({old.splitlines()[0].strip()!r})")
    # a real file, so Triton reads the kernels' source from the patched text
    path = Path(tempfile.mkdtemp(prefix="liger_fp32_grad_")) / "triton_liger_fp32_grad.py"
    path.write_text(src.replace(OLD_ALLOC, NEW_ALLOC).replace(OLD_ADD, NEW_ADD), encoding="utf-8")
    return load_module(path, "triton_liger_fp32_grad")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lab", type=Path, default=REPO)
    ap.add_argument("--bench", type=Path, default=None, help="default: the vendored copy (check_team6_arms.BENCH)")
    ap.add_argument("--widths", default="768,4096")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--lab-commit", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    arms = load_module(HERE / "check_team6_arms.py", "check_team6_arms")
    lab = a.lab.resolve()
    bench_arg = a.bench or Path(arms.BENCH)
    bench = arms.load_bench(lab, (bench_arg if bench_arg.is_absolute() else lab / bench_arg).resolve())
    liger = patched_liger(lab)

    def build(ctx, args):
        head = ctx.head

        def fn(h, y):
            W, b = bench._fold_fp32(head)
            x, Wb = bench._bf16_pair(h, W)
            return liger.linear_cross_entropy_liger(x, Wb, y, bias=b, ignore_index=bench.IGNORE_INDEX)

        return fn, {k: getattr(head, k) for k in bench.HEAD_PARAMS}, False

    bench.ARMS["fold_liger_fp32_grad"] = build
    bench.KAS_ARMS = set(bench.KAS_ARMS) | {"fold_liger_fp32_grad"}
    ctx = arms.CHECK.load_context(lab, "cuda")
    rows = []
    for d in (int(w) for w in a.widths.split(",")):
        spec = arms.REF.make_spec(ctx, True, d, a.tokens, 2, init_scale=True)
        ref = arms.reference_fp64(spec, None, 512)
        for name in ("fold_liger", "fold_liger_fp32_grad"):
            row = arms.check_arm(bench, name, spec, d, a.tokens, None, ref, 8)
            rows.append(row)
            print(arms.row_line(row), flush=True)
    rep = {
        "what": "fold_liger with Team 6's vendored Liger as is vs with its weight gradient accumulated in fp32 "
        "(exactness only)",
        "patch": {"file": LIGER, "allocation": [OLD_ALLOC, NEW_ALLOC], "accumulation": [OLD_ADD, NEW_ADD]},
        "lab_commit": a.lab_commit or arms.CHECK.git_head(lab),
        "liger_py_sha256_lf": arms.sha256_lf(lab / LIGER),
        "shape": {"V": 131072, "d": [int(w) for w in a.widths.split(",")], "N": a.tokens},
        "parameters": "KASHead init scales (the referee's --init-scale)",
        "gate": arms.TSAI_GATE,
        "torch": torch.__version__,
        "rows": rows,
        "seconds": round(time.time() - t0, 1),
    }
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
