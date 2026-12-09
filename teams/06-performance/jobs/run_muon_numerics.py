"""Audit lab Muon numerics and effective NS-GEMM throughput; all run values are required.

Run --help for the explicit shape/device/seed/iteration inputs. Small fixtures
prove the tool works; only a matched training-box run can support a launch plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

PERF = Path(__file__).resolve().parents[1]
ROOT = PERF.parents[1]
sys.path.insert(0, str(PERF))

from perfkit.muon_numerics import audit_case


def parse_shape(value):
    try:
        shape = tuple(int(v) for v in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("shape must be rowsxcols or batchxrowsxcols") from None
    if len(shape) not in (2, 3) or min(shape) < 1:
        raise argparse.ArgumentTypeError("shape must have two or three positive dimensions")
    return shape


def provenance(root):
    """V6-PF-003: (git_revision, working_tree_changes, source) without ever raising: a Git checkout, else the commit a source bundle carries
    (teams/BUNDLE_COMMIT or the SOURCE_COMMIT variable), else an explicit 'unavailable' (the file hashes in the report still bind it to the source)."""
    try:
        rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return rev, dirty, "git"
    except (OSError, subprocess.CalledProcessError):
        pass
    for cand in (os.environ.get("SOURCE_COMMIT"), (Path(root) / "teams" / "BUNDLE_COMMIT").read_text().strip() if (Path(root) / "teams" / "BUNDLE_COMMIT").is_file() else None):
        if cand and len(cand) == 40 and all(c in "0123456789abcdef" for c in cand):
            return cand, None, "source-bundle"
    return None, None, "unavailable"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=parse_shape, action="append", required=True)
    parser.add_argument("--kind", nargs="+", choices=("classic", "polar"), required=True)
    parser.add_argument("--impl", nargs="+", choices=("loop", "batched"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-provenance", action="store_true", help="V6-PF-003: refuse to start (before any work) when no Git checkout or source-bundle commit is available")
    args = parser.parse_args(argv)
    git_revision, tree_changes, provenance_source = provenance(ROOT)
    if args.require_provenance and git_revision is None:
        parser.error("no provenance: this is not a Git checkout and no source-bundle commit (SOURCE_COMMIT or teams/BUNDLE_COMMIT) is given; nothing was run")
    if args.steps < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("steps/repeats must be positive and warmup nonnegative")
    if "polar" in args.kind and args.steps > 5:
        parser.error("Polar Express has five coefficient triplets")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA with BF16 support is required; no CPU timing fallback")
    device = torch.device(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    rows = []
    for shape in args.shape:
        # FP32 caller, BF16-representable values: isolates arithmetic from input
        # quantization and feeds the identical values to the fp64 reference.
        g = torch.randn(shape, generator=generator).bfloat16().float().to(device)
        for kind in args.kind:
            for impl in args.impl:
                rows.append(audit_case(g, kind=kind, impl=impl, steps=args.steps,
                                       warmup=args.warmup, repeats=args.repeats))
    paths = [
        "models/optim.py", "perfkit/muon_numerics.py", "jobs/run_muon_numerics.py",
        "correctness/test_muon_numerics.py",
    ]
    report = dict(
        schema_version=1, seed=args.seed, torch=torch.__version__,
        input_values="CPU-seeded BF16-rounded values, presented as FP32 to both paths",
        cuda_runtime=torch.version.cuda, cpu_threads=torch.get_num_threads(),
        scope="lab optimizer audit; synthetic fixtures, not matched production performance",
        flops_convention="GEMMs only, two FLOPs per multiply-add; steps*batch*(4*m*m*n+2*m^3)",
        source_hash_basis="SHA256 of LF-normalized working-tree bytes; source may be uncommitted",
        source_sha256={p: hashlib.sha256((PERF / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       for p in paths},
        git_revision=git_revision, working_tree_changes=tree_changes, provenance=provenance_source,
        cases=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)   # a completed result is never lost half written
    print(json.dumps(dict(cases=len(rows), device=args.device, git_revision=report["git_revision"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
