"""Run fp8_bench.py on the local CUDA GPU, one shape per process, and write the raw files into raw/.

Each shape (or each shape and M, with --ms-each) runs in its own process, so one crash loses one shape and every
process starts with a fresh compile cache. Each process writes its own JSONL under raw/<run_id>.parts/ as it goes;
at the end the parts are joined into raw/<run_id>.jsonl (shapes in order) and the per-process log (return code, seconds,
the tail of stdout and stderr) goes to raw/<run_id>.log. raw/ is not tracked (see .gitignore).

  python run_fp8_bench.py --smoke --prefix class-a            # check the install and every arm, a few minutes
  python run_fp8_bench.py --tag full --prefix class-a   # full sweep, dynamic compile (add --fast-accum-both where supported)
  python run_fp8_bench.py --tag static --prefix class-a --compile-mode static --skip-gemm --skip-numerics \\
      --ms-each 512,2048,4096,8192,16384 --only T2-dryrun2,Qwen3-30B-A3B     # one process per shape and M
  python run_fp8_bench.py --nan-repro --prefix class-c        # nan_repro.py: non-finite dW from poisoned memory

--prefix is the start of the run id and of the raw file name (default `gpu`): use a neutral label, for example
`class-a`. The plain command for one process on one cloud GPU with FP8 support is
`python fp8_bench.py --out raw/class-a-run.jsonl`; this file only splits the sweep into processes and names the files.
Pins: torch 2.14.1+cu130 (the dry run 2 manifest's torch), torchao 0.18.0, Python 3.12.
"""

import argparse
import json
import pathlib
import subprocess
import sys
import time

from fp8_diagnostics import public_diagnostic

HERE = pathlib.Path(__file__).resolve().parent
SHAPES = ["T2-dryrun2", "Qwen3-30B-A3B", "MiniMax-M2", "Qwen3-235B-A22B", "DeepSeek-V3", "A1-design", "B3-design",
          "T2-dense-fastpath"]
SMOKE_SHAPES = ["T2-dryrun2", "Qwen3-30B-A3B"]


def build_argv(args) -> list:
    """The fp8_bench.py arguments (without --out, --only and --ms of a single process) for the parsed options."""
    argv = []
    if args.coverage_only:
        argv.append("--coverage-only")
    if args.ms:
        argv += ["--ms", args.ms]
    if args.skip_gemm:
        argv.append("--skip-gemm")
    if args.skip_numerics:
        argv.append("--skip-numerics")
    if args.smoke:
        argv.append("--smoke")
    if args.arms:
        argv += ["--arms", args.arms]
    if args.shapes:
        argv += ["--shapes", *args.shapes.split(",")]
    if args.no_compile:
        argv.append("--no-compile")
    else:
        argv += ["--compile", args.compile_mode]
    if args.fast_accum_both:
        argv.append("--fast-accum-both")
    return argv


def run_shapes_for(args) -> list:
    if args.only:
        return args.only.split(",")
    if args.smoke:
        return list(SMOKE_SHAPES)
    return SHAPES + [s.split(":")[0] for s in args.shapes.split(",") if s]


def run_id_for(args, stamp: str) -> str:
    return f"{args.prefix}-{'smoke-' if args.smoke else ''}{args.tag + '-' if args.tag else ''}{stamp}"


def bench(argv: list, run_id: str, shapes: list, ms_each: list = None, raw: pathlib.Path = None,
          script: pathlib.Path = None) -> dict:
    """Run each shape in its own process (a crash loses one shape) and write the log after each.

    ms_each: run each (shape, M) pair in its own process instead (`--ms M`), so every M gets a fresh compile and
    fresh Triton autotuning; the part files are then named <shape>__M<M>.jsonl.
    Returns {"seconds", "log", "files": {part name: JSONL text}}.
    """
    raw = pathlib.Path(raw) if raw else HERE / "raw"
    script = pathlib.Path(script) if script else HERE / "fp8_bench.py"
    parts = raw / f"{run_id}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    jobs = [(shape, None) for shape in shapes] if not ms_each else [(s, m) for s in shapes for m in ms_each]
    for shape, m in jobs:
        out = parts / (f"{shape}.jsonl" if m is None else f"{shape}__M{m}.jsonl")
        extra = [] if m is None else ["--ms", str(m)]
        ts = time.time()
        r = subprocess.run([sys.executable, str(script), "--out", str(out), "--only", shape, *argv, *extra],
                           capture_output=True, text=True)
        entry = {"shape": shape, "M": m, "rc": r.returncode, "seconds": round(time.time() - ts, 1),
                 "stdout": public_diagnostic(r.stdout)[-3000:], "stderr": public_diagnostic(r.stderr)[-6000:]}
        log.append(entry)
        (parts / "log.json").write_text(json.dumps(log, indent=1))
        print(f"[{time.time() - t0:7.0f}s] {shape} M {m}: rc {r.returncode}, {entry['seconds']} s", flush=True)
    return {"seconds": time.time() - t0, "log": log,
            "files": {p.name: p.read_text() for p in parts.glob("*.jsonl")}}


def assemble(res: dict, shapes: list, ms_each: list = None) -> str:
    """The parts in order (shapes, then M within a shape), each ending in a newline."""
    names = [f"{s}.jsonl" for s in shapes] if not ms_each else [f"{s}__M{m}.jsonl" for s in shapes for m in ms_each]
    rows = [res["files"].get(n, "") for n in names]
    return "".join(r if r.endswith("\n") or not r else r + "\n" for r in rows)


def run_nan_repro(prefix: str, raw: pathlib.Path = None, script: pathlib.Path = None) -> tuple:
    """Run nan_repro.py (one JSON line per case), write raw/nan-repro-<prefix>-<stamp>.jsonl; returns (path, return code)."""
    raw = pathlib.Path(raw) if raw else HERE / "raw"
    script = pathlib.Path(script) if script else HERE / "nan_repro.py"
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    text = r.stdout + (f"\nrc {r.returncode}\n{public_diagnostic(r.stderr)[-3000:]}" if r.returncode else "")
    raw.mkdir(exist_ok=True)
    path = raw / f"nan-repro-{prefix}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    path.write_text(text)
    print(text)
    print(f"wrote raw/{path.name}")
    return path, r.returncode


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prefix", default="gpu", help="start of the run id and of the raw file name, e.g. class-a")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--arms", default="")
    p.add_argument("--shapes", default="", help="extra shapes, name:d:h comma-separated (passed to fp8_bench.py --shapes)")
    p.add_argument("--only", default="", help="comma-separated shape names to run (default: all, or two with --smoke)")
    p.add_argument("--tag", default="")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--compile-mode", default="dynamic", choices=("auto", "dynamic", "static", "none"))
    p.add_argument("--fast-accum-both", action="store_true")
    p.add_argument("--ms", default="", help="token counts for every process (fp8_bench.py --ms)")
    p.add_argument("--ms-each", default="", help="token counts, one process per shape and M (fresh compile for each)")
    p.add_argument("--skip-gemm", action="store_true")
    p.add_argument("--skip-numerics", action="store_true")
    p.add_argument("--coverage-only", action="store_true")
    p.add_argument("--nan-repro", action="store_true", help="run nan_repro.py instead of the benchmark")
    args = p.parse_args(argv)
    if args.ms and args.ms_each:
        p.error("--ms and --ms-each together")
    return args


def main(argv=None, raw: pathlib.Path = None):
    args = parse(argv)
    raw = pathlib.Path(raw) if raw else HERE / "raw"
    if args.nan_repro:
        _, rc = run_nan_repro(args.prefix, raw)
        return 1 if rc else 0
    bench_argv = build_argv(args)
    shapes = run_shapes_for(args)
    ms_each = [int(m) for m in args.ms_each.split(",")] if args.ms_each else None
    run_id = run_id_for(args, time.strftime("%Y%m%d-%H%M%S"))
    print(f"run {run_id}: shapes {shapes}, args {bench_argv}" + (f", one process per M in {ms_each}" if ms_each else ""))
    t0 = time.time()
    res = bench(bench_argv, run_id, shapes, ms_each, raw=raw)
    wall = time.time() - t0
    (raw / f"{run_id}.jsonl").write_text(assemble(res, shapes, ms_each))
    (raw / f"{run_id}.log").write_text(json.dumps(res["log"], indent=1))
    print(f"bench {res['seconds']:.0f} s, wall {wall:.0f} s; wrote raw/{run_id}.jsonl")
    failed = 0
    for e in res["log"]:
        print(f"  {e['shape']}{'' if e['M'] is None else ' M ' + str(e['M'])}: rc {e['rc']}, {e['seconds']} s")
        if e["rc"]:
            failed += 1
            print(e["stderr"][-2000:])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
