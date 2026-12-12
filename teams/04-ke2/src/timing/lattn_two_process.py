#!/usr/bin/env python3
"""Layer attention, one block, forward and backward, in N SEPARATE processes: are the output and every gradient bit-equal?

Production resumes from checkpoints and must reproduce the same bits, so a layer-attention implementation must give
bit-equal output and gradients in two separate processes, not only twice inside one process. The merged R1 work checked
repeatability within one process only: results/timing/r1_lattn_chunked (#1637) compares the chunked arm with its rerun
in the same process, and results/timing/fused_lattn_mix (#1684, #1692) says it does not establish cross-process
determinism. This script is the referee of handoff/kas_v2_speed/check_determinism.py (bit-equal twice, under torch's
default algorithms and under torch.use_deterministic_algorithms(True), the setting Team 5's trainer runs with) applied
to the layer-attention arms, with each repeat in a fresh child process.

    python -B teams/04-ke2/src/timing/lattn_two_process.py --review <checkout holding v5/model/lattn.py> \
        --device cpu|cuda --dtype fp32|bf16 --d-model <W> --n-layer <L> --batch <B> --seq <T> --n-heads <H> \
        --per-slice-norm on|off --block <k> --chunk-size <C> --seed <S> --runs <N> \
        --arms unchunked chunked chunked_ckpt fused --out <report .json>

Arms (--arms, one or more): unchunked, chunked and chunked_ckpt are bench_lattn_chunked.py's (its Bench builds the
inputs and points the pinned module's lattn_mix at the arm's mix; nothing is copied). fused is the Triton prototype
fused_lattn_triton.py wired through the chunked adapter as bench_fused_lattn.py wires it (one head, full-width norm, no
recompute); it is CUDA only, so without CUDA, or with --device cpu, it is reported as `needs GPU run`, not skipped
silently and not an error. --candidate name=path/to/module.py:factory adds an arm: factory(bench) returns a mix with
the lattn_mix(x, deltas, n_heads, per_slice_norm) interface (the referee pattern of check_determinism.py).

For every arm and both modes, the parent starts --runs child processes (this file with --child flags) that build the
same inputs (--seed), run one forward and backward of block --block for the arm, and write the output and every input
gradient (x, y and each delta) to a temporary .pt file with a sha256 per tensor. The parent compares the first process
with every other one with torch.equal and the sha256 (so -0.0 against 0.0 counts as different bits), and reports
bit-equal yes/no and the largest absolute difference when not. Per child it records torch's version, the device type
as a generic word only (cpu, cuda gpu), the thread count and the deterministic flag. Under the deterministic mode a
CUDA child gets CUBLAS_WORKSPACE_CONFIG=:4096:8 when unset, as the trainer does, and torch raises on an operation
with no deterministic implementation: that child is then an error, which the report shows.

Every stage value and setting is required, with no default in this code (TSAI, 6 Dec). The report is --out (JSON), the
log is beside it with the .log suffix; its first line is the command, its second the code commit. No local path is
kept in either (r1_rerun.py's scrub); the .pt files are temporary and removed. Exit 0 when every arm that ran is
bit-equal across its processes in both modes (`needs GPU run` is not a failure), else 1.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent  # teams/04-ke2/src/timing
TEAM = HERE.parents[1]
for p in (TEAM / "kegram_gate", HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import r1_rerun as r1  # noqa: E402
from kegram_gate import PIN_INFO, sha256_file  # noqa: E402
from timing import bench_lattn_chunked as bench  # noqa: E402
from timing.chunked_lattn import chunked_lattn_mix  # noqa: E402

ARMS = (*bench.ARMS, "fused")
MODES = {"default_algorithms": False, "deterministic_algorithms": True}
CUBLAS = ":4096:8"  # the trainer's cuBLAS workspace setting for bit-equal resume (teams/07-infrastructure)
SCRIPT = Path(__file__).resolve()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", type=Path, required=True, help="checkout holding v5/model/lattn.py (the review repo)")
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--dtype", required=True, choices=["fp32", "bf16"])
    ap.add_argument("--d-model", type=int, required=True, help="width")
    ap.add_argument("--n-layer", type=int, required=True, help="layers; block k reads k earlier deltas")
    ap.add_argument("--batch", type=int, required=True, help="rows")
    ap.add_argument("--seq", type=int, required=True, help="sequence length")
    ap.add_argument("--n-heads", type=int, required=True, help="layer attention heads")
    ap.add_argument("--per-slice-norm", required=True, choices=["on", "off"])
    ap.add_argument("--block", type=int, required=True, help="block k, 1 <= k <= L-1")
    ap.add_argument(
        "--chunk-size", type=int, required=True, help="sequence positions per chunk (chunked and fused arms)"
    )
    ap.add_argument("--seed", type=int, required=True, help="seed of the random inputs, the same in every process")
    ap.add_argument("--runs", type=int, required=True, help="child processes per arm and mode, at least 2")
    ap.add_argument("--arms", nargs="+", required=True, metavar="ARM", help=", ".join(ARMS) + ", or a --candidate name")
    ap.add_argument("--out", type=Path, required=True, help="the JSON report; the log goes beside it as .log")
    ap.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="NAME=MODULE.py:FACTORY",
        help="another arm: factory(bench) returns a mix with the lattn_mix interface",
    )
    # the child's own flags: set by the parent, never on the command line
    ap.add_argument("--child-pt", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-arm", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-deterministic", default=None, choices=["on", "off"], help=argparse.SUPPRESS)
    return ap


def parse(argv=None) -> argparse.Namespace:
    ap = build_parser()
    a = ap.parse_args(argv)
    for name in ("d_model", "n_layer", "batch", "seq", "n_heads"):
        if getattr(a, name) < (2 if name == "n_layer" else 1):
            ap.error(f"--{name.replace('_', '-')} {getattr(a, name)} is too small")
    if a.d_model % a.n_heads:
        ap.error(f"--d-model {a.d_model} is not divisible by --n-heads {a.n_heads}")
    if not 1 <= a.block <= a.n_layer - 1:
        ap.error(f"--block {a.block}: the blocks with earlier deltas are 1..{a.n_layer - 1}")
    if a.chunk_size < 1:
        ap.error(f"--chunk-size {a.chunk_size} must be at least 1")
    if a.runs < 2:
        ap.error(f"--runs {a.runs}: comparing processes needs at least 2")
    names = []
    for item in a.candidate:
        name, sep, target = item.partition("=")
        path, sep2, fn = target.rpartition(":")
        if not (sep and sep2 and name and path and fn):
            ap.error(f"--candidate {item!r}: use name=path/to/module.py:factory")
        if name in ARMS or name in names:
            ap.error(f"--candidate {name!r}: that arm name is taken")
        names.append(name)
    unknown = [x for x in a.arms if x not in ARMS and x not in names]
    if unknown:
        ap.error(
            f"--arms: unknown arm {', '.join(unknown)} (known: {', '.join(ARMS)}"
            + (f", {', '.join(names)})" if names else ")")
        )
    if len(set(a.arms)) != len(a.arms):
        ap.error(f"--arms repeats an arm: {a.arms}")
    return a


# ------------------------------------------------------------------------------------------------------------ the child
def load_candidate(item: str):
    """name=path/to/module.py:factory -> (name, factory)."""
    name, _, target = item.partition("=")
    path, _, fn = target.rpartition(":")
    spec = importlib.util.spec_from_file_location(f"candidate_{name}", Path(path).resolve())
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return name, getattr(mod, fn)


def use_arm(b: bench.Bench, arm: str, candidates: dict) -> None:
    """Point the loaded module's lattn_mix at the arm's mix: Bench's own arms, the fused prototype, or a candidate."""
    if arm in bench.ARMS:
        b.use(arm)
        return
    if arm == "fused":
        from timing.bench_fused_lattn import effective_rn_eps
        from timing.fused_lattn_triton import fused_lattn_mix

        eps, size = effective_rn_eps(b.lattn.RN_EPS[0]), b.a.chunk_size

        def fused_op(query, past, n_heads, per_slice_norm):
            return fused_lattn_mix(query, past, n_heads=n_heads, per_slice_norm=per_slice_norm, eps=eps)

        def mix(x, deltas, n_heads, per_slice_norm):
            return chunked_lattn_mix(
                x,
                deltas,
                reference_mix=fused_op,
                chunk_size=size,
                n_heads=n_heads,
                per_slice_norm=per_slice_norm,
                recompute=False,
            )

        b.lattn.lattn_mix = mix
        return
    b.lattn.lattn_mix = candidates[arm](b)


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def child(a: argparse.Namespace) -> int:
    """One process: the mode, the inputs, one forward and backward of block --block for --child-arm; tensors to --child-pt."""
    deterministic = a.child_deterministic == "on"
    torch.use_deterministic_algorithms(deterministic)
    b = bench.Bench(a)
    use_arm(b, a.child_arm, dict(load_candidate(c) for c in a.candidate))
    tensors = {n: t.detach().cpu() for n, t in b.step(a.block, keep=True).items()}
    b.sync()
    torch.save(tensors, a.child_pt)
    info = {
        "pid": os.getpid(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_type": "cuda gpu" if b.dev.type == "cuda" else "cpu",
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "tensors": {
            n: {"sha256": tensor_sha256(t), "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}
            for n, t in tensors.items()
        },
    }
    a.child_pt.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("child " + json.dumps({k: v for k, v in info.items() if k != "tensors"}), flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------- the parent
def compare(runs: list[dict]) -> dict:
    """The first process's tensors against every other process's: torch.equal, the sha256 and the largest absolute
    difference per tensor. bit_equal needs both torch.equal (shape, dtype and values) and equal sha256 (the bits)."""
    ref, out = runs[0], {}
    for name, r in ref.items():
        shas, equal, diff = [tensor_sha256(r)], True, 0.0
        for g in runs[1:]:
            t = g[name]
            shas.append(tensor_sha256(t))
            same = r.dtype == t.dtype and r.shape == t.shape and torch.equal(r, t)
            equal = equal and same
            diff = max(diff, float((r.double() - t.double()).abs().max())) if r.shape == t.shape else float("inf")
        out[name] = {
            "bit_equal": bool(equal and len(set(shas)) == 1),
            "torch_equal": bool(equal),
            "max_abs_diff": diff,
            "sha256": shas,
        }
    return {
        "bit_equal_all": all(v["bit_equal"] for v in out.values()),
        "max_abs_diff": max((v["max_abs_diff"] for v in out.values()), default=0.0),
        "tensors": out,
    }


def child_command(argv: list[str], pt: Path, arm: str, deterministic: bool) -> list[str]:
    return [
        sys.executable,
        "-B",
        str(SCRIPT),
        *argv,
        "--child-pt",
        str(pt),
        "--child-arm",
        arm,
        "--child-deterministic",
        "on" if deterministic else "off",
    ]


def run_arm(
    a: argparse.Namespace, argv: list[str], arm: str, mode: str, tmp: Path, log, roots: dict, cuda: bool
) -> dict:
    """--runs child processes of one arm under one mode, then the comparison."""
    deterministic = MODES[mode]
    children, tensors = [], []
    env = dict(os.environ)
    if cuda and deterministic:
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS)
    for i in range(a.runs):
        pt = tmp / f"{arm}_{mode}_{i}.pt"
        cmd = child_command(argv, pt, arm, deterministic)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=r1.LAB, capture_output=True, text=True, env=env)
        seconds = round(time.perf_counter() - t0, 1)
        log.write(
            r1.scrub(
                f"\n## {arm}, {mode}, process {i}\n$ {r1.shown(cmd, a.review, a.out.parent)}\n# exit code "
                f"{r.returncode}, {seconds} s\n" + r.stdout + r.stderr,
                roots,
            )
        )
        if r.returncode != 0 or not pt.is_file():
            rest = [x.strip() for x in r1.scrub(r.stderr + r.stdout, roots).splitlines() if x.strip()] or ["no output"]
            return {
                "status": "error",
                "bit_equal_all": None,
                "max_abs_diff": None,
                "runs": a.runs,
                "message": rest[-1][:300],
                "failed_process": i,
                "children": children,
                "tensors": {},
            }
        info = json.loads(pt.with_suffix(".json").read_text(encoding="utf-8"))
        children.append(
            {**{k: v for k, v in info.items() if k != "tensors"}, "exit_code": r.returncode, "seconds": seconds}
        )
        tensors.append(torch.load(pt, weights_only=True))
        for n, t in tensors[-1].items():  # the child's own hash of what it wrote, against what the parent read back
            if info["tensors"][n]["sha256"] != tensor_sha256(t):
                raise RuntimeError(
                    f"{arm} {mode} process {i}: {n} read back with a different sha256 than the child wrote"
                )
    return {"status": "ok", "runs": a.runs, **compare(tensors), "children": children}


def not_run(status: str, runs: int) -> dict:
    return {"status": status, "bit_equal_all": None, "max_abs_diff": None, "runs": runs, "children": [], "tensors": {}}


def summary_lines(rep: dict) -> list[str]:
    c = rep["config"]
    lines = [
        f"layer attention across processes: {c['device']} {c['dtype']}, width {c['d_model']}, {c['n_layer']} layers, "
        f"batch {c['batch']}, seq {c['seq']}, heads {c['n_heads']}, per-slice norm {'on' if c['per_slice_norm'] else 'off'}, "
        f"block {c['block']}, chunk {c['chunk_size']}, seed {c['seed']}, {c['runs']} processes per arm and mode; "
        f"torch {rep['torch']}, {rep['device_type']}",
        f"{'arm':<16}{'mode':<26}{'bit-equal across processes':<28}{'max abs diff':<16}status",
    ]
    for arm, modes in rep["arms"].items():
        for mode, r in modes.items():
            be = {True: "yes", False: "no", None: ""}[r["bit_equal_all"]]
            diff = "" if r["max_abs_diff"] is None else f"{r['max_abs_diff']:.3g}"
            lines.append(
                f"{arm:<16}{mode:<26}{be:<28}{diff:<16}{r['status']}" + (f": {r['message']}" if "message" in r else "")
            )
    verdict = {
        True: "bit-equal over the arms that ran",
        False: "NOT bit-equal over the arms that ran",
        None: "no arm ran here",
    }[rep["bit_equal_all"]]
    lines.append(f"OVERALL {verdict} ({rep['seconds']} s)")
    return lines


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parse(argv)
    if a.child_pt is not None:
        if a.child_arm is None or a.child_deterministic is None:
            raise SystemExit("--child-pt, --child-arm and --child-deterministic go together (set by the parent)")
        return child(a)
    cuda = a.device == "cuda"
    if cuda and not torch.cuda.is_available():
        raise SystemExit("needs GPU run: CUDA is not available here")
    t0 = time.perf_counter()
    review = a.review.expanduser().resolve()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sha = sha256_file(review / "v5" / "model" / "lattn.py")
    code = r1.code_commit()
    rep = {
        "check": "layer attention, one block, forward and backward in separate processes: bit-equal output and gradients, "
        "under torch's default algorithms and under torch.use_deterministic_algorithms(True); the referee of "
        "handoff/kas_v2_speed/check_determinism.py applied to the layer-attention arms",
        "code_commit": code,
        "command": r1.shown([sys.executable, "-B", str(SCRIPT), *argv], review, a.out.parent),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_type": "cuda gpu" if cuda else "cpu",
        "lattn_sha256": sha,
        "matches_pin": sha == PIN_INFO["files"].get("v5/model/lattn.py"),
        "chunked_lattn_sha256": sha256_file(bench.ADAPTER),
        "config": {
            "device": a.device,
            "dtype": a.dtype,
            "d_model": a.d_model,
            "n_layer": a.n_layer,
            "batch": a.batch,
            "seq": a.seq,
            "n_heads": a.n_heads,
            "per_slice_norm": a.per_slice_norm == "on",
            "block": a.block,
            "deltas_read": a.block,
            "chunk_size": a.chunk_size,
            "seed": a.seed,
            "runs": a.runs,
        },
        "candidates": [c.partition("=")[0] for c in a.candidate],
        "modes": {
            m: f"torch.use_deterministic_algorithms({flag})"
            + (f" with CUBLAS_WORKSPACE_CONFIG={CUBLAS} on CUDA" if flag else "")
            for m, flag in MODES.items()
        },
        "scope": "one forward and backward of one block's layer attention; output and every input gradient (x, y, each delta)",
        "arms": {},
    }
    with tempfile.TemporaryDirectory(prefix="lattn_two_process_") as tmpdir:
        tmp = Path(tmpdir)
        roots = r1.local_roots(review, a.out.parent)
        for form in (str(tmp), str(tmp.resolve())):
            roots.setdefault(form, "<tmp>")
        for item in a.candidate:  # the candidate module's path is local too
            cand = Path(item.partition("=")[2].rpartition(":")[0])
            for form in (str(cand), str(cand.resolve()), str(cand.parent), str(cand.parent.resolve())):
                roots.setdefault(form, "<candidate>")
        with a.out.with_suffix(".log").open("w", encoding="utf-8", newline="\n") as log:
            log.write(
                r1.scrub(
                    f"$ {rep['command']}\n# code: {code}\n# torch {rep['torch']}, {rep['device_type']}, "
                    f"python {rep['python']}\n",
                    roots,
                )
            )
            for arm in a.arms:
                rep["arms"][arm] = {}
                for mode in MODES:
                    if arm == "fused" and not cuda:
                        r = not_run("needs GPU run", a.runs)
                        r["message"] = (
                            "the fused arm is CUDA only (fused_lattn_triton.py); run this command with --device cuda on one GPU"
                        )
                        log.write(f"\n## {arm}, {mode}: needs GPU run ({r['message']})\n")
                    elif arm == "fused" and (a.n_heads != 1 or a.per_slice_norm == "on"):
                        r = not_run("not supported", a.runs)
                        r["message"] = "the fused prototype supports one head with the full-width norm only"
                        log.write(f"\n## {arm}, {mode}: not supported ({r['message']})\n")
                    else:
                        r = run_arm(a, argv, arm, mode, tmp, log, roots, cuda)
                    rep["arms"][arm][mode] = r
                    print(
                        f"{arm} {mode}: {r['status']}"
                        + (
                            ""
                            if r["bit_equal_all"] is None
                            else (
                                ", bit-equal"
                                if r["bit_equal_all"]
                                else f", NOT bit-equal, max abs diff {r['max_abs_diff']:.3g}"
                            )
                        ),
                        flush=True,
                    )
            ran = [r for modes in rep["arms"].values() for r in modes.values() if r["status"] in ("ok", "error")]
            rep["bit_equal_all"] = all(r["bit_equal_all"] is True for r in ran) if ran else None
            rep["seconds"] = round(time.perf_counter() - t0, 1)
            log.write("\n" + "\n".join(summary_lines(rep)) + "\n")
    text = r1.scrub(json.dumps(rep, indent=1), roots)
    json.loads(text)
    a.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print("\n".join(summary_lines(rep)))
    return 0 if rep["bit_equal_all"] in (True, None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
