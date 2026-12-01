"""The referee on every arm Team 6 times (TSAI head-speed task, 1 Dec 2026; Team 4 exactness, Team 6 timing).

Team 6's `jobs/bench_kas_head.py` times each arm (gather, fold_cached, fold_liger, fold_cce, the dense floors,
gather_cap and any fused `kas_*` kernel) at TSAI's shape. This script runs the same arm builders, with the same autocast
setting as the timed loop, through Team 4's referee (`check_determinism.py`, #1130) at the same shape:

  bit-equal twice     two identical forward + backward runs give the same loss bits and the same dL/dh and parameter
                      gradients (torch.equal), once with torch's default algorithms and once under
                      torch.use_deterministic_algorithms(True), the setting Team 5's trainer runs with
  loss, gradients     against Team 6's KASHead in float64 with the same parameters: |loss diff| and, per tensor,
                      max |diff| / max |reference| for the five head parameters and dL/dh
  gate                TSAI's (1 Dec): loss 1e-4, gradients 3e-2 relative. Arms that do fp32 maths throughout (gather,
                      gather_cap) are also held to the fp32 class of the referee (loss 1e-5, gradients 1e-4)
  dtype               each row says which maths the arm does: fp32 throughout, bf16 matmuls under autocast, or bf16
                      inputs cast by the arm; all accumulate in fp32. Ratios to dense_cached (bf16 under autocast)
                      compare different maths for the fp32 rows
  counts              an arm counts for the table only if it is within the gate AND gives the same bits twice under
                      both settings (production resumes bit-exact; TSAI's review of #1139)
  ms, peak memory     not measured here: Team 6's runner

The arm builders come from Team 6's bench_kas_head.py. It is not on main yet, so a byte-identical copy of it at
vaibh27/era-v5-lab 626d078e sits in vendor/ (sha256 pinned below and in the tests); --bench takes Team 6's own file
once it lands on main.

The float64 reference is computed in token chunks (--ref-chunk): at N 8,192 the one-piece float64 logits alone take
8 GiB, and a mean cross-entropy is the sum of the chunks' sums divided by N, so chunking changes no value (row R1 checks
it). Team 6's MTP arms (vaibh27/era-v5-lab#113: main head + 3 MTP heads, loss = the sum of their mean CEs) compare with the same sum in
float64, every head's dL/dh included, and report their fold builds per forward. Arms with the softcap (Team 6's
CAP_ARMS: gather_cap and the kas_* kernels) compare with the softcapped reference,
cap * tanh(z / cap), the others with the plain one. Parameters: the referee's --init-scale values (KASHead's init scales)
by default, as Swati asked for the table; --param-scale stress uses check_fold.py's stress values. Vocabulary dropout is
off, as in Team 6's timed loop (their Ctx sets tok_dropout = 0); check_fold.py covers the mask paths.

Usage, from the repository root (default: the vendored bench; --bench points at another copy, e.g. Team 6's):
  python teams/04-ke2/handoff/kas_v2_speed/check_team6_arms.py --widths 768,4096 --tokens 8192 \
         [--arms gather,fold_cached,...] [--bench teams/06-performance/jobs/bench_kas_head.py] --out report.json

Exit 0 when every arm that ran is within TSAI's gate; arms that cannot run here (for example the Triton arms without
triton) are rows with the error, not failures, and the summary names them.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA starts: cuBLAS needs it to be deterministic

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TEAM6_BENCH = "teams/06-performance/jobs/bench_kas_head.py"  # where Team 6 keeps it (on its branch, not on main yet)
BENCH = "teams/04-ke2/handoff/kas_v2_speed/vendor/bench_kas_head.py"  # the vendored copy (TSAI's review of #1139)
VENDORED_BENCH = {
    "repo": "vaibh27/era-v5-lab",
    "commit": "626d078ee8771b99840bde59b9ca95dc7346d2d7",
    "path": TEAM6_BENCH,
    "sha256_lf": "01827205789d1863d40860b885fc01a1d299064daff51bdd78e7c6874d6b34d2",
}
TSAI_GATE = {"loss_abs": 1e-4, "grad_rel": 3e-2}
FP32_ARMS = {"gather", "gather_cap"}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


REF = load_module(HERE / "check_determinism.py", "check_determinism")
CHECK = REF.CHECK
PARAMS = CHECK.PARAMS
FP32_GATE = REF.TOL["fp32"]


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def softcap(z, cap):
    return z if not cap else cap * torch.tanh(z / cap)


def load_bench(lab: Path, path: Path):
    """Team 6's bench module. The vendored copy sits outside teams/06-performance, so the folders its imports need
    (models/, perfkit/, kernels/ and Team 4's fold) go on sys.path first; the vendored file must be Team 6's, byte for
    byte (LF), at the pinned commit."""
    for p in (lab / "teams/06-performance", REPO / "teams/04-ke2/handoff/kas_v2_fold"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if path.resolve() == (REPO / BENCH).resolve() and sha256_lf(path) != VENDORED_BENCH["sha256_lf"]:
        raise SystemExit(f"{BENCH} is no longer Team 6's file at {VENDORED_BENCH['commit'][:8]}: its sha256 changed")
    return load_module(path, "team6_bench_kas_head")


def arm_math(name: str, autocast: bool) -> str:
    """The dtype of an arm's maths, from the autocast flag its own builder returns."""
    if name in FP32_ARMS:
        return "fp32 throughout"
    if autocast:
        return "bf16 matmuls (autocast), fp32 accumulation"
    return "bf16 inputs cast by the arm, fp32 accumulation"


# ------------------------------------------------------------------ the float64 reference


def reference_fp64(spec, cap, chunk):
    """Team 6's KASHead in float64, no dropout, (softcapped) mean CE accumulated over token chunks."""
    head = REF._head(spec, spec["t6"].KASHead, torch.float64)
    head.tok_dropout = 0.0
    dev = spec["device"]
    h = spec["h"].to(device=dev, dtype=torch.float64).clone().requires_grad_(True)
    y = spec["y"].to(dev)
    n = h.shape[0]
    total = torch.zeros((), dtype=torch.float64, device=dev)
    for s in range(0, n, chunk):
        part = F.cross_entropy(softcap(head(h[s : s + chunk]), cap), y[s : s + chunk], reduction="sum") / n
        part.backward()
        total += part.detach()
    grads = {name: getattr(head, name).grad.detach().cpu().double().numpy() for name in PARAMS}
    grads["h"] = h.grad.detach().cpu().double().numpy()
    del head, h
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return float(total), grads


def chunking_check(spec, cap, chunk, n=256):
    """R1: the chunked reference equals the one-piece reference (same function, chunk = N) at a small N."""
    small = dict(spec, h=spec["h"][:n], y=spec["y"][:n])
    l1, g1 = reference_fp64(small, cap, n)
    l2, g2 = reference_fp64(small, cap, min(chunk, n // 4))
    worst = max(CHECK.rel_tensor_max(g2[k], g1[k]) for k in g1)
    return {"n": n, "loss_abs": abs(l1 - l2), "grad_rel_max": worst, "pass": abs(l1 - l2) <= 1e-12 and worst <= 1e-10}


# ------------------------------------------------------------------ Team 6's arms


def arm_context(bench, spec, d, n):
    """Team 6's Ctx (their KASHead, tok_dropout 0) with the referee's parameter values, h and y."""
    ctx = bench.Ctx(spec["rows"], spec["lengths"], d, n, 0, "cuda")
    with torch.no_grad():
        for name in PARAMS:
            getattr(ctx.head, name).copy_(spec["values"][name].to(torch.float32))
    ctx.h = spec["h"].to(device="cuda", dtype=torch.float32).requires_grad_(True)
    ctx.y = spec["y"].to("cuda")
    ctx._dense = None
    return ctx


def mtp_reference(bench, spec, d, n, cap, chunk):
    """For Team 6's MTP arms (vaibh27/era-v5-lab#113): the float64 reference summed over the main head's (h, y) and the MTP heads'
    (h, y) pairs, which Team 6's Ctx.mtp() builds from its own seed; one dL/dh per head."""
    ctx = arm_context(bench, spec, d, n)
    pairs = [(spec["h"], spec["y"])]
    pairs += [(hk.detach().cpu().double(), yk.cpu()) for hk, yk in ctx.mtp(bench.MTP_DEPTHS)]
    del ctx
    torch.cuda.empty_cache()
    total, grads = 0.0, {}
    for i, (hk, yk) in enumerate(pairs):
        loss, g = reference_fp64(dict(spec, h=hk, y=yk), cap, chunk)
        total += loss
        for name in PARAMS:
            grads[name] = grads.get(name, 0) + g[name]
        grads["h" if i == 0 else f"h_mtp{i}"] = g["h"]
    return total, grads


def one_run(bench, ctx, fn, params, autocast):
    loss, dh, grads = bench.fwd_bwd(ctx, fn, params, autocast)
    out = {"loss": loss.cpu(), "h": dh.cpu()}
    out.update({k: (g.cpu() if g is not None else None) for k, g in grads.items()})
    for i, (hk, _) in enumerate(
        getattr(ctx, "_mtp", None) or (), 1
    ):  # the MTP heads' hidden states (vaibh27/era-v5-lab#113)
        out[f"h_mtp{i}"] = hk.grad.detach().cpu() if hk.grad is not None else None
    del loss, dh, grads
    return out


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))


def twice(bench, ctx, fn, params, autocast, deterministic):
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r1 = one_run(bench, ctx, fn, params, autocast)
            r2 = one_run(bench, ctx, fn, params, autocast)
    finally:
        torch.use_deterministic_algorithms(prev)
    differ = sorted(k for k in r1 if not same(r1[k], r2[k]))
    flagged = sorted(
        {
            str(w.message).split(" does not have a deterministic")[0].strip()
            for w in caught
            if "deterministic" in str(w.message)
        }
    )
    return r1, {"bit_equal": not differ, "tensors_that_differ": differ, "nondeterministic_ops_torch_flagged": flagged}


def check_arm(bench, name, spec, d, n, cap_value, ref, ce_chunks):
    ctx = arm_context(bench, spec, d, n)
    args = SimpleNamespace(ce_chunks=ce_chunks, softcap=cap_value)
    fn, params, autocast = bench.ARMS[name](ctx, args)
    counter = getattr(fn, "fold_count", None)  # Team 6's MTP arms count their fold builds (vaibh27/era-v5-lab#113)
    if counter is not None:
        counter.n = 0
    r_default, det_default = twice(bench, ctx, fn, params, autocast, False)
    _, det_determ = twice(bench, ctx, fn, params, autocast, True)
    ref_loss, ref_g = ref
    loss = float(r_default["loss"])
    is_kas = name in bench.KAS_ARMS
    tensors = (list(PARAMS) if is_kas else []) + ["h"] + sorted(k for k in r_default if k.startswith("h_mtp"))
    grad_rel = {k: CHECK.rel_tensor_max(r_default[k].double().numpy(), ref_g[k]) for k in tensors}
    loss_abs = abs(loss - ref_loss)
    worst = max(grad_rel.values())
    row = {
        "arm": name,
        "d": d,
        "softcap": cap_value,
        "autocast_bf16": autocast,
        "class": "fp32" if name in FP32_ARMS else "bf16",
        "math": arm_math(name, autocast),
        "loss": loss,
        "loss_abs_vs_fp64": loss_abs,
        "loss_rel_vs_fp64": loss_abs / abs(ref_loss),
        "grad_rel_vs_fp64": grad_rel,
        "grad_rel_max": worst,
        "grads_compared": "five head parameters and dL/dh"
        if is_kas
        else "dL/dh only (the dense weight is a copy of the fold)",
        "tsai_gate_pass": loss_abs <= TSAI_GATE["loss_abs"] and worst <= TSAI_GATE["grad_rel"],
        "bit_equal_default": det_default["bit_equal"],
        "bit_equal_deterministic": det_determ["bit_equal"],
        "determinism_detail": {"default_algorithms": det_default, "deterministic_algorithms": det_determ},
    }
    row["counts_in_table"] = bool(row["tsai_gate_pass"] and row["bit_equal_default"] and row["bit_equal_deterministic"])
    if name in FP32_ARMS:
        row["fp32_class_pass"] = loss_abs <= FP32_GATE["loss_abs"] and worst <= FP32_GATE["grad_rel"]
    if name in getattr(bench, "MTP_ARMS", ()):
        row["heads"] = 1 + bench.MTP_DEPTHS
        row["loss_is"] = "the sum of the main head's and the MTP heads' mean CEs, as Team 6's MTP arms"
    if counter is not None:
        row["fold_builds_per_forward"] = counter.n / 4  # four forward + backward runs above
    del ctx, fn, params
    torch.cuda.empty_cache()
    return row


# ------------------------------------------------------------------ report


def run(a) -> dict:
    t0 = time.time()
    torch.manual_seed(0)
    lab = a.lab.resolve()
    bench_path = (a.bench if a.bench.is_absolute() else lab / a.bench).resolve()
    bench = load_bench(lab, bench_path)
    vendored = bench_path == (REPO / BENCH).resolve()
    arms = [x for x in a.arms.split(",") if x] if a.arms else list(bench.ARMS)
    unknown = sorted(set(arms) - set(bench.ARMS))
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; Team 6's bench has {list(bench.ARMS)}")
    ctx = CHECK.load_context(lab, "cuda")
    widths = [int(w) for w in a.widths.split(",")]
    rows, refs, r1 = [], {}, {}
    log = []
    for d in widths:
        spec = REF.make_spec(ctx, True, d, a.tokens, a.seed, init_scale=(a.param_scale == "init"))
        caps = sorted({a.softcap if x in bench.CAP_ARMS else None for x in arms}, key=lambda c: c or 0)
        for cap in caps:
            t = time.time()
            refs[(d, cap)] = reference_fp64(spec, cap, a.ref_chunk)
            r1[f"d{d}_cap{cap}"] = chunking_check(spec, cap, a.ref_chunk)
            log.append(
                f"d={d} reference float64 (softcap {cap}): loss {refs[(d, cap)][0]:.12f} ({time.time() - t:.1f} s)"
            )
            print(log[-1], flush=True)
        for name in arms:
            cap = a.softcap if name in bench.CAP_ARMS else None
            t = time.time()
            try:
                ref = refs[(d, cap)]
                if name in getattr(bench, "MTP_ARMS", ()):
                    if (d, cap, "mtp") not in refs:
                        refs[(d, cap, "mtp")] = mtp_reference(bench, spec, d, a.tokens, cap, a.ref_chunk)
                        log.append(f"d={d} MTP reference float64 (softcap {cap}): loss {refs[(d, cap, 'mtp')][0]:.12f}")
                        print(log[-1], flush=True)
                    ref = refs[(d, cap, "mtp")]
                row = check_arm(bench, name, spec, d, a.tokens, cap, ref, a.ce_chunks)
            except Exception as exc:  # an arm that cannot run here is a row, not a crash
                row = {"arm": name, "d": d, "softcap": cap, "error": f"{type(exc).__name__}: {exc}"[:400]}
                log.append(f"==== error {name} d={d}\n{traceback.format_exc()}")
                torch.cuda.empty_cache()
            row["seconds"] = round(time.time() - t, 1)
            rows.append(row)
            print(row_line(row), flush=True)
    ran = [r for r in rows if "error" not in r]
    pin = CHECK.PINNED_TEAM6_SHA256
    t6_sha = sha256_lf(lab / "teams/06-performance/models/kas_v2.py")
    rep = {
        "what": "Team 4's referee on Team 6's timed KAS v2 head arms: bit-equal twice (default and deterministic "
        "algorithms) and loss/gradients vs KASHead float64, at TSAI's shape",
        "provenance": {
            "lab_commit": a.lab_commit or CHECK.git_head(lab),
            "team6_bench_kas_head_py": {
                "used": BENCH if vendored else str(a.bench).replace("\\", "/"),
                "vendored_copy_of": VENDORED_BENCH if vendored else None,
                "commit": VENDORED_BENCH["commit"][:8] if vendored else a.bench_commit,
                "sha256_lf": sha256_lf(bench_path),
            },
            "check_team6_arms_py_sha256_lf": sha256_lf(Path(__file__)),
            "team6_kas_v2_py_sha256_lf": t6_sha,
            "team4_pinned_kas_v2_sha256": pin,
            "pin_matches": t6_sha == pin,
            "team6_linear_ce_py_sha256_lf": sha256_lf(lab / "teams/06-performance/models/linear_ce.py"),
            "kas_fold_py_sha256_lf": sha256_lf(REPO / "teams/04-ke2/handoff/kas_v2_fold/kas_fold.py"),
            "check_determinism_py_sha256_lf": sha256_lf(HERE / "check_determinism.py"),
            "command": "python teams/04-ke2/handoff/kas_v2_speed/check_team6_arms.py "
            f"--widths {a.widths} --tokens {a.tokens} --param-scale {a.param_scale} --softcap {a.softcap}"
            + (f" --arms {a.arms}" if a.arms else ""),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": _triton_version(),
            "device": "one CUDA GPU",
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "shape": {"V": 131072, "d": widths, "N": a.tokens},
        "parameters": "KASHead init scales (the referee's --init-scale)"
        if a.param_scale == "init"
        else "check_fold.py stress scale",
        "mask": "none: tok_dropout 0, as Team 6's timed loop runs",
        "reference": "Team 6's KASHead (teams/06-performance/models/kas_v2.py) in float64, mean CE over token chunks "
        f"of {a.ref_chunk}; softcap {a.softcap} for Team 6's CAP_ARMS",
        "gates": {"tsai": TSAI_GATE, "fp32_class": FP32_GATE},
        "R1_chunked_reference_equals_one_piece": r1,
        "rows": rows,
        "not_run_here": sorted({f"{r['arm']}: {r['error'].splitlines()[0][:120]}" for r in rows if "error" in r}),
        "counting_rule": "a row counts for the table only if it is within TSAI's gate and bit-equal twice under both "
        "default and deterministic algorithms",
        "count": sorted({f"{r['arm']} d{r['d']}" for r in ran if r["counts_in_table"]}),
        "pass": all(r["tsai_gate_pass"] for r in ran) and all(v["pass"] for v in r1.values()),
        "seconds": round(time.time() - t0, 1),
    }
    rep["log"] = log
    return rep


def _triton_version():
    try:
        import triton

        return triton.__version__
    except Exception:
        return None


def row_line(r) -> str:
    if "error" in r:
        return f"{r['arm']:<14}{r['softcap'] or '-'!s:<6}{r['d']:<6}not run here: {r['error'].splitlines()[0][:90]}"
    fp32 = {True: " fp32-class PASS", False: " fp32-class FAIL"}.get(r.get("fp32_class_pass"), "")
    return (
        f"{r['arm']:<14}{r['softcap'] or '-'!s:<6}{r['d']:<6}{r['class']:<6}{r['loss_abs_vs_fp64']:<11.2e}"
        f"{r['grad_rel_max']:<11.2e}{r['grad_rel_vs_fp64']['h']:<11.2e}"
        f"{'Y' if r['bit_equal_default'] else 'N':<9}{'Y' if r['bit_equal_deterministic'] else 'N':<9}"
        f"{'PASS' if r['tsai_gate_pass'] else 'FAIL'}{fp32}; counts: {'yes' if r['counts_in_table'] else 'no'}"
    )


def summary_lines(rep) -> list[str]:
    s = rep["shape"]
    lines = [
        f"Team 6's arms through Team 4's referee: V {s['V']}, N {s['N']}, d {s['d']}, parameters: {rep['parameters']}, "
        f"torch {rep['environment']['torch']}, triton {rep['environment']['triton']}",
        f"{'arm':<14}{'cap':<6}{'d':<6}{'class':<6}{'loss abs':<11}{'grad rel':<11}{'dh rel':<11}"
        f"{'bit-eq':<9}{'bit-eq':<9}TSAI gate",
        f"{'':<43}{'(max)':<22}{'default':<9}{'determ.':<9}",
    ]
    lines += [row_line(r) for r in rep["rows"]]
    for k, v in rep["R1_chunked_reference_equals_one_piece"].items():
        lines.append(
            f"R1 {k}: chunked vs one-piece float64 reference at N {v['n']}: loss {v['loss_abs']:.1e}, "
            f"gradients {v['grad_rel_max']:.1e} {'PASS' if v['pass'] else 'FAIL'}"
        )
    if not rep["provenance"]["pin_matches"]:
        lines.append("note: Team 6's kas_v2.py is not the file Team 4's checks pin (the keep argument, #1123)")
    lines.append(
        f"OVERALL {'PASS' if rep['pass'] else 'FAIL'} for the arms that ran ({rep['seconds']} s)"
        + (f"; not run here: {len(rep['not_run_here'])}" if rep["not_run_here"] else "")
    )
    return lines


def markdown(rep) -> str:
    out = [
        f"Team 4's referee on Team 6's arms. V 131,072, N {rep['shape']['N']}, parameters: {rep['parameters']}; "
        f"mask: {rep['mask']}. Reference: KASHead in float64. Gate: TSAI's (loss 1e-4, gradients 3e-2 relative). "
        f"torch {rep['environment']['torch']}, triton {rep['environment']['triton']}; nothing timed here. "
        "A row counts only if it passes the gate and is bit-equal twice under both settings.",
        "",
        "| arm | cap | d | dtype (maths) | loss abs vs fp64 | grad rel max (params and dh) | dh rel "
        "| bit-equal twice, default | bit-equal twice, deterministic | TSAI gate | counts |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rep["rows"]:
        if "error" in r:
            out.append(
                f"| {r['arm']} | {r['softcap'] or '-'} | {r['d']} | | not run here: "
                f"{r['error'].splitlines()[0][:80]} | | | | | | no |"
            )
            continue
        gate = "PASS" if r["tsai_gate_pass"] else "**FAIL**"
        if "fp32_class_pass" in r:
            gate += " (fp32 class " + ("PASS" if r["fp32_class_pass"] else "FAIL") + ")"
        out.append(
            f"| {r['arm']} | {r['softcap'] or '-'} | {r['d']} | {r['math']} | {r['loss_abs_vs_fp64']:.1e} "
            f"| {r['grad_rel_max']:.1e} | {r['grad_rel_vs_fp64']['h']:.1e} | {'Y' if r['bit_equal_default'] else '**N**'} "
            f"| {'Y' if r['bit_equal_deterministic'] else '**N**'} | {gate} | {'yes' if r['counts_in_table'] else 'no'} |"
        )
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lab", type=Path, default=REPO)
    ap.add_argument(
        "--bench", type=Path, default=Path(BENCH), help="Team 6's bench_kas_head.py (default: the vendored copy)"
    )
    ap.add_argument("--bench-commit", default=None, help="for another --bench: its commit, for the record")
    ap.add_argument("--lab-commit", default=None, help="for a copy without .git")
    ap.add_argument("--arms", default="", help="comma-separated; default every arm Team 6's bench registers")
    ap.add_argument("--widths", default="768,4096")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--param-scale", choices=["init", "stress"], default="init")
    ap.add_argument(
        "--softcap", type=float, default=15.0, help="for Team 6's CAP_ARMS, as their bench (V4 EXP_SOFTCAP)"
    )
    ap.add_argument("--ce-chunks", type=int, default=8, help="as Team 6's bench")
    ap.add_argument("--ref-chunk", type=int, default=512, help="tokens per chunk of the float64 reference")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required (Team 6's arms run on CUDA)")
    rep = run(a)
    lines = summary_lines(rep)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
        a.out.with_suffix(".md").write_text(markdown(rep), encoding="utf-8", newline="\n")
        a.out.with_suffix(".log").write_text("\n".join(rep["log"] + lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
