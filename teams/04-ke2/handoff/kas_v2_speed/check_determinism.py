"""The referee for the KAS v2 head-speed task (TSAI, 30 Nov and 1 Dec; Team 4 owns exactness, Team 6 owns timing).

TSAI's fused kernel reaches 79 ms (d 768) and 100 ms (d 4096) with fp32 atomics in the backward, and asks for a
DETERMINISTIC backward at the same speed, because production needs bit-exact resume. This script is the check any
candidate head must pass before its timing row counts. For every candidate it reports, on one device:

  bit-equal twice     the same forward + backward run twice, same inputs, same mask: the loss bits and every gradient
                      (the five head parameters and dL/dh) compared with torch.equal; once with torch's default
                      algorithms and once under torch.use_deterministic_algorithms(True)
  loss, gradients     against Team 6's KASHead in float64 with the same parameters and mask: |loss diff| and the
                      gradients' max |diff| / max |reference|, at the candidate's tolerance class:
                      fp32: loss 1e-5, gradients 1e-4 (Team 6's fused-CE pair);  bf16: loss 1e-4, gradients 3e-2 (TSAI, 1 Dec)
  ms fwd + bwd        not measured here: Team 6's runner, on the GPU

Built-in candidates: kashead_fp32 (the gather head), fold_fp32 (kas_fold), fold_fused_ce_fp32 (kas_fold + Team 6's
cached-gradient CE), fold_bf16_inputs_fp32_acc, fold_chunked_over_V and kernel_numerics_bf16_fp32_acc (TSAI's kernel
arithmetic in plain torch; fold_variants.py). The loss tolerance is absolute, as TSAI quoted it ("loss within
4.2e-5"); the relative value is reported beside it. Another implementation is
added with --candidate name=path/to/module.py:factory, where factory(spec) returns (module, loss_fn, "fp32" | "bf16")
and loss_fn(h, y, keep) returns the mean cross-entropy; ``spec`` carries rows, lengths, width, codec, device, the
parameter values and the Team 6 modules (see make_spec). The candidate's module must expose the five parameters by
their KASHead names so the gradients can be compared.

Shapes: the 48-token fixture (d 32, N 8) by default; --table uses all 131,072 p1536 ids with --d and --n (CPU default
d 256, N 64; a GPU run can use TSAI's N 8192, d 768 and 4096). With --table the parameters are check_fold.py's stress
values (unit-scale unigram, beta 1 +- 0.25, tok_u about 50 times its init), chosen there so a wrong term shows;
--init-scale uses KASHead's init scales instead (W_out randn * 2048^-0.5, beta 1, unigram 0, tok_u randn * 0.02 * 64^-0.5,
tok_c randn * d^-0.5), the scale a fresh head trains from. bf16 rows depend on this choice: report both. --threads sets the CPU thread count, because thread-order
sums are the usual reason a CPU backward is not bit-repeatable.

Usage, from the repository root:
  python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py [--device cpu|cuda] [--table --d 256 --n 64]
         [--threads 6] [--candidate name=module.py:factory ...] [--out report.json]

Exit 0 when every candidate is within its tolerance class; the bit-equal columns are reported, not required, because
the gather head itself is not bit-repeatable on a multi-threaded CPU. "deterministic" in the summary means bit-equal
twice under torch.use_deterministic_algorithms(True), the setting Team 5's trainer runs with.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LINEAR_CE = "teams/06-performance/models/linear_ce.py"
TOL = {"fp32": {"loss_abs": 1e-5, "grad_rel": 1e-4}, "bf16": {"loss_abs": 1e-4, "grad_rel": 3e-2}}
TABLE_V, CE_CHUNKS, FOLD_CHUNK = 131072, 4, 4096


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHECK = load_module(REPO / "teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py", "check_team6_kas_head")
FOLD = load_module(REPO / "teams/04-ke2/handoff/kas_v2_fold/kas_fold.py", "kas_fold")
VARIANTS = load_module(HERE / "fold_variants.py", "fold_variants")
PARAMS = CHECK.PARAMS


# ------------------------------------------------------------------ candidates

def _head(spec, cls, dtype=torch.float32):
    head = cls(spec["rows"], spec["lengths"], spec["width"], spec["codec"])
    if dtype == torch.float64:
        head = head.to(torch.float64)
    with torch.no_grad():
        for name in PARAMS:
            getattr(head, name).copy_(spec["values"][name])
    return head.to(spec["device"]).train()


def kashead_fp32(spec):
    head = _head(spec, spec["t6"].KASHead)
    return head, (lambda h, y, keep: F.cross_entropy(head(h), y)), "fp32"


def fold_fp32(spec):
    head = _head(spec, FOLD.folded_class(spec["t6"].KASHead))
    return head, (lambda h, y, keep: F.cross_entropy(head(h, keep=keep), y)), "fp32"


def fold_fused_ce_fp32(spec):
    head = _head(spec, FOLD.folded_class(spec["t6"].KASHead))
    lce = spec["lce"]

    def loss(h, y, keep):
        weight, bias = head.fold(keep)
        return lce.linear_cross_entropy_fused(h, weight, y, bias=bias, chunks=CE_CHUNKS)

    return head, loss, "fp32"


def fold_bf16_inputs_fp32_acc(spec):
    head = _head(spec, FOLD.folded_class(spec["t6"].KASHead))
    return head, (lambda h, y, keep: F.cross_entropy(VARIANTS.bf16_inputs_fp32_acc_logits(head, h, keep), y)), "bf16"


def kernel_numerics_bf16_fp32_acc(spec):
    head = _head(spec, FOLD.folded_class(spec["t6"].KASHead))
    return head, (lambda h, y, keep: F.cross_entropy(VARIANTS.kernel_numerics_logits(head, h, keep), y)), "bf16"


def fold_chunked_over_V(spec):
    head = _head(spec, FOLD.folded_class(spec["t6"].KASHead))
    chunk = min(FOLD_CHUNK, max(1, head.out_features // 3))
    return head, (lambda h, y, keep: VARIANTS.chunked_fold_ce(head, h, y, keep, chunk=chunk)), "fp32"


BUILTIN = {
    "kashead_fp32": kashead_fp32,
    "fold_fp32": fold_fp32,
    "fold_fused_ce_fp32": fold_fused_ce_fp32,
    "fold_bf16_inputs_fp32_acc": fold_bf16_inputs_fp32_acc,
    "fold_chunked_over_V": fold_chunked_over_V,
    "kernel_numerics_bf16_fp32_acc": kernel_numerics_bf16_fp32_acc,
}


def load_candidate(arg: str):
    """name=path/to/module.py:factory"""
    name, _, target = arg.partition("=")
    path, _, fn = target.rpartition(":")  # the last colon: a Windows path has one after the drive letter
    if not (name and path and fn):
        raise ValueError(f"--candidate {arg!r}: use name=path/to/module.py:factory")
    mod = load_module(Path(path).resolve(), f"candidate_{name}")
    return name, getattr(mod, fn)


# ------------------------------------------------------------------ the check

def make_spec(ctx, table: bool, d: int, n: int, seed: int = 2, init_scale: bool = False):
    """rows, lengths, width, codec, device, parameter values, h, y and the Team 6 modules for one run."""
    if table:
        rows, lengths = ctx.t6.load_kas_table(TABLE_V)
        g = torch.Generator().manual_seed(seed)
        V = TABLE_V
        if init_scale:  # KASHead.__init__ scales (teams/06-performance/models/kas_v2.py)
            values = {
                "W_out": torch.randn(d, 2048, generator=g, dtype=torch.float64) * 2048**-0.5,
                "beta": torch.ones(33, dtype=torch.float64),
                "unigram": torch.zeros(V, dtype=torch.float64),
                "tok_u": torch.randn(V, 64, generator=g, dtype=torch.float64) * (0.02 * 64**-0.5),
                "tok_c": torch.randn(64, d, generator=g, dtype=torch.float64) * d**-0.5,
            }
        else:  # check_fold.py's T values: a stress scale, so a wrong term shows
            values = {
                "W_out": torch.randn(d, 2048, generator=g, dtype=torch.float64) * 2048**-0.5,
                "beta": 1 + 0.25 * torch.randn(33, generator=g, dtype=torch.float64),
                "unigram": torch.randn(V, generator=g, dtype=torch.float64),
                "tok_u": torch.randn(V, 64, generator=g, dtype=torch.float64) * 64**-0.5,
                "tok_c": torch.randn(64, d, generator=g, dtype=torch.float64) * d**-0.5,
            }
        h = torch.randn(n, d, generator=g, dtype=torch.float64)
        y = torch.randint(0, V, (n,), generator=g)
    else:
        z = ctx.z
        rows, lengths = torch.from_numpy(z["bytes"].copy()), torch.from_numpy(z["lengths"].copy())
        values = {name: torch.from_numpy(z[name]) for name in PARAMS}
        h = torch.from_numpy(z["h"])
        d, n = h.shape[1], h.shape[0]
        y = torch.tensor([(7 * i + 3) % len(lengths) for i in range(n)])
    keep = CHECK.derived_keep(len(lengths))
    return {
        "rows": rows, "lengths": lengths, "width": d, "codec": ctx.codec, "device": ctx.dev, "values": values,
        "h": h, "y": y, "keep": keep, "t6": ctx.t6, "lce": load_module(ctx.lab / LINEAR_CE, "team6_linear_ce"),
        "fold": FOLD, "variants": VARIANTS, "shape": {"V": len(lengths), "d": d, "N": n},
        "parameters": ("init scale" if init_scale else "stress scale (check_fold.py T values)") if table else "fixture",
    }


def reference(spec):
    """Team 6's KASHead in float64: loss and gradients with the same mask."""
    head = _head(spec, spec["t6"].KASHead, torch.float64)
    h = spec["h"].to(device=spec["device"], dtype=torch.float64).clone().requires_grad_(True)
    with CHECK.FixedKeep(spec["keep"]):
        loss = F.cross_entropy(head(h), spec["y"].to(spec["device"]))
    loss.backward()
    g = {name: getattr(head, name).grad.detach().cpu().double().numpy() for name in PARAMS}
    g["h"] = h.grad.detach().cpu().double().numpy()
    return float(loss), g


def run_twice(module, loss_fn, spec, deterministic: bool):
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    try:
        runs = []
        for _ in range(2):
            module.zero_grad(set_to_none=True)
            h = spec["h"].to(device=spec["device"], dtype=torch.float32).clone().requires_grad_(True)
            keep_t = torch.from_numpy(spec["keep"]).to(spec["device"])
            with CHECK.FixedKeep(spec["keep"]):
                loss = loss_fn(h, spec["y"].to(spec["device"]), keep_t)
            loss.backward()
            grads = {name: getattr(module, name).grad.detach().clone() for name in PARAMS}
            grads["h"] = h.grad.detach().clone()
            runs.append((loss.detach().clone(), grads))
    finally:
        torch.use_deterministic_algorithms(prev)
    (l1, g1), (l2, g2) = runs
    differ = {k: float((g1[k] - g2[k]).abs().max()) for k in g1 if not torch.equal(g1[k], g2[k])}
    loss_equal = float(l1).hex() == float(l2).hex()
    return {
        "loss_bits_equal": loss_equal,
        "gradients_bit_equal": not differ,
        "bit_equal": loss_equal and not differ,
        "tensors_that_differ_max_abs": differ,
    }, float(l1), {k: v.cpu().double().numpy() for k, v in g1.items()}


def run(lab: Path, device="cpu", table=False, d=256, n=64, threads=None, extra=(), seed=2, init_scale=False) -> dict:
    t0 = time.time()
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(0)
    ctx = CHECK.load_context(lab, device)
    spec = make_spec(ctx, table, d, n, seed, init_scale)
    ref_loss, ref_g = reference(spec)
    candidates = dict(BUILTIN)
    for arg in extra:
        name, factory = load_candidate(arg)
        candidates[name] = factory
    rows = {}
    for name, factory in candidates.items():
        module, loss_fn, tol_class = factory(spec)
        tol = TOL[tol_class]
        det = {}
        loss = None
        for flag in (False, True):
            det["deterministic_algorithms" if flag else "default_algorithms"], loss, g = run_twice(
                module, loss_fn, spec, flag
            )
        grad_rel = {k: CHECK.rel_tensor_max(g[k], ref_g[k]) for k in ref_g}
        loss_abs = abs(loss - ref_loss)
        rows[name] = {
            "tolerance_class": tol_class,
            "ms_fwd_bwd": "Team 6 (not measured here)",
            "bit_equal_twice": {k: v["bit_equal"] for k, v in det.items()},
            "determinism_detail": det,
            "loss_abs_vs_fp64_kashead": loss_abs,
            "loss_rel_vs_fp64_kashead": loss_abs / abs(ref_loss),
            "grad_rel_vs_fp64_kashead": grad_rel,
            "grad_rel_max": max(grad_rel.values()),
            "limit": tol,
            "pass": loss_abs <= tol["loss_abs"] and max(grad_rel.values()) <= tol["grad_rel"],
            "deterministic": det["deterministic_algorithms"]["bit_equal"],
        }
        del module
    rep = {
        "what": "KAS v2 head candidates: bit-equal twice (default and deterministic algorithms) and loss/gradients vs KASHead float64",
        "provenance": {
            "lab_commit": CHECK.git_head(ctx.lab),
            "team6_kas_v2_py_sha256_lf": CHECK.sha256_text(ctx.lab / "teams/06-performance/models/kas_v2.py"),
            "team6_kas_v2_py_pinned_sha256": CHECK.PINNED_TEAM6_SHA256,
            "team6_linear_ce_py_sha256_lf": CHECK.sha256_text(ctx.lab / LINEAR_CE),
            "kas_fold_py_sha256_lf": CHECK.sha256_text(REPO / "teams/04-ke2/handoff/kas_v2_fold/kas_fold.py"),
            "fold_variants_py_sha256_lf": CHECK.sha256_text(HERE / "fold_variants.py"),
            "fixture_npz_sha256": ctx.meta["npz_sha256"],
            "command": "python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --device "
            + device + (f" --table --d {d} --n {n}" if table else "") + (" --init-scale" if init_scale else "")
            + (f" --threads {threads}" if threads else ""),
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "device": device, "cpu_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else None,
        },
        "shape": spec["shape"],
        "parameters": spec["parameters"],
        "mask": "derived_keep: every id divisible by 5 dropped (training mode)",
        "reference": "Team 6's KASHead (teams/06-performance/models/kas_v2.py) in float64, same parameters and mask",
        "reference_loss": ref_loss,
        "tolerances": TOL,
        "candidates": rows,
        "pass": all(r["pass"] for r in rows.values()),
        "seconds": round(time.time() - t0, 1),
    }
    return rep


def summary_lines(rep: dict) -> list[str]:
    s = rep["shape"]
    lines = [
        f"KAS v2 head referee: V {s['V']}, d {s['d']}, N {s['N']}, parameters: {rep['parameters']}, "
        f"device {rep['environment']['device']}, threads {rep['environment']['cpu_threads']}, torch {rep['environment']['torch']}",
        f"{'impl':<30}{'class':<6}{'ms fwd+bwd':<14}{'bit-equal default':<19}{'bit-equal determ.':<19}"
        f"{'loss abs':<11}{'loss rel':<11}{'grad rel':<11}result",
    ]
    for name, r in rep["candidates"].items():
        be = r["bit_equal_twice"]
        lines.append(
            f"{name:<30}{r['tolerance_class']:<6}{'Team 6':<14}{be['default_algorithms']!s:<19}"
            f"{be['deterministic_algorithms']!s:<19}{r['loss_abs_vs_fp64_kashead']:<11.2e}"
            f"{r['loss_rel_vs_fp64_kashead']:<11.2e}{r['grad_rel_max']:<11.2e}{'PASS' if r['pass'] else 'FAIL'}"
        )
    lines.append(f"OVERALL {'PASS' if rep['pass'] else 'FAIL'} ({rep['seconds']} s)")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lab", type=Path, default=REPO)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--table", action="store_true", help="all 131,072 p1536 ids instead of the 48-token fixture")
    ap.add_argument("--d", type=int, default=256, help="model width with --table")
    ap.add_argument("--n", type=int, default=64, help="tokens with --table")
    ap.add_argument("--init-scale", action="store_true", help="with --table: KASHead init scales instead of the stress values")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--candidate", action="append", default=[], help="name=path/to/module.py:factory")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = run(a.lab, a.device, a.table, a.d, a.n, a.threads, a.candidate, init_scale=a.init_scale)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(summary_lines(rep)))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
