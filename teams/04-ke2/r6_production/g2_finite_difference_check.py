#!/usr/bin/env python3
"""Why gate 2's every-weight test fails on the production-shaped block, and what it does not mean (T04, 6 Dec 2026).

#1327's test_g2_finite_differences_every_weight compares, for every weight tensor W and a random direction v, a central
difference (L(W + eps v) - L(W - eps v)) / 2 eps at eps = 1e-6 with the reversible backward's <dL/dW, v>, and needs the
relative gap below 1e-6 on every weight. On KE2's production-shaped stack it fails (6.7e-6 and 2.6e-5). This script
measures, on the test's own stacks (3 layers, width 8, 4 tokens, float64, the test file's float64 lattn):

  C1  reversible vs stored: the reversible backward's <dL/dW, v> against ordinary autograd's, every weight (exactness of
      the memory-saving backward, which is what gate 2 is for);
  C2  the 2-point difference at eps 1e-6, 1e-5, 1e-4: the worst weight and its gap (rounding error on weights with tiny
      derivatives falls as eps grows; truncation error on curved weights grows as eps^2);
  C3  a 4-point central difference (error O(h^4)) at h = 1e-4;
  C4  the size of a delta at init: RMS of f(x) for x ~ N(0, 1), Team 5's block vs the production-shaped one. layer
      attention reads rn(delta), whose derivatives scale as 1 / RMS(delta), so small deltas make the loss curved.

    python -B teams/04-ke2/r6_production/g2_finite_difference_check.py --out <file.json>

The test file is imported unchanged, with production_stack registered as r6_reference_stack (as run_r6_production.py does).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
T05 = LAB / "teams/05-architecture/tests"
CONFIGS = [(1, False), (2, True)]  # the test's parametrisation


def _setup():
    sys.path.insert(0, str(HERE))
    import production_stack

    sys.modules["r6_reference_stack"] = production_stack
    sys.path.insert(0, str(T05))
    import test_r6_lattn_reversible as t

    spec = importlib.util.spec_from_file_location("t05_reference_for_c4", T05 / "r6_reference_stack.py")
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref
    spec.loader.exec_module(ref)
    return production_stack, t, ref


def _loss(s, x, w):
    import torch

    with torch.no_grad():
        return (s(x, stored=True) * w).sum().item()


def check(heads: int, per_slice: bool, t) -> dict:
    import torch

    s = t.stack(t.cfg(3, heads, per_slice, **t.SMALL), dtype=torch.float64, lattn_cls=t.LayerAttention64)
    x, w = t.data(torch.float64, b=1, t=4, d=8)
    _, _, g_rev = t.grads(s, x, w, stored=False)
    _, _, g_st = t.grads(s, x, w, stored=True)
    named = list(s.named_parameters())
    out = {"heads": heads, "per_slice_norm": per_slice, "weights": len(named)}

    gen = torch.Generator().manual_seed(7)
    dirs = [torch.randn(p.shape, generator=gen, dtype=torch.float64) for _, p in named]  # the test's directions (seed 7)
    an = [(g * v).sum().item() for g, v in zip(g_rev, dirs, strict=True)]
    out["C1_reversible_vs_stored_max_abs"] = max(abs(a - (g * v).sum().item()) for a, g, v in zip(an, g_st, dirs, strict=True))

    start = [p.detach().clone() for _, p in named]

    def worst(four_point: bool, h: float, as_the_test: bool = False):
        """as_the_test: the test's own steps (+h, -2h, +h), which leave each weight a rounding step off before the next
        weight is measured; otherwise every weight is restored exactly."""
        rows = []
        with torch.no_grad():
            for (_, p), p0 in zip(named, start, strict=True):
                p.copy_(p0)
        for (name, p), v, a in zip(named, dirs, an, strict=True):
            p0 = p.detach().clone()
            with torch.no_grad():
                if four_point:
                    f = {}
                    for k in (-2, -1, 1, 2):
                        p.copy_(p0 + k * h * v)
                        f[k] = _loss(s, x, w)
                    fd = (-f[2] + 8 * f[1] - 8 * f[-1] + f[-2]) / (12 * h)
                else:
                    p.add_(h * v)
                    lp = _loss(s, x, w)
                    p.sub_(2 * h * v)
                    lm = _loss(s, x, w)
                    fd = (lp - lm) / (2 * h)
                p.add_(h * v) if as_the_test else p.copy_(p0)
            rows.append((abs(fd - a) / max(abs(fd), 1e-12), name, fd, a))
        r = max(rows)
        return {"worst_relative_gap": r[0], "weight": r[1], "difference": r[2], "backward": r[3]}

    out["C2_two_point_as_the_test_eps1e-6"] = worst(False, 1e-6, as_the_test=True)
    out["C2_two_point"] = {f"{h:g}": worst(False, h) for h in (1e-6, 1e-5, 1e-4)}
    out["C3_four_point_h1e-4"] = worst(True, 1e-4)
    return out


def delta_rms(ps, ref) -> dict:
    import torch

    res = {}
    for d, hidden, T in ((8, 16, 4), (64, 128, 16)):
        torch.manual_seed(0)
        x = torch.randn(1, T, d, dtype=torch.float64)
        with torch.no_grad():
            t5 = ref.Block(d, hidden).double().force(x).pow(2).mean().sqrt().item()
            ke2 = ps.Block(d, hidden, dtype=torch.float64).double().force(x).pow(2).mean().sqrt().item()
        res[f"width_{d}"] = {"team5_reference_block": t5, "production_shaped_block": ke2}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    ps, t, ref = _setup()
    import run_r6_production
    import torch

    report = {"check": "gate 2 every-weight test on the production-shaped stack: C1 to C4 (see the docstring)",
              "code_commit": run_r6_production.code_commit(), "test_file_sha256": run_r6_production.sha_of_test_file(),
              "torch": torch.__version__, "test_tolerance": 1e-6, "configs": [check(h, sl, t) for h, sl in CONFIGS],
              "C4_delta_rms_at_init": delta_rms(ps, ref)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c in report["configs"]:
        two = ", ".join(f"eps {k}: {v['worst_relative_gap']:.1e} ({v['weight']})" for k, v in c["C2_two_point"].items())
        tst = c["C2_two_point_as_the_test_eps1e-6"]
        print(f"heads={c['heads']} slice={c['per_slice_norm']}: C1 reversible vs stored {c['C1_reversible_vs_stored_max_abs']:.1e}; "
              f"C2 as the test, eps 1e-6: {tst['worst_relative_gap']:.1e} ({tst['weight']}); C2 weights restored exactly: {two}; "
              f"C3 4-point h 1e-4: {c['C3_four_point_h1e-4']['worst_relative_gap']:.1e} ({c['C3_four_point_h1e-4']['weight']})")
    for k, v in report["C4_delta_rms_at_init"].items():
        print(f"C4 {k}: delta RMS at init, Team 5's block {v['team5_reference_block']:.3g}, production-shaped {v['production_shaped_block']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
