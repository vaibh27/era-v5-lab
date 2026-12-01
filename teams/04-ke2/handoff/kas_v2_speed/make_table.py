"""Team 4's sign-off sheet: Team 6's timing rows beside Team 4's exactness rows, in TSAI's table form (1 Dec 2026).

The table itself is Team 6's (K5); this sheet is its exactness side.

  timing      Team 6's bench_kas_head.py JSON (ms fwd + bwd per run, peak GiB), as Team 6 ran it on its GPU
  exactness   check_team6_arms.py JSON: loss and gradients vs KASHead float64, bit-equal twice (default and
              deterministic algorithms), TSAI's gate

Nothing is measured here; every number is read from the two JSON files, whose sha256 the table prints.
- A row counts ("in table": yes) only if the referee passes it AND it gives the same bits twice under both default and
  deterministic algorithms (Swati, 1 Dec; TSAI's review of #1139: production resumes bit-exact).
- Each row names its dtype: x dense divides by dense_cached, which runs bf16 matmuls under autocast, so for the fp32 rows
  (gather, gather_cap) the ratio compares different maths.

  python -I teams/04-ke2/handoff/kas_v2_speed/make_table.py --timing <team6.json> --exactness <team4.json> --out table.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TSAI_POSTED = {  # TSAI, 1 Dec 12 am IST, their GPU: (ms d 768, ms d 4096, peak GiB d 4096)
    "gather": (628, 683, 1.84),
    "fold_cached": (144, 552, 10.1),
    "dense_cached": (126, 458, 5.9),
    "tsai_fused_bf16": (79, 100, 1.43),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(timing_path: Path, exact_path: Path) -> str:
    t = json.loads(timing_path.read_text(encoding="utf-8"))
    x = json.loads(exact_path.read_text(encoding="utf-8"))
    times = {}
    for r in t["rows"]:
        if "ms" in r:
            times.setdefault((r["arm"], r["d"]), {})[r["run"]] = r
    exact = {(r["arm"], r["d"]): r for r in x["rows"]}
    floor = {d: sorted(v["ms"] for v in times.get(("dense_cached", d), {}).values()) for d in {k[1] for k in times}}
    floor = {d: v[len(v) // 2] for d, v in floor.items() if v}
    env = t["env"]
    out = [
        f"Timing: Team 6, `{t['args'].get('out', timing_path.name)}`, bench commit `{env['git_sha'][:8]}`, "
        f"{env['gpu']}, torch {env['torch']}, triton {env['triton']}; N {t['args']['tokens']}, median of "
        f"{t['args']['iters']}, {t['args']['runs']} runs (JSON sha256 `{sha(timing_path)[:12]}`).",
        f"Exactness: Team 4, `check_team6_arms.py`, lab `{x['provenance']['lab_commit']}`, torch "
        f"{x['environment']['torch']}, triton {x['environment']['triton']}; N {x['shape']['N']}, parameters: "
        f"{x['parameters']}; reference KASHead float64 (JSON sha256 `{sha(exact_path)[:12]}`). Gate: TSAI's, loss 1e-4, "
        "gradients 3e-2 relative (the five head parameters and dL/dh).",
        "",
        "| impl | d | dtype (maths) | ms fwd+bwd, run 1 / 2 | x dense | peak GiB | loss diff vs fp64 | grad rel vs fp64 "
        "| bit-equal twice: default / deterministic | gate | in table |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    keys = sorted(
        set(times) | set(exact),
        key=lambda k: (k[1], list(dict.fromkeys([a for a, _ in times] + [a for a, _ in exact])).index(k[0])),
    )
    for arm, d in keys:
        runs = times.get((arm, d), {})
        ms = " / ".join(f"{runs[i]['ms']:.1f}" for i in sorted(runs)) or "-"
        ratio = f"{runs[1]['ms'] / floor[d]:.2f}" if 1 in runs and d in floor else "-"
        peak = f"{runs[1]['peak_GiB']:.2f}" if 1 in runs else "-"
        e = exact.get((arm, d))
        if e is None or "error" in e:
            note = "not checked" if e is None else "not run: " + e["error"].splitlines()[0][:60]
            out.append(f"| {arm} | {d} | | {ms} | {ratio} | {peak} | {note} | | | | no |")
            continue
        be = f"{'Y' if e['bit_equal_default'] else '**N**'} / {'Y' if e['bit_equal_deterministic'] else '**N**'}"
        gate = "PASS" if e["tsai_gate_pass"] else "**FAIL**"
        repeatable = e["bit_equal_default"] and e["bit_equal_deterministic"]
        counts = e.get("counts_in_table", e["tsai_gate_pass"] and repeatable)
        counted = "yes" if counts else ("no (not bit-repeatable)" if e["tsai_gate_pass"] else "no")
        math = e.get("math") or ("fp32 throughout" if e.get("class") == "fp32" else "bf16, fp32 accumulation")
        out.append(
            f"| {arm} | {d} | {math} | {ms} | {ratio} | {peak} | {e['loss_abs_vs_fp64']:.1e} | {e['grad_rel_max']:.1e} "
            f"| {be} | {gate} | {counted} |"
        )
    for d, i in ((768, 0), (4096, 1)):
        tf, td = TSAI_POSTED["tsai_fused_bf16"][i], TSAI_POSTED["dense_cached"][i]
        out.append(
            f"| TSAI fused kernel (TSAI's GPU, posted) | {d} | bf16 | {tf} | {tf / td:.2f} | "
            f"{TSAI_POSTED['tsai_fused_bf16'][2] if d == 4096 else '-'} | within 4.2e-5 (vs the fp32 head) "
            "| within 6.4e-3 (vs the fp32 head) | fp32 atomics in the backward, so the sum order can change between runs "
            "| posted | target |"
        )
    out += [
        "",
        "x dense: each arm's run-1 ms over dense_cached's median on the same GPU. dense_cached runs bf16 matmuls under "
        "autocast, so for the fp32 rows the ratio compares different maths. A row counts only if it passes the gate "
        "and gives the same bits twice under both settings.",
    ]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--exactness", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    md = build(a.timing, a.exactness)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
