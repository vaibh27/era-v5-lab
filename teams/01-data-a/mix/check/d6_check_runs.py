"""Independent check of D6's 6 check runs (1 Dec): W1 x seeds 1234/1235/1236, B0 seed 1236, Sswap x seeds 1234/1235.

Follow-up to the 16-run check (d6_bootstrap_check.py, #1085), with the same method and the same code: it imports that script's
loader, per-target bpb and paired document bootstrap, and does not import or read the D6 analysis code (#1046). The fit and the
best mix come from the 16 runs, which the first check already covers, so they are not refitted here.

Inputs, per run <runs>/<arm>/s<seed>/{h1_docs.csv, h2_docs.csv.gz}:
    B0 s1234, s1235      evidence file d6_v1_docs.tar.gz        (sha256 ade712ca...)
    B0 s1236, W1, Sswap  evidence file d6_v1_check_docs.tar.gz  (sha256 c3829e32...)
    (evidence files, listed with sizes and sha256 in teams/01-data-a/mix/evidence/README.md; not in the repo)

Two comparisons, each paired by seed against B0 on the seeds both arms have:
    W1 vs B0     seeds 1234, 1235, 1236
    Sswap vs B0  seeds 1234, 1235
Per target: per-seed delta, mean delta, 95% paired document bootstrap interval of the mean, seed ranges and the rule's flag
(* = |delta| above the larger seed range and the interval excludes 0; dagger = interval excludes 0 only).
Objective = mean of H1 en, code, math, sci and H2 code-adjacent (W1's objective).

With --reference <check.json> (D6's results/d6_v1/analysis/check/check.json) every point value is compared with D6's, and every
interval bound within a bootstrap tolerance.

    python teams/01-data-a/mix/check/d6_check_runs.py --runs <dir> --out <dir> [--reference check.json] [--resamples 10000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d6_bootstrap_check as C  # noqa: E402

COMPARISONS = {"W1": [1234, 1235, 1236], "Sswap": [1234, 1235]}
OBJ = [("h1", "en"), ("h1", "code"), ("h1", "math"), ("h1", "sci"), ("h2", "code-adjacent")]
# D6's names in check.json for the targets here
D6_NAME = {("h1", "en"): ("h1", "english"), ("h1", "code"): ("h1", "code"), ("h1", "math"): ("h1", "math"),
           ("h1", "sci"): ("h1", "science"), ("h1", "indic"): ("h1", "indic"), ("h1", "indic_mean"): ("h1", "indic_mean"),
           ("h1", "pooled"): ("h1", "pooled"), **{("h2", t): ("h2", t) for t in C.H2_TARGETS}}
POINT_TOL = 1e-9
CI_TOL = 0.001


def compare_arm(runs, arm, seeds, n, seed):
    keys, H1, H2 = C.load_runs(runs, ["B0", arm], seeds)
    rng = np.random.default_rng(seed)
    pt = {"h1": C.h1_targets(H1, *H1.stratum_sums()), "h2": C.h2_targets(H2, *H2.stratum_sums())}
    bs = {"h1": C.h1_targets(H1, *H1.resampled_sums(rng, n)), "h2": C.h2_targets(H2, *H2.resampled_sums(rng, n))}
    for d in (pt, bs):
        d["obj"] = {"objective": np.mean([d[h][t] for h, t in OBJ], axis=0)}
    pos = {k: i for i, k in enumerate(keys)}
    rows = []
    for h in ("h1", "h2", "obj"):
        for t in pt[h]:
            v, b = pt[h][t], bs[h][t]
            per_seed = {s: float(v[pos[(arm, s)]] - v[pos[("B0", s)]]) for s in seeds}
            mean = C.paired_deltas(v, keys, ["B0", arm], seeds)[arm]
            lo, hi = np.percentile(C.paired_deltas(b, keys, ["B0", arm], seeds)[arm], [2.5, 97.5])
            rb, ra = C.seed_range(v, keys, "B0", seeds), C.seed_range(v, keys, arm, seeds)
            rows.append({"arm": arm, "set": h, "target": t, "seeds": seeds, "per_seed": per_seed, "delta": float(mean),
                         "lo": float(lo), "hi": float(hi), "b0_range": rb, "arm_range": ra, "threshold": max(rb, ra),
                         "flag": C.flag(mean, lo, hi, max(rb, ra)),
                         "b0_by_seed": {s: float(v[pos[("B0", s)]]) for s in seeds},
                         "arm_by_seed": {s: float(v[pos[(arm, s)]]) for s in seeds}})
    return rows, {"h1_docs": H1.bits.shape[1], "h1_sha256": H1.doc_sha256, "h2_docs": H2.bits.shape[1], "h2_sha256": H2.doc_sha256}


def compare_with_d6(rows, ref):
    """Every point value against D6's; interval bounds within CI_TOL. Returns (checks, misses)."""
    checks, misses = 0, []

    def chk(name, mine, theirs, tol):
        nonlocal checks
        checks += 1
        if theirs is None or abs(mine - theirs) > tol:
            misses.append({"what": name, "mine": mine, "d6": theirs})

    obr = ref["objective_by_run"]
    lane_key = {("h1", "en"): "english", ("h1", "code"): "code", ("h1", "math"): "math", ("h1", "sci"): "science",
                ("h2", "code-adjacent"): "code-adjacent"}
    for r in rows:
        k = (r["set"], r["target"])
        for who, by in (("B0", r["b0_by_seed"]), (r["arm"], r["arm_by_seed"])):
            for s, x in by.items():
                d6 = obr.get(f"{who}/s{s}", {})
                if k in lane_key:
                    chk(f"bpb {who} s{s} {k}", x, d6.get(lane_key[k]), POINT_TOL)
                if k == ("obj", "objective"):
                    chk(f"objective {who} s{s}", x, d6.get("objective"), POINT_TOL)
        if r["arm"] == "W1":
            w = ref["w1"]
            if k == ("obj", "objective"):
                o = w["objective"]
                for s, x in zip(o["seeds"], o["per_seed"]):
                    chk(f"W1 objective delta s{s}", r["per_seed"][s], x, POINT_TOL)
                chk("W1 objective mean delta", r["delta"], o["mean"], POINT_TOL)
                chk("W1 objective CI lo", r["lo"], o["mean_ci"][0], CI_TOL)
                chk("W1 objective CI hi", r["hi"], o["mean_ci"][1], CI_TOL)
            if k in lane_key:
                lane = lane_key[k]
                for s, x in zip(w["objective"]["seeds"], w["objective"]["lane_deltas_by_seed"][lane]):
                    chk(f"W1 {lane} delta s{s}", r["per_seed"][s], x, POINT_TOL)
                chk(f"W1 {lane} CI lo", r["lo"], w["objective"]["lane_ci_mean"][lane][0], CI_TOL)
                chk(f"W1 {lane} CI hi", r["hi"], w["objective"]["lane_ci_mean"][lane][1], CI_TOL)
        if r["arm"] == "Sswap" and k in D6_NAME:
            lvl, name = D6_NAME[k]
            d6 = next((x for x in ref["sswap"]["rows"] if x["level"] == lvl and x["name"] == name), None)
            if d6 is None:
                continue
            chk(f"Sswap {lvl} {name} mean delta", r["delta"], d6["mean"], POINT_TOL)
            for ps in d6["per_seed"]:
                chk(f"Sswap {lvl} {name} delta s{ps['seed']}", r["per_seed"][ps["seed"]], ps["delta"], POINT_TOL)
            chk(f"Sswap {lvl} {name} CI lo", r["lo"], d6["lo"], CI_TOL)
            chk(f"Sswap {lvl} {name} CI hi", r["hi"], d6["hi"], CI_TOL)
            mine = r["flag"] == "*"
            if mine != bool(d6["counts"]):
                misses.append({"what": f"Sswap {lvl} {name} counts under the rule", "mine": r["flag"], "d6": d6["counts"],
                               "note": f"threshold here {r['threshold']:.4f} (B0 range on seeds 1234, 1235); D6 {d6['threshold']:.4f}"})
    return checks, misses


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, docs = [], {}
    for arm, seeds in COMPARISONS.items():
        r, d = compare_arm(a.runs, arm, seeds, a.resamples, a.seed)
        rows += r
        docs[arm] = d
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows]
    pd.DataFrame(flat).to_csv(out / "check_runs_deltas.csv", index=False)
    res = {"inputs": docs, "resamples": a.resamples, "bootstrap_seed": a.seed, "comparisons": COMPARISONS}
    lines = ["# D6 check runs: independent check", "",
             f"Method and code of d6_bootstrap_check.py (#1085); paired document bootstrap, {a.resamples} resamples, seed {a.seed}.", ""]
    for arm in COMPARISONS:
        o = next(r for r in rows if r["arm"] == arm and r["target"] == "objective")
        lines.append(f"- **{arm} vs B0** (seeds {', '.join(map(str, COMPARISONS[arm]))}): objective "
                     + " / ".join(f"{o['per_seed'][s]:+.4f}" for s in COMPARISONS[arm])
                     + f", mean {o['delta']:+.4f} [{o['lo']:+.4f}, {o['hi']:+.4f}]")
    lines += ["", "| arm | set | target | mean delta | 95% CI | threshold | flag |", "|---|---|---|---:|---|---:|---|"]
    for r in rows:
        if r["target"] in ("en", "code", "math", "sci", "indic_mean", "pooled", "objective") or r["set"] == "h2":
            lines.append(f"| {r['arm']} | {r['set']} | {r['target']} | {r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | "
                         f"{r['threshold']:.4f} | {r['flag']} |")
    if a.reference:
        checks, misses = compare_with_d6(rows, json.loads(Path(a.reference).read_text(encoding="utf-8")))
        res["comparison_with_d6"] = {"checked": checks, "outside": misses, "point_tolerance": POINT_TOL, "ci_tolerance": CI_TOL}
        lines += ["", "## Comparison with D6's check.json", "",
                  f"Numbers compared: {checks}; outside tolerance: {len(misses)} (points {POINT_TOL}, interval bounds {CI_TOL})."]
        lines += [f"- {m['what']}: here {m['mine']}, D6 {m['d6']}" + (f" ({m['note']})" if "note" in m else "") for m in misses]
    (out / "check_runs.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    (out / "check_runs_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
