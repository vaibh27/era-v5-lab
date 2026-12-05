"""Independent check of D6's 6 check runs against the frozen plan (Team 1, Lab 5).

Follow-up to d6_bootstrap_check.py (#1085), asked for by TSAI's review of #1085. It applies the rules of
`teams/01-data-a/mix/d6_check_plan_v1.md` (frozen before the runs) as written in the plan, with this check's own code;
it does not import or read D6's analysis code (`proxy/analyze.py`, `results/d6_v1/scripts/d6_v1_check.py`).

Runs, per <runs>/<arm>/s<seed>/{h1_docs.csv, h2_docs.csv.gz}:
    B0 s1234, s1235 (release d6-v1, d6_v1_docs.tar.gz, sha256 ade712ca...)
    W1 s1234, s1235, s1236; B0 s1236; Sswap s1234, s1235 (d6_v1_check_docs.tar.gz, sha256 c3829e32...)
    The other 7 arms of the 16 runs (--runs16) give the pooled paired noise for the Indic t.

What it computes, for W1 (seeds 1234-1236) and Sswap (1234-1235), each paired with B0 at the same seed:
  * every target of the plan: H1 en, code, math, sci, Indic pooled, indic_mean, the 11 Indic slices, H1 pooled; H2 per lane
    and pooled; and the objective (mean of H1 en, code, math, sci and H2 code-adjacent);
  * per-seed deltas with a 5,000-resample paired document bootstrap, the mean delta with 10,000 resamples;
  * the rule: |delta| above the larger seed range of the arm and B0 (B0 over its 3 seeds), interval excluding 0;
  * the W1 outcome table, the expected english/science rises against their widened intervals, the unexpected
    regressions, the Indic t with the pooled paired noise of the 16 runs (|t| >= 3 flagged), and the Sswap outcome.
With --reference <check.json> every value is compared with D6's results/d6_v1/analysis/check/check.json.

Dependency: check.json (and the d6_mix_v1.md that d6_bootstrap_check.py reads) come from PR #1046, still open when this was
written; the files used are at its head fe602aeb (sourav-dhar/era-v5-lab). The plan constants below are copied from
d6_check_plan_v1.md and d6_mix_v1.md at that revision.

    python teams/01-data-a/mix/check/d6_check_plan_runs.py --runs <8 runs> --runs16 <16 runs> --out <dir> \
        [--reference check.json] [--seed 20261130]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d6_bootstrap_check as C  # noqa: E402  (this check's own loader, bpb and bootstrap; #1085)

# Constants fixed by the frozen plan (d6_check_plan_v1.md) and the D6 note it cites (d6_mix_v1.md section 6),
# copied here as written there.
PLAN = {
    "pred_objective": (-0.0208, -0.0270, -0.0147),       # d6_check_plan_v1.md "W1: the decision"
    "widened_objective": (-0.033, -0.009),               # same, widened by the objective's LOO RMS 0.0059
    "aup_code_adjacent": -0.0419,                        # same, Aup's observed H2 code-adjacent delta
    "wide_expected": {"en": (0.0266, 0.0451), "sci": (0.0224, 0.0465)},   # "W1: every lane, every seed"
    "pred_lanes": {"en": 0.0360, "code": -0.0611, "math": -0.0401, "sci": 0.0345,   # d6_mix_v1.md section 6 table
                   "code-adjacent": -0.0733, "indic_mean": 0.0012},
    "sswap_pred": {"h1 sci": -0.005, "h2 science": -0.008, "h1 code": 0.049},       # plan, Sswap section
    "t_flag": 3.0,
}
OBJ = [("h1", "en"), ("h1", "code"), ("h1", "math"), ("h1", "sci"), ("h2", "code-adjacent")]
EXPECTED = {("h1", "en"), ("h1", "sci")}
N_MEAN, N_SEED = 10000, 5000


def all_targets(H1, H2, sums1, sums2):
    """Every target of the plan from stratum sums: dict (set, name) -> array (..., runs)."""
    out = {("h1", k): v for k, v in C.h1_targets(H1, *sums1).items()}
    sb, sy = sums1
    lane = set(C.H1_LANE_SLICES)
    for k, s in enumerate(H1.strata):
        if s not in lane:
            out[("h1", s)] = sb[..., k] / sy[..., None, k]
    out.update({("h2", k): v for k, v in C.h2_targets(H2, *sums2).items()})
    out[("obj", "objective")] = np.mean([out[t] for t in OBJ], axis=0)
    return out


def boot(H1, H2, rng, n):
    return all_targets(H1, H2, H1.resampled_sums(rng, n), H2.resampled_sums(rng, n))


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def pooled_noise(runs16, arms16):
    """s2d per target: mean over the 7 non-baseline arms of (d1234 - d1235)^2 / 2, d = arm - B0 at the seed."""
    keys, H1, H2 = C.load_runs(runs16, arms16, [1234, 1235])
    pt = all_targets(H1, H2, H1.stratum_sums(), H2.stratum_sums())
    pos = {k: i for i, k in enumerate(keys)}
    out = {}
    for t, v in pt.items():
        terms = []
        for a in arms16:
            if a == "B0":
                continue
            d = [v[pos[(a, s)]] - v[pos[("B0", s)]] for s in (1234, 1235)]
            terms.append((d[0] - d[1]) ** 2 / 2)
        out[t] = float(np.mean(terms))
    return out


def analyse_arm(arm, seeds, keys, pt, bm, bseed, b0_seeds, s2d):
    pos = {k: i for i, k in enumerate(keys)}
    rows = {}
    for t in pt:
        v = pt[t]
        d_seed = [float(v[pos[(arm, s)]] - v[pos[("B0", s)]]) for s in seeds]
        seed_ci = [ci(bseed[s][t][:, pos[(arm, s)]] - bseed[s][t][:, pos[("B0", s)]]) for s in seeds]
        mean = float(np.mean(d_seed))
        lo, hi = ci(np.mean([bm[t][:, pos[(arm, s)]] - bm[t][:, pos[("B0", s)]] for s in seeds], axis=0))
        r_arm = float(np.ptp([v[pos[(arm, s)]] for s in seeds]))
        r_b0 = float(np.ptp([v[pos[("B0", s)]] for s in b0_seeds]))
        r_b0_same = float(np.ptp([v[pos[("B0", s)]] for s in seeds]))
        thr = max(r_arm, r_b0)
        excl = lo > 0 or hi < 0
        counts = excl and abs(mean) > thr
        row = {"per_seed": d_seed, "seed_ci": seed_ci, "mean": mean, "lo": lo, "hi": hi, "range_arm": r_arm,
               "range_b0": r_b0, "range_b0_same_seeds": r_b0_same, "threshold": thr, "ci_excludes_0": excl,
               "counts": counts, "regresses": counts and mean > 0,
               "flag": "*" if counts else ("†" if excl else "")}
        if t in s2d and is_indic(t):
            se = math.sqrt(s2d[t] / len(seeds))
            row["se_pooled"], row["t_pooled"] = se, mean / se
        rows[t] = row
    return rows


def w1_decision(rows):
    o = rows[("obj", "objective")]
    d, m = o["per_seed"], o["mean"]
    cadj = rows[("h2", "code-adjacent")]["mean"]
    lo_w, hi_w = PLAN["widened_objective"]
    allneg = all(x < 0 for x in d)
    cond = {
        "refuted": m >= 0 or cadj >= PLAN["aup_code_adjacent"],
        "confirmed": allneg and lo_w <= m <= hi_w,
        "larger gain than predicted": allneg and m < lo_w,
        "smaller gain than predicted": allneg and hi_w < m < 0,
        "inconclusive": True,
    }
    outcome = next(k for k, v in cond.items() if v)
    return outcome, cond


def is_indic(t):
    """Indic targets: H1 Indic pooled, indic_mean and the 11 slices; H2 indic."""
    return (t[0] == "h1" and t[1] not in C.H1_LANE_SLICES and t[1] != "pooled") or t == ("h2", "indic")


def w1_flags(rows):
    flags = []
    for t, r in rows.items():
        if t[0] == "obj":
            continue
        indic = is_indic(t)
        if r["regresses"] and t not in EXPECTED:
            flags.append(f"{t[0]} {t[1]}: " + ("Indic regression (rule)" if indic else "unexpected regression"))
        if indic and "t_pooled" in r and abs(r["t_pooled"]) >= PLAN["t_flag"]:
            flags.append(f"{t[0]} {t[1]}: abs(t) >= 3")
    for t in EXPECTED:
        lo, hi = PLAN["wide_expected"][t[1]]
        if rows[t]["mean"] > hi:
            flags.append(f"{t[0]} {t[1]}: above the widened interval")
    return flags


def sswap_outcome(rows):
    a, b = rows[("h1", "sci")]["per_seed"], rows[("h2", "science")]["per_seed"]
    if all(x < 0 for x in a + b):
        return "science tokens help"
    if all(x >= 0 for x in a + b):
        return "science tokens worth little at this scale"
    return "inconclusive"


# ---------------------------------------------------------------- comparison with D6's check.json

D6_NAME = {"english": "en", "science": "sci"}


def d6_key(row):
    lvl, kind, name = row["level"], row["kind"], row["name"]
    if lvl == "h1" and kind in ("lane", "pooled"):
        return ("h1", D6_NAME.get(name, name))
    return (lvl, name)


def compare(ref, res, point_tol=1e-9, ci_tol=0.001):
    n, out, ci_diffs = 0, [], []

    def num(what, mine, theirs, tol):
        nonlocal n
        n += 1
        if abs(mine - theirs) > tol:
            out.append(f"| {what} | {mine:+.5f} | {theirs:+.5f} | {mine - theirs:+.5f} |")
        if tol == ci_tol:
            ci_diffs.append(abs(mine - theirs))

    def same(what, mine, theirs):
        nonlocal n
        n += 1
        if mine != theirs:
            out.append(f"| {what} | {mine} | {theirs} | differs |")

    for arm, key in (("W1", "w1"), ("Sswap", "sswap")):
        mine_rows = res[arm]["rows"]
        for r in ref[key]["rows"]:
            t = d6_key(r)
            m = mine_rows[t]
            nm = f"{arm} {t[0]} {t[1]}"
            for i, ps in enumerate(r["per_seed"]):
                num(f"{nm} delta s{ps['seed']}", m["per_seed"][i], ps["delta"], point_tol)
                num(f"{nm} s{ps['seed']} CI low", m["seed_ci"][i][0], ps["lo"], ci_tol)
                num(f"{nm} s{ps['seed']} CI high", m["seed_ci"][i][1], ps["hi"], ci_tol)
            num(f"{nm} mean", m["mean"], r["mean"], point_tol)
            num(f"{nm} CI low", m["lo"], r["lo"], ci_tol)
            num(f"{nm} CI high", m["hi"], r["hi"], ci_tol)
            for f in ("range_arm", "range_b0", "threshold"):
                num(f"{nm} {f}", m[f], r[f], point_tol)
            same(f"{nm} ci_excludes_0", m["ci_excludes_0"], r["ci_excludes_0"])
            same(f"{nm} counts", m["counts"], r.get("counts", bool(r.get("exceeds")) and r["ci_excludes_0"]))
            if "regresses" in r:
                same(f"{nm} regresses", m["regresses"], r["regresses"])
            if "indic" in r and "t_pooled" in m:
                num(f"{nm} SE (pooled)", m["se_pooled"], r["indic"]["se_pooled"], 1e-9)
                num(f"{nm} t (pooled)", m["t_pooled"], r["indic"]["t_pooled"], 1e-6)
    o, ro = res["W1"]["rows"][("obj", "objective")], ref["w1"]["objective"]
    for i, s in enumerate(ro["seeds"]):
        num(f"W1 objective delta s{s}", o["per_seed"][i], ro["per_seed"][i], point_tol)
        num(f"W1 objective s{s} CI low", o["seed_ci"][i][0], ro["seed_ci"][str(s)][0], ci_tol)
        num(f"W1 objective s{s} CI high", o["seed_ci"][i][1], ro["seed_ci"][str(s)][1], ci_tol)
    num("W1 objective mean", o["mean"], ro["mean"], point_tol)
    num("W1 objective CI low", o["lo"], ro["mean_ci"][0], ci_tol)
    num("W1 objective CI high", o["hi"], ro["mean_ci"][1], ci_tol)
    num("W1 code-adjacent mean", res["W1"]["rows"][("h2", "code-adjacent")]["mean"], ref["w1"]["code_adjacent_mean_delta"], point_tol)
    same("W1 outcome", res["W1"]["outcome"], ref["w1"]["decision"]["outcome"])
    for k, v in ref["w1"]["decision"]["conditions"].items():
        same(f"W1 condition '{k}'", res["W1"]["conditions"][k], v)
    same("Sswap outcome", res["Sswap"]["outcome"], ref["sswap"]["outcome"])
    same("W1 flag list", sorted(_norm(f) for f in res["W1"]["flags"]), sorted(_norm(f) for f in ref["w1"]["flags"]))
    return n, out, (max(ci_diffs) if ci_diffs else 0.0)


def _norm(flag):
    """Reduce a flag to (target, kind) so D6's labels and these compare."""
    f = flag.replace("indic (pooled)", "h1 indic").replace("indic_mean (11 slices)", "h1 indic_mean")
    if f.startswith("indic: "):
        f = "h1 " + f[len("indic: "):]
    if f.startswith("H2 "):
        f = "h2 " + f[3:]
    label, kind = f.split(": ", 1)
    kind = "unexpected regression" if kind.startswith("unexpected regression") else kind
    return f"{label.strip()}: {kind}"


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="the 8 runs: B0 s1234-6, W1 s1234-6, Sswap s1234-5")
    p.add_argument("--runs16", required=True, help="the 16 runs of d6-v1 (for the pooled paired noise)")
    p.add_argument("--out", required=True)
    p.add_argument("--reference", help="D6's results/d6_v1/analysis/check/check.json")
    p.add_argument("--seed", type=int, default=20261130)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    seeds3 = [1234, 1235, 1236]
    keys = [("B0", s) for s in seeds3] + [("W1", s) for s in seeds3] + [("Sswap", s) for s in (1234, 1235)]
    h1 = [pd.read_csv(Path(a.runs) / k / f"s{s}" / "h1_docs.csv") for k, s in keys]
    h2 = [pd.read_csv(Path(a.runs) / k / f"s{s}" / "h2_docs.csv.gz") for k, s in keys]
    H1, H2 = C.EvalSet("H1", h1, "slice", "slice"), C.EvalSet("H2", h2, "pack", "lane")
    _, H1_16, H2_16 = C.load_runs(a.runs16, ["B0"], [1234])
    if H1.doc_sha256 != H1_16.doc_sha256 or H2.doc_sha256 != H2_16.doc_sha256:
        raise ValueError("the check runs and the 16 runs score different documents")

    rng = np.random.default_rng(a.seed)
    pt = all_targets(H1, H2, H1.stratum_sums(), H2.stratum_sums())
    bm = boot(H1, H2, rng, N_MEAN)
    bseed = {s: boot(H1, H2, rng, N_SEED) for s in seeds3}
    s2d = pooled_noise(a.runs16, list(C.load_mixes()["arms"]))

    res = {}
    for arm, seeds in (("W1", seeds3), ("Sswap", [1234, 1235])):
        rows = analyse_arm(arm, seeds, keys, pt, bm, bseed, seeds3, s2d)
        res[arm] = {"seeds": seeds, "rows": rows}
    res["W1"]["outcome"], res["W1"]["conditions"] = w1_decision(res["W1"]["rows"])
    res["W1"]["flags"] = w1_flags(res["W1"]["rows"])
    res["Sswap"]["outcome"] = sswap_outcome(res["Sswap"]["rows"])

    # outputs
    recs = []
    for arm in ("W1", "Sswap"):
        for t, r in res[arm]["rows"].items():
            rec = {"arm": arm, "set": t[0], "target": t[1], "mean": r["mean"], "lo": r["lo"], "hi": r["hi"],
                   "threshold": r["threshold"], "range_arm": r["range_arm"], "range_b0": r["range_b0"],
                   "range_b0_same_seeds": r["range_b0_same_seeds"], "flag": r["flag"], "regresses": r["regresses"],
                   "t_pooled": r.get("t_pooled")}
            for s, d, (lo, hi) in zip(res[arm]["seeds"], r["per_seed"], r["seed_ci"]):
                rec.update({f"d_s{s}": d, f"lo_s{s}": lo, f"hi_s{s}": hi})
            recs.append(rec)
    pd.DataFrame(recs).to_csv(out / "plan_check_deltas.csv", index=False)
    summary = {"seed": a.seed, "resamples_mean": N_MEAN, "resamples_per_seed": N_SEED, "plan_constants": PLAN,
               "H1_docs_sha256": H1.doc_sha256, "H2_docs_sha256": H2.doc_sha256,
               "W1": {"outcome": res["W1"]["outcome"], "conditions": res["W1"]["conditions"], "flags": res["W1"]["flags"]},
               "Sswap": {"outcome": res["Sswap"]["outcome"]}}
    (out / "plan_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rep = report(res, a.seed)
    if a.reference:
        n, diffs, max_ci = compare(json.loads(Path(a.reference).read_text(encoding="utf-8")), res)
        rep += ["", "## Comparison with D6's check.json", "",
                f"Values compared: {n}; outside tolerance: {len(diffs)} (points 1e-9; interval ends 0.001, a different "
                f"random draw; largest interval-end difference {max_ci:.4f}).", ""]
        if diffs:
            rep += ["| quantity | mine | D6 | difference |", "|---|---:|---:|---:|", *diffs]
    (out / "plan_check_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    return 0


def fmt(x):
    return f"{x:+.4f}"


def report(res, seed):
    """The markdown report. `seed` is the RNG seed the bootstrap actually used (--seed)."""
    w, s = res["W1"], res["Sswap"]
    o = w["rows"][("obj", "objective")]
    lines = ["# D6 check runs: independent check against the frozen plan", "",
             "Rules of `d6_check_plan_v1.md`, applied with this check's own code (no D6 analysis code). Paired document "
             f"bootstrap: {N_MEAN:,} resamples for the multi-seed mean, {N_SEED:,} per seed; RNG seed {seed}.", "",
             "## W1 (seeds 1234, 1235, 1236)", "",
             f"Objective delta vs B0 by seed: {', '.join(fmt(x) for x in o['per_seed'])}; mean **{fmt(o['mean'])}** "
             f"[{fmt(o['lo'])}, {fmt(o['hi'])}]. Predicted {PLAN['pred_objective'][0]} "
             f"[{PLAN['pred_objective'][1]}, {PLAN['pred_objective'][2]}], widened [{PLAN['widened_objective'][0]}, "
             f"{PLAN['widened_objective'][1]}]. H2 code-adjacent mean {fmt(w['rows'][('h2', 'code-adjacent')]['mean'])} "
             f"against Aup's {PLAN['aup_code_adjacent']}.", "",
             f"**Outcome: {w['outcome']}** (conditions: " + ", ".join(f"{k} {v}" for k, v in w["conditions"].items()) + ").", ""]
    for t in sorted(EXPECTED):
        r = w["rows"][t]
        lo, hi = PLAN["wide_expected"][t[1]]
        lines.append(f"- Expected rise, {t[0]} {t[1]}: {fmt(r['mean'])} [{fmt(r['lo'])}, {fmt(r['hi'])}]; widened interval "
                     f"[{lo}, {hi}]: {'inside' if lo <= r['mean'] <= hi else 'OUTSIDE'}.")
    lines += ["", "**Flags:** " + ("; ".join(w["flags"]) if w["flags"] else "none") + ".", "",
              "| target | s1234 | s1235 | s1236 | mean [95%] | threshold | flag | t (pooled) |", "|---|---|---|---|---|---:|---|---:|"]
    for t, r in w["rows"].items():
        tt = f"{r['t_pooled']:+.1f}" if "t_pooled" in r else ""
        lines.append(f"| {t[0]} {t[1]} | " + " | ".join(fmt(x) for x in r["per_seed"]) +
                     f" | {fmt(r['mean'])} [{fmt(r['lo'])}, {fmt(r['hi'])}] | {r['threshold']:.4f} | {r['flag']} | {tt} |")
    lines += ["", "## Sswap (seeds 1234, 1235)", "",
              f"**Outcome: {s['outcome']}** (H1 sci by seed {', '.join(fmt(x) for x in s['rows'][('h1', 'sci')]['per_seed'])}; "
              f"H2 science {', '.join(fmt(x) for x in s['rows'][('h2', 'science')]['per_seed'])}; H1 code side check "
              f"{fmt(s['rows'][('h1', 'code')]['mean'])}, fit predicts +0.049).", "",
              "| target | s1234 | s1235 | mean [95%] | threshold (B0 3 seeds) | B0 range on 1234, 1235 | flag |",
              "|---|---|---|---|---:|---:|---|"]
    for t, r in s["rows"].items():
        lines.append(f"| {t[0]} {t[1]} | " + " | ".join(fmt(x) for x in r["per_seed"]) +
                     f" | {fmt(r['mean'])} [{fmt(r['lo'])}, {fmt(r['hi'])}] | {r['threshold']:.4f} | "
                     f"{r['range_b0_same_seeds']:.4f} | {r['flag']} |")
    return lines


if __name__ == "__main__":
    sys.exit(main())
