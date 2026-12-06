"""Analyse the D6 proxy runs: per slice/lane bpb, deltas against the baseline, paired bootstrap, log-weight fit, best mix.

    python analyze.py --runs-dir <runs> --baseline B0 --out <dir> [--caps caps.yaml] [--bootstrap 10000]

A run is a folder holding eval/h1_docs.csv (+ eval/h2_docs.csv.gz) written by eval_proxy.py, and run_manifest.json
(arm, seed, lane weights, mix_name, doc_weights) written by train_proxy.py; without a manifest the arm is read from h1_summary.json. Everything is pooled bits over pooled bytes, never a mean of
ratios (only `indic_mean` is a mean: of the 11 Indic slices, Team 5's `indic_mean_bpb`).

What it reports, for every slice, lane and pack:
* bpb of each run, mean over seeds, half-range ((max - min) / 2) over seeds;
* delta against the baseline arm, paired by seed (arm seed s minus baseline seed s), averaged over seeds;
* a paired bootstrap over documents: 10,000 resamples of the documents WITHIN each slice (pack for H2), the same
  resampled documents for every arm, per-document bits averaged over the arm's seeds; lane and pooled values are pooled
  bits over pooled bytes of the resampled slices. 95% interval = 2.5 and 97.5 percentile of the arm-minus-baseline delta;
* a verdict: a difference counts only if |delta| > the larger seed spread (max - min over seeds, the rule of Team 5's
  scoring.compare_arms, of the arm and of the baseline) AND the interval excludes 0.
Then a fit per target, bpb = alpha + sum_l beta_l ln w_l over the runs of the plain mixes (lanes with a constant weight, Indic, fall into alpha;
per-document-weights runs, arm `<mix>+<file>-<sha8>`, are compared with the baseline but kept out of the fit, the best mix and the tried ranges, and listed):
the 15 H1 slices and, when every run has H2 scores, the H2 code-adjacent lane (heldout_v1 has no code-adjacent slice).
Lack of fit is the between-mix residual against the within-mix seed variance: F = (SS_lack_of_fit / df_lof) / (SS_pure_error /
df_pe) with df_lof = distinct mixes - parameters, df_pe = runs - distinct mixes (not r2 over replicated seeds).
Best mix. Objective (stated in analysis.json): the mean over lanes of the predicted lane bpb, lanes = english, code, math, science,
indic (H1; Indic = mean of its 11 slices) and code-adjacent (H2 validation shards), equal weights unless --caps' yaml gives
`objective`. The main answer is the minimiser with each free lane held to the range of weights actually tried,
[max(floor, lowest tried), highest tried], and to the supply caps (weights/caps.yaml: math 0.20, english 0.70 for 100M-token runs).
The unconstrained-extrapolated minimiser (floor to cap) is reported second and labelled: nothing in the data supports it.
Writes analysis_summary.csv and analysis.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
LANES = ("english", "code", "code-adjacent", "math", "science", "indic")
H1_LANES = ("english", "code", "math", "science", "indic")  # lanes heldout_v1 has slices for
INDIC = ("hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as")
H1_SLICES = ("en", "code", "math", "sci") + INDIC
SLICE_LANE = {"en": "english", "code": "code", "math": "math", "sci": "science", **{k: "indic" for k in INDIC}}
H2_CADJ = "h2:code-adjacent"  # fit target: the H2 code-adjacent lane (pooled over its validation packs)
DEFAULT_CAPS = HERE.parent / "weights" / "caps.yaml"


# ----------------------------------------------------------------------------------------------------- loading
class Run:
    """One (arm, seed). `in_fit` is False for a per-document-weights run (a `B0+d5...` arm): it has its mix's lane weights, so the
    log-weight fit, the best mix and the tried ranges would count it as an extra seed of that mix. It is still compared against the baseline."""

    def __init__(self, arm, seed, lanes, h1, h2, path, in_fit=True):
        self.arm, self.seed, self.lanes, self.h1, self.h2, self.path, self.in_fit = arm, seed, lanes, h1, h2, path, in_fit


def load_runs(runs_dir, weights_dir=None, eval_subdir="eval"):
    weights_dir = Path(weights_dir or HERE.parent / "weights")
    runs = []
    for h1 in sorted(Path(runs_dir).rglob("h1_docs.csv")):
        ev = h1.parent
        base = ev.parent if ev.name == eval_subdir else ev
        man = base / "run_manifest.json"
        if man.exists():
            m = json.loads(man.read_text())
            arm, seed, lanes = m["arm"], int(m["seed"]), m.get("lane_weights")
            doc_w = m.get("doc_weights") is not None or arm != m.get("mix_name", arm)
            mix = m.get("mix_name") or (arm.split("+", 1)[0] if doc_w else arm)
        else:  # no manifest: the arm is the eval's `weights_name`; `<mix>+<file>...` is a doc-weights run (its mix's weights file gives the lanes)
            s = json.loads((ev / "h1_summary.json").read_text())
            arm, seed, lanes = s["weights_name"], int(s["seed"]), None
            doc_w = "+" in arm
            mix = arm.split("+", 1)[0]
        if lanes is None:
            wf = weights_dir / f"{mix}.yaml"
            if not wf.exists():
                raise SystemExit(f"{base}: no run_manifest.json and no mix file {wf} to take the lane weights of arm {arm} from")
            lanes = yaml.safe_load(wf.read_text())["lanes"]
        d1 = pd.read_csv(h1)
        h2p = ev / "h2_docs.csv.gz"
        runs.append(Run(arm, seed, {k: float(v) for k, v in lanes.items()}, d1,
                        pd.read_csv(h2p) if h2p.exists() else None, str(base), in_fit=not doc_w))
    if not runs:
        raise SystemExit(f"no runs (eval/h1_docs.csv) under {runs_dir}")
    seen = set()
    for r in runs:
        if (r.arm, r.seed) in seen:
            raise SystemExit(f"two runs for arm {r.arm} seed {r.seed}")
        seen.add((r.arm, r.seed))
    return runs


def check_same_docs(runs, key="doc_id"):
    ref = runs[0].h1[key].tolist()
    for r in runs:
        if r.h1[key].tolist() != ref:
            raise ValueError(f"{r.arm}/{r.seed}: heldout documents differ from the first run's")
        if not np.array_equal(r.h1["bytes"].to_numpy(), runs[0].h1["bytes"].to_numpy()):
            raise ValueError(f"{r.arm}/{r.seed}: bytes differ from the first run's")


# ------------------------------------------------------------------------------------------------------ values
def group_value(df, col, names, kind="pooled"):
    """bpb of the documents whose `col` is in `names`: pooled bits over bytes, or the mean of the per-name pooled bpbs."""
    part = df[df[col].isin(names)]
    if kind == "pooled":
        return float(part["bits"].sum() / part["bytes"].sum())
    per = part.groupby(col).apply(lambda g: g["bits"].sum() / g["bytes"].sum(), include_groups=False)
    return float(per.mean())


def groups_for(level, df):
    """[(kind_label, name, strata names, aggregation)] for H1 (strata: slices) or H2 (strata: packs)."""
    if level == "h1":
        g = [("slice", s, [s], "pooled") for s in H1_SLICES if s in set(df["slice"])]
        for lane in H1_LANES:
            names = [s for s in H1_SLICES if SLICE_LANE[s] == lane and s in set(df["slice"])]
            if names:
                g.append(("lane", lane, names, "pooled"))
        g.append(("lane", "indic_mean", [s for s in INDIC if s in set(df["slice"])], "mean"))
        g.append(("pooled", "pooled", sorted(set(df["slice"])), "pooled"))
        return g
    packs = sorted(set(df["pack"]))
    g = [("pack", p, [p], "pooled") for p in packs]
    for lane in sorted(set(df["lane"])):
        g.append(("lane", lane, sorted(set(df[df["lane"] == lane]["pack"])), "pooled"))
    g.append(("pooled", "pooled", packs, "pooled"))
    return g


# --------------------------------------------------------------------------------------------------- bootstrap
def bootstrap_sums(strata, n_boot, seed, chunk=500):
    """strata: {name: (bytes[n], {arm: bits[n]})} -> {name: {"bytes": [B], arm: [B]}} resampled sums.

    The documents of a stratum are resampled with replacement; the same indices serve every arm (paired)."""
    out = {}
    for name, (nbytes, arms) in strata.items():
        n = len(nbytes)
        rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(str(name).encode())]))
        acc = {"bytes": np.empty(n_boot)} | {a: np.empty(n_boot) for a in arms}
        for lo in range(0, n_boot, chunk):
            hi = min(lo + chunk, n_boot)
            idx = rng.integers(0, n, size=(hi - lo, n))
            acc["bytes"][lo:hi] = nbytes[idx].sum(1)
            for a, bits in arms.items():
                acc[a][lo:hi] = bits[idx].sum(1)
        out[name] = acc
    return out


def boot_group(sums, names, arm, agg):
    if agg == "pooled":
        return sum(sums[s][arm] for s in names) / sum(sums[s]["bytes"] for s in names)
    return np.mean([sums[s][arm] / sums[s]["bytes"] for s in names], axis=0)


def seed_stats(vals):
    v = np.asarray(vals, dtype=float)
    return {"mean": float(v.mean()), "half_range": float((v.max() - v.min()) / 2), "spread": float(v.max() - v.min()),
            "n": int(len(v)), "values": [float(x) for x in v]}


def verdict(delta, lo, hi, spread_arm, spread_base):
    thr = max(spread_arm, spread_base)
    exceeds, excludes = abs(delta) > thr, not (lo <= 0.0 <= hi)
    return {"threshold": thr, "exceeds_seed_spread": bool(exceeds), "ci_excludes_0": bool(excludes),
            "counts": bool(exceeds and excludes)}


def compare_level(runs, level, baseline, n_boot, seed, strat_col):
    """Rows (list of dicts) for one level (h1 / h2).

    The delta of an arm against the baseline is paired by seed: the mean over the seeds BOTH have. The bootstrap uses the
    same seeds: for every arm-baseline comparison the per-document bits of the arm and of the baseline are averaged over the
    shared seeds only, and the same resampled documents serve both. (Averaging each over all its own seeds would put a
    seed-mean difference into the interval that the delta does not contain.)"""
    by_arm = {}
    for r in runs:
        by_arm.setdefault(r.arm, {})[r.seed] = getattr(r, level)
    arms = sorted(by_arm)
    first = by_arm[baseline][min(by_arm[baseline])]
    ref_ids = first["doc_id"].tolist()
    for a in arms:
        for d in by_arm[a].values():
            if d["doc_id"].tolist() != ref_ids:
                raise ValueError(f"{level}: documents of arm {a} differ from the baseline's")
    shared = {a: sorted(set(by_arm[a]) & set(by_arm[baseline])) for a in arms if a != baseline}
    groups = groups_for(level, first)
    strata_names = sorted({s for _, _, names, _ in groups for s in names})
    strata = {}

    def mean_bits(arm, seeds, sel):
        return np.mean([by_arm[arm][k]["bits"].to_numpy() for k in seeds], axis=0)[sel]

    for s in strata_names:
        sel = (first[strat_col] == s).to_numpy()
        arm_bits = {}
        for a, seeds in shared.items():
            if seeds:
                arm_bits[a] = mean_bits(a, seeds, sel)
                arm_bits[f"{baseline}|shared with {a}"] = mean_bits(baseline, seeds, sel)
        arm_bits[baseline] = mean_bits(baseline, sorted(by_arm[baseline]), sel)  # all baseline seeds (no delta uses it)
        strata[s] = (first["bytes"].to_numpy()[sel].astype(float), arm_bits)
    sums = bootstrap_sums(strata, n_boot, seed)
    rows = []
    for kind, name, names, agg in groups:
        per_run = {a: {k: group_value(by_arm[a][k], strat_col, names, "pooled" if agg == "pooled" else "mean")
                       for k in by_arm[a]} for a in arms}
        base_stats = seed_stats(list(per_run[baseline].values()))
        for a in arms:
            st = seed_stats(list(per_run[a].values()))
            row = {"level": level, "kind": kind, "name": name, "arm": a, "n_seeds": st["n"], "bpb_mean": st["mean"],
                   "bpb_half_range": st["half_range"], "bpb_by_seed": json.dumps(dict(sorted(per_run[a].items())))}
            if a != baseline and shared[a]:
                common = shared[a]
                d = float(np.mean([per_run[a][k] - per_run[baseline][k] for k in common]))
                boot = boot_group(sums, names, a, agg) - boot_group(sums, names, f"{baseline}|shared with {a}", agg)
                lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
                row.update({"delta_vs_base": d, "delta_ci_lo": lo, "delta_ci_hi": hi, "paired_seeds": len(common),
                            "spread_arm": st["spread"], "spread_base": base_stats["spread"],
                            **verdict(d, lo, hi, st["spread"], base_stats["spread"])})
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------------- fit
def design(runs, lanes=LANES, floor=1e-6):
    W = np.array([[max(r.lanes[l], floor) for l in lanes] for r in runs])
    vary = [i for i in range(len(lanes)) if np.ptp(W[:, i]) > 1e-12]
    return W, vary


def fit_targets(runs):
    """{target: (y per run, lane)}: the 15 H1 slices, and the H2 code-adjacent lane when every run has it."""
    t = {s: ([group_value(r.h1, "slice", [s]) for r in runs], SLICE_LANE[s]) for s in H1_SLICES if all(s in set(r.h1["slice"]) for r in runs)}
    if all(r.h2 is not None and "code-adjacent" in set(r.h2["lane"]) for r in runs):
        t[H2_CADJ] = ([group_value(r.h2, "lane", ["code-adjacent"]) for r in runs], "code-adjacent")
    return t


def lack_of_fit(y, mix_id, res, n_params, rank):
    """Between-mix residual against within-mix seed variance.

    SS_pure_error = sum over mixes of the squared deviations of the seeds from their mix mean (df = runs - distinct mixes);
    SS_lack_of_fit = SS_residual - SS_pure_error (df = distinct mixes - rank). F = (SS_lof / df_lof) / (SS_pe / df_pe).
    Not testable (None) when df_lof <= 0 (the fit is exactly determined by the distinct mixes) or df_pe <= 0 (no repeated seeds)."""
    y, mix_id = np.asarray(y), np.asarray(mix_id)
    n_mix = len(set(mix_id.tolist()))
    ss_pe = float(sum(((y[mix_id == m] - y[mix_id == m].mean()) ** 2).sum() for m in set(mix_id.tolist())))
    ss_res = float((res ** 2).sum())
    df_lof, df_pe = n_mix - rank, len(y) - n_mix
    out = {"ss_pure_error": ss_pe, "df_pure_error": int(df_pe), "ss_lack_of_fit": max(ss_res - ss_pe, 0.0), "df_lack_of_fit": int(df_lof),
           "F": None, "p_value": None, "testable": bool(df_lof > 0 and df_pe > 0 and ss_pe > 0)}
    if out["testable"]:
        out["F"] = float((out["ss_lack_of_fit"] / df_lof) / (ss_pe / df_pe))
        try:
            from scipy.stats import f as f_dist  # noqa: PLC0415
            out["p_value"] = float(f_dist.sf(out["F"], df_lof, df_pe))
        except ImportError:  # pragma: no cover
            pass
    return out


def fit_runs_of(runs):
    """The runs the fit, the best mix and the tried ranges use: not the per-document-weights runs (`Run.in_fit` False)."""
    return [r for r in runs if getattr(r, "in_fit", True)]


def n_distinct_mixes(runs):
    return len({tuple(np.round([r.lanes[l] for l in LANES], 9)) for r in runs})


def fit_slices(runs, lanes=LANES):
    """Per target: bpb = alpha + sum_l beta_l ln w_l over the runs of the plain mixes (lanes with a constant weight are folded into alpha).
    Per-document-weights runs (`in_fit` False) are left out: they carry their mix's lane weights, so they would count as extra seeds of it.

    lstsq gives the minimum-norm solution when there are fewer distinct mixes than parameters."""
    runs = fit_runs_of(runs)
    if not runs:
        raise SystemExit("no run of a plain mix to fit (every run has per-document weights)")
    W, vary = design(runs, lanes)
    X = np.column_stack([np.ones(len(runs))] + [np.log(W[:, i]) for i in vary])
    rank = int(np.linalg.matrix_rank(X))
    keys = [tuple(np.round(w, 9)) for w in W]
    mix_id = [sorted(set(keys)).index(k) for k in keys]
    n_mix = len(set(mix_id))
    fits, targets = {}, fit_targets(runs)
    for s, (yl, lane) in targets.items():
        y = np.array(yl)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        fits[s] = {"alpha": float(coef[0]), "beta": {lanes[i]: float(c) for i, c in zip(vary, coef[1:])}, "lane": lane,
                   "residual_rms": float(np.sqrt((res ** 2).mean())), "lack_of_fit": lack_of_fit(y, mix_id, res, X.shape[1], rank)}
    return {"slices": fits, "lanes_fitted": [lanes[i] for i in vary], "lanes_constant": [l for j, l in enumerate(lanes) if j not in vary],
            "n_runs": len(runs), "n_distinct_mixes": n_mix, "n_params": X.shape[1], "design_rank": rank,
            "exactly_determined_or_less": bool(n_mix <= X.shape[1]), "includes_h2_code_adjacent": H2_CADJ in fits}


def objective_lanes(fit, objective=None):
    """Normalised lane weights of the objective: `objective` (lane: weight) if given, else equal over the lanes that have a fit."""
    have = sorted({f["lane"] for f in fit["slices"].values()})
    obj = {l: float(w) for l, w in (objective or {l: 1.0 for l in have}).items() if l in have and w > 0}
    tot = sum(obj.values())
    return {l: w / tot for l, w in obj.items()}


def lane_objective(fit, objective=None):
    """alpha_total and per-lane beta_total of the objective = weighted mean over its lanes of the predicted lane bpb."""
    obj = objective_lanes(fit, objective)
    alpha, beta = 0.0, {}
    for lane, wl in obj.items():
        names = [t for t, f in fit["slices"].items() if f["lane"] == lane]
        for t in names:
            c = wl / len(names)  # indic: mean of its slices; the other lanes have one target
            alpha += c * fit["slices"][t]["alpha"]
            for l, b in fit["slices"][t]["beta"].items():
                beta[l] = beta.get(l, 0.0) + c * b
    return alpha, beta


def minimise_logsum(beta, lo, hi, total):
    """argmin sum_l beta_l ln w_l  s.t. sum w = total, lo_l <= w_l <= hi_l. Exact.

    Lanes with beta < 0 (more weight helps, a convex cost) and the others (beta >= 0, a concave cost).
    * The helpers can take all the weight to distribute (sum of hi - lo >= what is left after the floors): any weight on a
      non-helper beyond its floor could move to a helper below its cap and improve, so the non-helpers sit at their floors and the helpers
      are water-filled on the KKT conditions: w_l = clip(-beta_l / lam, lo, hi), lam found by bisection.
    * They cannot: every helper is at its cap (same exchange argument) and the leftover goes to the non-helpers. Their cost
      beta ln((lo + d) / lo) is concave in the weight d added to a lane and differs by lane, so ordering the lanes by beta alone is wrong. A concave
      function on a box with a sum constraint is minimised at a vertex: every lane at its floor or its cap except at most one,
      which takes the remainder. All such vertices are enumerated (at most 5 x 2^4 = 80) and the best one is taken."""
    names = list(beta)
    w = {l: lo[l] for l in names}
    if sum(lo.values()) > total + 1e-12:
        raise ValueError("the floors exceed the weight to distribute")
    helpers = [l for l in names if beta[l] < 0]
    left = total - sum(lo.values())
    if helpers and sum(hi[l] - lo[l] for l in helpers) >= left - 1e-12:
        a, b = 1e-12, 1e12

        def used(lam):
            return sum(min(max(-beta[l] / lam, lo[l]), hi[l]) - lo[l] for l in helpers)
        for _ in range(300):  # used() decreases in lam
            mid = np.sqrt(a * b)
            a, b = (mid, b) if used(mid) > left else (a, mid)
        lam = np.sqrt(a * b)
        for l in helpers:
            w[l] = min(max(-beta[l] / lam, lo[l]), hi[l])
        return w
    for l in helpers:
        w[l] = hi[l]
    left -= sum(hi[l] - lo[l] for l in helpers)
    others = [l for l in names if l not in helpers]
    room = {l: hi[l] - lo[l] for l in others}
    if not others:
        if left > 1e-9:
            raise ValueError("the caps leave no way to place all the weight")
        return w

    def cost(add):
        return sum(beta[l] * np.log((lo[l] + d) / lo[l]) for l, d in add.items() if beta[l] != 0 and d > 0)
    best = None
    for free in others:
        rest = [l for l in others if l != free]
        for k in range(len(rest) + 1):
            for at_cap in itertools.combinations(rest, k):
                rem = left - sum(room[l] for l in at_cap)
                if rem < -1e-12 or rem > room[free] + 1e-12:
                    continue
                add = {l: (room[l] if l in at_cap else 0.0) for l in rest}
                add[free] = min(max(rem, 0.0), room[free])
                c = cost(add)
                if best is None or c < best[0] - 1e-15:
                    best = (c, add)
    if best is None or abs(sum(best[1].values()) - left) > 1e-9:
        raise ValueError("the caps leave no way to place all the weight")
    for l, d in best[1].items():
        w[l] = lo[l] + d
    return w


def best_mix(fit, floor=0.02, fixed=None, caps=None, objective=None, tried=None):
    """Minimiser of the objective with sum w = 1, Indic (`fixed`) held, every free lane in [lo, hi].

    lo = floor, hi = the cap (1 if none); with `tried` ({lane: (lowest, highest) weight tried}) the range is cut to
    [max(floor, lowest tried), min(highest tried, cap)]."""
    fixed = fixed or {"indic": 0.08}
    caps = caps or {}
    alpha, beta_all = lane_objective(fit, objective)
    free = [l for l in LANES if l not in fixed]
    beta = {l: beta_all.get(l, 0.0) for l in free}
    lo = {l: max(floor, tried[l][0]) if tried else floor for l in free}
    hi = {l: min(1.0, caps.get(l, 1.0), tried[l][1] if tried else 1.0) for l in free}
    bad = [l for l in free if lo[l] > hi[l] + 1e-12]
    if bad:
        raise ValueError(f"empty weight range for {bad}: lo {[lo[l] for l in bad]} > hi {[hi[l] for l in bad]}")
    w = minimise_logsum(beta, lo, hi, 1.0 - sum(fixed.values()))
    w.update(fixed)
    return {"weights": {l: float(w[l]) for l in LANES}, "predicted_objective_bpb": predict_objective(fit, w, objective),
            "predicted_lane_bpb": predict_lanes(fit, w), "range_used": {l: [lo[l], hi[l]] for l in free}}


def predict_slice(fit, s, w):
    f = fit["slices"][s]
    return f["alpha"] + sum(b * np.log(max(w[l], 1e-6)) for l, b in f["beta"].items())


def predict_lanes(fit, w):
    lanes = sorted({f["lane"] for f in fit["slices"].values()})
    return {lane: float(np.mean([predict_slice(fit, t, w) for t, f in fit["slices"].items() if f["lane"] == lane])) for lane in lanes}


def predict_objective(fit, w, objective=None):
    obj = objective_lanes(fit, objective)
    lanes = predict_lanes(fit, w)
    return float(sum(obj[l] * lanes[l] for l in obj))


# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--baseline", default="B0")
    p.add_argument("--out", required=True)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261130, help="bootstrap seed")
    p.add_argument("--caps", default=str(DEFAULT_CAPS), help="yaml: floor, fixed (lane: weight), caps (lane: max weight), objective (lane: weight); default weights/caps.yaml")
    p.add_argument("--no-caps", action="store_true", help="ignore the caps yaml (floor 0.02, Indic 0.08, no supply caps)")
    p.add_argument("--weights-dir", default=None)
    p.add_argument("--no-h2-bootstrap", action="store_true", help="skip the bootstrap over validation documents (slow for big shards)")
    a = p.parse_args(argv)

    runs = load_runs(a.runs_dir, a.weights_dir)
    if a.baseline not in {r.arm for r in runs}:
        raise SystemExit(f"baseline arm {a.baseline} has no runs")
    check_same_docs(runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = compare_level(runs, "h1", a.baseline, a.bootstrap, a.seed, "slice")
    if all(r.h2 is not None for r in runs) and not a.no_h2_bootstrap:
        rows += compare_level(runs, "h2", a.baseline, a.bootstrap, a.seed, "pack")
    pd.DataFrame(rows).to_csv(out / "analysis_summary.csv", index=False)

    fit_runs = fit_runs_of(runs)
    excluded = sorted({(r.arm, r.seed) for r in runs if not r.in_fit})
    if excluded:
        print(f"excluded from the fit, the best mix and the tried ranges (per-document-weights runs; still compared against {a.baseline}): "
              + ", ".join(f"{arm} s{sd}" for arm, sd in excluded))
    if not fit_runs:
        raise SystemExit("no run of a plain mix: nothing to fit")
    if a.baseline not in {r.arm for r in fit_runs}:
        print(f"WARNING: baseline {a.baseline} is itself a per-document-weights arm and is not in the fit", file=sys.stderr)
    n_mix = n_distinct_mixes(fit_runs)
    if n_mix < 2:
        print(f"WARNING: only {n_mix} distinct mix in {a.runs_dir}: no delta between mixes, and the fit / best mix below are not meaningful", file=sys.stderr)
    res = {"baseline": a.baseline, "arms": sorted({r.arm for r in runs}), "seeds": sorted({r.seed for r in runs}),
           "bootstrap": a.bootstrap, "rows": rows,
           "excluded_from_fit": [{"arm": arm, "seed": sd} for arm, sd in excluded]}
    cfg = yaml.safe_load(Path(a.caps).read_text()) if (a.caps and not a.no_caps) else {}
    fit = fit_slices(fit_runs)
    res["fit"] = fit
    floor = float(cfg.get("floor", 0.02))
    fixed = cfg.get("fixed") or {"indic": 0.08}
    caps = cfg.get("caps") or {}
    objective = cfg.get("objective")
    tried = {l: [min(r.lanes[l] for r in fit_runs), max(r.lanes[l] for r in fit_runs)] for l in LANES}
    res["tried_weight_range"] = tried
    res["supply_caps"] = caps
    obj = objective_lanes(fit, objective)
    res["objective"] = {
        "definition": "weighted mean over lanes of the predicted lane bpb (fit: bpb = alpha + sum_l beta_l ln w_l); lane bpb: english, code, "
                      "math, science = H1 slices (heldout_v1), indic = mean of its 11 H1 slices, code-adjacent = H2 validation shards "
                      "(pooled over its packs; heldout_v1 has no code-adjacent slice)",
        "lane_weights": obj, "includes_h2_code_adjacent": "code-adjacent" in obj}
    if "code-adjacent" not in obj:
        print("WARNING: code-adjacent is not in the objective (no H2 scores for every run, or the objective excludes it)", file=sys.stderr)
    res["best_mix"] = {
        "main_in_tried_range": {"label": "main answer: each free lane held to the range of weights actually tried and to the supply caps",
                                **best_mix(fit, floor, fixed, caps, objective, tried)},
        "extrapolated": {"label": "EXTRAPOLATED, not supported by the data: lanes may go from the floor to the cap, outside the tried range",
                         **best_mix(fit, floor, fixed, caps, objective, None)}}
    for v in res["best_mix"].values():
        v["outside_tried_range"] = [l for l in LANES if not tried[l][0] - 1e-9 <= v["weights"][l] <= tried[l][1] + 1e-9]
    res["fit_prediction_for_baseline"] = predict_objective(fit, next(r.lanes for r in runs if r.arm == a.baseline), objective)
    (out / "analysis.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out}/analysis_summary.csv and analysis.json ({len(rows)} rows)")
    print("objective:", {k: round(x, 3) for k, x in obj.items()})
    for name, v in res["best_mix"].items():
        print(name, {k: round(x, 4) for k, x in v["weights"].items()}, "predicted", round(v["predicted_objective_bpb"], 4),
              "outside tried range:", v["outside_tried_range"])
    return res


if __name__ == "__main__":
    main()
