"""Independent bootstrap check of D6's 16 proxy runs (Team 1, Lab 5).

Reads only the per-document scores of the release `d6-v1` (sourav-dhar/era-v5-lab):
    <runs>/<arm>/s<seed>/h1_docs.csv       doc_id, slice, bits, bytes, tokens       (heldout_v1)
    <runs>/<arm>/s<seed>/h2_docs.csv.gz    pack, lane, shard_id, doc_id, bits, bytes, tokens (validation shards)
and the mix weights in mixes_d6_v1.json. It does not import or read the D6 analysis code (#1046), so its
numbers are a second, separate computation.

What it computes:
  1. bpb of every target and run: sum bits / sum bytes (indic_mean = mean of the 11 Indic slice bpbs).
  2. Seed-paired deltas vs B0 (mean of the 2 seeds) with a paired document bootstrap: resample documents
     within each stratum (H1: slice, H2: pack), the same documents for every run.
  3. The decision rule of d6_mix_v1.md section 2 (* and dagger flags).
  4. The log-weight fit per target (OLS, SEs, lack-of-fit F from the seed replicates).
  5. The best mix of the 5-lane objective, and its uncertainty by a NONPARAMETRIC bootstrap: refit and
     re-optimise on document resamples (a) documents only, (b) documents and seeds. The D6 note uses a
     parametric bootstrap of the fit, so this is a different method on the same question.

Dependency: --reference reads d6_mix_v1.md from PR #1046 (still open when this was written), at its head fe602aeb
(sourav-dhar/era-v5-lab); W1's weights and predicted change are parsed from it. Without --reference the check still runs,
but compares nothing.

Usage (from the repo root):
    python teams/01-data-a/mix/check/d6_bootstrap_check.py --runs <dir with arm folders> --out <dir> \
        [--reference <d6_mix_v1.md>] [--resamples 10000] [--fit-resamples 2000] [--seed 20261130]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIT_LANES = ["english", "code", "code-adjacent", "math", "science"]
H1_LANE_SLICES = {"en", "code", "math", "sci"}
H1_TARGETS = ["en", "code", "math", "sci", "indic", "indic_mean", "pooled"]
H2_TARGETS = ["english", "code", "code-adjacent", "math", "science", "indic", "pooled"]
FIT_TARGETS = [("h1", "en"), ("h1", "code"), ("h1", "math"), ("h1", "sci"), ("h1", "indic_mean"),
               ("h2", "code-adjacent"), ("h2", "english"), ("h2", "code"), ("h2", "math"), ("h2", "science"),
               ("h2", "indic")]


# ---------------------------------------------------------------- loading

def load_mixes(path=HERE / "mixes_d6_v1.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class EvalSet:
    """One held-out set over all runs: bits (runs x docs), bytes (docs), stratum id per doc."""

    def __init__(self, name, frames, stratum_col, target_col):
        first = frames[0]
        for f in frames[1:]:
            if not (f["doc_id"].equals(first["doc_id"]) and f["bytes"].equals(first["bytes"])
                    and f[stratum_col].equals(first[stratum_col])):
                raise ValueError(f"{name}: documents, bytes or strata differ between runs")
        if (first["bytes"] <= 0).any() or not first["doc_id"].is_unique:
            raise ValueError(f"{name}: non-positive bytes or repeated doc_id")
        self.name = name
        self.doc_sha256 = hashlib.sha256("\n".join(first["doc_id"]).encode()).hexdigest()
        self.bits = np.stack([f["bits"].to_numpy(float) for f in frames])
        self.bytes = first["bytes"].to_numpy(float)
        self.strata = sorted(first[stratum_col].unique())
        self.stratum_of = first[stratum_col].map({s: i for i, s in enumerate(self.strata)}).to_numpy()
        # target label of every stratum (H1: the slice itself; H2: the lane of the pack)
        lab = first.groupby(stratum_col)[target_col].first()
        self.stratum_target = [lab[s] for s in self.strata]
        self.index = [np.flatnonzero(self.stratum_of == k) for k in range(len(self.strata))]

    def stratum_sums(self):
        """Point estimate: bits (runs x K) and bytes (K) per stratum."""
        K = len(self.strata)
        sb = np.stack([self.bits[:, ix].sum(1) for ix in self.index], axis=1)
        sy = np.array([self.bytes[ix].sum() for ix in self.index])
        assert sb.shape[1] == K
        return sb, sy

    def resampled_sums(self, rng, n, chunk=500):
        """Paired document bootstrap within each stratum: bits (n x runs x K), bytes (n x K)."""
        R, K = self.bits.shape[0], len(self.strata)
        out_b = np.empty((n, R, K))
        out_y = np.empty((n, K))
        for k, ix in enumerate(self.index):
            m = len(ix)
            bits_k, bytes_k = self.bits[:, ix], self.bytes[ix]
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                counts = rng.multinomial(m, np.full(m, 1.0 / m), size=e - s).astype(float)
                out_b[s:e, :, k] = counts @ bits_k.T
                out_y[s:e, k] = counts @ bytes_k
        return out_b, out_y


def load_runs(runs_dir, arms, seeds):
    runs_dir = Path(runs_dir)
    keys, h1, h2 = [], [], []
    for a in arms:
        for s in seeds:
            d = runs_dir / a / f"s{s}"
            h1.append(pd.read_csv(d / "h1_docs.csv"))
            h2.append(pd.read_csv(d / "h2_docs.csv.gz"))
            keys.append((a, s))
    return keys, EvalSet("H1", h1, "slice", "slice"), EvalSet("H2", h2, "pack", "lane")


# ---------------------------------------------------------------- targets from stratum sums

def h1_targets(es, sb, sy):
    """sb (..., runs, K), sy (..., K) -> dict target -> (..., runs)."""
    names = es.strata
    idx = {n: i for i, n in enumerate(names)}
    indic = [i for i, n in enumerate(names) if n not in H1_LANE_SLICES]
    out = {}
    for t in ("en", "code", "math", "sci"):
        k = idx[t]
        out[t] = sb[..., k] / sy[..., None, k]
    out["indic"] = sb[..., indic].sum(-1) / sy[..., indic].sum(-1)[..., None]
    out["indic_mean"] = (sb[..., indic] / sy[..., None, indic]).mean(-1)
    out["pooled"] = sb.sum(-1) / sy.sum(-1)[..., None]
    return out


def h2_targets(es, sb, sy):
    out = {}
    lanes = np.array(es.stratum_target)
    for t in H2_TARGETS:
        cols = np.arange(len(lanes)) if t == "pooled" else np.flatnonzero(lanes == t)
        out[t] = sb[..., cols].sum(-1) / sy[..., cols].sum(-1)[..., None]
    return out


# ---------------------------------------------------------------- deltas and the decision rule

def paired_deltas(values, keys, arms, seeds, base="B0"):
    """values (..., runs) -> dict arm -> (...,) mean over seeds of (arm - base) at the same seed."""
    pos = {k: i for i, k in enumerate(keys)}
    out = {}
    for a in arms:
        if a == base:
            continue
        diffs = [values[..., pos[(a, s)]] - values[..., pos[(base, s)]] for s in seeds]
        out[a] = np.mean(diffs, axis=0)
    return out


def seed_range(values, keys, arm, seeds):
    pos = {k: i for i, k in enumerate(keys)}
    v = [values[pos[(arm, s)]] for s in seeds]
    return max(v) - min(v)


def flag(delta, lo, hi, threshold):
    excludes0 = lo > 0 or hi < 0
    if excludes0 and abs(delta) > threshold:
        return "*"
    return "†" if excludes0 else ""


# ---------------------------------------------------------------- fit and best mix

def design(mixes, keys):
    return np.array([[1.0] + [math.log(mixes["arms"][a][l]) for l in FIT_LANES] for a, _ in keys])


def ols(X, y):
    """y (n,) or (n, B). Returns beta, se, resid df, rss."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = X.shape[0] - X.shape[1]
    rss = (resid ** 2).sum(0)
    cov = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.outer(np.diag(cov), np.atleast_1d(rss / df))).squeeze()
    return beta, se, df, rss


def lack_of_fit(X, y, groups):
    beta, se, df, rss = ols(X, y)
    pe = sum(((y[g] - y[g].mean()) ** 2).sum() for g in groups)
    df_pe = sum(len(g) - 1 for g in groups)
    df_lof = df - df_pe
    lof = rss - pe
    F = (lof / df_lof) / (pe / df_pe)
    from scipy import stats
    return F, df_lof, df_pe, float(stats.f.sf(F, df_lof, df_pe))


def search_bounds(mixes):
    arms = mixes["arms"].values()
    s = mixes["search"]
    lo = np.array([max(s["floor"], min(a[l] for a in arms)) for l in FIT_LANES])
    hi = np.array([min(s["caps"].get(l, 1.0), max(a[l] for a in arms)) for l in FIT_LANES])
    total = 1.0 - sum(s["fixed"].values())
    return lo, hi, total


def best_mix(c, lo, hi, total):
    """Minimise sum_l c_l ln w_l, sum w = total, lo <= w <= hi (exact KKT solution).

    For c_l < 0 the term is convex and w_l = clip(-c_l / lam, lo, hi); for c_l >= 0 the term only grows
    with w_l, so w_l sits at its lower bound unless the budget forces more (then the cheapest such lanes rise).
    """
    neg = c < 0
    w = lo.copy()
    if neg.any():
        def fill(lam):
            v = lo.copy()
            v[neg] = np.clip(-c[neg] / lam, lo[neg], hi[neg])
            return v
        a, b = 1e-12, 1e6
        if fill(a).sum() < total:          # negative lanes all at their caps: rest must go elsewhere
            w = fill(a)
        else:
            for _ in range(200):
                m = math.sqrt(a * b)
                if fill(m).sum() > total:
                    a = m
                else:
                    b = m
            w = fill(b)
    rest = total - w.sum()
    if rest > 1e-12:
        # The negative lanes are all at their caps, so the rest goes to lanes whose term is concave
        # (c >= 0). A concave minimum over a box and a budget is at a vertex: fill lanes to their caps in
        # some order, the last one partly. Try every order (at most 5! = 120) and keep the best.
        from itertools import permutations
        pos = [l for l in range(len(c)) if not neg[l]]
        best_w, best_f = None, math.inf
        for order in permutations(pos):
            v, r = w.copy(), rest
            for l in order:
                add = min(r, hi[l] - v[l])
                v[l] += add
                r -= add
            f = float(np.sum(c * np.log(v)))
            if r <= 1e-12 and f < best_f:
                best_w, best_f = v, f
        w = best_w if best_w is not None else w
    return w


def objective_coef(betas_by_target):
    """Equal-weight 5-lane objective: mean over its targets of the lane betas (intercept dropped)."""
    return np.mean([betas_by_target[t][1:] for t in betas_by_target], axis=0)


def gain(c, w, w0):
    return float(np.sum(c * (np.log(w) - np.log(w0))))


# ---------------------------------------------------------------- reference tables (d6_mix_v1.md)

NUM = r"[+-]?\d+\.\d+"


def parse_reference(md_text):
    """Pull the 4 lane tables, the fit table and W1 from d6_mix_v1.md. Returns nested dicts."""
    ref = {"h1_mean": {}, "h1_delta": {}, "h2_mean": {}, "h2_delta": {}, "fit": {}}
    sections = [("h1_mean", "**H1 (heldout_v1), mean bpb**"), ("h1_delta", "**H1, delta vs B0"),
                ("h2_mean", "**H2 (validation shards), mean bpb**"), ("h2_delta", "**H2, delta vs B0**"),
                ("fit", "## 5. The fit")]
    for key, head in sections:
        start = md_text.index(head)
        lines = md_text[start:].splitlines()
        rows, header = [], None
        for ln in lines[1:]:
            if ln.startswith("|"):
                cells = [c.strip() for c in ln.strip("|").split("|")]
                if header is None:
                    header = cells
                elif not set(cells[0]) <= set("-: "):
                    rows.append(cells)
            elif rows:
                break
        for cells in rows:
            name = cells[0]
            if key.endswith("_mean"):
                ref[key][name] = {arm: tuple(float(x) for x in re.findall(NUM, v))
                                  for arm, v in zip(header[1:], cells[1:])}
            elif key.endswith("_delta"):
                d = {"B0 range": float(cells[1])}
                for arm, v in zip(header[2:], cells[2:]):
                    nums = [float(x) for x in re.findall(NUM, v)]
                    d[arm] = (nums[0], nums[1], nums[2], "*" if "*" in v else ("†" if "†" in v else ""))
                ref[key][name] = d
            else:
                nums = [float(x) for x in re.findall(NUM, " ".join(cells[1:]))]
                # alpha, (beta, se) x5, seed SD, resid SD, F, p
                ref[key][name] = {"alpha": nums[0], "beta": nums[1:11:2], "se": nums[2:11:2],
                                  "F": nums[13], "p": nums[14]}
    # W1's weights: the W1 row of the mixes table in section 3 ("| mix | what it moves | english | code | ...").
    sec3 = md_text[md_text.index("## 3. The mixes"):]
    header = next(ln for ln in sec3.splitlines() if ln.startswith("| mix |"))
    cols = [c.strip() for c in header.strip("|").split("|")]
    w1row = next(ln for ln in sec3.splitlines() if ln.startswith("| W1 |"))
    cells = [c.strip() for c in w1row.strip("|").split("|")]
    ref["w1_weights"] = {l: float(cells[cols.index(l)]) for l in FIT_LANES}
    # W1's predicted change vs B0: the objective row of the table in section 6.
    m = re.search(r"\| \*\*objective \(mean of 5 lanes\)\*\* \| \*\*([+-]?\d+\.\d+)\*\* \|", md_text)
    ref["w1_gain"] = float(m.group(1))
    return ref


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reference", help="d6_mix_v1.md, to compare every number with")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--fit-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261130)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mixes = load_mixes()
    arms, seeds = list(mixes["arms"]), mixes["seeds"]
    keys, H1, H2 = load_runs(args.runs, arms, seeds)
    rng = np.random.default_rng(args.seed)
    log = [f"runs: {len(keys)}; H1 docs {H1.bits.shape[1]} (sha256 {H1.doc_sha256[:12]}), "
           f"H2 docs {H2.bits.shape[1]} (sha256 {H2.doc_sha256[:12]}); bootstrap seed {args.seed}"]

    # 1. point values
    pt = {"h1": h1_targets(H1, *H1.stratum_sums()), "h2": h2_targets(H2, *H2.stratum_sums())}
    rows = []
    for h, tg in pt.items():
        for t, v in tg.items():
            for (a, s), x in zip(keys, v):
                rows.append({"set": h, "target": t, "arm": a, "seed": s, "bpb": x})
    pd.DataFrame(rows).to_csv(out / "bpb_by_run.csv", index=False)

    # 2-3. paired bootstrap deltas and flags
    bs = {"h1": h1_targets(H1, *H1.resampled_sums(rng, args.resamples)),
          "h2": h2_targets(H2, *H2.resampled_sums(rng, args.resamples))}
    rows = []
    for h in ("h1", "h2"):
        for t in pt[h]:
            d_pt = paired_deltas(pt[h][t], keys, arms, seeds)
            d_bs = paired_deltas(bs[h][t], keys, arms, seeds)
            b0r = seed_range(pt[h][t], keys, "B0", seeds)
            for a in d_pt:
                lo, hi = np.percentile(d_bs[a], [2.5, 97.5])
                thr = max(b0r, seed_range(pt[h][t], keys, a, seeds))
                rows.append({"set": h, "target": t, "arm": a, "delta": d_pt[a], "lo": lo, "hi": hi,
                             "b0_range": b0r, "threshold": thr, "flag": flag(d_pt[a], lo, hi, thr)})
    deltas = pd.DataFrame(rows)
    deltas.to_csv(out / "paired_deltas.csv", index=False)

    # 4. fit
    X = design(mixes, keys)
    mix_groups = [np.array([i for i, (a, _) in enumerate(keys) if a == arm]) for arm in arms]
    fit_rows, betas = [], {}
    for h, t in FIT_TARGETS:
        y = pt[h][t]
        beta, se, df, rss = ols(X, y)
        F, d1, d2, pval = lack_of_fit(X, y, mix_groups)
        betas[(h, t)] = beta
        fit_rows.append({"set": h, "target": t, "alpha": beta[0],
                         **{f"beta_{l}": b for l, b in zip(FIT_LANES, beta[1:])},
                         **{f"se_{l}": s for l, s in zip(FIT_LANES, se[1:])},
                         "resid_sd": math.sqrt(rss / df), "F": F, "df": f"({d1},{d2})", "p": pval})
    pd.DataFrame(fit_rows).to_csv(out / "fit.csv", index=False)

    # 5. best mix and its nonparametric uncertainty
    obj = [tuple(mixes["objective"][l].split(":")) for l in FIT_LANES]
    lo_b, hi_b, total = search_bounds(mixes)
    w0 = np.array([mixes["arms"]["B0"][l] for l in FIT_LANES])
    w1 = np.array([mixes["W1"][l] for l in FIT_LANES])
    c = objective_coef({k: betas[k] for k in obj})
    w_star = best_mix(c, lo_b, hi_b, total)
    point = {"weights": dict(zip(FIT_LANES, w_star.round(4))), "gain_best": gain(c, w_star, w0),
             "gain_W1": gain(c, w1, w0)}

    # resampled fits: (a) documents only, (b) documents and seeds (seed drawn with replacement per arm)
    nf = min(args.fit_resamples, args.resamples)
    Yb = np.stack([bs[h][t][:nf] for h, t in obj], axis=0)          # 5 x nf x runs
    pinv = np.linalg.pinv(X)
    res = {}
    for mode in ("documents", "documents+seeds"):
        W, G, G1 = [], [], []
        for b in range(nf):
            rows_idx = np.arange(len(keys))
            if mode == "documents+seeds":
                rows_idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in mix_groups])
            Xb = X[rows_idx]
            pb = pinv if mode == "documents" else np.linalg.pinv(Xb)
            cb = np.mean([(pb @ Yb[j, b, rows_idx])[1:] for j in range(len(obj))], axis=0)
            wb = best_mix(cb, lo_b, hi_b, total)
            W.append(wb); G.append(gain(cb, wb, w0)); G1.append(gain(cb, w1, w0))
        W, G, G1 = np.array(W), np.array(G), np.array(G1)
        res[mode] = {"weights_2.5_50_97.5": {l: list(np.percentile(W[:, i], [2.5, 50, 97.5]).round(4))
                                             for i, l in enumerate(FIT_LANES)},
                     "gain_best_ci": list(np.percentile(G, [2.5, 97.5])),
                     "gain_W1_ci": list(np.percentile(G1, [2.5, 97.5])),
                     "P_gain_W1_below_0": float((G1 < 0).mean())}
    best = {"point": point, "bootstrap": res, "fit_resamples": nf, "bounds": {
        "lo": dict(zip(FIT_LANES, lo_b)), "hi": dict(zip(FIT_LANES, hi_b)), "total": total}}
    (out / "best_mix.json").write_text(json.dumps(best, indent=2, default=float), encoding="utf-8")

    # comparison with the D6 note
    report = [f"# D6 independent bootstrap check", "", *log, ""]
    if args.reference:
        report += compare(parse_reference(Path(args.reference).read_text(encoding="utf-8")),
                          pt, deltas, fit_rows, best, keys, seeds)
    (out / "check_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0


H1_NAME = {"en": "en", "code": "code", "math": "math", "sci": "sci", "indic": "indic (pooled)",
           "indic_mean": "indic_mean (11 slices)", "pooled": "pooled (all 15 slices)"}
H2_NAME = {t: t for t in H2_TARGETS}
H2_NAME["pooled"] = "pooled (all packs)"
FIT_NAME = {("h1", "en"): "H1 english (en)", ("h1", "code"): "H1 code", ("h1", "math"): "H1 math",
            ("h1", "sci"): "H1 science (sci)", ("h1", "indic_mean"): "H1 indic_mean (11 slices)",
            ("h2", "code-adjacent"): "H2 code-adjacent", ("h2", "english"): "H2 english", ("h2", "code"): "H2 code",
            ("h2", "math"): "H2 math", ("h2", "science"): "H2 science", ("h2", "indic"): "H2 indic"}


def compare(ref, pt, deltas, fit_rows, best, keys, seeds):
    """Compare with the D6 note. Tolerances: values printed to 4 dp -> 0.00006; bootstrap bounds 0.0006
    (two different random draws of 10,000 resamples), fit F 0.02."""
    out, n_ok, n_all, n_flags, diffs = ["## Comparison with d6_mix_v1.md", ""], 0, 0, 0, []

    def chk(what, mine, theirs, tol):
        nonlocal n_ok, n_all
        n_all += 1
        if abs(mine - theirs) <= tol:
            n_ok += 1
        else:
            diffs.append(f"| {what} | {mine:+.4f} | {theirs:+.4f} | {mine - theirs:+.4f} |")

    pos = {k: i for i, k in enumerate(keys)}
    for h, names, mean_key, d_key in (("h1", H1_NAME, "h1_mean", "h1_delta"), ("h2", H2_NAME, "h2_mean", "h2_delta")):
        for t, nm in names.items():
            for arm, (m, r) in ref[mean_key][nm].items():
                v = [pt[h][t][pos[(arm, s)]] for s in seeds]
                chk(f"{h.upper()} {t} {arm} mean", float(np.mean(v)), m, 6e-5)
                chk(f"{h.upper()} {t} {arm} seed range", max(v) - min(v), r, 6e-5)
            for arm, (d, lo, hi, fl) in ((a, v) for a, v in ref[d_key][nm].items() if a != "B0 range"):
                row = deltas[(deltas.set == h) & (deltas.target == t) & (deltas.arm == arm)].iloc[0]
                chk(f"{h.upper()} {t} {arm} delta", row.delta, d, 6e-5)
                chk(f"{h.upper()} {t} {arm} CI low", row.lo, lo, 6e-4)
                chk(f"{h.upper()} {t} {arm} CI high", row.hi, hi, 6e-4)
                n_flags += 1
                if row.flag != fl:
                    diffs.append(f"| {h.upper()} {t} {arm} flag | {row.flag or '-'} | {fl or '-'} | differs |")
    for fr in fit_rows:
        r = ref["fit"][FIT_NAME[(fr["set"], fr["target"])]]
        nm = FIT_NAME[(fr["set"], fr["target"])]
        chk(f"fit {nm} alpha", fr["alpha"], r["alpha"], 6e-5)
        for l, b, s in zip(FIT_LANES, r["beta"], r["se"]):
            chk(f"fit {nm} beta {l}", fr[f"beta_{l}"], b, 6e-5)
            chk(f"fit {nm} SE {l}", fr[f"se_{l}"], s, 6e-5)
        chk(f"fit {nm} F", fr["F"], r["F"], 0.02)
    # W1's weights and predicted change are read from the note (section 3 mixes table, section 6 objective row).
    w = best["point"]["weights"]
    for l in FIT_LANES:
        chk(f"best mix {l}", w[l], ref["w1_weights"][l], 6e-4)
    chk("predicted objective change of W1 vs B0", best["point"]["gain_W1"], ref["w1_gain"], 6e-5)
    flags_diff = sum(1 for d in diffs if d.endswith("differs |"))
    out.append(f"Numbers compared: {n_all}; within tolerance: {n_ok}; outside: {n_all - n_ok}; "
               f"decision-rule flags compared: {n_flags}; flags that differ: {flags_diff}.")
    out.append("")
    if diffs:
        out += ["| quantity | mine | D6 note | difference |", "|---|---:|---:|---:|", *diffs, ""]
    return out


if __name__ == "__main__":
    sys.exit(main())
