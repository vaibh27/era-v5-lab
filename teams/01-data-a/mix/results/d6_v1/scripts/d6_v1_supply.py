r"""D6: W1 against #959's merged supply, and a supply-constrained alternative (the lead's review of #1046, points 1 and 2).

    python teams/01-data-a/mix/results/d6_v1/scripts/d6_v1_supply.py --runs-dir <16 runs, per-document files unpacked> \
        --out teams/01-data-a/mix/results/d6_v1/analysis/supply

Supply: #959 as merged (teams/01-data-a/supply/supply_by_part.md, raw p1536 tokens, B), three tiers per lane:
  S0  the 38 packs: #959's estimate of their full-source supply (measured p1536 rates x full source sizes; not all of it staged)
  S1  S0 + new sources marked "yes" (sure to be new; B2 #974 onboards the non-Indic ones)
  S2  S1 + new sources marked "partly" (may overlap text already counted, so an upper bound; commitpack full is 0.94T of it)
Lanes as #959 maps them to D6: english = English real + synthetic, code = code + synthetic code. Post-training sets TSAI reserves
are left out. Stage 1 = 20T tokens; reads = share x 20T / supply; the rule is at most 4 reads (3 under TSAI's G6 reading).

Mixes scored with D6's own fit (analyze.py: bpb = alpha + sum_l beta_l ln w_l over the 16 runs, objective = W1's five lanes):
  B0, W1                      as run
  capped-S0/S1/S2             every lane at or under its 4-read supply cap, Indic 8%, the rest placed by the fit: EXTRAPOLATED
                              (code, code-adjacent and math caps sit below every share the runs tried)
  W1s-S2 / W1s-S1             near-feasible candidates, not feasible mixes: the best mix with every lane inside the tried range and under the tier's cap where the range allows;
                              code is held at its lowest tried share (0.10, mix Cdn), the nearest the runs come to the supply
Numbers only; no data is read except the 16 runs' per-document scores (the evidence file d6_v1_docs.tar.gz; see teams/01-data-a/mix/evidence/README.md).
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve()
MIX = HERE.parents[3]
sys.path.insert(0, str(MIX / "proxy"))
import analyze as A  # noqa: E402

T = 20000.0  # Stage 1, B tokens
READS = 4
SUPPLY_SRC = "teams/01-data-a/supply/supply_by_part.md at 110730e9 (#959 merged), sha256 b19841cd2f25ec11..."
_YES = {"english": 6.8 + 54.8, "code": 121.0 + 36.8, "code-adjacent": 20.4, "math": 34.5, "science": 83.4, "indic": 0.0}
_PARTLY = {"english": 17361.4, "code": 0.0, "code-adjacent": 1017.8, "math": 144.6, "science": 37.3, "indic": 98.6}
_S0 = {"english": 3664.0 + 1900.0, "code": 84.3, "code-adjacent": 11.0, "math": 219.4, "science": 1206.9, "indic": 144.1}
SUPPLY = {"S0": _S0, "S1": {l: _S0[l] + _YES[l] for l in _S0}, "S2": {l: _S0[l] + _YES[l] + _PARTLY[l] for l in _S0}}
# Indic per language, copied from #959's table "each language against its share of the 8%" (Data B's indic_share_v2.csv), 4 reads:
# (share of every batch, unique needed B, supply in the 38 B, reads needed now, new "partly" B, gap now B, gap with all new B).
# No language has "yes" new supply, so S1 = S0. Indic is 0.08 in every mix here, so these gaps hold for B0, W1 and W1s alike.
INDIC_LANG = {"hi": (0.0124, 62.2, 76.9, 3.2, 12.8, 0.0, 0.0), "gu": (0.0083, 41.6, 1.6, 106.4, 8.1, 40.0, 31.9),
              "bn": (0.0077, 38.3, 20.4, 7.5, 29.3, 17.9, 0.0), "ml": (0.0076, 38.2, 2.4, 64.3, 11.9, 35.8, 23.9),
              "mr": (0.0076, 38.1, 6.1, 25.0, 7.1, 32.0, 24.9), "or": (0.0076, 37.9, 0.6, 254.0, 2.0, 37.3, 35.3),
              "kn": (0.0074, 36.9, 9.4, 15.7, 5.4, 27.5, 22.1), "te": (0.0073, 36.5, 12.1, 12.1, 7.6, 24.4, 16.8),
              "ta": (0.0073, 36.3, 14.6, 10.0, 11.9, 21.7, 9.8), "sa": (0.0068, 34.2, 0.1, 2307.9, 2.5, 34.1, 31.6)}
INDIC_LANG_TOTAL = {"gap_S0_S1_B": 270.7, "gap_S2_B": 196.3}
B0 = {"english": .50, "code": .22, "code-adjacent": .05, "math": .08, "science": .07, "indic": .08}
W1 = {"english": .335, "code": .292, "code-adjacent": .100, "math": .148, "science": .045, "indic": .08}
SHORT = ("code", "code-adjacent", "math")


def caps(tier, reads=READS):
    return {l: SUPPLY[tier][l] * reads / T for l in A.LANES}


def score(fit, obj, w, tier, tried, base):
    lanes, lb = A.predict_lanes(fit, w), A.predict_lanes(fit, base)
    return {"weights": {l: round(w[l], 4) for l in A.LANES},
            "objective_delta_vs_B0": round(A.predict_objective(fit, w, obj) - A.predict_objective(fit, base, obj), 4),
            "lane_delta_vs_B0": {l: round(lanes[l] - lb[l], 3) for l in lanes},
            "outside_tried_range": [l for l in A.LANES if not tried[l][0] - 1e-9 <= w[l] <= tried[l][1] + 1e-9],
            "reads": {l: round(w[l] * T / SUPPLY[tier][l], 1) for l in A.LANES},
            "unique_still_needed_4_reads_B": {l: round(max(0.0, w[l] * T / READS - SUPPLY[tier][l]), 1) for l in A.LANES},
            "unique_still_needed_3_reads_B": {l: round(max(0.0, w[l] * T / 3 - SUPPLY[tier][l]), 1) for l in A.LANES}}


def indic_by_language():
    keys = ("share", "unique_needed_B", "supply_S0_B", "reads_S0", "new_partly_B", "gap_S0_S1_B", "gap_S2_B")
    return {lang: dict(zip(keys, v)) for lang, v in INDIC_LANG.items()}, INDIC_LANG_TOTAL


def capped(fit, obj, tier):
    """Every free lane under its 4-read cap; the short lanes below the tried range are pinned at their cap (each has beta < 0 in the
    objective, so more is better); the fit places the rest. Extrapolated."""
    c = caps(tier)
    fixed = {"indic": .08}
    for l in SHORT:
        if c[l] < 0.02:  # under analyze.py's floor: pin
            fixed[l] = c[l]
    return A.best_mix(fit, 0.02, fixed, {l: min(1.0, c[l]) for l in A.LANES if l not in fixed}, obj, None)["weights"]


def in_range(fit, obj, tier, tried):
    """Best mix inside the tried range; code at its lowest tried share; other lanes also under the tier's cap where the range allows,
    else at their lowest tried share (reported with the reads it costs)."""
    c = caps(tier)
    rng = {l: list(tried[l]) for l in A.LANES}
    fixed = {"indic": .08, "code": tried["code"][0]}
    lim = {}
    for l in ("code-adjacent", "math", "science", "english"):
        if c[l] < tried[l][0]:
            fixed[l] = tried[l][0]
        else:
            lim[l] = min(c[l], tried[l][1])
    return A.best_mix(fit, 0.02, fixed, lim, obj, rng)["weights"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    runs = [r for r in A.load_runs(a.runs_dir, weights_dir=str(MIX / "weights")) if r.seed in (1234, 1235)]
    arms = sorted({r.arm for r in runs})
    if len(runs) != 16:
        sys.exit(f"ERROR: expected the 16 runs (8 mixes x seeds 1234, 1235), found {len(runs)}: {arms}")
    obj = yaml.safe_load((MIX / "weights" / "caps_noindic.yaml").read_text())["objective"]
    fit = A.fit_slices(A.fit_runs_of(runs))
    tried = {l: [min(r.lanes[l] for r in runs), max(r.lanes[l] for r in runs)] for l in A.LANES}
    res = {"supply_source": SUPPLY_SRC, "stage1_B": T, "reads_rule": READS, "supply_B": SUPPLY,
           "cap_4_reads": {t: {l: round(v, 4) for l, v in caps(t).items()} for t in SUPPLY},
           "cap_3_reads": {t: {l: round(v, 4) for l, v in caps(t, 3).items()} for t in SUPPLY},
           "indic_by_language_4_reads": indic_by_language()[0], "indic_gap_sum_of_languages_4_reads_B": indic_by_language()[1],
           "tried_range": tried, "objective": obj, "mixes": {}}
    for t in SUPPLY:
        res["mixes"][f"B0@{t}"] = score(fit, obj, B0, t, tried, B0)
        res["mixes"][f"W1@{t}"] = score(fit, obj, W1, t, tried, B0)
        res["mixes"][f"capped-{t} (EXTRAPOLATED)"] = score(fit, obj, capped(fit, obj, t), t, tried, B0)
    for t in ("S1", "S2"):
        res["mixes"][f"W1s-{t}"] = score(fit, obj, in_range(fit, obj, t, tried), t, tried, B0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "supply_alternative.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for k, v in res["mixes"].items():
        print(f"{k:28s} {v['weights']} obj {v['objective_delta_vs_B0']:+.4f} reads {v['reads']} "
              f"need@4 { {l: x for l, x in v['unique_still_needed_4_reads_B'].items() if x} } outside {v['outside_tried_range']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
