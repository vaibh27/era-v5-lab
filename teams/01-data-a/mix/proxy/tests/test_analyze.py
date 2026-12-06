import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import analyze as A

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
ARMS6 = ["B0", "Cup", "Mup", "Sup", "Aup", "Eup"]
ARMS = ARMS6 + ["Cdn", "E30C42"]
FITTED = ("english", "code", "code-adjacent", "math", "science")
# true model: bpb_slice = alpha + sum_l beta[slice-lane][l] ln w_l ; a slice mostly gains from its own lane
TRUE_BETA = {"english": -0.20, "code": -0.15, "math": -0.12, "science": -0.10}
TRUE_H2_CADJ = {"code-adjacent": -0.06, "english": -0.01}  # the H2 code-adjacent lane gains mostly from its own weight


def true_beta(slice_name):
    lane = A.SLICE_LANE[slice_name]
    b = {l: 0.0 for l in FITTED}
    if lane in TRUE_BETA:
        b[lane] = TRUE_BETA[lane]
        b["code-adjacent"] = -0.02 if lane == "code" else 0.0
    else:  # indic slices gain a little from english and code-adjacent
        b["english"], b["code-adjacent"] = -0.03, -0.01
    return b


def lanes_of(arm):
    return yaml.safe_load((WEIGHTS / f"{arm}.yaml").read_text())["lanes"]


def make_h2(rng, lanes, run_off):
    rows = []
    for i in range(30):
        n = int(rng.integers(300, 3000))
        bpb = 1.5 + sum(b * np.log(lanes[l]) for l, b in TRUE_H2_CADJ.items()) + run_off + 0.1 * (i % 3) + rng.normal(0, 0.01)
        rows.append(("cadj-x", "code-adjacent", "cadj-x-validation-000000", f"c{i}", n * bpb, n, n // 4))
    for i in range(10):
        n = int(rng.integers(300, 3000))
        rows.append(("en-x", "english", "en-x-validation-000000", f"e{i}", n * 1.2, n, n // 4))
    return pd.DataFrame(rows, columns=["pack", "lane", "shard_id", "doc_id", "bits", "bytes", "tokens"])


def make_runs(root, arms=ARMS, seeds=(1234, 1235, 1236), docs_per_slice=40, noise=0.002, seed=0, mixes=None, h2=True):
    rng = np.random.default_rng(seed)
    doc_rows = [(f"{s}-{i}", s, int(rng.integers(300, 3000))) for s in A.H1_SLICES for i in range(docs_per_slice)]
    doc_eff = rng.normal(0, 0.3, len(doc_rows))  # shared across arms: some documents are just harder
    alpha = {s: 1.2 + 0.1 * k for k, s in enumerate(A.H1_SLICES)}
    for arm in arms:
        lanes = (mixes or {}).get(arm) or lanes_of(arm)
        for sd in seeds:
            run_off = rng.normal(0, noise)
            bits, rows = [], []
            for (did, s, nbytes), de in zip(doc_rows, doc_eff):
                bpb = alpha[s] + sum(b * np.log(lanes[l]) for l, b in true_beta(s).items()) + run_off + de + rng.normal(0, 0.01)
                rows.append((did, s, nbytes * bpb, nbytes, nbytes // 4))
            d = root / arm / f"s{sd}"
            (d / "eval").mkdir(parents=True)
            pd.DataFrame(rows, columns=["doc_id", "slice", "bits", "bytes", "tokens"]).to_csv(d / "eval" / "h1_docs.csv", index=False)
            if h2:
                make_h2(np.random.default_rng(99), lanes, run_off).to_csv(d / "eval" / "h2_docs.csv.gz", index=False)
            (d / "run_manifest.json").write_text(json.dumps({"arm": arm, "seed": sd, "lane_weights": lanes}))
    return alpha


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    make_runs(root)
    return root


def test_fit_recovers_known_betas(runs_dir):
    runs = A.load_runs(runs_dir)
    fit = A.fit_slices(runs)
    assert fit["n_runs"] == 24 and fit["n_distinct_mixes"] == 8 and fit["lanes_constant"] == ["indic"]
    assert fit["n_params"] == 6  # alpha + 5 lanes
    assert fit["exactly_determined_or_less"] is False  # 8 distinct mixes > 6 parameters: two degrees of freedom to test the form
    for s in ("en", "code", "math", "sci", "hi"):
        for lane, b in true_beta(s).items():
            assert fit["slices"][s]["beta"][lane] == pytest.approx(b, abs=0.03), (s, lane)
    assert fit["slices"]["en"]["residual_rms"] < 0.01
    assert fit["includes_h2_code_adjacent"] and fit["slices"][A.H2_CADJ]["beta"]["code-adjacent"] == pytest.approx(-0.06, abs=0.03)
    assert "r2" not in fit["slices"]["en"]


def test_exactly_determined_is_decided_by_distinct_mixes_not_runs(tmp_path):
    make_runs(tmp_path, arms=ARMS6, h2=False)  # 6 distinct mixes, 18 runs, 6 parameters
    fit = A.fit_slices(A.load_runs(tmp_path))
    assert fit["n_runs"] == 18 and fit["n_distinct_mixes"] == 6 and fit["n_params"] == 6
    assert fit["exactly_determined_or_less"] is True  # (the old test, runs <= params, would have said False)
    lof = fit["slices"]["en"]["lack_of_fit"]
    assert lof["testable"] is False and lof["df_lack_of_fit"] == 0 and lof["F"] is None
    assert lof["df_pure_error"] == 12  # 18 runs - 6 mixes


def test_lack_of_fit_is_between_mix_residual_against_seed_variance(tmp_path):
    # a slice whose true form is NOT log-linear in the weights: the F test should flag it, and not flag the log-linear ones
    root = tmp_path / "runs"
    make_runs(root, noise=0.0005)
    runs = A.load_runs(root)
    for r in runs:  # replace the math slice by a strongly curved function of the math weight
        w = r.lanes["math"]
        m = r.h1["slice"] == "math"
        r.h1.loc[m, "bits"] = r.h1.loc[m, "bytes"] * (2.0 + 40 * (w - 0.09) ** 2 + np.random.default_rng(int(w * 1e4) % 7 + r.seed).normal(0, 0.0005))
    fit = A.fit_slices(runs)
    bad, good = fit["slices"]["math"]["lack_of_fit"], fit["slices"]["en"]["lack_of_fit"]
    assert bad["testable"] and bad["df_lack_of_fit"] == 2 and bad["df_pure_error"] == 16
    assert bad["F"] > 20 * good["F"] and bad["p_value"] < 0.01
    assert good["p_value"] > 0.01


def test_paired_bootstrap_flags_real_effect_and_not_null(tmp_path):
    # a Null arm with B0's exact mix, and a big change of the math lane
    mixes = {"B0": lanes_of("B0"), "Null": lanes_of("B0"), "Mup": lanes_of("Mup")}
    make_runs(tmp_path, arms=["B0", "Null", "Mup"], mixes=mixes, noise=0.0005, seed=3)
    res = A.compare_level(A.load_runs(tmp_path), "h1", "B0", 2000, 1, "slice")
    row = {(r["arm"], r["name"]): r for r in res}
    m = row[("Mup", "math")]
    assert m["delta_vs_base"] < -0.05 and m["delta_ci_hi"] < 0 and m["counts"] is True  # math up -> math bpb down
    n = row[("Null", "math")]
    assert abs(n["delta_vs_base"]) < 0.005 and n["delta_ci_lo"] <= 0 <= n["delta_ci_hi"] and n["counts"] is False
    assert ("B0", "math") in row and "delta_vs_base" not in row[("B0", "math")]  # the baseline has no delta
    assert row[("Mup", "pooled")]["n_seeds"] == 3 and row[("Mup", "math")]["bpb_half_range"] >= 0


def test_delta_is_paired_by_seed_and_verdict_rule(tmp_path):
    """Hand case: 2 docs, two seeds. A - B per seed = (-0.1, -0.3): mean -0.2; spreads 0.2 and 0.4 -> threshold 0.4."""
    def put(arm, seed, bpb):
        d = tmp_path / arm / f"s{seed}"
        (d / "eval").mkdir(parents=True)
        rows = [(f"d{i}", "en", 100 * bpb, 100, 25) for i in range(2)] + [(f"x{i}", s, 100.0, 100, 25) for i, s in enumerate(A.H1_SLICES[1:])]
        pd.DataFrame(rows, columns=["doc_id", "slice", "bits", "bytes", "tokens"]).to_csv(d / "eval" / "h1_docs.csv", index=False)
        (d / "run_manifest.json").write_text(json.dumps({"arm": arm, "seed": seed, "lane_weights": lanes_of("B0")}))
    for seed, a, b in ((1, 1.9, 2.0), (2, 1.7, 2.0)):
        put("A", seed, a)
        put("B", seed, b)
    put("B", 3, 2.4)  # a seed only the baseline has: not paired
    rows = A.compare_level(A.load_runs(tmp_path), "h1", "B", 200, 1, "slice")
    en = next(r for r in rows if r["arm"] == "A" and r["name"] == "en")
    assert en["delta_vs_base"] == pytest.approx(-0.2) and en["paired_seeds"] == 2
    assert en["spread_arm"] == pytest.approx(0.2) and en["spread_base"] == pytest.approx(0.4)
    assert en["threshold"] == pytest.approx(0.4) and en["exceeds_seed_spread"] is False and en["counts"] is False
    assert A.verdict(-0.5, -0.6, -0.4, 0.2, 0.3)["counts"] is True
    assert A.verdict(-0.5, -0.6, 0.1, 0.2, 0.3)["counts"] is False  # interval includes 0
    assert A.verdict(-0.25, -0.3, -0.2, 0.2, 0.3)["counts"] is False  # inside the larger seed spread


def test_bootstrap_uses_the_shared_seeds_only(tmp_path):
    """An arm identical to B0 seed by seed, with B0 holding one more (worse) seed: delta 0 and an interval around 0."""
    rng = np.random.default_rng(0)

    def put(arm, seed, bpb):
        d = tmp_path / arm / f"s{seed}"
        (d / "eval").mkdir(parents=True)
        rows = [(f"d{i}", "en", 100 * (bpb + rng.normal(0, 0.001)), 100, 25) for i in range(40)] + \
               [(f"x{i}", s, 100.0, 100, 25) for i, s in enumerate(A.H1_SLICES[1:])]
        pd.DataFrame(rows, columns=["doc_id", "slice", "bits", "bytes", "tokens"]).to_csv(d / "eval" / "h1_docs.csv", index=False)
        (d / "run_manifest.json").write_text(json.dumps({"arm": arm, "seed": seed, "lane_weights": lanes_of("B0")}))
    for sd, v in ((1234, 2.00), (1235, 2.02)):
        put("B0", sd, v)
        put("Same", sd, v)
    # B0's third seed is a worse seed; "Same" does not have it. Make Same's documents equal to B0's seed by seed.
    for sd in (1234, 1235):
        (tmp_path / "Same" / f"s{sd}" / "eval" / "h1_docs.csv").write_bytes((tmp_path / "B0" / f"s{sd}" / "eval" / "h1_docs.csv").read_bytes())
    put("B0", 1236, 2.30)
    rows = A.compare_level(A.load_runs(tmp_path), "h1", "B0", 1000, 1, "slice")
    en = next(r for r in rows if r["arm"] == "Same" and r["name"] == "en")
    assert en["paired_seeds"] == 2 and en["delta_vs_base"] == pytest.approx(0.0, abs=1e-12)
    assert en["delta_ci_lo"] <= 0.0 <= en["delta_ci_hi"] and abs(en["delta_ci_lo"]) < 1e-9 and abs(en["delta_ci_hi"]) < 1e-9
    assert en["counts"] is False


def test_bootstrap_sums_deterministic_and_unbiased():
    rng = np.random.default_rng(0)
    bits, nb = rng.uniform(100, 300, 50), rng.integers(50, 150, 50).astype(float)
    st = {"s": (nb, {"a": bits})}
    x, y = A.bootstrap_sums(st, 4000, 7), A.bootstrap_sums(st, 4000, 7)
    assert np.array_equal(x["s"]["a"], y["s"]["a"])
    assert x["s"]["a"].mean() == pytest.approx(bits.sum(), rel=0.02)
    assert (x["s"]["a"] / x["s"]["bytes"]).mean() == pytest.approx(bits.sum() / nb.sum(), rel=0.02)
    assert A.bootstrap_sums(st, 100, 8)["s"]["a"].tolist() != x["s"]["a"][:100].tolist()


def test_best_mix_matches_brute_force_and_respects_floor_and_caps():
    from scipy.optimize import minimize
    rng = np.random.default_rng(1)
    for _ in range(20):
        beta = {l: float(b) for l, b in zip(("english", "code", "code-adjacent", "math", "science"), rng.uniform(-0.3, 0.05, 5))}
        lo = {l: 0.02 for l in beta}
        hi = {"english": 0.7, "code": 0.5, "code-adjacent": 0.15, "math": 0.3, "science": 0.3}
        w = A.minimise_logsum(beta, lo, hi, 0.92)
        assert sum(w.values()) == pytest.approx(0.92) and all(lo[l] - 1e-9 <= w[l] <= hi[l] + 1e-9 for l in w)
        names = list(beta)
        f = lambda v: sum(beta[l] * np.log(x) for l, x in zip(names, v))  # noqa: E731
        best = min((minimize(f, rng.dirichlet(np.ones(5)) * 0.92, method="SLSQP", bounds=[(lo[l], hi[l]) for l in names],
                             constraints=[{"type": "eq", "fun": lambda v: sum(v) - 0.92}]) for _ in range(5)), key=lambda r: r.fun)
        assert f([w[l] for l in names]) <= best.fun + 1e-7


def test_minimise_logsum_when_every_helper_is_at_its_cap_the_leftover_goes_to_the_best_vertex():
    """Reviewer's counterexample: only the three small lanes help (beta < 0) and all sit at their caps; english and code hurt slightly.
    Ordering them by beta alone gave english 0.30 / code 0.22 (objective 0.27548); the optimum is english 0.42 / code 0.10 (0.27163)."""
    lo = {"english": .30, "code": .10, "code-adjacent": .032, "math": .051, "science": .045}
    hi = {"english": .651, "code": .44, "code-adjacent": .10, "math": .16, "science": .14}
    beta = {"english": 0.012, "code": 0.010, "code-adjacent": -0.05, "math": -0.05, "science": -0.05}
    f = lambda w: sum(beta[l] * np.log(w[l]) for l in beta)  # noqa: E731
    w = A.minimise_logsum(beta, lo, hi, 0.92)
    assert sum(w.values()) == pytest.approx(0.92) and all(lo[l] - 1e-9 <= w[l] <= hi[l] + 1e-9 for l in w)
    assert w["english"] == pytest.approx(0.42) and w["code"] == pytest.approx(0.10) and f(w) == pytest.approx(0.27163, abs=2e-5)
    left = 0.92 - sum(hi[l] for l in ("code-adjacent", "math", "science"))  # fine grid over english (code takes the rest)
    grid = [f(dict(w, english=e, code=left - e)) for e in np.linspace(lo["english"], hi["english"], 7001) if lo["code"] - 1e-12 <= left - e <= hi["code"] + 1e-12]
    assert f(w) <= min(grid) + 1e-9


def test_minimise_logsum_is_optimal_when_helpers_saturate_random_cases():
    from scipy.optimize import minimize
    rng = np.random.default_rng(7)
    names = ["english", "code", "code-adjacent", "math", "science"]
    for _ in range(40):
        n_help = int(rng.integers(1, 4))  # 1-3 helpers, the 2-4 others hurt (or do nothing)
        beta = {l: float(-rng.uniform(0.01, 0.1) if i < n_help else rng.uniform(0.0, 0.05)) for i, l in enumerate(names)}
        lo = {l: float(x) for l, x in zip(names, rng.uniform(0.03, 0.12, 5))}
        hi = {l: lo[l] + float(x) for l, x in zip(names, rng.uniform(0.05, 0.3, 5))}
        room_h = sum(hi[l] - lo[l] for l in names[:n_help])
        room_o = sum(hi[l] - lo[l] for l in names[n_help:])
        total = sum(lo.values()) + room_h + float(rng.uniform(0.05, 0.95)) * room_o  # the helpers cannot take it all
        w = A.minimise_logsum(beta, lo, hi, total)
        assert sum(w.values()) == pytest.approx(total) and all(lo[l] - 1e-9 <= w[l] <= hi[l] + 1e-9 for l in w)
        f = lambda v: sum(beta[l] * np.log(x) for l, x in zip(names, v))  # noqa: E731
        best = min((minimize(f, np.array([lo[l] + rng.uniform() * (hi[l] - lo[l]) for l in names]), method="SLSQP",
                             bounds=[(lo[l], hi[l]) for l in names], constraints=[{"type": "eq", "fun": lambda v: sum(v) - total}])
                    for _ in range(30)), key=lambda r: r.fun if r.success else np.inf)
        assert f([w[l] for l in names]) <= best.fun + 1e-7


def test_minimise_logsum_refuses_infeasible_inputs():
    lo, hi = {"a": .1, "b": .1}, {"a": .3, "b": .3}
    with pytest.raises(ValueError, match="floors"):
        A.minimise_logsum({"a": 1.0, "b": 1.0}, lo, hi, 0.1)
    with pytest.raises(ValueError, match="caps"):
        A.minimise_logsum({"a": 1.0, "b": -1.0}, lo, hi, 0.9)


def analytic_objective_beta():
    """Objective beta per lane from the TRUE betas: mean over 6 lanes (indic = mean of its slices, code-adjacent = the H2 target)."""
    B = {l: 0.0 for l in FITTED}
    for lane in ("english", "code", "math", "science", "indic"):
        names = [s for s in A.H1_SLICES if A.SLICE_LANE[s] == lane]
        for s in names:
            for l, b in true_beta(s).items():
                B[l] += b / (6 * len(names))
    for l, b in TRUE_H2_CADJ.items():
        B[l] += b / 6
    return B


def test_best_mix_objective_includes_h2_code_adjacent_and_main_answer_stays_in_tried_range(runs_dir, tmp_path):
    caps = tmp_path / "caps.yaml"
    caps.write_text("floor: 0.02\nfixed: {indic: 0.08}\ncaps: {math: 0.20, english: 0.70}\n")
    res = A.main(["--runs-dir", str(runs_dir), "--baseline", "B0", "--out", str(tmp_path / "o"), "--bootstrap", "300", "--caps", str(caps)])
    obj = res["objective"]
    assert obj["includes_h2_code_adjacent"] and set(obj["lane_weights"]) == set(A.LANES) and "heldout_v1 has no code-adjacent" in obj["definition"]
    main_, extra = res["best_mix"]["main_in_tried_range"], res["best_mix"]["extrapolated"]
    assert "EXTRAPOLATED" in extra["label"] and "main answer" in main_["label"]
    tried = res["tried_weight_range"]
    for b in (main_, extra):
        assert sum(b["weights"].values()) == pytest.approx(1.0) and b["weights"]["indic"] == 0.08
        assert all(v >= 0.02 - 1e-9 for v in b["weights"].values())
        assert b["weights"]["math"] <= 0.20 + 1e-9 and b["weights"]["english"] <= 0.70 + 1e-9  # the supply caps bind in both
    assert main_["outside_tried_range"] == []  # the main answer never leaves the tried range
    for l in A.LANES:
        if l != "indic":
            assert tried[l][0] - 1e-9 <= main_["weights"][l] <= tried[l][1] + 1e-9
    assert extra["predicted_objective_bpb"] <= main_["predicted_objective_bpb"] + 1e-9  # a wider range cannot be worse
    assert main_["predicted_objective_bpb"] < res["fit_prediction_for_baseline"]
    # the unconstrained optimum is w_l ~ -B_l with B_l the objective's beta (code-adjacent included), up to the caps
    B = analytic_objective_beta()
    free = A.best_mix(res["fit"], 0.02, {"indic": 0.08}, None, None, None)["weights"]
    for l in FITTED:
        assert free[l] == pytest.approx(0.92 * B[l] / sum(B.values()), abs=0.03), l
    assert (tmp_path / "o" / "analysis_summary.csv").exists() and (tmp_path / "o" / "analysis.json").exists()
    csv = pd.read_csv(tmp_path / "o" / "analysis_summary.csv")
    assert {"slice", "lane", "pooled", "pack"} <= set(csv["kind"]) and set(csv["arm"]) == set(ARMS)
    assert csv[(csv["arm"] == "B0")]["delta_vs_base"].isna().all()


def test_code_adjacent_changes_the_answer_when_it_is_in_the_objective(runs_dir):
    runs = A.load_runs(runs_dir)
    fit = A.fit_slices(runs)
    with_h2 = A.best_mix(fit, 0.02, None, None, None, None)["weights"]
    no_cadj = A.best_mix(fit, 0.02, None, None, {l: 1.0 for l in A.H1_LANES}, None)["weights"]
    assert with_h2["code-adjacent"] > no_cadj["code-adjacent"] + 0.02  # code-adjacent only matters because the H2 lane is scored


def test_caps_file_is_read_by_default_and_has_the_supply_caps():
    cfg = yaml.safe_load(A.DEFAULT_CAPS.read_text())
    assert cfg["caps"] == {"math": 0.20, "english": 0.70} and cfg["fixed"] == {"indic": 0.08} and cfg["floor"] == 0.02


def test_one_arm_runs_warn_but_do_not_crash(tmp_path, capsys):
    make_runs(tmp_path / "r", arms=["B0"], seeds=(1234,), docs_per_slice=5)
    res = A.main(["--runs-dir", str(tmp_path / "r"), "--out", str(tmp_path / "o"), "--bootstrap", "50"])
    assert "only 1 distinct mix" in capsys.readouterr().err and res["arms"] == ["B0"]


def add_d5_arm(root, seeds, gain=0.05, manifest=True, name="B0+d5_drop-1a2b3c4d"):
    """A per-document-weights arm: B0's lane weights, every document `gain` bpb better (what train_proxy writes: arm `<mix>+<file>-<sha8>`)."""
    for sd in seeds:
        src, dst = root / "B0" / f"s{sd}", root / name / f"s{sd}"
        (dst / "eval").mkdir(parents=True)
        d = pd.read_csv(src / "eval" / "h1_docs.csv")
        d["bits"] -= gain * d["bytes"]
        d.to_csv(dst / "eval" / "h1_docs.csv", index=False)
        h = pd.read_csv(src / "eval" / "h2_docs.csv.gz")
        h["bits"] -= gain * h["bytes"]
        h.to_csv(dst / "eval" / "h2_docs.csv.gz", index=False)
        if manifest:
            m = json.loads((src / "run_manifest.json").read_text())
            m.update(arm=name, mix_name="B0", doc_weights={"path": "x", "sha256": "1a2b3c4d" + "0" * 56})
            (dst / "run_manifest.json").write_text(json.dumps(m))
        else:  # no manifest: eval's h1_summary.json names the arm, there is no weights/<arm>.yaml
            (dst / "eval" / "h1_summary.json").write_text(json.dumps({"weights_name": name, "seed": sd}))


def test_a_doc_weights_arm_is_compared_but_not_fitted(tmp_path, capsys):
    """8 mixes x 2 seeds + a B0+d5 arm (B0's lane weights): the fit, the best mix and the tried ranges are those of the plain mixes only;
    the D5 delta against B0 is still reported."""
    plain, with_d5 = tmp_path / "plain", tmp_path / "d5"
    make_runs(plain, seeds=(1234, 1235))
    make_runs(with_d5, seeds=(1234, 1235))
    add_d5_arm(with_d5, (1234, 1235))
    r1 = A.main(["--runs-dir", str(plain), "--out", str(tmp_path / "o1"), "--bootstrap", "100"])
    capsys.readouterr()
    r2 = A.main(["--runs-dir", str(with_d5), "--out", str(tmp_path / "o2"), "--bootstrap", "100"])
    cap = capsys.readouterr()
    assert r2["fit"] == r1["fit"] and r2["fit"]["n_runs"] == 16 and r2["fit"]["n_distinct_mixes"] == 8
    assert r2["best_mix"] == r1["best_mix"] and r2["tried_weight_range"] == r1["tried_weight_range"]
    assert r2["fit_prediction_for_baseline"] == r1["fit_prediction_for_baseline"]
    assert r2["excluded_from_fit"] == [{"arm": "B0+d5_drop-1a2b3c4d", "seed": 1234}, {"arm": "B0+d5_drop-1a2b3c4d", "seed": 1235}]
    assert "excluded from the fit" in cap.out and "B0+d5_drop-1a2b3c4d s1234" in cap.out and "distinct mix" not in cap.err
    assert r1["excluded_from_fit"] == []
    d5 = [r for r in r2["rows"] if r["arm"] == "B0+d5_drop-1a2b3c4d" and r["level"] == "h1" and r["name"] == "pooled"][0]
    assert d5["delta_vs_base"] == pytest.approx(-0.05, abs=1e-9) and d5["paired_seeds"] == 2 and d5["counts"]
    # the old behaviour would have added the D5 runs as 2 more B0 seeds
    runs = A.load_runs(with_d5)
    assert len(runs) == 18 and sum(not r.in_fit for r in runs) == 2
    assert A.fit_slices(runs) == A.fit_slices([r for r in runs if r.in_fit])


def test_doc_weights_run_without_a_manifest_is_marked_and_does_not_crash(tmp_path):
    make_runs(tmp_path, arms=["B0", "Cup"], seeds=(1234,))
    add_d5_arm(tmp_path, (1234,), manifest=False)
    runs = {r.arm: r for r in A.load_runs(tmp_path)}  # must not look for weights/B0+d5_drop-1a2b3c4d.yaml
    d5 = runs["B0+d5_drop-1a2b3c4d"]
    assert not d5.in_fit and d5.lanes == lanes_of("B0") and runs["B0"].in_fit
    with pytest.raises(SystemExit, match="no mix file"):  # a missing mix file is a clear error, not a traceback
        A.load_runs(tmp_path, weights_dir=tmp_path / "nowhere")


def test_the_warning_counts_distinct_mixes_not_arms(tmp_path, capsys):
    """B0 and a doc-weights arm are two arms but one mix: the fit is not meaningful."""
    make_runs(tmp_path, arms=["B0"], seeds=(1234, 1235), docs_per_slice=5)
    add_d5_arm(tmp_path, (1234, 1235))
    res = A.main(["--runs-dir", str(tmp_path), "--out", str(tmp_path / "o"), "--bootstrap", "50"])
    err = capsys.readouterr().err
    assert "only 1 distinct mix" in err and len(res["arms"]) == 2


def test_mismatched_documents_are_refused(tmp_path):
    make_runs(tmp_path, arms=["B0", "Cup"], seeds=(1,), docs_per_slice=3)
    p = tmp_path / "Cup" / "s1" / "eval" / "h1_docs.csv"
    d = pd.read_csv(p)
    d.loc[0, "doc_id"] = "other"
    d.to_csv(p, index=False)
    with pytest.raises(ValueError, match="differ"):
        A.check_same_docs(A.load_runs(tmp_path))
