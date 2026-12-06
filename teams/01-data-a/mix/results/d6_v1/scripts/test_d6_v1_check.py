"""Unit tests of d6_v1_check.py: the W1 and Sswap outcome tables (one case per row, ordering, boundaries), the regression rule, the frozen
constants against the plan and d6_mix_v1.md, and a dry run of the whole script on existing arms when the run files are present.

    python -m pytest -p no:cacheprovider teams/01-data-a/mix/results/d6_v1/scripts/test_d6_v1_check.py -q
"""
import sys
sys.dont_write_bytecode = True
import json
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d6_v1_check as C  # noqa: E402

MIX = HERE.parents[2]
OK_CADJ = -0.07          # code-adjacent clearly better than Aup's -0.0419


# ------------------------------------------------------------------------------------------------ W1 outcome table, one case per row
def test_refuted_by_mean_not_below_zero():
    out, cond, why = C.decide_w1([0.004, -0.002, 0.001], OK_CADJ)
    assert out == "refuted" and "mean" in why


def test_refuted_when_mean_is_exactly_zero():
    assert C.decide_w1([0.01, -0.01, 0.0], OK_CADJ)[0] == "refuted"


def test_refuted_by_code_adjacent_no_better_than_aup():
    # objective deltas would be "confirmed" but code-adjacent is only -0.0300
    out, cond, why = C.decide_w1([-0.02, -0.02, -0.02], -0.0300)
    assert out == "refuted" and cond["confirmed"] and "Aup" in why


def test_confirmed():
    out, cond, _ = C.decide_w1([-0.018, -0.022, -0.020], OK_CADJ)
    assert out == "confirmed" and cond["confirmed"] and not cond["larger gain than predicted"] and not cond["smaller gain than predicted"]


def test_larger_gain_than_predicted():
    assert C.decide_w1([-0.040, -0.045, -0.050], OK_CADJ)[0] == "larger gain than predicted"


def test_smaller_gain_than_predicted():
    assert C.decide_w1([-0.002, -0.006, -0.004], OK_CADJ)[0] == "smaller gain than predicted"


@pytest.mark.parametrize("deltas", [[-0.05, -0.03, 0.0],       # mean -0.0267 inside the interval, but one seed is not below 0
                                    [-0.06, -0.01, 0.02],      # seeds disagree in sign, mean -0.0167 inside
                                    [-0.10, -0.02, 0.01],      # mean -0.0367 below -0.033 but one seed positive
                                    [-0.03, 0.005, -0.001]])   # mean -0.0087 between -0.009 and 0 but one seed positive
def test_inconclusive_when_a_seed_is_not_below_zero(deltas):
    out, cond, _ = C.decide_w1(deltas, OK_CADJ)
    assert out == "inconclusive" and not any(cond[k] for k in ("refuted", "confirmed", "larger gain than predicted", "smaller gain than predicted"))


# --------------------------------------------------------------------------------------------------------- ordering and boundaries
def test_refuted_is_checked_before_confirmed():
    out, cond, _ = C.decide_w1([-0.02, -0.02, -0.02], C.AUP_CADJ)   # equal to Aup: "no better"
    assert cond["refuted"] and cond["confirmed"] and out == "refuted"


def test_code_adjacent_just_better_than_aup_is_not_refuted():
    assert C.decide_w1([-0.02, -0.02, -0.02], C.AUP_CADJ - 1e-6)[0] == "confirmed"
    assert C.decide_w1([-0.02, -0.02, -0.02], C.AUP_CADJ + 1e-6)[0] == "refuted"


def test_boundaries_of_the_plan_constants():
    lo, hi = C.WIDE_OBJ
    assert (lo, hi) == (-0.033, -0.009)
    assert C.decide_w1([lo + 1e-4] * 3, OK_CADJ)[0] == "confirmed"           # -0.0329
    assert C.decide_w1([lo - 1e-4] * 3, OK_CADJ)[0] == "larger gain than predicted"   # -0.0331
    assert C.decide_w1([hi - 1e-4] * 3, OK_CADJ)[0] == "confirmed"           # -0.0091
    assert C.decide_w1([hi + 1e-4] * 3, OK_CADJ)[0] == "smaller gain than predicted"  # -0.0089
    assert C.decide_w1([-1e-4] * 3, OK_CADJ)[0] == "smaller gain than predicted"


def test_exact_boundaries(monkeypatch):
    # exactly representable constants, so the mean equals the boundary exactly: both ends of 'confirmed' are inside, neighbours are not
    monkeypatch.setattr(C, "WIDE_OBJ", (-0.5, -0.25))
    assert C.decide_w1([-0.5] * 3, OK_CADJ)[0] == "confirmed"
    assert C.decide_w1([-0.25] * 3, OK_CADJ)[0] == "confirmed"
    assert C.decide_w1([-0.5000001] * 3, OK_CADJ)[0] == "larger gain than predicted"
    assert C.decide_w1([-0.2499999] * 3, OK_CADJ)[0] == "smaller gain than predicted"
    monkeypatch.setattr(C, "AUP_CADJ", -0.0625)
    assert C.decide_w1([-0.3] * 3, -0.0625)[0] == "refuted"
    assert C.decide_w1([-0.3] * 3, -0.0625 - 2 ** -30)[0] == "confirmed"


def test_rows_two_to_four_never_overlap_and_exactly_one_applies():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(4000):
        d = rng.normal(-0.02, 0.025, 3)
        cadj = float(rng.normal(-0.05, 0.02))
        out, cond, _ = C.decide_w1(d, cadj)
        assert sum(cond[k] for k in ("confirmed", "larger gain than predicted", "smaller gain than predicted")) <= 1
        first = next(k for k in ("refuted", "confirmed", "larger gain than predicted", "smaller gain than predicted", "inconclusive") if cond[k])
        assert out == first
        seen.add(out)
    assert seen == {"refuted", "confirmed", "larger gain than predicted", "smaller gain than predicted", "inconclusive"}


def test_needs_three_seeds():
    with pytest.raises(ValueError):
        C.decide_w1([-0.02, -0.02], OK_CADJ)
    assert C.decide_w1([-0.02, -0.02], OK_CADJ, n_seeds_expected=2)[0] == "confirmed"   # stand-in only


# ----------------------------------------------------------------------------------------------------------------------- Sswap
def test_sswap_rows():
    assert C.decide_sswap([-0.004, -0.006], [-0.007, -0.009]) == "science tokens help"
    assert C.decide_sswap([0.008, 0.005], [0.007, 0.004]) == "science tokens worth little at this scale"
    assert C.decide_sswap([0.0, 0.0], [0.0, 0.0]) == "science tokens worth little at this scale"      # at 0 counts as 'at or above'
    assert C.decide_sswap([-0.004, 0.003], [-0.007, -0.009]) == "inconclusive"
    assert C.decide_sswap([-0.004, -0.006], [-0.007, 0.0]) == "inconclusive"                           # 0 is not below 0
    assert C.decide_sswap([-0.004, -0.006], [0.002, 0.003]) == "inconclusive"                          # H1 helps, H2 does not


# --------------------------------------------------------------------------------------------------------------- regression rule
def test_regresses_needs_positive_delta_and_the_rule():
    assert C.regresses(0.01, True)
    assert not C.regresses(0.01, False)
    assert not C.regresses(-0.01, True)       # a passing improvement is not a regression
    assert not C.regresses(0.0, True)


def test_within_is_closed_and_lane_class():
    assert C.within(0.0266, 0.0266, 0.0451) and C.within(0.0451, 0.0266, 0.0451)
    assert not C.within(0.0452, 0.0266, 0.0451) and not C.within(0.0265, 0.0266, 0.0451)
    assert C.lane_class("h1", "lane", "english") == C.lane_class("h1", "lane", "science") == "expected"
    assert C.lane_class("h2", "lane", "english") == "other" and C.lane_class("h1", "lane", "code") == "other"
    for k in ("indic", "indic_mean"):
        assert C.lane_class("h1", "lane", k) == "indic"
    assert C.lane_class("h1", "slice", "bn") == "indic" and C.lane_class("h2", "lane", "indic") == "indic"
    assert C.lane_class("h1", "slice", "en") == "other" and C.lane_class("h1", "pooled", "pooled") == "other"


def test_indic_t():
    assert C.indic_t(0.009, 0.003) == pytest.approx(3.0)
    assert np.isnan(C.indic_t(0.009, 0.0))


# ------------------------------------------------------------------------------------------------------------ frozen constants
def test_setup_line_is_the_line_of_d6_mix_v1():
    text = (MIX / "d6_mix_v1.md").read_text()
    lines = {l for l in text.splitlines() if l.startswith("*Setup: 92M dense")}
    assert lines == {C.SETUP_LINE}


def test_constants_match_the_plan_and_the_fit():
    plan = (MIX / "d6_check_plan_v1.md").read_text().replace("\u2212", "-")
    for s in ("-0.0208 [-0.0270, -0.0147]", "[-0.033, -0.009]", "-0.0419", "[+0.0266, +0.0451]", "[+0.0224, +0.0465]", "0.0059 RMS"):
        assert s in plan, s
    assert C.PRED_OBJ == (-0.0208, -0.0270, -0.0147)
    assert (round(C.PRED_OBJ[1] - C.OBJ_LOO_RMS, 3), round(C.PRED_OBJ[2] + C.OBJ_LOO_RMS, 3)) == C.WIDE_OBJ
    for key, (lo, hi) in C.WIDE_EXPECTED.items():
        pt, plo, phi, loo = C.PRED_LANES[key]
        assert (round(plo - loo, 4), round(phi + loo, 4)) == (lo, hi)
    bm = json.loads((MIX / "results/d6_v1/analysis/best_mix_uncertainty.json").read_text())["bm"]["noindic_main"]["joint"]
    names = {"english": ("h1", "lane", "english"), "code": ("h1", "lane", "code"), "math": ("h1", "lane", "math"), "science": ("h1", "lane", "science"),
             "code-adjacent": ("h2", "lane", "code-adjacent"), "indic": ("h1", "lane", "indic_mean")}
    for lane, key in names.items():
        pt, lo, hi, _ = C.PRED_LANES[key]
        assert (pt, lo, hi) == (round(bm["lanes"][lane]["pt"], 4), round(bm["lanes"][lane]["lo"], 4), round(bm["lanes"][lane]["hi"], 4)), lane
    assert C.PRED_OBJ == (round(bm["obj"]["pt"], 4), round(bm["obj"]["lo"], 4), round(bm["obj"]["hi"], 4))


# ------------------------------------------------------------------------------------------------- dry run on existing arms
RUNS = Path.home() / "Workspace" / "era-v5-data" / "d6-runs"


@pytest.mark.skipif(not (RUNS / "Aup" / "s1235" / "eval" / "h2_docs.csv.gz").exists(), reason="the 16 runs are not on this machine")
def test_standin_dry_run_reproduces_the_stored_analysis(tmp_path):
    summary = MIX / "results/d6_v1/analysis/analysis_summary.csv"
    rc = C.main(["--standin", "--runs-dir", str(RUNS), "--w1-arm", "Aup", "--w1-seeds", "1234,1235", "--b0-seeds", "1234,1235",
                 "--sswap-arm", "Sup", "--sswap-seeds", "1234,1235", "--existing-summary", str(summary), "--out", str(tmp_path)])
    assert rc == 0
    res = json.loads((tmp_path / "check.json").read_text())
    assert res["standin"] and res["validation_against_stored"]["rows_compared"] > 50 and res["validation_against_stored"]["max_abs_gap"] < 1e-12
    assert res["w1"]["objective"]["mean"] == pytest.approx(-0.0095, abs=5e-5)           # Aup observed -0.0095 (section 6)
    assert res["w1"]["objective"]["consistency_gap_vs_compare_level"] < 1e-12
    assert res["sswap"]["outcome"] == "science tokens worth little at this scale"        # Sup: +0.0081 and +0.0067
    md = (tmp_path / "check_report.md").read_text()
    assert md.count(C.SETUP_LINE) == md.count("\n**") - md.count("\n**Outcome") - md.count("\n**Other") - md.count("\n**All flags")
    assert "STAND-IN" in md and not list(tmp_path.glob("*.pyc"))


def test_real_run_refuses_a_missing_run(tmp_path):
    with pytest.raises(SystemExit):
        C.main(["--runs-dir", str(tmp_path / "none"), "--out", str(tmp_path / "o")])
