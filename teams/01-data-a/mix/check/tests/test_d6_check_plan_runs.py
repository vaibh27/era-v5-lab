"""Tests for the frozen-plan rules in d6_check_plan_runs.py (no real data needed).

    python -m pytest -p no:cacheprovider teams/01-data-a/mix/check/tests -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import d6_check_plan_runs as P  # noqa: E402


def w1_rows(per_seed, cadj=-0.05):
    m = sum(per_seed) / len(per_seed)
    return {("obj", "objective"): {"per_seed": per_seed, "mean": m}, ("h2", "code-adjacent"): {"mean": cadj}}


@pytest.mark.parametrize("deltas, cadj, outcome", [
    ([-0.010, -0.012, -0.011], -0.05, "confirmed"),
    ([-0.040, -0.035, -0.038], -0.05, "larger gain than predicted"),
    ([-0.004, -0.006, -0.005], -0.05, "smaller gain than predicted"),
    ([-0.020, +0.001, -0.015], -0.05, "inconclusive"),        # seeds disagree in sign
    ([+0.002, +0.001, -0.001], -0.05, "refuted"),             # mean >= 0
    ([-0.020, -0.020, -0.020], -0.040, "refuted"),            # code-adjacent no better than Aup's -0.0419
])
def test_w1_outcome_table_first_row_that_applies(deltas, cadj, outcome):
    assert P.w1_decision(w1_rows(deltas, cadj))[0] == outcome


def test_w1_boundaries_of_the_widened_interval():
    assert P.w1_decision(w1_rows([-0.033, -0.033, -0.033]))[0] == "confirmed"
    assert P.w1_decision(w1_rows([-0.009, -0.009, -0.009]))[0] == "confirmed"


@pytest.mark.parametrize("sci, sci2, outcome", [
    ([-0.004, -0.005], [-0.003, -0.007], "science tokens help"),
    ([+0.008, +0.001], [0.0, +0.007], "science tokens worth little at this scale"),
    ([-0.004, +0.005], [-0.003, -0.007], "inconclusive"),
])
def test_sswap_outcome(sci, sci2, outcome):
    rows = {("h1", "sci"): {"per_seed": sci}, ("h2", "science"): {"per_seed": sci2}}
    assert P.sswap_outcome(rows) == outcome


def test_indic_targets():
    assert P.is_indic(("h1", "pa")) and P.is_indic(("h1", "indic_mean")) and P.is_indic(("h2", "indic"))
    assert not P.is_indic(("h1", "en")) and not P.is_indic(("h1", "pooled")) and not P.is_indic(("h2", "english"))


def test_flags_unexpected_and_indic():
    base = {"regresses": False}
    rows = {("h1", "en"): {**base, "regresses": True, "mean": 0.03},
            ("h1", "sci"): {**base, "regresses": True, "mean": 0.05},     # above its widened top 0.0465
            ("h2", "english"): {**base, "regresses": True},
            ("h1", "pa"): {**base, "regresses": True, "t_pooled": 2.5},
            ("h1", "mr"): {**base, "t_pooled": 4.3},
            ("obj", "objective"): {**base}}
    f = P.w1_flags(rows)
    assert "h2 english: unexpected regression" in f
    assert "h1 pa: Indic regression (rule)" in f and "h1 mr: abs(t) >= 3" in f
    assert "h1 sci: above the widened interval" in f
    assert not any(x.startswith("h1 en:") for x in f)


def test_report_prints_the_seed_it_was_given():
    row = {"per_seed": [-0.01, -0.01, -0.01], "seed_ci": [(-0.02, 0.0)] * 3, "mean": -0.01, "lo": -0.02, "hi": 0.0,
           "threshold": 0.001, "flag": "", "range_b0_same_seeds": 0.0}
    rows = {t: dict(row) for t in [("h1", "en"), ("h1", "sci"), ("h1", "code"), ("h2", "science"),
                                   ("h2", "code-adjacent"), ("obj", "objective")]}
    res = {"W1": {"rows": rows, "outcome": "confirmed", "conditions": {}, "flags": []},
           "Sswap": {"rows": rows, "outcome": "inconclusive"}}
    text = "\n".join(P.report(res, 12345))
    assert "RNG seed 12345." in text and "20261130" not in text


def test_flag_names_match_d6_labels():
    assert P._norm("indic: pa: Indic regression (rule)") == "h1 pa: Indic regression (rule)"
    assert P._norm("indic (pooled): abs(t) >= 3") == "h1 indic: abs(t) >= 3"
    assert P._norm("H2 english: unexpected regression (H2 counterpart of an expected lane)") == "h2 english: unexpected regression"
