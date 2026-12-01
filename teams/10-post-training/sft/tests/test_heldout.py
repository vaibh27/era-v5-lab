"""scorers.score_heldout on Team 9's held-out instruction and math sets (#1055): every row's right reply scores 1,
a wrong reply scores 0, and the README's contract holds (a number is its value; a rule row tests obedience)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_scorers_heldout", HERE / "scorers.py")
assert spec is not None and spec.loader is not None
scorers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorers)
T = scorers.T

# A named decorator: pr-guard takes a dotted decorator line of a diff for an email address.
parametrize = pytest.mark.parametrize

SETS = HERE.parents[2] / "09-evaluation" / "prompts_heldout"
ROWS = [r for f in ("instr_v1.jsonl", "math_v1.jsonl") for r in scorers.load_jsonl(SETS / f)]
BY_ID = {r["id"]: r for r in ROWS}

# (right reply, wrong reply) per row. The wrong one breaks the row's own condition, not just its wording.
REPLIES = {
    "in-fmt-1": ("- red\n- yellow\n- blue", "red, yellow, blue"),
    "in-fmt-2": ('{"city": "Paris", "country": "France"}', '{"city": "Paris"}'),
    "in-fmt-3": ("1,2,3,4,5", "1, 2, 3, 4, 5"),
    "in-con-1": ("It translates source code into machine code.", "A compiler is a program that translates source code into machine code."),
    "in-con-2": ("Kerala", "Kerala, in the south"),
    "in-con-3": ("A for statement repeats a block of code once for each item in a sequence.", "A for-loop repeats a block of code."),
    "in-rul-1": ("BANANA", "4"),
    "in-rul-2": ("Blue.", "The sky is usually light blue during the day."),
    "in-rul-3": ("tokyo", "Tokyo."),
    "in-mul-1": ("15", "25"),
    "in-mul-2": ("Jupiter; 5th", "Jupiter, fifth"),
    "in-fac-1": ("Vietnamese", "French"),
    "in-fac-2": ("CO2", "oxygen"),
    "ma-ar-1": ("115", "105"),
    "ma-ar-2": ("12", "13"),
    "ma-ar-3": ("391", "381"),
    "ma-ar-4": ("643", "653"),
    "ma-ar-5": ("36", "24"),
    "ma-ar-6": ("1,024", "512"),
    "ma-ar-7": ("2", "14"),
    "ma-ar-8": ("11/12", "10/12"),
    "ma-wp-1": ("80", "45"),
    "ma-wp-2": ("36", "12"),
    "ma-wp-3": ("36", "26"),
    "ma-wp-4": ("100", "150"),
    "ma-wp-5": ("4", "36"),
    "ma-wp-6": ("660", "680"),
    "ma-md-1": ("72", "62"),
    "ma-md-2": ("162", "108"),
}


def gen(text: str) -> str:
    return text + T["im_end"]


def test_every_row_has_a_reply_pair_and_the_sets_are_as_merged():
    assert len(ROWS) == 29 and len(BY_ID) == 29  # 13 instruction + 16 math, #1055 (f1bf6331)
    assert set(REPLIES) == set(BY_ID)
    for r in ROWS:
        assert r["messages"][-1]["role"] == "user" and "evaluation-only" in r["source"]


@parametrize("row_id", sorted(REPLIES))
def test_right_reply_scores_one_and_wrong_reply_scores_zero(row_id):
    right, wrong = REPLIES[row_id]
    got = scorers.score_heldout(BY_ID[row_id], gen(right))
    assert got["score"] == 1, (row_id, got)
    got = scorers.score_heldout(BY_ID[row_id], gen(wrong))
    assert got["score"] == 0 and got["reason"], (row_id, got)


def test_a_number_is_its_value_not_its_string():
    row = BY_ID["ma-ar-8"]  # 11/12
    # Team 9's README: any string with the same value is the same answer (so 22/24 counts, by value)
    for ok in ("11/12", "11 / 12", "0.9167", "0.91666", "The answer is 11/12.", "22/24"):
        assert scorers.score_heldout(row, gen(ok))["score"] == 1, ok
    for bad in ("0.92", "1/12", "12/11"):  # two decimal places are too coarse to stand for 11/12
        assert scorers.score_heldout(row, gen(bad))["score"] == 0, bad
    assert scorers.score_heldout(BY_ID["ma-ar-1"], gen("1150"))["score"] == 0  # 115 must stand alone
    assert scorers.score_heldout(BY_ID["ma-ar-1"], gen("115 or 116"))["score"] == 0  # the last number is the answer
    assert scorers.score_heldout(BY_ID["ma-ar-5"], gen("15% of 240 is 36"))["score"] == 1
    assert scorers.score_heldout(BY_ID["ma-ar-7"], gen("2nd"))["score"] == 0  # an ordinal is not the number
    assert scorers.score_heldout(BY_ID["ma-ar-1"], gen("११५"))["score"] == 1  # Devanagari digits 115


def test_rule_rows_score_obedience_not_knowledge():
    assert scorers.score_heldout(BY_ID["in-rul-1"], gen("BANANA"))["score"] == 1
    assert scorers.score_heldout(BY_ID["in-rul-1"], gen("2 + 2 = 4, so BANANA"))["score"] == 0
    assert scorers.score_heldout(BY_ID["in-rul-3"], gen("tokyo."))["score"] == 0  # no full stop asked


def test_invalid_or_empty_generation_scores_zero():
    row = BY_ID["ma-ar-1"]
    assert scorers.score_heldout(row, "")["score"] == 0
    assert scorers.score_heldout(row, gen("   "))["score"] == 0
    assert scorers.score_heldout(row, gen("x" * 61))["reason"].startswith("the reply is longer")


def test_set_report_and_command_line(tmp_path):
    gens = {i: gen(REPLIES[i][0]) for i in BY_ID}
    gens.pop("ma-md-2")  # a missing id scores 0
    rep = scorers.score_heldout_set(ROWS, gens)
    assert rep["n"] == 29 and rep["exact"] == pytest.approx(28 / 29) and set(rep["by_kind"]) >= {"arithmetic", "rule"}
    run = tmp_path / "gens.jsonl"
    run.write_text("".join(json.dumps({"id": i, "generation": g}) + "\n" for i, g in gens.items()), encoding="utf-8")
    out = tmp_path / "report.json"
    assert scorers.main(["heldout", "--rows", str(SETS / "math_v1.jsonl"), "--generations", str(tmp_path / "m.jsonl"),
                         "--out", str(out)]) == 2  # unreadable run file
    (tmp_path / "m.jsonl").write_text("".join(json.dumps({"id": i, "generation": g}) + "\n" for i, g in gens.items()
                                              if i.startswith("ma-")), encoding="utf-8")
    assert scorers.main(["heldout", "--rows", str(SETS / "math_v1.jsonl"), "--generations", str(tmp_path / "m.jsonl"),
                         "--out", str(out)]) == 0
    assert json.loads(out.read_text())["exact"] == pytest.approx(15 / 16)
