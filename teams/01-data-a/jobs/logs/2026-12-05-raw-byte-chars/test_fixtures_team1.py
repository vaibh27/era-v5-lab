"""CPU tests for fixtures_team1.py, on a small made-up sample v0 and stand-in cleaners (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_fixtures_team1.py
"""
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("fixtures_team1", HERE / "fixtures_team1.py")
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)
from test_c1_controls import DOCS, GREEK, MAN, RDQ, RSQ, SCHOOL, THETA, ZWJ, sample  # noqa: E402
from test_candidate_rules import shown_as  # noqa: E402

NNBSP, O, C = chr(0x202F), fx.OPEN, fx.CLOSE
WITH_NNBSP = dict(DOCS, **{"en-dclm": DOCS["en-dclm"] + [("a4", "it is 10" + NNBSP + "000 m long")]})
DROP_C1 = '''
import re

C1 = re.compile("[" + chr(0x80) + "-" + chr(0x9F) + "]")


def clean(doc):
    return ("drop", doc["text"]) if C1.search(doc["text"]) else ("keep", doc["text"])
'''


def built(tmp_path, docs=WITH_NNBSP):
    clean_py, root = sample(tmp_path, docs)
    Path(clean_py).write_text(DROP_C1, encoding="utf-8")
    fixtures, sheet = tmp_path / "fixtures.json", tmp_path / "sheet.csv"
    assert fx.main(["build", clean_py, root, str(fixtures), str(sheet)]) == 0
    return clean_py, root, fixtures, sheet


def read_sheet(sheet):
    with open(sheet, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_build_writes_the_sheet_and_a_fixtures_file_with_no_text(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    raw = fixtures.read_text(encoding="utf-8")
    rows = json.loads(raw)["rows"]
    got = [(r["rule"], r["pack"], r["doc_id"], r["start"] is None) for r in rows]
    assert got == [("C1R", "en-dclm", "a1", False), ("C1R", "en-nemotroncc", "b1", False),
                   ("C1R", "en-nemotroncc", "b1", True), ("C1R", "math-finemath", "c1", False),
                   ("C1R2", "en-dclm", "a1", False), ("C1R2", "en-nemotroncc", "b1", True),
                   ("C1R2", "math-finemath", "c1", False), ("NNBSP", "en-dclm", "a4", False),
                   ("C1R", "math-finemath", "c1", False)]
    assert [r["row"] for r in rows] == [f"R{i:03d}" for i in range(1, 10)]
    for _, text in [t for docs in WITH_NNBSP.values() for t in docs]:
        assert text not in raw
    assert GREEK not in raw and all(r["label"] is None for r in rows)
    s = {r["row"]: r for r in read_sheet(sheet)}
    assert s["R001"]["after"].count(O + RDQ + C) == 1 and "<009D>" + C in s["R001"]["before"]
    assert s["R003"]["change"] == "v1.3 action drop -> keep"
    assert s["R003"]["after"] == s["R006"]["after"] == "a " + O + RDQ + C + " " + GREEK + " b"
    assert s["R005"]["after"].count(O + RSQ + C) == 1 and s["R005"]["change"] == "cp1252, no C1 control"
    assert s["R007"]["after"].count(O + THETA + C) == 1
    assert "10" + O + "<202F>" + C + "000" in s["R008"]["before"] and "10" + O + " " + C + "000" in s["R008"]["after"]
    assert all(r["label"] == "" and r["note"] == "" for r in s.values())


def test_build_stops_on_a_document_that_holds_a_marker(tmp_path):
    docs = dict(WITH_NNBSP, **{"en-dclm": WITH_NNBSP["en-dclm"] + [("a5", O + " " + shown_as(RDQ, "cp1252"))]})
    with pytest.raises(ValueError, match="en-dclm/a5"):
        built(tmp_path, docs)


def test_view_marks_the_change_and_keeps_the_start_of_the_document():
    text = "abcdefghij" * 50
    assert fx.view(text, 100, 101) == text[40:100] + O + "a" + C + text[101:161]
    assert fx.view(text, 5, 6, head=10) == text[:5] + O + "f" + C + text[6:66]
    gap = " " + chr(0x2026) + " "
    assert fx.view(text, 450, 451, head=10) == text[:10] + gap + text[390:450] + O + "a" + C + text[451:]


def test_check_passes_as_built_and_fails_on_a_changed_document(tmp_path, capsys):
    clean_py, root, fixtures, _ = built(tmp_path)
    assert fx.main(["check", clean_py, root, str(fixtures)]) == 0
    assert "FAIL" not in capsys.readouterr().out
    changed = dict(WITH_NNBSP, **{"en-nemotroncc": [("b1", "a " + RDQ + " " + GREEK + " b")]})
    sample(tmp_path, changed)
    Path(clean_py).write_text(DROP_C1, encoding="utf-8")
    assert fx.main(["check", clean_py, root, str(fixtures)]) == 1
    failed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL")]
    assert [line.split()[1] for line in failed] == ["R002", "R003", "R006"]


def write_sheet_rows(path, rows, quoting=csv.QUOTE_MINIMAL):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:   # csv's own CRLF and quoting, as the tool exports
        w = csv.DictWriter(fh, fx.COLUMNS, quoting=quoting)
        w.writeheader()
        w.writerows(rows)


def sent_and_returned(tmp_path, name, rows, filled=None, quoting=csv.QUOTE_MINIMAL):
    """Writes the sheet as sent and as returned, with filled = {row: {column: value}} changed in the returned one."""
    sent, back = tmp_path / f"{name}.csv", tmp_path / f"{name}_returned.csv"
    write_sheet_rows(sent, rows)
    write_sheet_rows(back, [dict(r, **(filled or {}).get(r["row"], {})) for r in rows], quoting)
    return str(sent), str(back)


def test_labels_are_copied_checked_and_counted(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    sent, back = sent_and_returned(tmp_path, "all", rows, {
        "R001": {"label": "right"}, "R002": {"label": " Harm ", "note": "a note stays in the sheet"}})
    assert fx.main(["labels", str(fixtures), "--sheet", sent, back, "reader-1", "2026-12-07"]) == 0
    raw = fixtures.read_text(encoding="utf-8")
    spec = json.loads(raw)
    assert [r["label"] for r in spec["rows"]][:3] == ["right", "harm", None]
    assert spec["meta"]["labels"] == {"right": 1, "harm": 1, "not read": 7}
    assert "a note" not in raw
    sent, back = sent_and_returned(tmp_path, "all", rows, {"R003": {"label": "maybe"}})
    with pytest.raises(ValueError, match="R003"):
        fx.labels(spec, [(sent, back, "reader-1", "2026-12-07")])


def test_labels_record_who_reviewed_which_sheet_and_its_hashes(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    before = fx.rows_sha256(spec)
    sent, back = sent_and_returned(tmp_path, "math", rows, {"R009": {"label": "right"}})
    fx.labels(spec, [(sent, back, "reader-1", "2026-12-07")])
    (rec,) = spec["meta"]["reviews"]
    assert rec == {"sheet": "math.csv", "reviewer": "reader-1", "review_date": "2026-12-07",
                   "sent_sha256": hashlib.sha256(Path(sent).read_bytes()).hexdigest(),
                   "returned_sha256": hashlib.sha256(Path(back).read_bytes()).hexdigest(),
                   "fixtures_rows_sha256": before, "rows": [f"R{i:03d}" for i in range(1, 10)],
                   "row_labels": {"R009": "right"}, "labels": {"not read": 8, "right": 1}}
    assert fx.rows_sha256(spec) == before                  # labels do not change the rows' hash
    sent, back = sent_and_returned(tmp_path, "math", rows, {"R009": {"label": "harm"}})
    fx.labels(spec, [(sent, back, "reader-2", "2026-12-08")])     # another reviewer: a record of its own
    assert [(r["reviewer"], r["labels"]) for r in spec["meta"]["reviews"]] == [
        ("reader-1", {"not read": 8, "right": 1}), ("reader-2", {"not read": 8, "harm": 1})]
    sent, back = sent_and_returned(tmp_path, "math", rows, {"R009": {"label": "unsure"}})
    fx.labels(spec, [(sent, back, "reader-1", "2026-12-09")])     # the same reviewer again: in place of their record
    assert [(r["reviewer"], r["review_date"]) for r in spec["meta"]["reviews"]] == [
        ("reader-1", "2026-12-09"), ("reader-2", "2026-12-08")]
    assert spec["rows"][8]["label"] == "unsure"
    for reviewer, date, why in [("Jane Doe", "2026-12-07", "not a GitHub handle"), ("reader-1", "7 Dec", "YYYY-MM-DD")]:
        with pytest.raises(ValueError, match=why):
            fx.labels(spec, [(sent, back, reviewer, date)])


def test_labels_refuse_a_changed_cell_or_row_and_copy_nothing(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    for filled, why in [({"R002": {"after": rows[1]["after"] + "x"}}, "R002: the returned sheet changes after"),
                        ({"R004": {"before": "", "v13_action": "keep"}}, "R004: the returned sheet changes before, "
                                                                         "v13_action")]:
        sent, back = sent_and_returned(tmp_path, "all", rows, dict(filled, R001={"label": "right"}))
        with pytest.raises(ValueError, match=why):
            fx.labels(spec, [(sent, back, "reader-1", "2026-12-07")])
    sent, _ = sent_and_returned(tmp_path, "all", rows)
    _, short = sent_and_returned(tmp_path, "short", rows[:-1])
    with pytest.raises(ValueError, match="rows are not the sent sheet's"):
        fx.labels(spec, [(sent, short, "reader-1", "2026-12-07")])
    assert all(r["label"] is None for r in spec["rows"]) and "reviews" not in spec["meta"]
    sent, back = sent_and_returned(tmp_path, "all", rows, {"R001": {"label": "right"}}, quoting=csv.QUOTE_ALL)
    assert fx.labels(spec, [(sent, back, "reader-1", "2026-12-07")])["right"] == 1   # other quoting, same cells


def test_build_adds_a_row_for_each_restored_joiner(tmp_path):
    clean_py, root, fixtures, sheet = built(tmp_path)
    row = json.loads(fixtures.read_text(encoding="utf-8"))["rows"][-1]
    assert row["change"] == "cp1252, with a C1 control, ZWJ restored"
    assert row["end"] - row["start"] == 3 and row["out_end"] - row["out_start"] == 1
    assert (row["v13_action"], row["rule_then_v13_action"]) == ("drop", "drop")
    s = read_sheet(sheet)[-1]
    assert (s["row"], s["rule"], s["doc_id"]) == ("R009", "C1R", "c1")
    assert MAN + O + shown_as(ZWJ, "cp1252").replace(chr(0x8D), "<008D>") + C + SCHOOL in s["before"]
    assert MAN + O + "<200D>" + C + SCHOOL in s["after"]
    assert json.loads(fixtures.read_text(encoding="utf-8"))["meta"]["by_rule_and_pack"]["C1R math-finemath ZWJ"] == 1
    assert fx.main(["check", clean_py, root, str(fixtures)]) == 0


def test_labels_come_from_partial_sheets_and_other_rows_keep_theirs(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    s1, b1 = sent_and_returned(tmp_path, "first", rows[:4], {"R001": {"label": "right"}})
    s2, b2 = sent_and_returned(tmp_path, "second", rows[4:], {"R009": {"label": "unsure"}})
    assert b"\r\n" in Path(b1).read_bytes() and Path(b1).read_bytes().startswith(b"\xef\xbb\xbf")
    assert fx.main(["labels", str(fixtures), "--sheet", s1, b1, "reader-1", "2026-12-07",
                    "--sheet", s2, b2, "reader-2", "2026-12-07"]) == 0
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    assert [r["label"] for r in spec["rows"]] == ["right"] + [None] * 7 + ["unsure"]
    assert spec["meta"]["labels"] == {"right": 1, "not read": 7, "unsure": 1}
    s1, b1 = sent_and_returned(tmp_path, "first", rows[:4], {"R001": {"label": "harm"}})
    assert fx.main(["labels", str(fixtures), "--sheet", s1, b1, "reader-1", "2026-12-08"]) == 0
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    assert [r["label"] for r in spec["rows"]] == ["harm"] + [None] * 7 + ["unsure"]
    assert [(r["sheet"], r["review_date"]) for r in spec["meta"]["reviews"]] == [("first.csv", "2026-12-08"),
                                                                                  ("second.csv", "2026-12-07")]


def test_a_second_reader_labels_only_the_rows_sent_back_and_both_readers_stay_recorded(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    first = {r["row"]: {"label": "unsure" if r["row"] in ("R002", "R005") else "right"} for r in rows}
    sent, back = sent_and_returned(tmp_path, "all", rows, first)
    assert fx.main(["labels", str(fixtures), "--sheet", sent, back, "reader-1", "2026-12-07"]) == 0
    second = {"R002": {"label": "right"}, "R005": {"label": "unsure"}}
    _, back2 = sent_and_returned(tmp_path, "all_second", rows, second)
    assert fx.main(["labels", str(fixtures), "--sheet", sent, back2, "reader-2", "2026-12-07"]) == 0
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    assert [r["label"] for r in spec["rows"]] == ["right", "right", "right", "right", "unsure"] + ["right"] * 4
    one, two = spec["meta"]["reviews"]
    assert (one["reviewer"], one["sheet"], one["labels"]) == ("reader-1", "all.csv", {"right": 7, "unsure": 2})
    assert (two["reviewer"], two["sheet"], two["labels"]) == ("reader-2", "all.csv", {"not read": 7, "right": 1,
                                                                                       "unsure": 1})
    assert (one["row_labels"]["R002"], two["row_labels"]) == ("unsure", {"R002": "right", "R005": "unsure"})
    assert one["sent_sha256"] == two["sent_sha256"] and one["returned_sha256"] != two["returned_sha256"]


def test_a_record_only_import_records_a_further_reader_and_changes_no_label(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    sent, back = sent_and_returned(tmp_path, "all", rows, {r["row"]: {"label": "right"} for r in rows})
    assert fx.main(["labels", str(fixtures), "--sheet", sent, back, "reader-1", "2026-12-07"]) == 0
    _, back2 = sent_and_returned(tmp_path, "all_second", rows, {"R002": {"label": "unsure"}})
    assert fx.main(["labels", str(fixtures), "--sheet", sent, back2, "reader-2", "2026-12-07"]) == 0
    before = json.loads(fixtures.read_text(encoding="utf-8"))
    _, back3 = sent_and_returned(tmp_path, "all_third", rows, {"R001": {"label": "harm"}, "R002": {"label": "right"}})
    assert fx.main(["labels", str(fixtures), "--record-only", "--sheet", sent, back3, "reader-3", "2026-12-08"]) == 0
    after = json.loads(fixtures.read_text(encoding="utf-8"))
    assert after["rows"] == before["rows"]                 # every label as it was: R002 stays the second reader's
    assert [r["label"] for r in after["rows"]][:2] == ["right", "unsure"]
    assert {k: v for k, v in after["meta"].items() if k != "reviews"} == {
        k: v for k, v in before["meta"].items() if k != "reviews"}
    assert after["meta"]["reviews"][:2] == before["meta"]["reviews"]
    (third,) = after["meta"]["reviews"][2:]
    assert (third["reviewer"], third["record_only"], third["row_labels"]) == (
        "reader-3", True, {"R001": "harm", "R002": "right"})
    assert "record_only" not in before["meta"]["reviews"][0]


def test_compare_shows_what_an_import_changed_by_card(tmp_path, capsys):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    before = tmp_path / "before.json"
    before.write_bytes(fixtures.read_bytes())
    sent, back = sent_and_returned(tmp_path, "all", rows, {"R001": {"label": "right"}, "R008": {"label": "unsure"}})
    assert fx.main(["labels", str(fixtures), "--sheet", sent, back, "reader-1", "2026-12-07"]) == 0
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (before, fixtures))
    got = fx.compare(a, b)
    assert got["rows"] == 9 and got["rows_sha256"][0] == got["rows_sha256"][1] == fx.rows_sha256(a)
    assert got["labels_changed"] == {"R001": [None, "right"], "R008": [None, "unsure"]}
    assert (got["meta_changed"], got["other_keys_changed"]) == (["labels", "reviews"], [])
    assert (got["unsure_after"], got["harm_after"]) == (["R008"], [])
    assert got["by_card"]["before"] == {"C1R2 (no card)": {"not read": 3}, "DA-A1-007": {"not read": 1},
                                        "DA-A3-003": {"not read": 3}, "DA-A3-004": {"not read": 2}}
    assert got["by_card"]["after"] == {"C1R2 (no card)": {"not read": 3}, "DA-A1-007": {"unsure": 1},
                                       "DA-A3-003": {"not read": 2, "right": 1}, "DA-A3-004": {"not read": 2}}
    assert fx.compare(b, b)["labels_changed"] == {} and fx.compare(b, b)["meta_changed"] == []
    capsys.readouterr()
    assert fx.main(["compare", str(before), str(fixtures)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert 'DA-A3-003: {"not read": 3} -> {"not read": 2, "right": 1}' in out
    assert json.loads(out[-1])["labels_changed"] == {"R001": [None, "right"], "R008": [None, "unsure"]}
    with pytest.raises(ValueError, match="same row ids"):
        fx.compare(a, dict(b, rows=b["rows"][:-1]))


def test_labels_refuse_a_row_on_two_sheets_or_not_in_the_fixtures_and_copy_nothing(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    s1, b1 = sent_and_returned(tmp_path, "first", rows[:2], {"R001": {"label": "right"}})
    s2, b2 = sent_and_returned(tmp_path, "second", rows[1:3])
    with pytest.raises(ValueError, match="R002: on two sheets"):
        fx.labels(spec, [(s1, b1, "reader-1", "2026-12-07"), (s2, b2, "reader-2", "2026-12-07")])
    s2, b2 = sent_and_returned(tmp_path, "second", [dict(rows[2], row="R999")])
    with pytest.raises(ValueError, match="R999"):
        fx.labels(spec, [(s1, b1, "reader-1", "2026-12-07"), (s2, b2, "reader-2", "2026-12-07")])
    assert all(r["label"] is None for r in spec["rows"]) and "reviews" not in spec["meta"]


def test_shown_marks_invisible_characters():
    text = "a" + chr(0xA0) + "b\nc" + chr(0x200D) + chr(0x85) + " d"
    assert fx.shown(text) == "a<00A0>b" + chr(0x23CE) + "c<200D><0085> d"
