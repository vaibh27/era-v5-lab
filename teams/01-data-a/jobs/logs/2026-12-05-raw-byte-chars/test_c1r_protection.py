"""CPU tests for c1_repair_option1.py (C1RP) and c1r_protection_check.py, on small made-up documents and a stand-in
cleaner (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_c1r_protection.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c1_repair_option1 as op1  # noqa: E402
import c1r_protection_check as pc1  # noqa: E402
import candidate_rules as cr  # noqa: E402
from test_candidate_rules import shown_as  # noqa: E402

RDQ, ZWJ = chr(0x201D), chr(0x200D)
Y_ACUTE = chr(0xDD)                      # C3 9D: as cp1252, "A tilde" and a C1 control
MATH_X, LE = chr(0x1D465), chr(0x2264)
MAN, SCHOOL = chr(0x1F468), chr(0x1F3EB)
# Y_ACUTE broken as cp1252, then a C1 control the cp1252 pass leaves: C1R's cp874 pass reads the repaired Y_ACUTE
# (cp874 leaves byte DD undefined) and the C1 control as one sequence, DD 81, and makes U+0741 of them.
REREAD = shown_as(Y_ACUTE, "cp1252") + chr(0x81)

CLEAN_PY = r'''
PACKS = {"en-dclm", "math-finemath"}
SCOPE = {"Q": {"en-dclm"}, "L": {"en-dclm"}, "D": {"en-dclm"}, "F1": PACKS, "S": PACKS}


def _quotes():
    return lambda d: ("fix", d["text"].replace("”", '"'))


def _lines():
    def m(d):
        t = "".join(x for x in d["text"].splitlines(keepends=True) if "DELETE" not in x)
        return ("fix" if t != d["text"] else "keep", t)
    return m


def _drop():
    return lambda d: ("drop", d["text"]) if "DROPME" in d["text"] else ("keep", d["text"])


def _f1():
    return lambda d: ("keep", d["text"])


def _shared():
    return lambda d: ("keep", d["text"])


_RULE = {"Q": _quotes, "L": _lines, "D": _drop, "F1": _f1, "S": _shared}
_ID = {v: k for k, v in _RULE.items()}
_PIPELINES = {"english": (_quotes, _lines, _drop), "math": ()}
_FAMILY = {"en-dclm": "english", "math-finemath": "math"}
_shared_f1_rule = _f1
_SHARED = (_shared,)


def _run(doc, *factories):
    d = dict(doc)
    for make in factories:
        if doc.get("pack_id") not in SCOPE[_ID[make]]:
            continue
        a, t = make()(d)
        if a == "drop":
            return ("drop", doc["text"])
        d["text"] = t
    return ("fix" if d["text"] != doc["text"] else "keep", d["text"])


def clean(doc):
    return _run(doc, *_PIPELINES[_FAMILY[doc["pack_id"]]], _shared_f1_rule, *_SHARED)
'''


def stand_in(tmp_path, source=CLEAN_PY):
    path = tmp_path / "clean.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("clean_stand_in", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return str(path), mod


def test_c1r_reads_a_repair_again_and_c1rp_keeps_it():
    text = "zebra " + REREAD + " quokka"
    assert cr.RULES["C1R"](text)[1] == "zebra " + chr(0x741) + " quokka"
    assert op1.RULES["C1RP"](text) == ("fix", "zebra " + Y_ACUTE + chr(0x81) + " quokka")
    out, reread = pc1.c1r_reread(text)
    assert out == cr.RULES["C1R"](text)[1]
    assert reread == [("cp1252", "cp874", True)]
    parts, left = op1.c1_repair_protected_parts(text)
    assert [src for _, src in parts if src] == [("cp1252", shown_as(Y_ACUTE, "cp1252"))]
    assert left == []


@pytest.mark.parametrize("text", [
    "x " + shown_as(RDQ, "cp1252") + " y",
    "let " + shown_as(MATH_X, "iso8859_7") + " " + shown_as(LE, "cp874") + " z",
    MAN + shown_as(ZWJ, "cp1252") + SCHOOL,
    "a lone " + chr(0x85) + " and " + chr(0xE0) + chr(0x20AC) + chr(0x81) + " kept",
    "plain text",
])
def test_c1rp_is_c1r_where_no_later_pass_reads_a_repair(text):
    assert op1.RULES["C1RP"](text) == cr.RULES["C1R"](text)
    assert pc1.c1r_reread(text)[1] == []


def test_each_repair_is_in_the_output_at_its_offsets():
    text = "x " + shown_as(RDQ, "cp1252") + " y " + REREAD + " " + shown_as(MATH_X, "iso8859_7")
    parts = op1.c1_repair_protected_parts(text)[0]
    out = "".join(p for p, _ in parts)
    reps = pc1.repairs_of(parts)
    assert [(r[4], r[6]) for r in reps] == [("cp1252", RDQ), ("cp1252", Y_ACUTE), ("iso8859_7", MATH_X)]
    for s, e, os_, oe, _, seq, new in reps:
        assert text[s:e] == seq and out[os_:oe] == new


def test_move_follows_kept_removed_and_replaced_characters():
    before = "one " + RDQ + " two\nDELETE " + MATH_X + "\nthree\n"
    after = 'one " two\nthree\n'
    i_rdq, i_x, i_t = before.index(RDQ), before.index(MATH_X), before.index("three")
    got = pc1.move(before, after, {i_rdq, i_x, i_t})
    assert got[i_rdq] == ("replaced", "U+0022", 1)
    assert got[i_x] == ("removed",)
    assert after[got[i_t]:got[i_t] + 5] == "three"


def test_through_clean_names_the_rule_and_the_drop(tmp_path):
    _, clean = stand_in(tmp_path)
    text = "say " + RDQ + " now\nDELETE " + MATH_X + "\nkeep\n"
    row = {"doc_id": "d", "pack_id": "en-dclm", "text": text}
    action, dropped, fate = pc1.through_clean(clean, row, text, [text.index(RDQ), text.index(MATH_X)])
    assert (action, dropped) == ("fix", None)
    assert fate == {text.index(RDQ): ("Q", "replaced by U+0022 (block of 1)"), text.index(MATH_X): ("L", "removed")}
    row = dict(row, text="DROPME " + RDQ)
    assert pc1.through_clean(clean, row, row["text"], [7])[:2] == ("drop", "D")


def sample(tmp_path, docs):
    for pack, rows in docs.items():
        part = tmp_path / "v0" / pack / "Part_1"
        part.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"doc_id": [i for i, _ in rows], "pack_id": [pack] * len(rows),
                                 "text": [t for _, t in rows]}), part / "part-0.parquet")
    return str(tmp_path / "v0")


E1 = "zebra " + shown_as(RDQ, "cp1252") + " now\nDELETE " + shown_as(RDQ, "cp1252") + "\nquokka\n"
DOCS = {
    "en-dclm": [("e1", E1), ("e2", "zebra " + REREAD + " quokka"), ("e3", "DROPME " + shown_as(RDQ, "cp1252")),
                ("e4", "zebra " + chr(0x85) + " quokka"), ("e5", "no control here")],
    "math-finemath": [("m1", "let " + shown_as(MATH_X, "iso8859_7") + " and " + MAN + shown_as(ZWJ, "cp1252")
                       + SCHOOL)],
}


def fixtures(tmp_path):
    s = len("zebra ")
    rows = [{"row": "R001", "rule": "C1R", "pack": "en-dclm", "split_folder": "Part_1", "doc_id": "e1",
             "start": s, "end": s + 3, "out_start": s, "out_end": s + 1,
             "before_sha256": pc1.sha(shown_as(RDQ, "cp1252")), "after_sha256": pc1.sha(RDQ)},
            {"row": "R002", "rule": "C1R", "pack": "en-dclm", "split_folder": "Part_1", "doc_id": "e3",
             "start": None, "end": None, "out_start": None, "out_end": None, "v13_action": "drop",
             "rule_then_v13_action": "drop", "before_sha256": pc1.sha(DOCS["en-dclm"][2][1]),
             "after_sha256": pc1.sha("")},
            {"row": "R003", "rule": "NNBSP", "pack": "en-dclm", "split_folder": "Part_1", "doc_id": "e5"}]
    path = tmp_path / "fixtures.json"
    path.write_text(json.dumps({"meta": {}, "rows": rows}), encoding="utf-8")
    return str(path)


def test_main_counts_and_writes_no_text(tmp_path, capsys):
    clean_py, _ = stand_in(tmp_path)
    root, out = sample(tmp_path, DOCS), tmp_path / "check.json"
    assert pc1.main([clean_py, root, str(out), "--fixtures", fixtures(tmp_path)]) == 0
    raw, printed = out.read_text(encoding="utf-8"), capsys.readouterr().out
    for word in ("zebra", "quokka", "DROPME", "DELETE"):
        assert word not in raw and word not in printed
    got = json.loads(raw)
    en, math = got["packs"]["en-dclm"], got["packs"]["math-finemath"]
    assert (en["docs_with_c1"], en["docs_changed"], en["repairs"], en["repairs_in_output_as_repaired"]) == (4, 3, 4, 4)
    assert (en["c1r_sequences_reread"], en["c1r_sequences_reread_changed"], en["docs_c1rp_differs_from_c1r"]) == (1, 1, 1)
    assert en["v13_changes_repaired_chars"] == {"Q: U+201D replaced by U+0022 (block of 1)": 2}
    assert en["v13_drops"] == [{"doc_id": "e3", "by": "D", "v13_on_raw_text": "drop"}]
    assert (en["repaired_chars_in_docs_v13_keeps"], en["repaired_chars_v13_keeps"]) == (3, 1)
    assert math["zwj_repairs"] == {"repairs": 1, "docs": 1, "kept_after_v13": 1}
    assert math["v13_changes_repaired_chars"] == {}
    fx = {f["row"]: f for f in got["fixtures_c1r"]}
    assert set(fx) == {"R001", "R002"}
    assert fx["R001"]["ok"] and fx["R001"]["v13"] == [["Q", "replaced by U+0022 (block of 1)"]]
    assert fx["R002"]["ok"] and fx["R002"]["action"] == ["drop", "drop"]


def test_a_cleaner_that_is_not_its_rules_in_order_fails_loudly(tmp_path, capsys):
    clean_py, _ = stand_in(tmp_path, CLEAN_PY + '\n\ndef clean(doc):\n    return ("keep", doc["text"])\n')
    root = sample(tmp_path, DOCS)
    assert pc1.main([clean_py, root, str(tmp_path / "check.json"), "--fixtures", fixtures(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().out
    assert not (tmp_path / "check.json").exists()
