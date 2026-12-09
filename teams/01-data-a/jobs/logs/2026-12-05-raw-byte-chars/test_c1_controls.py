"""CPU tests for c1_controls.py, on a small made-up sample v0 and a stand-in cleaner (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_c1_controls.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("c1_controls", HERE / "c1_controls.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
from test_candidate_rules import shown_as  # noqa: E402

RDQ, RSQ, ZWJ = chr(0x201D), chr(0x2019), chr(0x200D)
GREEK = "".join(map(chr, (0x3BB, 0x3CC, 0x3B3, 0x3BF, 0x3C2)))
THAI = "".join(map(chr, (0xE2A, 0xE01, 0xE25, 0xE19, 0xE04, 0xE23)))
MATH_X, LE, THETA = chr(0x1D465), chr(0x2264), chr(0x3B8)
MAN, SCHOOL = chr(0x1F468), chr(0x1F3EB)
OVERLONG = chr(0xE0) + chr(0x20AC) + chr(0x81)     # E0 80 81 as cp1252: holds a C1 control, not UTF-8
DOCS = {
    "en-dclm": [("a1", "x " + shown_as(RDQ, "cp1252") + " y " + shown_as(RSQ, "cp1252") + " don" + chr(0x92) + "t "
                 + OVERLONG + " z"),
                ("a2", "Thai " + THAI + " text"),
                ("a3", "plain")],
    "en-nemotroncc": [("b1", "a " + shown_as(RDQ, "cp1252") + " " + GREEK + " b")],
    "math-finemath": [("c1", "let " + shown_as(MATH_X, "iso8859_7") + " " + shown_as(LE, "cp874") + " "
                       + shown_as(THETA, "cp874") + " " + MAN + shown_as(ZWJ, "cp1252") + SCHOOL + " a" + chr(0x9D)
                       + "b " + OVERLONG)],
}
CLEAN_PY = '''
def clean(doc):
    return ("keep", doc["text"])
'''


def sample(tmp_path, docs=DOCS):
    for pack, rows in docs.items():
        part = tmp_path / "v0" / pack / "Part_1"
        part.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"doc_id": [i for i, _ in rows], "pack_id": [pack] * len(rows),
                                 "text": [t for _, t in rows]}), part / "part-0.parquet")
    (tmp_path / "clean.py").write_text(CLEAN_PY, encoding="utf-8")
    return str(tmp_path / "clean.py"), str(tmp_path / "v0")


def test_build_finds_every_kind_and_writes_no_text(tmp_path):
    clean_py, root = sample(tmp_path)
    out = tmp_path / "c1_controls.json"
    assert cc.main(["build", clean_py, root, str(out)]) == 0
    raw = out.read_text(encoding="utf-8")
    spec = json.loads(raw)
    assert spec["meta"]["by_kind"] == {k: 1 for k in cc.KINDS}
    by = {c["kind"]: c for c in spec["controls"]}
    assert by["p_cp1252_punct"]["rules"]["C1R"]["after_codepoints"] == ["U+201D"]
    assert by["p_read_as_greek_math_letter"]["rules"]["C1R2"]["after_codepoints"] == ["U+1D465"]
    assert by["p_read_as_thai"]["rules"]["C1R"]["after_codepoints"] == ["U+2264"]
    assert by["p_emoji_zwj"]["rules"]["C1R"]["after_codepoints"] == ["U+200D"]
    assert by["d_no_c1_cp874"]["rules"]["C1R"]["outcome"] == "keep"
    assert by["d_no_c1_cp874"]["rules"]["C1R2"]["after_codepoints"] == ["U+03B8"]
    assert by["d_no_c1_cp1252"]["rules"]["C1R2"]["after_codepoints"] == ["U+2019"]
    for k in ("n_lone_c1_en", "n_lone_c1_math", "n_not_decoded_en", "n_not_decoded_math", "n_greek_run", "n_thai_run"):
        assert all(r["outcome"] == "keep" and r["after_sha256"] == by[k]["before_sha256"] for r in by[k]["rules"].values())
    assert set(spec["documents"]) == {"en-dclm/a1", "en-dclm/a2", "en-nemotroncc/b1", "math-finemath/c1"}
    for text in [GREEK, THAI] + [t for rows in DOCS.values() for _, t in rows]:
        assert text not in raw


def test_check_passes_as_built_and_fails_on_a_changed_rule_or_text(tmp_path, monkeypatch, capsys):
    clean_py, root = sample(tmp_path)
    out = str(tmp_path / "c1_controls.json")
    cc.main(["build", clean_py, root, out])
    assert cc.main(["check", clean_py, root, out]) == 0
    assert "FAIL" not in capsys.readouterr().out

    monkeypatch.setitem(cc.cr.RULES, "C1R", lambda t: ("keep", t))       # a C1R that repairs nothing
    assert cc.main(["check", clean_py, root, out]) == 1
    printed = capsys.readouterr().out
    failed = {line.split()[3] for line in printed.splitlines() if line.startswith("FAIL control")}
    assert failed == {"p_cp1252_punct", "p_cp1252", "p_read_as_greek_math_letter", "p_read_as_thai", "p_emoji_zwj"}
    monkeypatch.undo()

    changed = dict(DOCS, **{"en-nemotroncc": [("b1", "a " + RDQ + " " + GREEK + " b")]})
    sample(tmp_path, changed)
    assert cc.main(["check", clean_py, root, out]) == 1
    printed = capsys.readouterr().out
    assert "FAIL document en-nemotroncc/b1 (text differs)" in printed
    assert "FAIL control" in printed and "PASS document math-finemath/c1 C1R" in printed


def test_a_document_broken_twice_gives_no_positive_or_option_2_control(tmp_path):
    twice = "q " + shown_as(RDQ, "cp1252") + " it" + shown_as(shown_as(RSQ, "cp1252"), "cp1252") + "s"
    assert cc.broken_twice(twice) and not cc.broken_twice(DOCS["en-dclm"][0][1])
    clean_py, root = sample(tmp_path, dict(DOCS, **{"en-dclm": [("a0", twice)] + DOCS["en-dclm"]}))
    out = tmp_path / "c1_controls.json"
    cc.main(["build", clean_py, root, str(out)])
    used = {(c["kind"], c["doc_id"]) for c in json.loads(out.read_text(encoding="utf-8"))["controls"]}
    assert ("p_cp1252_punct", "a1") in used and ("d_no_c1_cp1252", "a1") in used
    assert not any(doc == "a0" and kind.startswith(("p_", "d_")) for kind, doc in used)


def test_the_span_under_c1r2_maps_through_its_repairs():
    text = shown_as(LE, "cp874") + " " + shown_as(THETA, "cp874") + " end"
    s = len(shown_as(LE, "cp874")) + 1
    assert cc.c1r2_span(text, s, s + 2) == (2, 3, THETA)
    assert cc.c1r_span(text, s, s + 2) == (2, 4, text[s:s + 2])
    assert cc.c1r2_span(text, 1, 2) is None                      # inside a repair
    assert cc.c1r2_span(text, len(text) - 3, len(text)) == (4, 7, "end")
