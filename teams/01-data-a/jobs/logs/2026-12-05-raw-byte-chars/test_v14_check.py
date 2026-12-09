"""CPU tests for v14_check.py, on a small made-up sample v0 and stand-in v1.3, v1.4 and v1.5 cleaners of the generated
form (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_v14_check.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vc, fx = _load("v14_check"), _load("fixtures_team1")
from test_c1_controls import DOCS, RDQ, sample  # noqa: E402
from test_candidate_rules import shown_as  # noqa: E402

NNBSP = chr(0x202F)
# #1463's R021 as #1557's test writes it: garbled more than once, so the repair leaves a lead pair behind
R021 = "".join(map(chr, (0xC3, 0x83, 0xE2, 0x80, 0x9A, 0xC3, 0x82, 0xC2, 0xA0))) + "..."
DOCS_V14 = dict(DOCS, **{"en-dclm": DOCS["en-dclm"] + [
    ("a4", "it is 10" + NNBSP + "000 m long"),                          # a U+202F only
    ("a5", "q " + shown_as(RDQ, "cp1252") + " 5" + NNBSP + "km"),      # a C1 control and a U+202F
    ("a6", "w " + shown_as(RDQ, "cp1252") + " mail me@example.com"),   # a C1 control and an address
    ("a7", "z " + R021 + " end"),                                      # still broken after the repair
]})

CLEANER = '''
import re
import sys

sys.path.insert(0, @HERE@)
import candidate_rules as cr

CLEANER_VERSION = @VERSION@
@DISABLED@
KEEP_EXAMPLE = @KEEP@
C1 = re.compile("[" + chr(0x80) + "-" + chr(0x9F) + "]")
MAIL = re.compile("[a-z]+@[a-z.]+")
EN = frozenset({"en-dclm", "en-fineweb-edu", "en-nemotroncc", "en-nemotroncc-synth"})
MATH = frozenset({"math-finemath", "math-megamath"})


def _card(rule):
    def make():
        return lambda d: cr.RULES[rule](d["text"])
    return make


STILL_BROKEN = re.compile("[" + chr(0x80) + "-" + chr(0x9F) + "]|[" + chr(0xC3) + chr(0xC2) + "][" + chr(0x80) + "-"
                          + chr(0x9F) + chr(0xA0) + "]")


def _c1_card(rule):
    def make():
        def f(d):
            action, out = cr.RULES[rule](d["text"])
            if out != d["text"] and STILL_BROKEN.search(out):    # still broken: repair nothing
                return ("keep", d["text"])
            return action, out
        return f
    return make


def _drop_c1():
    return lambda d: ("drop", d["text"]) if C1.search(d["text"]) else ("keep", d["text"])


def _drop_c1_math():
    return lambda d: ("drop", d["text"]) if C1.search(d["text"]) else ("keep", d["text"])


def _km():
    return lambda d: ("fix", d["text"].replace("km", "kilometres"))


def _f1_rule():
    return lambda d: ("keep", d["text"])


def _f1_007():
    def f(d):
        def mask(m):
            return m.group() if KEEP_EXAMPLE and m.group().endswith("@example.com") else "<EMAIL>"
        new = MAIL.sub(mask, d["text"])
        return ("fix" if new != d["text"] else "keep", new)
    return f


_a3_en, _a1_en, _a3_m, _a1_m = _c1_card(@C1_RULE@), _card("NNBSP"), _c1_card("C1R"), _card("NNBSP")
SCOPE = {"DA-A3-003": EN, "DA-A1-007": EN, "DA-A3-004": MATH, "DA-A1-008": MATH, "DA-X1-001": EN, "DA-X1-002": MATH,
         "DA-X1-003": EN, "f1_rule.py": EN | MATH, "DA-F1-007": EN | MATH}
_RULE = {"DA-A3-003": _a3_en, "DA-A1-007": _a1_en, "DA-A3-004": _a3_m, "DA-A1-008": _a1_m, "DA-X1-001": _drop_c1,
         "DA-X1-002": _drop_c1_math, "DA-X1-003": _km, "f1_rule.py": _f1_rule, "DA-F1-007": _f1_007}
_ID = {make: rid for rid, make in _RULE.items()}
_PIPELINES = @PIPELINES@
_FAMILY = {pack: family for family, rules in _PIPELINES.items() for make in rules for pack in SCOPE[_ID[make]]}
_shared_f1_rule = _f1_rule
_SHARED = (_f1_007,)


def _run(doc, *factories):
    d = dict(doc)
    for make in factories:
        if _ID[make] in globals().get("DISABLED_RULES", ()) or doc.get("pack_id") not in SCOPE[_ID[make]]:
            continue
        action, text = make()(d)
        if action == "drop":
            return ("drop", doc["text"])
        d["text"] = text
    return ("fix" if d["text"] != doc["text"] else "keep", d["text"])


def clean(doc):
    return _run(doc, *_PIPELINES[_FAMILY[doc["pack_id"]]]@SKIP@, _shared_f1_rule, *_SHARED)
'''
V13_PIPELINES = '{"english": (_drop_c1,), "math": (_drop_c1_math,)}'
V14_PIPELINES = '{"english": (_a3_en, _a1_en, _drop_c1), "math": (_a3_m, _a1_m, _drop_c1_math)}'


def cleaner(tmp_path, name, version, keep, pipelines, c1_rule="C1R", skip="", disabled=()):
    off = f"DISABLED_RULES = frozenset({sorted(disabled)!r})" if disabled else ""   # v1.5 has the set; v1.3, v1.4 not
    src = (CLEANER.replace("@HERE@", repr(str(HERE))).replace("@VERSION@", repr(version))
           .replace("@KEEP@", repr(keep)).replace("@PIPELINES@", pipelines).replace("@C1_RULE@", repr(c1_rule))
           .replace("@SKIP@", skip).replace("@DISABLED@", off))
    path = tmp_path / f"{name}.py"
    path.write_text(src, encoding="utf-8")
    return str(path)


def setup(tmp_path, docs=DOCS_V14, v13_pipelines=V13_PIPELINES, **v14):
    """(v1.3 path, newer path, sample v0, fixtures path, out path), with fixtures built under the stand-in v1.3. The
    newer cleaner is v1.4 unless version is given."""
    _, root = sample(tmp_path, docs)
    v13 = cleaner(tmp_path, "v13", "1.3", False, v13_pipelines)
    v14_path = cleaner(tmp_path, "v14", v14.pop("version", "1.4"), True, v14.pop("pipelines", V14_PIPELINES), **v14)
    fixtures = tmp_path / "fixtures.json"
    assert fx.main(["build", v13, root, str(fixtures), str(tmp_path / "sheet.csv")]) == 0
    return v13, v14_path, root, str(fixtures), str(tmp_path / "v14_check.json")


def results(fixtures, out):
    rows = {r["row"]: r for r in json.loads(Path(fixtures).read_text(encoding="utf-8"))["rows"]}
    got = json.loads(Path(out).read_text(encoding="utf-8"))
    return got, [dict(r, doc_id=rows[r["row"]]["doc_id"], start=rows[r["row"]]["start"]) for r in got["rows"]]


def test_every_row_passes_and_each_class_is_named(tmp_path):
    v13, v14, root, fixtures, out = setup(tmp_path)
    assert vc.main([v13, v14, root, fixtures, out]) == 0
    got, rows = results(fixtures, out)
    assert got["summary"]["rows"] == len(rows) and all(r["ok"] for r in rows)
    for r in rows:
        want = {"a5": vc.OTHER, "a6": vc.CHANGE, "a7": vc.STILL}.get(r["doc_id"], vc.SAME)
        assert r["class"] == want, r
        assert r["checked_as"] == ("C1R" if r["rule"] == "C1R2" else r["rule"])
        assert r["still_broken"] == (r["doc_id"] in ("a1", "c1", "a7"))  # a1, c1: C1 controls left, dropped either way
    a7 = [r for r in rows if r["doc_id"] == "a7"]
    assert {r["start"] is None for r in a7} == {True, False}          # a span row and an action row
    assert all(r["action_differs"] and (r["reviewed_action"], r["v14_action"]) == ("kept", "drop") for r in a7)
    assert all(r["span_ok"] for r in a7 if r["start"] is not None)   # the span stays as it came in
    a5 = [r for r in rows if r["doc_id"] == "a5"]
    assert {r["checked_as"] for r in a5} == {"C1R", "NNBSP"}
    for r in a5:
        assert r["other_cards"] == (["DA-A1-007"] if r["checked_as"] == "C1R" else ["DA-A3-003"])
        assert r["action_differs"] == (r["checked_as"] == "NNBSP")   # v1.3 drops it with its C1 control left
    assert all(r["v14_rules"] == ["DA-F1-007"] for r in rows if r["doc_id"] == "a6")
    assert {r["card"] for r in rows if r["pack"] == "math-finemath"} == {"DA-A3-004"}
    assert all((r["span_ok"] is None) == (r["start"] is None) for r in rows)


def test_the_output_holds_no_text(tmp_path):
    v13, v14, root, fixtures, out = setup(tmp_path)
    vc.main([v13, v14, root, fixtures, out])
    raw = Path(out).read_text(encoding="utf-8")
    for _, text in [t for docs in DOCS_V14.values() for t in docs]:
        assert text not in raw
    assert "example.com" not in raw and "EMAIL" not in raw
    meta = json.loads(raw)["meta"]
    assert meta["v14_cleaner_version"] == "1.4" and "v14_disabled_rules" not in meta


def test_a_card_unlike_the_reviewed_rule_fails(tmp_path):
    v13, v14, root, fixtures, out = setup(tmp_path, c1_rule="NNBSP")  # the English C1 card does not repair
    assert vc.main([v13, v14, root, fixtures, out]) == 1
    _, rows = results(fixtures, out)
    bad = {r["doc_id"] for r in rows if "cards differ from the reviewed rules" in r["problems"]}
    assert {"a5", "b1"} <= bad and "c1" not in bad                   # the math card is still C1R


def test_a_rule_only_v14_runs_is_named_where_it_changes_the_document(tmp_path):
    pipelines = V14_PIPELINES.replace("_a1_en, _drop_c1", "_a1_en, _km, _drop_c1")
    v13, v14, root, fixtures, out = setup(tmp_path, pipelines=pipelines)
    assert vc.main([v13, v14, root, fixtures, out]) == 0
    _, rows = results(fixtures, out)
    named = {r["doc_id"]: r["v14_rules"] for r in rows if r["class"] == vc.CHANGE}
    assert named == {"a5": ["DA-X1-003"], "a6": ["DA-F1-007"]}


def test_a_rule_v15_switches_off_is_named_where_v13_changes_the_document(tmp_path):
    v13p = V13_PIPELINES.replace("(_drop_c1,)", "(_km, _drop_c1)")      # v1.3 runs DA-X1-003; v1.5 has it, switched off
    v15p = V14_PIPELINES.replace("_a1_en, _drop_c1", "_a1_en, _km, _drop_c1")
    v13, v15, root, fixtures, out = setup(tmp_path, v13_pipelines=v13p, pipelines=v15p, version="1.5",
                                           disabled={"DA-X1-003"})
    assert vc.main([v13, v15, root, fixtures, out]) == 0
    got, rows = results(fixtures, out)
    assert all(r["ok"] for r in rows) and not any(r["class"] == vc.CHANGE for r in rows)
    named = {r["doc_id"]: r["v14_rules"] for r in rows if r["class"] == "v1.5 change"}
    assert named == {"a5": ["DA-X1-003"], "a6": ["DA-F1-007"]}       # a5 holds "km", a6 an address
    assert got["meta"]["v14_cleaner_version"] == "1.5" and got["meta"]["v14_disabled_rules"] == ["DA-X1-003"]
    assert set(got["summary"]["v14_change_rows"]) == {r["row"] for r in rows if r["doc_id"] in named}


def test_a_rule_both_cleaners_run_alike_is_not_named(tmp_path):
    docs = dict(DOCS_V14, **{"en-dclm": DOCS_V14["en-dclm"] + [
        ("a8", "v " + shown_as(RDQ, "cp1252") + " 3 km, mail you@example.com")]})   # km changes in both cleaners
    v13p = V13_PIPELINES.replace("(_drop_c1,)", "(_km, _drop_c1)")
    v14p = V14_PIPELINES.replace("_a1_en, _drop_c1", "_a1_en, _km, _drop_c1")
    v13, v14, root, fixtures, out = setup(tmp_path, docs=docs, v13_pipelines=v13p, pipelines=v14p)
    assert vc.main([v13, v14, root, fixtures, out]) == 0
    _, rows = results(fixtures, out)
    named = {r["doc_id"]: r["v14_rules"] for r in rows if r["class"] == vc.CHANGE}
    assert named == {"a6": ["DA-F1-007"], "a8": ["DA-F1-007"]}       # only the rule whose v1.4 version differs


def test_a_rule_replaced_by_another_is_not_explained(tmp_path):
    pipelines = V14_PIPELINES.replace("_a1_en, _drop_c1", "_a1_en, _km")
    v13, v14, root, fixtures, out = setup(tmp_path, pipelines=pipelines)
    assert vc.main([v13, v14, root, fixtures, out]) == 1
    _, rows = results(fixtures, out)
    assert {r["doc_id"] for r in rows if not r["ok"]} == {"a1", "a5", "a6", "a7"}   # a1, a7: no drop rule left
    assert all(r["problems"] == ["not explained (v1.3 only ['DA-X1-001'], v1.4 only ['DA-X1-003'])"]
               for r in rows if not r["ok"])


def test_the_cards_must_run_first(tmp_path):
    pipelines = V14_PIPELINES.replace("(_a3_en, _a1_en, _drop_c1)", "(_drop_c1, _a3_en, _a1_en)")
    v13, v14, root, fixtures, out = setup(tmp_path, pipelines=pipelines)
    with pytest.raises(ValueError, match="do not run first"):
        vc.main([v13, v14, root, fixtures, out])


def test_clean_must_match_the_rules_run_here(tmp_path):
    v13, v14, root, fixtures, out = setup(tmp_path, skip="[2:]")     # clean() leaves out the cards
    with pytest.raises(SystemExit, match="v1.4 clean"):
        vc.main([v13, v14, root, fixtures, out])


def test_a_fixtures_row_that_no_longer_matches_stops_the_check(tmp_path):
    v13, v14, root, fixtures, out = setup(tmp_path)
    spec = json.loads(Path(fixtures).read_text(encoding="utf-8"))
    spec["rows"][0]["before_sha256"] = "0" * 64
    Path(fixtures).write_text(json.dumps(spec), encoding="utf-8")
    assert vc.main([v13, v14, root, fixtures, out]) == 1
    assert not Path(out).exists()


def test_the_cleaner_versions_are_checked(tmp_path):
    v13, v14, root, fixtures, out = setup(tmp_path)
    with pytest.raises(SystemExit, match="want 1.3, 1.4"):
        vc.main([v14, v13, root, fixtures, out])
