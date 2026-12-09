"""CPU tests for harm_candidates.py, with stand-in cleaners (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_harm_candidates.py
"""
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("harm_candidates", Path(__file__).with_name("harm_candidates.py"))
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)

KEEP = SimpleNamespace(clean=lambda doc: ("keep", doc["text"]))
COLLAPSE = SimpleNamespace(clean=lambda doc: ("fix", re.sub(" {2,}", " ", doc["text"])))   # acts on plain spaces only


def docs(*texts):
    return [{"doc_id": f"d{i}", "text": t} for i, t in enumerate(texts)]


def test_nnbsp_mapping_alone_and_through_a_cleaner():
    rows = docs("1\u202f000 km", "a \u202fb", "x\u202f!")
    s = hc.nnbsp_part(KEEP, rows)
    assert (s["docs"], s["nnbsp"], s["changed_alone"], s["alone_only_nnbsp_to_space"]) == (3, 3, 3, True)
    assert s["clean_differs_beyond_the_mapping"] == []
    assert s["context"]["between_digits"] == 1 and s["context"]["next_to_space"] == 1 and s["context"]["before_punct"] == 1
    s = hc.nnbsp_part(COLLAPSE, rows)       # "a \u202fb" becomes "a  b", which the cleaner then collapses
    assert s["clean_differs_beyond_the_mapping"] == [{"doc_id": "d1", "action": ["fix", "fix"], "first_difference": 2}]


def test_c1_counts_repairs_and_what_is_left():
    rows = docs("a \u00e2\u0080\u009d b \u00c2\u0085", "don\u0092t", "\u00c3\u0089t\u00e9")
    s = hc.c1_part(KEEP, rows)
    assert (s["sequences_with_c1_repaired"], s["changed_alone"]) == (2, 2)
    assert s["sequences_with_c1_by_reading"] == {"cp1252": {"repaired": 2, "not_decoded": 1},
                                                 "iso8859_7": {"repaired": 0, "not_decoded": 0},
                                                 "cp874": {"repaired": 0, "not_decoded": 0}}
    assert s["after_clean"]["sequences_with_c1_left"] == {"v13": 3, "rule_then_v13": 1}
    assert s["c1_codepoints_before"] == {"U+0080": 1, "U+0085": 1, "U+0089": 1, "U+0092": 1, "U+009D": 1}
    assert s["c1_codepoints_after_rule_alone"] == {"U+0085": 1, "U+0092": 1}
    assert (s["fffd_made"], s["c1_made"], s["c1_after_rule_alone"]) == (0, 0, 2)
    assert s["repairs_give_top"] == {"U+201D": 1, "U+00C9": 1} and s["repairs_give_by_category"] == {"Pf": 1, "Lu": 1}
    assert s["after_clean"]["c1_left"] == {"v13": 5, "rule_then_v13": 2}
    assert s["after_clean"]["docs_whose_clean_output_changes"] == 2 and dict(s["after_clean"]["action_changes"]) == {}
    assert set(s["after_clean"]["quotes_in_changed_docs"]["v13"]) == {"U+0027", "U+0022", "U+2018", "U+2019", "U+201C",
                                                                       "U+201D"}


RQ = chr(0x2019)


def straighten(doc):
    """Like DA-A3-002: the fixer runs only where a mojibake marker is left, and then makes every quote straight."""
    t = doc["text"]
    return ("fix", t.replace(RQ, "'")) if chr(0xE2) in t else ("keep", t)


def test_quotes_where_the_cleaner_output_changes():
    rows = docs(chr(0xE2) + chr(0x80) + chr(0x99) + " it" + RQ + "s", "plain " + RQ)
    s = hc.c1_part(SimpleNamespace(clean=straighten), rows)
    assert dict(s["after_clean"]["action_changes"]) == {"fix->keep": 1}
    q = s["after_clean"]["quotes_in_changed_docs"]
    assert (q["v13"]["U+0027"], q["v13"]["U+2019"]) == (1, 0)
    assert (q["rule_then_v13"]["U+0027"], q["rule_then_v13"]["U+2019"]) == (0, 2)
