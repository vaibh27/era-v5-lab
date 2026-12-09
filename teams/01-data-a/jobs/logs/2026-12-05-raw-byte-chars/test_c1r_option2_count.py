"""CPU tests for c1r_option2_count.py, with a stand-in cleaner (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_c1r_option2_count.py
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("c1r_option2_count", HERE / "c1r_option2_count.py")
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)
from test_candidate_rules import shown_as  # noqa: E402

KEEP = SimpleNamespace(clean=lambda doc: ("keep", doc["text"]))
LE, THETA, DEGREE = chr(0x2264), chr(0x3B8), chr(0xB0)
SAKON_NAKHON = "".join(map(chr, (0xE2A, 0xE01, 0xE25, 0xE19, 0xE04, 0xE23)))   # CA A1 C5 B9 A4 C3 in cp874
PHASA_THAI = "".join(map(chr, (0xE20, 0xE32, 0xE29, 0xE32, 0xE44, 0xE17, 0xE22)))   # holds no UTF-8-shaped pair


def test_gain_and_risk_counts():
    rows = [{"doc_id": "d0", "text": shown_as("0" + LE + THETA + LE + "90" + DEGREE, "cp874")},
            {"doc_id": "d1", "text": shown_as(LE, "cp874") + " " + SAKON_NAKHON + " " + PHASA_THAI},
            {"doc_id": "d2", "text": "don" + chr(0x92) + "t"}]
    examples = []
    s = oc.option2_part(KEEP, "p", rows, examples)
    assert (s["docs"], s["changed_by_c1r"], s["changed_by_c1r2"], s["changed_beyond_c1r"]) == (3, 2, 2, 2)
    assert s["c1_repairs_differ_from_c1r"] == []
    g = s["gain"]
    assert g["sequences_without_c1_by_reading"]["cp874"] == {"repaired": 4, "not_decoded": 0, "docs": 2}
    assert g["sequences_without_c1_by_reading"]["iso8859_7"] == {"repaired": 0, "not_decoded": 0, "docs": 0}
    assert g["repairs_give_by_class"] == {"cp874": {"Greek letter or mark": 1, "symbol": 1, "IPA or other Latin": 1,
                                                    "Latin Extended letter": 1}}
    assert g["letters_in_docs_c1r_found_broken"] == {"cp874": {"docs": 2, "raw": 23, "after_c1r": 17, "after_c1r2": 9}}
    r = s["risk"]
    assert r["docs_with_a_run_of_4_letters_after_c1r"] == {"iso8859_7": 0, "cp874": 1}
    assert r["runs_c1r2_changes"] == {"iso8859_7": 0, "cp874": 1} and r["docs_where_c1r2_changes_a_run"]["cp874"] == ["d1"]
    assert r["docs_changed_beyond_c1r_with_a_run_of_4_letters_left"] == {"iso8859_7": [], "cp874": ["d1"]}
    assert (r["fffd_made"], r["docs_where_c1_controls_are_added"]) == (0, 0)
    assert r["repairs_without_c1_next_to_a_letter_left"] == {"cp1252": 0, "iso8859_7": 0, "cp874": 1}
    assert r["docs_with_such_repairs"]["cp874"] == ["d1"]
    c = s["after_clean"]
    assert (c["docs_whose_clean_output_differs"], c["action_changes"]) == (2, {})
    assert c["letters_left"]["cp874"] == {"c1r_then_v13": 17, "c1r2_then_v13": 9}
    assert [(e["doc_id"], e["flag"]) for e in examples] == [("d1", "next_to_letter"), ("d1", "run_changed"),
                                                            ("d1", "run_left")]
    assert examples[0]["context"] == LE + " " + chr(0x2A1) + "[" + chr(0x179) + "]" + SAKON_NAKHON[4:] + " " + PHASA_THAI
    assert examples[1]["run"] == SAKON_NAKHON and examples[2]["run"] == PHASA_THAI


def test_restoring_a_replacement_character_is_counted():
    rows = [{"doc_id": "d0", "text": shown_as(chr(0x3B8), "cp874") + shown_as(LE + chr(0xFFFD), "cp874")}]
    s = oc.option2_part(KEEP, "p", rows, None)
    assert s["risk"]["fffd_made"] == 1


def test_a_dropping_cleaner_is_counted():
    drop = SimpleNamespace(clean=lambda doc: ("drop", "") if THETA in doc["text"] else ("keep", doc["text"]))
    rows = [{"doc_id": "d0", "text": shown_as("0" + LE + THETA, "cp874")}]
    s = oc.option2_part(drop, "p", rows, None)
    assert s["after_clean"]["action_changes"] == {"keep->drop": 1}
    assert s["after_clean"]["letters_left"]["cp874"] == {"c1r_then_v13": 2, "c1r2_then_v13": 0}


def test_quotes_after_the_cleaner():
    rq = chr(0x2019)
    straighten = SimpleNamespace(clean=lambda doc: ("fix", doc["text"].replace(rq, "'")) if chr(0xE2) in doc["text"]
                                 else ("keep", doc["text"]))
    cp1252_quote = chr(0xE2) + chr(0x20AC) + chr(0x2122)           # the right quote read as cp1252: no C1 control
    rows = [{"doc_id": "d0", "text": shown_as(rq, "latin-1") + " " + cp1252_quote + " it" + rq + "s"}]
    s = oc.option2_part(straighten, "p", rows, None)
    assert s["after_clean"]["action_changes"] == {"fix->keep": 1}
    q = s["after_clean"]["quotes"]
    assert (q["c1r_then_v13"]["U+0027"], q["c1r_then_v13"]["U+2019"]) == (2, 0)
    assert (q["c1r2_then_v13"]["U+0027"], q["c1r2_then_v13"]["U+2019"]) == (0, 3)
