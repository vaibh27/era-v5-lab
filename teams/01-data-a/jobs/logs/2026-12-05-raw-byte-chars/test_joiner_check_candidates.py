"""CPU tests for joiner_check_candidates.py, with stand-in cleaners (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_joiner_check_candidates.py
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("joiner_check_candidates", HERE / "joiner_check_candidates.py")
jc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jc)
from test_candidate_rules import shown_as  # noqa: E402

ZWNJ, ZWJ, NNBSP = chr(0x200C), chr(0x200D), chr(0x202F)
BROKEN_ZWJ = shown_as(ZWJ, "cp1252")            # E2 80 8D read as cp1252: two letters and the C1 control U+008D


def cleaner(*steps):
    """A stand-in cleaner in the shape joiner_trace.trace replays: steps are (rule id, function of the text), and a
    function that returns None drops the document."""
    def keep():
        return lambda d: ("keep", d["text"])

    makes = []
    for rid, fn in steps:
        def make(fn=fn):
            def run(d):
                t = fn(d["text"])
                return ("drop", d["text"]) if t is None else ("fix", t)
            return run
        makes.append((rid, make))

    def clean(doc):
        t = doc["text"]
        for _, fn in steps:
            t = fn(t)
            if t is None:
                return ("drop", doc["text"])
        return ("fix" if t != doc["text"] else "keep", t)

    return SimpleNamespace(_PIPELINES={"english": tuple(m for _, m in makes)}, _FAMILY={"p": "english"},
                           _shared_f1_rule=keep, _SHARED=(), _ID={**{m: rid for rid, m in makes}, keep: "F1"},
                           SCOPE={**{rid: {"p"} for rid, _ in makes}, "F1": {"p"}}, clean=clean)


def rows(*texts):
    return [{"doc_id": f"d{i}", "pack_id": "p", "text": t} for i, t in enumerate(texts)]


def test_a_broken_zwj_is_repaired_and_counted_as_added():
    assert BROKEN_ZWJ[-1] == chr(0x8D)
    for rule in ("C1R", "C1R2"):
        strips = []
        out, changed = jc.rule_part(rule, "p", rows("a" + BROKEN_ZWJ + "b", "plain"), strips)
        assert (out["docs"], out["changed"], out["changed_with_a_joiner"]) == (2, 1, 1)
        assert (out["added_zwj"], out["added_zwnj"], out["strip_zwj"], out["span_zwj"]) == (1, 0, 0, 0)
        assert out["added"] == [{"doc_id": "d0", "joiner": "zwj", "offset": 1, "left": "U+0061", "right": "U+0062"}]
        assert strips == [] and changed[0][1] == "a" + ZWJ + "b"


def test_the_space_mapping_leaves_the_joiners():
    strips = []
    out, changed = jc.rule_part("NNBSP", "p", rows("x" + ZWNJ + "y" + NNBSP + "z" + ZWJ), strips)
    assert (out["changed"], out["changed_with_a_joiner"]) == (1, 1)
    assert all(out[f"{w}_{k}"] == 0 for w in ("strip", "span", "added") for k in ("zwnj", "zwj"))
    assert strips == []


def test_a_cleaner_strip_on_the_rule_output_is_listed():
    clean = cleaner(("X-1", lambda t: t.replace(ZWNJ, "")))
    strips = []
    _, changed = jc.rule_part("NNBSP", "p", rows("a" + ZWNJ + "b" + NNBSP + "c"), strips)
    after = jc.clean_part(clean, "NNBSP", "p", changed, strips)
    t = after["trace_on_rule_output"]
    assert (t["docs"], t["match_clean"]) == (1, 1)
    assert t["rules"] == {"X-1": {"docs_changed": 1, "strip_zwnj": 1}}
    assert strips == [{"rule": "NNBSP", "pack": "p", "doc_id": "d0", "step": "v1.3 X-1", "joiner": "zwnj", "offset": 1,
                       "left": "U+0061", "right": "U+0062"}]
    assert (after["kept_by_both"], after["v13_zwnj"], after["rule_then_v13_zwnj"]) == (1, 0, 0)
    assert after["docs_where_joiners_differ"] == []


def test_joiners_and_actions_that_differ_after_clean():
    strips = []
    _, changed = jc.rule_part("C1R", "p", rows("a" + BROKEN_ZWJ + "b"), strips)
    after = jc.clean_part(cleaner(), "C1R", "p", changed, strips)
    assert after["kept_by_both"] == 1 and (after["v13_zwj"], after["rule_then_v13_zwj"]) == (0, 1)
    assert after["docs_where_joiners_differ"] == [{"doc_id": "d0", "v13": {"zwnj": 0, "zwj": 0},
                                                   "rule_then_v13": {"zwnj": 0, "zwj": 1}}]
    drop_c1 = cleaner(("X-2", lambda t: None if jc.cr.C1.search(t) else t))
    after = jc.clean_part(drop_c1, "C1R", "p", changed, strips)
    assert after["action_changes"] == {"drop->keep": 1} and after["kept_by_both"] == 0
    assert strips == []


CLEAN_PY = '''
def _keep():
    return lambda d: ("keep", d["text"])


_PIPELINES = {"english": (_keep,)}
_FAMILY = {"en-dclm": "english"}
_shared_f1_rule = _keep
_SHARED = ()
_ID = {_keep: "K-1"}
SCOPE = {"K-1": {"en-dclm"}}


def clean(doc):
    return ("keep", doc["text"])
'''


def test_main_writes_counts_and_no_text(tmp_path, capsys):
    (tmp_path / "clean.py").write_text(CLEAN_PY, encoding="utf-8")
    part = tmp_path / "v0" / "en-dclm" / "Part_1"
    part.mkdir(parents=True)
    texts = ["a" + BROKEN_ZWJ + "b", "x" + NNBSP + "y", "plain"]
    pq.write_table(pa.table({"doc_id": ["d0", "d1", "d2"], "pack_id": ["en-dclm"] * 3, "text": texts}),
                   part / "part-0.parquet")
    out = tmp_path / "out.json"
    assert jc.main([str(tmp_path / "clean.py"), str(tmp_path / "v0"), str(out)]) == 0
    raw = out.read_text(encoding="utf-8")
    r = json.loads(raw)
    assert r["meta"]["strips"] == 0 and r["strips"] == []
    for rule in ("C1R", "C1R2"):
        s = r["rules"][rule]["en-dclm"]
        assert (s["rule_alone"]["changed"], s["rule_alone"]["added_zwj"]) == (1, 1)
        assert s["after_clean"]["trace_on_rule_output"]["match_clean"] == 1
    assert r["rules"]["NNBSP"]["en-dclm"]["rule_alone"]["changed"] == 1
    assert set(r["rules"]) == {"C1R", "C1R2", "NNBSP"} and set(r["rules"]["NNBSP"]) == {"en-dclm"}
    assert "plain" not in raw and "plain" not in capsys.readouterr().out
