"""Tests for nfc_scope_check.py. Run: python3 -m pytest teams/01-data-a/jobs/logs/2026-12-03-nfc-scope -q"""
import importlib.util
import json
import types
import unicodedata
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("nfc_scope_check", HERE / "nfc_scope_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

FAKE_CLEANER = '''
import unicodedata
SCOPE = {"X-A5-001": frozenset({"pack-nfc"}), "X-C1-001": frozenset({"pack-nfc", "pack-plain", "pack-drop"})}
DEFERRED_RULES = {"X-A5-002": "deferred"}
def _a5():
    def medicine(doc):
        new = unicodedata.normalize("NFC", doc["text"])
        return ("fix" if new != doc["text"] else "keep", new)
    return medicine
def _c1():
    def medicine(doc):
        return ("drop", doc["text"]) if doc["pack_id"] == "pack-drop" else ("keep", doc["text"])
    return medicine
_RULE = {"X-A5-001": _a5, "X-C1-001": _c1}
_FAMILY = {"pack-nfc": "fake", "pack-plain": "fake", "pack-drop": "fake"}
def _run(doc, *makes):
    d = dict(doc)
    for rule_id, make in _RULE.items():
        if make not in makes or doc["pack_id"] not in SCOPE[rule_id]:
            continue
        action, text = make()(d)
        if action == "drop":
            return ("drop", doc["text"])
        d["text"] = text
    return ("fix" if d["text"] != doc["text"] else "keep", d["text"])
RULES = {"A5": lambda doc: _run(doc, _a5)}
def clean(doc):
    return _run(doc, _a5, _c1)
'''


@pytest.fixture
def fake(tmp_path):
    clean_path = tmp_path / "clean.py"
    clean_path.write_text(FAKE_CLEANER, encoding="utf-8")
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps({"packs": {p: {"language": "xx", "lane": "indic"} for p in ("pack-nfc", "pack-plain", "pack-drop")}}),
                     encoding="utf-8")
    return clean_path, table


def test_every_probe_is_not_nfc_and_changes_under_nfc():
    for name, text in check.PROBES.items():
        assert not check.is_nfc(text), name
        assert unicodedata.normalize("NFC", text) != text, name


@pytest.mark.parametrize("action, after, expected", [
    ("drop", "e\u0301", "dropped"),
    ("fix", "\u00e9", "nfc"),
    ("keep", "e\u0301", "unchanged"),
    ("fix", "xe\u0301", "changed_not_nfc"),
])
def test_classify_names_what_a_stage_did(action, after, expected):
    assert check.classify("e\u0301", action, after) == expected


def test_normalize_rules_ignores_rules_that_do_not_call_normalize():
    module = types.SimpleNamespace(_RULE={"R1": check.load_cleaner, "R2": check.classify})
    assert check.normalize_rules(module) == {}


def test_build_separates_nfc_plain_and_dropping_packs(fake):
    by_pack, probe_rows, summary = check.build(*fake)
    rows = {p["pack_id"]: p for p in by_pack}
    n = len(check.PROBES)
    assert summary["normalize_rules"] == {"X-A5-001": ["NFC"]}
    assert summary["packs_with_an_nfc_rule"] == ["pack-nfc"]
    assert summary["packs_all_probes_nfc_after_clean"] == ["pack-nfc"]
    assert summary["packs_all_probes_nfc_after_a5"] == ["pack-nfc"]
    assert summary["packs_some_probe_kept_not_nfc"] == ["pack-plain"]
    assert summary["packs_with_no_rule_in_scope"] == []
    assert summary["packs_any_probe_dropped"] == ["pack-drop"]
    assert summary["deferred_rules_with_a5"] == ["X-A5-002"]
    assert rows["pack-nfc"]["normalize_rules_in_scope"] == "X-A5-001:NFC"
    assert rows["pack-plain"]["probes_unchanged_after_clean"] == n
    assert rows["pack-drop"]["probes_dropped_after_clean"] == n
    assert len(probe_rows) == 3 * n


def test_check_mode_passes_on_fresh_files_and_fails_after_an_edit(fake, tmp_path):
    out = tmp_path / "out"
    args = ["--clean", str(fake[0]), "--pack-table", str(fake[1]), "--out", str(out)]
    check.main(args)
    check.main(args + ["--check"])
    (out / check.BY_PACK_CSV).write_text("edited\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        check.main(args + ["--check"])


def test_committed_results_match_the_cleaner_on_main():
    if not (HERE / check.SUMMARY_JSON).exists():
        pytest.skip("results not written yet")
    check.main(["--check"])
