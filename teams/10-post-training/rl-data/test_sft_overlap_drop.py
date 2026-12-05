"""Tests for the RL math overlap rule. Inline rows are made up for testing only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sft_overlap_drop as rule  # noqa: E402

TRIGGER = "sft-math-nemotron-sft-math-v4"


def pinned_copy(tmp_path: Path, **changes) -> tuple[Path, dict]:
    """Team 1's list with some fields changed, and a pin that matches the changed file's sha256."""
    data = json.loads((rule.TEAM1_POST_TRAINING / rule.PIN["file"]).read_text(encoding="utf-8"))
    data.update(changes)
    path = tmp_path / rule.PIN["file"]
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, dict(rule.PIN, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_the_pinned_list_holds_8504_distinct_pool_ids():
    ids = rule.overlap_ids()
    assert len(ids) == 8504
    assert all(i.startswith("omr_rl:") for i in ids)


def test_nothing_is_dropped_when_sft_does_not_train_on_the_trigger_set():
    assert rule.ids_to_drop(["sft-oasst2", "sft-dolly-15k"]) == frozenset()
    assert rule.ids_to_drop([]) == frozenset()


def test_the_whole_list_is_dropped_when_sft_trains_on_the_trigger_set():
    assert rule.ids_to_drop(["sft-oasst2", TRIGGER]) == rule.overlap_ids()


def test_split_rows_drops_the_listed_rows_and_keeps_the_rest_in_order():
    listed = sorted(rule.overlap_ids())[:2]
    rows = [{"doc_id": "omr_rl:not-on-the-list-a"}, {"doc_id": listed[0]}, {"doc_id": "omr_rl:not-on-the-list-b"},
            {"doc_id": listed[1]}]
    before = json.dumps(rows)
    kept, summary = rule.split_rows(rows, [TRIGGER])
    assert [r["doc_id"] for r in kept] == ["omr_rl:not-on-the-list-a", "omr_rl:not-on-the-list-b"]
    assert json.dumps(rows) == before
    assert summary["applied"] is True
    assert (summary["rows_in"], summary["rows_dropped"], summary["rows_kept"]) == (4, 2, 2)
    assert summary["list_sha256"] == rule.PIN["sha256"] and summary["reason"] == rule.DROP_REASON


def test_split_rows_keeps_every_row_when_the_rule_does_not_apply():
    listed = sorted(rule.overlap_ids())[0]
    kept, summary = rule.split_rows([{"doc_id": listed}], ["sft-oasst2"])
    assert kept == [{"doc_id": listed}]
    assert summary["applied"] is False and summary["rows_dropped"] == 0 and summary["rows_kept"] == 1


def test_split_rows_reads_the_id_from_the_named_field():
    listed = sorted(rule.overlap_ids())[0]
    kept, summary = rule.split_rows([{"id": listed}, {"id": "omr_rl:other"}], [TRIGGER], id_field="id")
    assert kept == [{"id": "omr_rl:other"}] and summary["rows_dropped"] == 1


def test_a_row_without_the_id_field_stops_the_run():
    with pytest.raises(RuntimeError, match="no 'doc_id'"):
        rule.split_rows([{"id": "omr_rl:1"}], [TRIGGER])


def test_a_missing_list_stops_the_run_even_when_the_rule_would_not_apply(tmp_path):
    with pytest.raises(RuntimeError, match="missing"):
        rule.overlap_ids(tmp_path / rule.PIN["file"])
    with pytest.raises(RuntimeError, match="missing"):
        rule.ids_to_drop(["sft-oasst2"], tmp_path / rule.PIN["file"])


def test_a_changed_list_stops_the_run(tmp_path):
    src = rule.TEAM1_POST_TRAINING / rule.PIN["file"]
    path = tmp_path / rule.PIN["file"]
    path.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="not the pinned version"):
        rule.overlap_ids(path)


def test_a_list_for_another_pool_is_refused(tmp_path):
    data = json.loads((rule.TEAM1_POST_TRAINING / rule.PIN["file"]).read_text(encoding="utf-8"))
    path, pin = pinned_copy(tmp_path, pool=dict(data["pool"], pack_id="rl-math-other-v1"))
    with pytest.raises(RuntimeError, match="pack_id"):
        rule.overlap_ids(path, pin)
    path, pin = pinned_copy(tmp_path, pool=dict(data["pool"], parquet_sha256="0" * 64))
    with pytest.raises(RuntimeError, match="parquet_sha256"):
        rule.overlap_ids(path, pin)


def test_a_list_with_the_wrong_number_of_ids_or_a_repeat_is_refused(tmp_path):
    ids = sorted(rule.overlap_ids())
    for bad in (ids[:-1], ids[:-1] + [ids[0]], ids[:-1] + ["other:1"]):
        path, pin = pinned_copy(tmp_path, doc_ids=bad)
        with pytest.raises(RuntimeError, match="8504 distinct"):
            rule.overlap_ids(path, pin)


def test_the_command_writes_the_kept_rows_and_prints_a_summary_without_row_text(tmp_path, capsys):
    listed = sorted(rule.overlap_ids())[0]
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(r) + "\n" for r in (
        {"doc_id": listed, "question": "made-up question one", "answer": "1"},
        {"doc_id": "omr_rl:other", "question": "made-up question two", "answer": "2"})), encoding="utf-8")
    out = tmp_path / "out" / "kept.jsonl"
    assert rule.main([str(pool), "--sft-set", "sft-oasst2", "--sft-set", TRIGGER, "--out", str(out)]) == 0
    assert [json.loads(line)["doc_id"] for line in out.read_text(encoding="utf-8").splitlines()] == ["omr_rl:other"]
    printed = capsys.readouterr().out
    summary = json.loads(printed)
    assert (summary["rows_in"], summary["rows_dropped"], summary["rows_kept"]) == (2, 1, 1)
    assert summary["out_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert "made-up question" not in printed


def test_the_command_keeps_every_row_when_the_trigger_set_is_not_named(tmp_path, capsys):
    listed = sorted(rule.overlap_ids())[0]
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps({"doc_id": listed}) + "\n", encoding="utf-8")
    out = tmp_path / "kept.jsonl"
    assert rule.main([str(pool), "--sft-set", "sft-oasst2", "--out", str(out)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
    assert json.loads(capsys.readouterr().out)["applied"] is False


def test_the_command_needs_the_sft_sets_to_be_named(tmp_path):
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps({"doc_id": "omr_rl:other"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        rule.main([str(pool), "--out", str(tmp_path / "kept.jsonl")])
