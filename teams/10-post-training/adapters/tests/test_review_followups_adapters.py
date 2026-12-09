"""Review follow-ups: the source turn mask takes literal booleans only (as sft/convert.py _literal_turn_mask); zero preference records
round-trip through an empty file."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import post_adapters as pa  # noqa: E402
import preference_record as pr  # noqa: E402


# ---- turn_targets: literal booleans only
def test_turn_targets_refuses_a_non_boolean_entry():
    for bad in ("false", "true", None, 2, -1, 1.0, "0"):
        with pytest.raises(ValueError, match="not a boolean"):
            pa.turn_targets(["assistant"], [bad])


def test_turn_targets_keeps_literal_booleans_and_0_1():
    assert pa.turn_targets(["user", "assistant", "user", "assistant"], [False, False, False, True]) == [False, False, False, True]
    assert pa.turn_targets(["user", "assistant", "assistant"], [0, 1, 0]) == [False, True, False]
    assert pa.turn_targets(["user"], [True]) == [False]            # a user turn is never a target
    with pytest.raises(ValueError, match="one entry per turn"):
        pa.turn_targets(["assistant"], [])


# ---- preference records: zero records round-trip
def test_zero_records_write_an_empty_file_that_reads_back_as_none(tmp_path):
    p = tmp_path / "pairs.jsonl"
    sha = pr.write_records(p, [])
    assert p.read_bytes() == b""
    assert pr.read_records(p, expect_sha256=sha) == []
