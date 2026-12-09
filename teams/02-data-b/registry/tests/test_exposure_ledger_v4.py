"""V4-PK-005 and V4-PK-006: immutable budget identity, complete reservation checks, and an audit log that is a repairable export of the SQLite state."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("el_v4", Path(__file__).resolve().parents[1] / "exposure_ledger.py")
el = importlib.util.module_from_spec(spec)
spec.loader.exec_module(el)


def ev(i, n, stage="rl"):
    return dict(event_id=i, stage=stage, source="s", language="en", attempt=0, loaded=n, processed=n, padding=0, supervised_targets=0)


# ---- V4-PK-005 --------------------------------------------------------------------------------------------------
def test_reopening_with_a_larger_cap_is_refused(tmp_path):
    p = tmp_path / "l.jsonl"
    el.ExposureLedger(p, 10, {"rl": 10}, "same").record(**ev("a", 10))
    with pytest.raises(el.ExposureRefused, match="needs a new ledger"):
        el.ExposureLedger(p, 100, {"rl": 100}, "same")
    with pytest.raises(el.ExposureRefused, match="needs a new ledger"):
        el.ExposureLedger(p, 10, {"rl": 20}, "same")          # a changed stage cap alone
    assert el.ExposureLedger(p, 10, {"rl": 10}, "same").totals()["processed"] == 10      # same identity still opens


@pytest.mark.parametrize("bad", [-100, -1, 1.5, True, "5", None])
def test_a_malformed_reservation_is_refused_and_never_creates_headroom(tmp_path, bad):
    l = el.ExposureLedger(tmp_path / "l.jsonl", 10)
    with pytest.raises(el.ExposureRefused):
        l.reserve("r", "rl", bad)
    with pytest.raises(el.ExposureRefused):
        l.reserve("normal", "rl", 100)                        # the cap still holds
    assert l.totals()["reserved"] == 0


def test_a_settlement_must_match_the_stage_of_its_reservation_and_booleans_are_refused(tmp_path):
    l = el.ExposureLedger(tmp_path / "l.jsonl", 100)
    l.reserve("r", "sft", 10)
    with pytest.raises(el.ExposureRefused, match="held for stage sft"):
        l.record("r", **ev("e", 5, stage="rl"))
    with pytest.raises(el.ExposureRefused):
        l.record("r", **dict(ev("e2", 5, stage="sft"), supervised_targets=True))
    assert l.record("r", **ev("e3", 5, stage="sft")) and l.totals()["reserved"] == 0
    assert l.record("r", **ev("e3", 5, stage="sft")) is False   # duplicate telemetry stays a no-op
    with pytest.raises(el.ExposureRefused):
        el.ExposureLedger(tmp_path / "m.jsonl", -1)
    with pytest.raises(el.ExposureRefused):
        el.ExposureLedger(tmp_path / "n.jsonl", 10, {"rl": -5})


# ---- V4-PK-006 --------------------------------------------------------------------------------------------------
def test_an_append_that_fails_after_commit_is_repaired_by_the_retry_and_never_double_charges(tmp_path):
    p = tmp_path / "l.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("old", 3))
    real = l._write_log
    l._write_log = lambda obj: (_ for _ in ()).throw(OSError("injected append failure after COMMIT"))
    with pytest.raises(OSError):
        l.record(**ev("gap", 7))
    assert l.totals()["processed"] == 10 and l.verify() != []         # the gap is visible
    l._write_log = real
    assert l.record(**ev("gap", 7)) is False                          # the retry does not charge again
    assert l.totals()["processed"] == 10 and l.verify() == []         # and it repaired the export
    assert el.replay(p)["processed"] == 10


def test_a_crash_between_commit_and_append_is_repaired_by_the_next_open(tmp_path):
    p = tmp_path / "l.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("a", 3))
    l._write_log = lambda obj: (_ for _ in ()).throw(OSError("crash"))
    for i, n in (("b", 4), ("c", 5)):
        with pytest.raises(OSError):
            l.record(**ev(i, n))
    l.db.close()
    again = el.ExposureLedger(p, 100, contract="u")
    assert again.totals()["processed"] == 12 and again.verify() == []


def test_a_crash_between_the_append_and_the_cursor_does_not_duplicate_a_line(tmp_path):
    p = tmp_path / "l.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("a", 3))
    l.db.execute("UPDATE meta SET v='0' WHERE k='exported'")           # the line is in the log, the cursor never moved
    l.db.execute("INSERT INTO outbox (seq, obj) VALUES (1, ?)", (json.dumps({"event": True, **ev("a", 3)}),))
    l.db.close()
    again = el.ExposureLedger(p, 100, contract="u")
    assert len(p.read_text().splitlines()) == 1 and again.verify() == []


def test_log_only_recovery_of_a_modern_ledger_is_refused_not_silently_lossy(tmp_path):
    p = tmp_path / "l.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("a", 10)); l.checkpoint("c1"); l.reserve("hold", "rl", 5)
    l.db.close()
    Path(str(p) + ".db").unlink()
    with pytest.raises(el.ExposureRefused, match="cannot recover"):
        el.ExposureLedger(p, 100, contract="u")


def test_a_gap_in_the_audit_sequence_fails_closed(tmp_path):
    p = tmp_path / "l.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    for i in range(3):
        l.record(**ev(f"e{i}", 1))
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert any("sequence" in x for x in l.verify())


def test_a_snapshot_restores_spent_lineage_and_holds_in_a_fresh_directory(tmp_path):
    p = tmp_path / "a" / "l.jsonl"
    l = el.ExposureLedger(p, 100, {"rl": 60}, "u")
    l.record(**ev("a", 10)); l.checkpoint("c1"); l.record(**ev("b", 20)); l.checkpoint("c2"); l.rollback("c1"); l.reserve("hold", "rl", 5)
    want = {k: l.totals()[k] for k in ("processed", "accepted_lineage", "reserved", "frontier")}
    l.snapshot(tmp_path / "restore" / "l.jsonl")
    r = el.ExposureLedger(tmp_path / "restore" / "l.jsonl", 100, {"rl": 60}, "u")
    assert {k: r.totals()[k] for k in want} == want and r.verify() == []
    assert want["processed"] == 30 and want["accepted_lineage"] == 10 and want["reserved"] == 5
    with pytest.raises(el.ExposureRefused):
        r.reserve("too-much", "rl", 40)                                # the restored stage cap still holds
