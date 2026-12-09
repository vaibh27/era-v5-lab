"""V3-PK-005: one 10T counter across stages with reservations, restart, duplicate telemetry, checkpoint lineage and rollback, bounded work per record."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from exposure_ledger import ExposureLedger, ExposureRefused, replay  # noqa: E402


def ev(i, stage="pretrain", processed=10, **kw):
    return dict(event_id=i, stage=stage, source="s", language="en", attempt=0, loaded=processed, processed=processed, **kw)


def test_a_multi_stage_run_reaches_the_cap_survives_a_restart_and_refuses_the_next_reservation(tmp_path):
    p = tmp_path / "b.jsonl"
    L = ExposureLedger(p, cap=100, contract="unit-v1")
    for i in range(5):
        L.record(**ev(f"a{i}"))                                              # 50 in pretrain
    assert L.record(**ev("a0")) is False                                     # duplicate telemetry counts once
    L = ExposureLedger(p, cap=100, contract="unit-v1")                      # restart
    L.record(**ev("b0", stage="sft", processed=30))                          # a second stage: one global total
    assert L.reserve("r1", "rl", 20) is True and L.reserve("r1", "rl", 20) is False
    with pytest.raises(ExposureRefused, match="pass the cap"):
        L.reserve("r2", "rl", 1)                                             # spent 80 + reserved 20 = cap
    L.record(reservation_id="r1", **ev("c0", stage="rl", processed=20))      # reservation becomes spent, not double counted
    t = L.totals()
    assert (t["processed"], t["reserved"], t["by_stage"]) == (100, 0, {"pretrain": 50, "rl": 20, "sft": 30})
    with pytest.raises(ExposureRefused):
        L.record(**ev("d0", processed=1))
    assert L.verify() == []


def test_a_contract_is_bound_and_a_changed_contract_is_refused(tmp_path):
    ExposureLedger(tmp_path / "b.jsonl", cap=100, contract="unit-v1")
    with pytest.raises(ExposureRefused, match="contract"):
        ExposureLedger(tmp_path / "b.jsonl", cap=100, contract="unit-v2")


def test_rollback_keeps_spent_attempts_and_the_accepted_lineage_follows_the_selected_ancestry(tmp_path):
    L = ExposureLedger(tmp_path / "b.jsonl", cap=1000)
    L.record(**ev("a", processed=100)); L.checkpoint("c1")
    L.record(**ev("b", processed=50)); L.checkpoint("c2")
    L.record(**ev("c", processed=70))                                         # an attempt after c2 that is then abandoned
    L.rollback("c1")
    t = L.totals()
    assert (t["processed"], t["accepted_lineage"], t["frontier"]) == (220, 100, "c1")
    L.record(**ev("d", processed=40)); L.checkpoint("c3")                     # a new branch from c1
    t = L.totals()
    assert (t["processed"], t["accepted_lineage"]) == (260, 140)              # spent keeps everything; the lineage is c1 + the branch
    assert L.verify() == []
    assert replay(tmp_path / "b.jsonl")["accepted_lineage"] == 140


def test_the_work_per_record_does_not_grow_with_the_history(tmp_path):
    L = ExposureLedger(tmp_path / "b.jsonl", cap=10**12)
    for i in range(200):
        L.record(**ev(f"w{i}"))
    before = L.db.total_changes
    L.record(**ev("last"))
    first = L.db.total_changes - before
    for i in range(200, 1000):
        L.record(**ev(f"w{i}"))
    before = L.db.total_changes
    L.record(**ev("last2"))
    assert L.db.total_changes - before == first                               # the same number of row updates with 5x the history


def test_an_older_jsonl_log_is_imported_and_never_resets_the_budget(tmp_path):
    p = tmp_path / "old.jsonl"
    import json
    p.write_text("".join(json.dumps(dict(event_id=f"e{i}", stage="D1", source="s", language="en", attempt=0, loaded=500, processed=500, padding=0,
                                         supervised_targets=0, tst_members=0, aux_targets=0)) + "\n" for i in range(3)) + json.dumps({"commit": ["e0"]}) + "\n")
    with pytest.raises(ExposureRefused, match="adopt_legacy_budget"):          # V6-PK-006: the migration is a deliberate act
        ExposureLedger(p, cap=2000)
    L = ExposureLedger(p, cap=2000, adopt_legacy_budget=True)
    assert "legacy JSONL import" in L._meta("budget_adopted")
    t = L.totals()
    assert (t["processed"], t["events"], t["committed"]) == (1500, 3, 500)
    with pytest.raises(ExposureRefused, match="pass the cap"):
        L.record(**ev("x", processed=501))                                       # the old 1500 still count against the cap
    assert L.verify() == []


def test_a_failed_commit_leaves_no_leaked_lock_and_no_log_line(tmp_path, monkeypatch):
    L = ExposureLedger(tmp_path / "b.jsonl", cap=1000)
    real = L.db

    class Flaky:
        def __init__(self): self.armed = True
        def execute(self, sql, *a):
            if sql == "COMMIT" and self.armed:
                self.armed = False
                real.execute("ROLLBACK")
                raise RuntimeError("disk full")
            return real.execute(sql, *a)
        def __getattr__(self, n): return getattr(real, n)
    L.db = Flaky()
    with pytest.raises(RuntimeError):
        L.record(**ev("a"))
    assert not (tmp_path / "b.jsonl").exists() or "e" not in (tmp_path / "b.jsonl").read_text() or '"a"' not in (tmp_path / "b.jsonl").read_text()
    assert L.record(**ev("a")) is True                                          # the lock was released: the same process can go on, and the event counts once
    assert L.totals()["processed"] == 10 and L.verify() == []


def test_the_committed_counter_leaves_out_an_abandoned_branch(tmp_path):
    L = ExposureLedger(tmp_path / "b.jsonl", cap=1000)
    L.record(**ev("a", processed=100)); L.checkpoint("c1")
    L.record(**ev("b", processed=300)); L.commit(["b"])
    L.rollback("c1")
    assert L.totals()["committed"] == 0 and L.totals()["processed"] == 400
