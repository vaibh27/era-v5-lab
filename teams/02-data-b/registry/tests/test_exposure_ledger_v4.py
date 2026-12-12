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


def test_v5_pk006_a_legacy_ledger_without_a_stored_budget_is_not_adopted_by_its_first_opener(tmp_path):
    p = tmp_path / "legacy.jsonl"
    l = el.ExposureLedger(p, 10, {"rl": 10}, "same")
    l.record(**ev("a", 5))
    l.db.execute("DELETE FROM meta WHERE k='budget'")            # a ledger made before the identity was stored
    l.db.close()
    with pytest.raises(el.ExposureRefused):                          # no cap chosen by whoever opens it first
        el.ExposureLedger(p, 10**12, {"rl": 10**12}, "same")
    with pytest.raises(el.ExposureRefused):
        el.ExposureLedger(p, 10, {"rl": 10}, "same")                 # even the right cap needs the explicit step
    m = el.ExposureLedger(p, 10, {"rl": 10}, "same", adopt_legacy_budget=True)   # the migration, on purpose
    assert m.totals()["processed"] == 5
    assert "legacy migration" in m._meta("budget_adopted")
    with pytest.raises(el.ExposureRefused):                          # and from then on the identity is fixed
        el.ExposureLedger(p, 99, {"rl": 99}, "same", adopt_legacy_budget=True)
    assert el.ExposureLedger(p, 10, {"rl": 10}, "same").totals()["processed"] == 5


def _log_seqs(path):
    import json
    seqs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        seqs.append(json.loads(line)["seq"])          # every line is whole JSON
    return seqs


def test_v5_pk005_a_torn_tail_is_cut_back_and_the_record_is_written_whole(tmp_path):
    p = tmp_path / "t.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("a", 5))
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"event_id": "torn", "seq": 99, "proc')      # a crash cut an append off in the middle of a line
    l.db.close()
    m = el.ExposureLedger(p, 100, contract="u")
    m.record(**ev("b", 7))
    seqs = _log_seqs(p)
    assert seqs == sorted(set(seqs)) and 99 not in seqs
    assert m.totals()["processed"] == 12
    assert el.audit_sequence(p) == []                # no gap, no repeat


def test_v5_pk005_a_failed_append_in_the_same_process_never_repeats_a_seq(tmp_path, monkeypatch):
    p = tmp_path / "s.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("a", 5))
    real = l._write_log
    calls = {"n": 0}

    def flaky(obj):
        real(obj)                                           # the line reaches the file ...
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("injected failure after the append")   # ... and the step still fails
    monkeypatch.setattr(l, "_write_log", flaky)
    with pytest.raises(OSError):
        l.record(**ev("b", 7))
    monkeypatch.setattr(l, "_write_log", real)
    l.record(**ev("c", 3))                                   # the retry in the same process
    seqs = _log_seqs(p)
    assert len(seqs) == len(set(seqs)), seqs                 # no seq twice
    assert seqs == sorted(seqs)


def test_v6_pk005_a_torn_write_in_the_same_instance_is_cut_back_before_the_next_append(tmp_path, monkeypatch):
    p = tmp_path / "w.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("a", 5))
    real = l._write_log

    def torn(obj):
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, sort_keys=True)[:25])     # half a line reaches the file ...
        raise OSError("injected torn write")                   # ... and the append fails
    monkeypatch.setattr(l, "_write_log", torn)
    with pytest.raises(OSError):
        l.record(**ev("b", 7))
    monkeypatch.setattr(l, "_write_log", real)
    l.record(**ev("c", 3))
    assert el.audit_sequence(p) == []                          # every line whole JSON, no gap, no repeat
    assert [json.loads(x)["seq"] for x in p.read_text().splitlines()] == sorted(set(json.loads(x)["seq"] for x in p.read_text().splitlines()))


def test_v6_pk005_two_openers_appending_at_once_never_repeat_or_skip_a_seq(tmp_path):
    import subprocess, sys
    p = tmp_path / "c.jsonl"
    el.ExposureLedger(p, 10 ** 9, contract="u").db.close()
    code = ("import sys; sys.path.insert(0, %r)\nimport exposure_ledger as el\nl = el.ExposureLedger(%r, 10**9, contract='u')\n"
            "for i in range(40):\n    l.record(event_id=sys.argv[1] + str(i), stage='rl', source='s', language='en', attempt=0, loaded=1, processed=1, padding=0, supervised_targets=0)\n"
            % (str(Path(el.__file__).parent), str(p)))
    procs = [subprocess.Popen([sys.executable, "-c", code, tag]) for tag in ("x", "y")]
    assert [q.wait() for q in procs] == [0, 0]
    assert el.audit_sequence(p) == []
    lines = p.read_text().splitlines()
    assert len(lines) == 80 and len({json.loads(x)["seq"] for x in lines}) == 80


def test_v7_pk005_a_second_opener_waits_for_a_live_fragmented_write_and_does_not_truncate_it(tmp_path):
    import fcntl
    import os
    import threading
    import time
    p = tmp_path / "w.jsonl"
    l = el.ExposureLedger(p, 100, contract="u")
    l.record(**ev("a", 5))
    l.db.close()
    fd = os.open(str(p) + ".lock", os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)                         # a live writer holds the log lock
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"event_id": "live", "seq": 2, "proc')    # and is in the middle of a line
    opened = []
    t = threading.Thread(target=lambda: opened.append(el.ExposureLedger(p, 100, contract="u").totals()["processed"]))
    t.start()
    time.sleep(0.6)
    assert not opened, "the second opener went ahead while the first writer held the lock"
    assert p.read_text(encoding="utf-8").endswith('"proc'), "the live fragment was cut by the waiting opener"
    with open(p, "a", encoding="utf-8") as f:
        f.write('essed": 1}\n')                            # the writer finishes its line
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    t.join(10)
    assert opened == [5]


def test_v7_pk005_the_torn_tail_scan_reads_backwards_not_the_whole_file(tmp_path):
    p = tmp_path / "big.jsonl"
    l = el.ExposureLedger(p, 10**9, contract="u")
    l.record(**ev("a", 5))
    l.db.close()
    with open(p, "a", encoding="utf-8") as f:
        f.write("x" * (3 << 20))                            # 3 MiB of fragment with no newline
    m = el.ExposureLedger(p, 10**9, contract="u")
    assert p.read_text(encoding="utf-8").endswith("\n") and m.totals()["processed"] == 5
