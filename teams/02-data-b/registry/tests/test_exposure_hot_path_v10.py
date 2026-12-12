"""V10-PF-001: the paid per-step path reads the maintained counters, not the event history.

Every paid update reserves before it dispatches and records after it. Both steps used to call the full totals report, which sums every committed event and
builds the dimension reports, so the work of one update grew with the length of the history. The path now reads the maintained processed and reserved
counters through the existing summary. These tests count the operations the database actually runs for one reserve and one record at three history
lengths, and check the plans of the statements that ran. They count database work, not elapsed time, and say nothing about wall-clock speed."""
import sqlite3
import sys
from pathlib import Path

import pytest

REG = Path(__file__).resolve().parents[1]
RL = REG.parents[1] / "10-post-training" / "rl-loop"
sys.path.insert(0, str(REG))
sys.path.insert(0, str(RL))
import campaign_authority as ca  # noqa: E402
import exposure_guard as eg  # noqa: E402
import exposure_ledger as el  # noqa: E402

CAP = 100_000
HISTORIES = (64, 256, 1024)


def paid_guard(root, history):
    led = el.ExposureLedger(root / "l.jsonl", CAP, None, "axiom-10t-v1")
    for i in range(history):                                   # history through the real ledger API, one event per call
        led.record(event_id=f"historical-{i}", stage="pretrain", source="fixture", language="en", loaded=1, processed=1)
    ca.CampaignAuthority(root / "auth.db").grant(led.ledger_id, "pretrain", CAP)
    led.db.close()
    block = dict(ledger_path=str(root / "l.jsonl"), cap=CAP, contract="axiom-10t-v1", stage="pretrain", source="fixture", language="en",
                 authority_path=str(root / "auth.db"))
    return eg.from_config(block, "timed", paid_launch=True)


def vm_ops(conn, fn):
    tally = [0]

    def tick():
        tally[0] += 1
        return 0
    conn.set_progress_handler(tick, 1)
    try:
        fn()
    finally:
        conn.set_progress_handler(None, 0)
    return tally[0]


@pytest.fixture(scope="module")
def counts(tmp_path_factory):
    rows = {}
    for n in HISTORIES:
        g = paid_guard(tmp_path_factory.mktemp(f"h{n}"), n)
        reserve = vm_ops(g.ledger.db, lambda: g.reserve(1, 1))
        record = vm_ops(g.ledger.db, lambda: g.record(1))
        g.reserve(2, 1)
        a_reserve = vm_ops(g._auth.db, lambda: g.record(1))      # the authority connection for the settle that follows a record
        rows[n] = {"reserve": reserve, "record": record, "authority_settle": a_reserve}
    return rows


def test_the_database_work_of_one_paid_reserve_does_not_grow_with_the_history(counts):
    lo, hi = counts[HISTORIES[0]]["reserve"], counts[HISTORIES[-1]]["reserve"]
    assert hi <= lo * 1.2, counts                              # the history is 16 times longer; an index lookup may add a little, a scan adds a multiple


def test_the_database_work_of_one_paid_record_does_not_grow_with_the_history(counts):
    lo, hi = counts[HISTORIES[0]]["record"], counts[HISTORIES[-1]]["record"]
    assert hi <= lo * 1.2, counts


def test_the_authority_side_of_a_paid_update_does_not_grow_with_the_history(counts):
    assert counts[HISTORIES[-1]]["authority_settle"] <= counts[HISTORIES[0]]["authority_settle"] * 1.2, counts


def test_the_hot_path_never_calls_the_full_totals_report(tmp_path):
    g = paid_guard(tmp_path, 32)
    calls = []
    real = type(g.ledger).totals
    type(g.ledger).totals = lambda self: calls.append(1) or real(self)
    try:
        for step in (1, 2, 3):
            g.reserve(step, 5)
            g.record(5)
        g.reserve(4, 5)
        g.fail()
    finally:
        type(g.ledger).totals = real
    assert calls == []
    assert g.summary()["spent"] == 32 + 15 + 5 and g.summary()["reserved"] == 0     # the counters it read are the ones totals() reports
    t = g.totals()
    assert (t["processed"], t["reserved"]) == (g.summary()["spent"], g.summary()["reserved"])


def test_no_statement_of_the_paid_reserve_and_record_scans_the_event_table(tmp_path):
    g = paid_guard(tmp_path, 200)
    seen = []
    g.ledger.db.set_trace_callback(seen.append)
    try:
        g.reserve(1, 7)
        g.record(7)
    finally:
        g.ledger.db.set_trace_callback(None)
    selects = sorted({s for s in seen if s.lstrip().upper().startswith("SELECT")})
    assert selects, "the trace saw no statements"
    plain = sqlite3.connect(str(tmp_path / "l.jsonl") + ".db")
    for sql in selects:
        plan = " | ".join(str(r[3]) for r in plain.execute("EXPLAIN QUERY PLAN " + sql))
        assert "SCAN events" not in plan, (sql, plan)
    plain.close()


def test_the_accounting_refusals_still_hold_with_the_cheap_read(tmp_path):
    g = paid_guard(tmp_path, 10)
    with pytest.raises(eg.ExposureRefused):
        g.reserve(1, CAP)                                       # spent plus held would pass the cap: refused before anything is held
    g.reserve(1, 20)
    with pytest.raises(RuntimeError):
        g.reserve(2, 1)                                         # one step in flight at a time
    g.record(15)
    assert (g.summary()["spent"], g.summary()["reserved"]) == (25, 0)
    assert ca.CampaignAuthority(tmp_path / "auth.db").watermark(g.ledger.ledger_id) == 25    # the authority was told the same total


def test_durability_settings_are_the_database_defaults(tmp_path):
    g = paid_guard(tmp_path, 1)
    for conn in (g.ledger.db, g._auth.db):
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2          # FULL
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
