"""V9-PK-001: dispatch is a durable reservation in the canonical campaign authority before any model work.

The authority holds, per ledger, ONE owner (the incarnation that claimed it) and every dispatch as a uniquely identified hold bound to the ledger id,
the incarnation, the stage and a token upper bound. A hold is settled idempotently after the local record; a hold that is unresolved after a crash is
burned (recorded as spent), never refunded. A recovered snapshot or a second copy of the ledger cannot erase a hold or dispatch beside the owner.
The actual authority, guard, ledger and snapshot API are used; the crashes are real (a child process exits with os._exit at the chosen boundary)."""
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REG = Path(__file__).resolve().parents[1]
RL = REG.parents[1] / "10-post-training" / "rl-loop"
sys.path.insert(0, str(REG))
sys.path.insert(0, str(RL))
import campaign_authority as ca  # noqa: E402
import exposure_guard as eg  # noqa: E402
import exposure_ledger as el  # noqa: E402

CLI = REG / "campaign_authority.py"
GRANT = 10_000


def cli(*args):
    return subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True)


def block(tmp, name="l"):
    return {"ledger_path": str(tmp / f"{name}.jsonl"), "cap": GRANT, "contract": "axiom-10t-v1", "stage": "pretrain", "source": "s", "language": "en",
            "authority_path": str(tmp / "auth.db")}


def grant(tmp, name="l"):
    r = cli("--authority", str(tmp / "auth.db"), "grant", "--ledger", str(tmp / f"{name}.jsonl"), "--stage", "pretrain", "--allowance", str(GRANT))
    assert r.returncode == 0, r.stderr


def open_guard(tmp, run="run", name="l"):
    return eg.from_config(block(tmp, name), run, paid_launch=True)


def auth(tmp):
    return ca.CampaignAuthority(tmp / "auth.db")


def holds(tmp, state="open"):
    return auth(tmp).db.execute("SELECT hold_id, ledger_id, incarnation, stage, tokens, state FROM holds WHERE state=?", (state,)).fetchall()


def copy_ledger(src, dst):
    """A plain file copy of a ledger (its database and, once it exists, its audit log)."""
    shutil.copyfile(f"{src}.db", f"{dst}.db")
    if Path(src).exists():
        shutil.copyfile(src, dst)


def child(tmp, body, run="run", name="l"):
    """Run `body` in a real child process holding a paid guard `g` and the authority module `ca`; returns the exit code."""
    code = textwrap.dedent(f"""
        import os, sys
        sys.path[:0] = [{str(REG)!r}, {str(RL)!r}]
        import campaign_authority as ca, exposure_guard as eg
        blk = {block(tmp, name)!r}
        g = eg.from_config(blk, {run!r}, paid_launch=True)
    """) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


# ---------------------------------------------------------------------------------------------------- the reservation is durable and bound
def test_dispatch_is_a_durable_hold_bound_to_ledger_incarnation_stage_and_upper_bound(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    g.reserve(1, 300)
    (hold,) = holds(tmp_path)
    assert hold[0] == "run:step1:a0" and hold[1] == g.ledger.ledger_id and hold[2] == g.ledger.incarnation and hold[3:5] == ("pretrain", 300)
    g.record(processed=250)
    assert holds(tmp_path) == [] and auth(tmp_path).watermark(g.ledger.ledger_id) == 250      # settled: the actual spend, the rest of the hold released


def test_a_hold_counts_against_the_grant_before_any_work_and_partial_settlement_frees_only_the_unused_part(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    g.reserve(1, 9_000)
    a = auth(tmp_path)
    lid, inc = g.ledger.ledger_id, g.ledger.incarnation
    with pytest.raises(ca.AuthorityRefused):
        a.reserve(lid, inc, "probe:1", "pretrain", 2_000, a.owner_seq(lid))                    # a second dispatch would pass the grant while the first is open
    g.record(processed=4_000)                                                                  # partial settlement: 4,000 spent, 5,000 released
    a.reserve(lid, inc, "probe:2", "pretrain", 6_000, a.owner_seq(lid))                        # exactly the remainder is available
    with pytest.raises(ca.AuthorityRefused):
        a.reserve(lid, inc, "probe:3", "pretrain", 1, a.owner_seq(lid))                        # and nothing more while it is held


def test_a_duplicate_reserve_and_a_duplicate_settlement_change_nothing(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    g.reserve(1, 500)
    a = auth(tmp_path)
    lid, inc = g.ledger.ledger_id, g.ledger.incarnation
    seq = a.owner_seq(lid)
    assert a.reserve(lid, inc, "run:step1:a0", "pretrain", 500, seq - 1) == seq                # the same dispatch delivered again: no new hold, same sequence
    assert len(holds(tmp_path)) == 1 and a.owner_seq(lid) == seq
    g.record(processed=400)
    before = (a.watermark(lid), len(holds(tmp_path, "settled")))
    a.settle(lid, inc, "run:step1:a0", 400, 0)                                                  # the settlement delivered again
    assert (a.watermark(lid), len(holds(tmp_path, "settled"))) == before


# ---------------------------------------------------------------------------------------------------- hard exits at the boundaries
def test_killed_after_reserve_the_hold_survives_and_is_burned_never_refunded(tmp_path):
    grant(tmp_path)
    r = child(tmp_path, "g.reserve(1, 600)\nos._exit(91)\n")
    assert r.returncode == 91, r.stderr
    assert len(holds(tmp_path)) == 1                                                            # the authority knows the dispatch even though no record exists
    g = open_guard(tmp_path, "run")
    assert holds(tmp_path) == [] and g.totals()["processed"] == 600                              # the unresolved dispatch is charged whole
    assert auth(tmp_path).watermark(g.ledger.ledger_id) == 600
    assert [h[0] for h in holds(tmp_path, "burned") + holds(tmp_path, "settled")] == ["run:step1:a0"]


def test_killed_between_the_local_record_and_the_authority_note_the_spend_is_not_lost(tmp_path):
    grant(tmp_path)
    body = """
        real = ca.CampaignAuthority.settle
        def boom(self, *a, **k):
            os._exit(91)
        type(g._auth).settle = boom
        g.reserve(1, 600)
        g.record(processed=600)
    """
    r = child(tmp_path, body)
    assert r.returncode == 91, r.stderr
    led = el.ExposureLedger(tmp_path / "l.jsonl", GRANT, None, "axiom-10t-v1")
    assert led.totals()["processed"] == 600                                                      # the local record committed
    led.db.close()
    assert len(holds(tmp_path)) == 1                                                             # the authority still holds the dispatch, so it cannot be erased
    g = open_guard(tmp_path)
    assert g.totals()["processed"] == 600 and auth(tmp_path).watermark(g.ledger.ledger_id) == 600 and holds(tmp_path) == []   # settled from the local record, once


def test_a_snapshot_taken_before_the_crash_cannot_dispatch_the_grant_again(tmp_path):
    """The reviewer's schedule: crash after the local record and before the authority note, then a supported snapshot opened under the same grant."""
    grant(tmp_path)
    g = open_guard(tmp_path)
    snap = tmp_path / "snap.jsonl"
    g.ledger.snapshot(snap)                                                                      # a supported snapshot at zero spend
    g.ledger.db.close()
    body = """
        type(g._auth).settle = lambda self, *a, **k: os._exit(91)
        g.reserve(1, 6000)
        g.record(processed=6000)
    """
    assert child(tmp_path, body).returncode == 91
    copy_ledger(snap, tmp_path / "copy.jsonl")
    with pytest.raises(eg.ExposureRefused):
        copy = eg.from_config(block(tmp_path, "copy"), "run", paid_launch=True)
        copy.reserve(1, 6000)
        copy.record(processed=6000)
    again = open_guard(tmp_path)
    total = again.totals()["processed"] + sum(h[4] for h in holds(tmp_path))
    assert total <= GRANT and auth(tmp_path).watermark(again.ledger.ledger_id) == 6000


def test_an_outstanding_hold_is_not_erased_by_restoring_an_older_snapshot(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    snap = tmp_path / "old.jsonl"
    g.ledger.snapshot(snap)
    g.reserve(1, 6000)                                                                           # an outstanding dispatch the older snapshot has never heard of
    g.ledger.db.close()
    copy_ledger(snap, tmp_path / "l.jsonl")
    assert [h[0] for h in holds(tmp_path)] == ["run:step1:a0"]                                  # still there
    with pytest.raises(eg.ExposureRefused):
        open_guard(tmp_path, "run2")                                                             # the restored copy is not the owner: refused until reconciled
    r = cli("--authority", str(tmp_path / "auth.db"), "reconcile", "--ledger", str(tmp_path / "l.jsonl"))
    assert r.returncode == 0, r.stderr
    g2 = open_guard(tmp_path, "run2")
    assert g2.totals()["processed"] >= 6000 and holds(tmp_path) == []                            # the uncertain 6,000 is burned, not refunded
    with pytest.raises(eg.ExposureRefused):
        g2.reserve(1, GRANT - 5999)


def test_reconcile_killed_after_the_burn_event_is_finished_by_running_it_again(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    snap = tmp_path / "old.jsonl"
    g.ledger.snapshot(snap)
    g.reserve(1, 3000)
    g.record(processed=3000)
    g.ledger.db.close()
    copy_ledger(snap, tmp_path / "l.jsonl")
    code = textwrap.dedent(f"""
        import os, sys
        sys.path[:0] = [{str(REG)!r}]
        import campaign_authority as ca
        ca.CampaignAuthority.note = lambda self, *a, **k: os._exit(92)
        ca.main(["--authority", {str(tmp_path / 'auth.db')!r}, "reconcile", "--ledger", {str(tmp_path / 'l.jsonl')!r}])
    """)
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).returncode == 92
    r = cli("--authority", str(tmp_path / "auth.db"), "reconcile", "--ledger", str(tmp_path / "l.jsonl"))
    assert r.returncode == 0, r.stderr
    g2 = open_guard(tmp_path, "run2")
    assert g2.totals()["processed"] == 3000                                                      # burned once, not twice


# ---------------------------------------------------------------------------------------------------- one owner, two copies
@pytest.mark.parametrize("how", ["snapshot-api", "file-copy"])
def test_two_copies_at_the_same_watermark_cannot_both_dispatch(tmp_path, how):
    grant(tmp_path)
    g = open_guard(tmp_path)
    snap = tmp_path / "twin.jsonl"
    if how == "snapshot-api":
        g.ledger.snapshot(snap)
    else:
        copy_ledger(tmp_path / "l.jsonl", snap)
    twin_dir = tmp_path / "twin"
    twin_dir.mkdir()
    copy_ledger(snap, twin_dir / "l.jsonl")
    outcomes = []
    for owner_dir, run in ((tmp_path, "a"), (twin_dir, "b")):
        blk = block(tmp_path)
        blk["ledger_path"] = str(owner_dir / "l.jsonl")
        try:
            guard = eg.from_config(blk, run, paid_launch=True)
            guard.reserve(1, 6000)
            guard.record(processed=6000)
            outcomes.append("ran")
        except eg.ExposureRefused:
            outcomes.append("refused")
    assert sorted(outcomes) == ["ran", "refused"]                                                # at most one dispatch owner proceeds
    assert auth(tmp_path).watermark(g.ledger.ledger_id) <= GRANT


def test_a_copy_that_was_never_opened_before_the_owner_advanced_is_refused_once_a_dispatch_settled(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    copy_ledger(tmp_path / "l.jsonl", tmp_path / "c.jsonl")
    g.reserve(1, 100)
    g.record(processed=100)
    with pytest.raises(eg.ExposureRefused):
        eg.from_config({**block(tmp_path), "ledger_path": str(tmp_path / "c.jsonl")}, "c", paid_launch=True).reserve(1, 100)


# ---------------------------------------------------------------------------------------------------- controls that stay
def test_the_successful_note_snapshot_refusal_still_holds(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    g.reserve(1, 400); g.record(processed=400)
    snap = tmp_path / "snap.jsonl"
    g.ledger.snapshot(snap)
    g.reserve(2, 500); g.record(processed=500)
    g.ledger.db.close()
    copy_ledger(snap, tmp_path / "l.jsonl")
    with pytest.raises(eg.ExposureRefused, match="older snapshot"):
        open_guard(tmp_path, "run2")


def test_the_grant_cli_still_makes_a_ledger_the_paid_guard_opens_and_refuses_bad_grants(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    assert g.totals()["processed"] == 0
    assert cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "x.jsonl"), "--stage", "s", "--allowance", "0").returncode != 0
    assert cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "l.jsonl"), "--stage", "pretrain", "--allowance", "5").returncode != 0


def test_a_legitimate_reopen_after_a_clean_stop_continues_the_same_ledger(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    g.reserve(1, 100); g.record(processed=100)
    g.ledger.db.close()
    g2 = open_guard(tmp_path, "run2")
    g2.reserve(1, 100); g2.record(processed=100)
    assert g2.totals()["processed"] == 200 and auth(tmp_path).watermark(g2.ledger.ledger_id) == 200


def test_the_grants_of_distinct_ledgers_still_add_up_to_at_most_the_campaign_total(tmp_path):
    a = auth(tmp_path)
    a.grant("a" * 32, "pretrain", a.total_cap)
    with pytest.raises(ca.AuthorityRefused):
        a.grant("b" * 32, "pretrain", 1)
