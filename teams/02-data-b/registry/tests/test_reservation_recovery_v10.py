"""V10-PK-002: one lifecycle for a reservation that lives in two stores.

A dispatch is first a hold in the campaign authority and then a reservation in the ledger. The states a crash or a refusal can leave are:
  authority hold only; authority hold plus local reservation; local record; settled authority; canceled before dispatch.
Recovery must charge the uncertainty of one attempt once, never twice and never zero, and a harmless local refusal must not strand the run.
The actual guard, ledger, authority and reconcile command are used; kills are real (a child process exits with os._exit at the chosen point)."""
import json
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
CONTRACT = "axiom-10t-v1"


def cli(*args):
    return subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True)


def block(root, name="l", stage_caps=None):
    b = {"ledger_path": str(root / f"{name}.jsonl"), "cap": GRANT, "contract": CONTRACT, "stage": "pretrain", "source": "s", "language": "en",
         "authority_path": str(root / "auth.db")}
    if stage_caps:
        b["stage_caps"] = stage_caps
    return b


def grant(root, name="l", stage_caps=None):
    # the ledger is made by the grant command with its own cap; a stage-capped ledger is made first with the same cap and grant
    if stage_caps:
        led = el.ExposureLedger(root / f"{name}.jsonl", GRANT, stage_caps, CONTRACT)
        ca.CampaignAuthority(root / "auth.db").grant(led.ledger_id, "pretrain", GRANT)
        led.db.close()
        return
    r = cli("--authority", str(root / "auth.db"), "grant", "--ledger", str(root / f"{name}.jsonl"), "--stage", "pretrain", "--allowance", str(GRANT))
    assert r.returncode == 0, r.stderr


def open_guard(root, run="run", name="l", stage_caps=None):
    return eg.from_config(block(root, name, stage_caps), run, paid_launch=True)


def auth(root):
    return ca.CampaignAuthority(root / "auth.db")


def hold_states(root):
    return dict(auth(root).db.execute("SELECT hold_id, state FROM holds").fetchall())


def reconcile(root, snap):
    return cli("--authority", str(root / "auth.db"), "reconcile", "--ledger", str(snap))


def snapshot_with_open_hold(root, tokens):
    grant(root)
    g = open_guard(root)
    g.reserve(1, tokens)
    snap = root / "snap.jsonl"
    g.ledger.snapshot(snap)
    return g, snap


def child(root, body, name="l", stage_caps=None, run="run"):
    code = textwrap.dedent(f"""
        import os, sys
        sys.path[:0] = [{str(REG)!r}, {str(RL)!r}]
        import campaign_authority as ca, exposure_guard as eg, exposure_ledger as el
        g = eg.from_config({block(root, name, stage_caps)!r}, {run!r}, paid_launch=True)
    """) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)


# ---------------------------------------------------------------------------------------------------- a snapshot that holds an open reservation
@pytest.mark.parametrize("held", [3_000, 6_000])
def test_a_snapshot_with_an_open_hold_reconciles_once_and_reopens_with_one_charge(tmp_path, held):
    g, snap = snapshot_with_open_hold(tmp_path, held)
    r = reconcile(tmp_path, snap)
    assert r.returncode == 0, r.stderr                                           # above half the grant too: its reservation is consumed, not added to
    led = el.ExposureLedger(snap, GRANT, None, CONTRACT)
    t = led.totals()
    assert (t["processed"], t["reserved"]) == (held, 0)                         # one conservative charge and no reservation left beside it
    led.db.close()
    for run in ("run", "another-run"):                                          # the same resumable run and a different one both reopen without a second charge
        again = eg.from_config({**block(tmp_path), "ledger_path": str(snap)}, run, paid_launch=True)
        assert (again.summary()["spent"], again.summary()["reserved"]) == (held, 0)
        again.ledger.db.close()
    assert hold_states(tmp_path) == {"run:step1:a0": "burned"}
    assert auth(tmp_path).watermark(g.ledger.ledger_id) == held


def test_repeated_reconcile_charges_the_same_uncertainty_once(tmp_path):
    g, snap = snapshot_with_open_hold(tmp_path, 3_000)
    for _ in range(3):
        assert reconcile(tmp_path, snap).returncode == 0
    led = el.ExposureLedger(snap, GRANT, None, CONTRACT)
    assert led.totals()["processed"] == 3_000 and led.totals()["reserved"] == 0


@pytest.mark.parametrize("kill_at", ["settle", "note"])
def test_a_killed_reconcile_is_finished_by_running_it_again_without_a_second_charge(tmp_path, kill_at):
    g, snap = snapshot_with_open_hold(tmp_path, 3_000)
    code = textwrap.dedent(f"""
        import os, sys
        sys.path[:0] = [{str(REG)!r}]
        import campaign_authority as ca
        ca.CampaignAuthority.{kill_at} = lambda self, *a, **k: os._exit(92)
        ca.main(["--authority", {str(tmp_path / 'auth.db')!r}, "reconcile", "--ledger", {str(snap)!r}])
    """)
    assert subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True).returncode == 92
    assert reconcile(tmp_path, snap).returncode == 0
    led = el.ExposureLedger(snap, GRANT, None, CONTRACT)
    assert (led.totals()["processed"], led.totals()["reserved"]) == (3_000, 0)
    assert hold_states(tmp_path)["run:step1:a0"] in ("burned", "settled")


def test_a_reservation_whose_dispatch_the_authority_already_settled_is_freed_without_a_second_charge(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    g.reserve(1, 300)
    snap = tmp_path / "snap.jsonl"
    g.ledger.snapshot(snap)                                                      # the copy still shows the reservation open
    g.record(processed=300)                                                      # the owner finished it: 300 are spent in the authority
    assert reconcile(tmp_path, snap).returncode == 0
    again = eg.from_config({**block(tmp_path), "ledger_path": str(snap)}, "run", paid_launch=True)
    assert (again.summary()["spent"], again.summary()["reserved"]) == (300, 0)


def test_the_hold_recovery_after_a_crash_is_the_same_for_authority_only_and_authority_plus_local(tmp_path):
    for n, body in ((1, "g.reserve(1, 400)\nos._exit(91)\n"),                   # authority hold and local reservation
                    (2, "g._auth.dispatch(g.ledger.ledger_id, g.ledger.incarnation, 'run:step1:a0', 'pretrain', 400, g.ledger.auth_seq)\nos._exit(91)\n")):   # authority only
        d = tmp_path / f"c{n}"
        d.mkdir()
        grant(d)
        assert child(d, body).returncode == 91
        g = open_guard(d)
        assert (g.summary()["spent"], g.summary()["reserved"]) == (400, 0)      # charged whole once, nothing left reserved
        assert list(hold_states(d).values()) in (["burned"], ["settled"])
        g.ledger.db.close()
        g2 = open_guard(d)                                                       # and a reopen does not charge it again
        assert g2.summary()["spent"] == 400


# ---------------------------------------------------------------------------------------------------- a local refusal after the authority held
def test_a_stage_cap_refusal_is_recorded_as_no_execution_and_a_smaller_request_then_works(tmp_path):
    caps = {"pretrain": 100}
    grant(tmp_path, stage_caps=caps)
    g = open_guard(tmp_path, stage_caps=caps)
    with pytest.raises(eg.ExposureRefused):
        g.reserve(1, 200)                                                        # over the stage cap: refused here after the authority numbered it
    a = auth(tmp_path)
    lid = g.ledger.ledger_id
    assert hold_states(tmp_path) == {"run:step1:a0": "canceled"}
    assert a.watermark(lid) == 0 and a.open_holds(lid) == []                    # nothing ran, nothing is held
    assert g.ledger.auth_seq == a.owner_seq(lid) == 1                            # the ledger's dispatch number caught up in step with the authority's
    assert g.ledger.is_canceled("run:step1:a0")
    g.reserve(1, 50)                                                             # the same step again, smaller: a fresh attempt id
    g.record(processed=50)
    assert sorted(hold_states(tmp_path)) == ["run:step1:a0", "run:step1:a1"]
    g.reserve(2, 10)
    g.record(processed=10)
    g.ledger.db.close()
    again = open_guard(tmp_path, "run", stage_caps=caps)                         # a normal reopen is accepted without any manual repair
    assert again.summary()["spent"] == 60 and again.summary()["reserved"] == 0
    assert auth(tmp_path).watermark(lid) == 60


def test_cancellation_killed_between_the_ledger_and_the_authority_is_closed_without_a_charge(tmp_path):
    caps = {"pretrain": 100}
    grant(tmp_path, stage_caps=caps)
    body = """
        type(g._auth).cancel = lambda self, *a, **k: os._exit(93)
        try:
            g.reserve(1, 200)
        except eg.ExposureRefused:
            os._exit(94)
    """
    assert child(tmp_path, body, stage_caps=caps).returncode == 93
    assert hold_states(tmp_path) == {"run:step1:a0": "open"}                    # the authority still shows it open
    g = open_guard(tmp_path, stage_caps=caps)
    assert hold_states(tmp_path) == {"run:step1:a0": "canceled"}                # the ledger said nothing ran, so it is closed with no spend
    assert g.summary()["spent"] == 0 and auth(tmp_path).watermark(g.ledger.ledger_id) == 0
    g.reserve(1, 50)
    g.record(processed=50)


def test_a_kill_after_the_authority_numbered_the_dispatch_and_before_the_ledger_has_any_trace_is_charged_whole_not_refunded(tmp_path):
    caps = {"pretrain": 100}
    grant(tmp_path, stage_caps=caps)
    body = """
        type(g.ledger).reserve = lambda self, *a, **k: os._exit(93)
        g.reserve(1, 200)
    """
    assert child(tmp_path, body, stage_caps=caps).returncode == 93
    assert hold_states(tmp_path) == {"run:step1:a0": "open"}
    g = open_guard(tmp_path, stage_caps=caps)                                    # no trace here: unresolved, so charged whole even past the stage ceiling, and closed
    assert list(hold_states(tmp_path).values()) in (["burned"], ["settled"])
    assert (g.summary()["spent"], g.summary()["reserved"]) == (200, 0)
    assert auth(tmp_path).watermark(g.ledger.ledger_id) == 200
    with pytest.raises(eg.ExposureRefused):
        g.reserve(2, 1)                                                          # nothing is refunded: the stage is used up, and nothing needs manual repair


def test_the_refusal_and_the_cancellation_are_one_local_commit(tmp_path):
    caps = {"pretrain": 100}
    grant(tmp_path, stage_caps=caps)
    g = open_guard(tmp_path, stage_caps=caps)
    lid, inc = g.ledger.ledger_id, g.ledger.incarnation
    seq = g._auth.dispatch(lid, inc, "run:step1:a0", "pretrain", 200, 0).seq
    with pytest.raises(eg.ExposureRefused):
        g.ledger.reserve("run:step1:a0", "pretrain", 200, auth_seq=seq)
    assert g.ledger.is_canceled("run:step1:a0") and g.ledger.auth_seq == seq and g.ledger.totals()["reserved"] == 0


def test_cancellation_is_idempotent_in_the_ledger_and_in_the_authority(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    lid, inc = g.ledger.ledger_id, g.ledger.incarnation
    a = g._auth
    assert a.dispatch(lid, inc, "run:step1:a0", "pretrain", 100, 0).seq == 1
    assert g.ledger.cancel("run:step1:a0", "pretrain", 1) is True
    assert g.ledger.cancel("run:step1:a0", "pretrain", 1) is False
    a.cancel(lid, inc, "run:step1:a0")
    a.cancel(lid, inc, "run:step1:a0")
    assert hold_states(tmp_path) == {"run:step1:a0": "canceled"} and g.ledger.auth_seq == 1
    g.reserve(1, 70)
    g.record(processed=70)
    with pytest.raises(g._auth_mod.AuthorityRefused):
        a.cancel(lid, inc, "no-such-hold")


def test_an_attempt_that_reserved_or_recorded_is_never_marked_canceled(tmp_path):
    grant(tmp_path)
    g = open_guard(tmp_path)
    g.reserve(1, 100)
    with pytest.raises(eg.ExposureRefused):
        g.ledger.cancel("run:step1:a0", "pretrain", 1)
    g.record(processed=100)
    with pytest.raises(eg.ExposureRefused):
        g.ledger.cancel("run:step1:a0", "pretrain", 1)


# ---------------------------------------------------------------------------------------------------- two ledgers, one human run name
def test_two_ledgers_sharing_a_run_name_recover_and_cancel_independently(tmp_path):
    grant(tmp_path, "a")
    grant(tmp_path, "b")
    ga = open_guard(tmp_path, "same", "a")
    gb = open_guard(tmp_path, "same", "b")
    ga.reserve(1, 300)
    gb.reserve(1, 300)
    snap = tmp_path / "snap_a.jsonl"
    ga.ledger.snapshot(snap)
    assert reconcile(tmp_path, snap).returncode == 0
    states = dict(((r[0], r[1]), r[2]) for r in auth(tmp_path).db.execute("SELECT hold_id, ledger_id, state FROM holds"))
    assert states[("same:step1:a0", ga.ledger.ledger_id)] == "burned"
    assert states[("same:step1:a0", gb.ledger.ledger_id)] == "open"             # the other ledger's hold of the same name is untouched
    gb.record(processed=300)
    assert gb.summary()["spent"] == 300


def test_the_old_recovery_controls_are_unchanged_for_a_reserve_that_is_never_recorded(tmp_path):
    grant(tmp_path)
    assert child(tmp_path, "g.reserve(1, 600)\nos._exit(91)\n").returncode == 91
    g = open_guard(tmp_path)
    assert g.summary()["spent"] == 600 and auth(tmp_path).watermark(g.ledger.ledger_id) == 600
    with pytest.raises(eg.ExposureRefused):
        g.reserve(1, GRANT - 599)
    shutil.rmtree(tmp_path / "unused", ignore_errors=True)
    assert json.loads(cli("--authority", str(tmp_path / "auth.db"), "show").stdout)["granted"] == GRANT
