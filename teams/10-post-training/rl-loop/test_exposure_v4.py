"""V4-PK-004 (repeated epochs and unknown work), V4-PF-002 (constant work per step), and one accounting fixture across stages on one ledger."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exposure_guard as eg  # noqa: E402


def block(tmp_path, **kw):
    return {"ledger_path": str(tmp_path / "ledger.jsonl"), "cap": 10**7, "contract": "unit-v1", "stage": "rl", "source": "fixture", "language": "en", **kw}


def test_repeats_reserve_the_upper_bound_and_record_every_pass(tmp_path):
    one = eg.from_config(block(tmp_path / "one"), "run")
    two = eg.from_config(block(tmp_path / "two"), "run")
    one.reserve(1, 100)
    two.reserve(1, 100, repeats=2)
    assert two.totals()["reserved"] == 2 * one.totals()["reserved"]
    one.record(processed=80, supervised=30)
    two.record(processed=80, supervised=30, repeats=2)
    assert two.totals()["processed"] == 2 * one.totals()["processed"] == 160
    assert two.totals()["supervised_targets"] == 60 and two.totals()["reserved"] == 0
    with pytest.raises(ValueError):
        two.reserve(2, 100, repeats=0)


def test_unknown_work_after_a_failed_step_or_a_restart_is_charged_not_zeroed(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 400)
    g.ledger.db.close()                                   # the process dies after work, before accounting
    g2 = eg.from_config(block(tmp_path), "run")
    assert g2.totals()["processed"] == 400 and g2.totals()["reserved"] == 0
    g2.reserve(2, 250)
    g2.fail()
    assert g2.totals()["processed"] == 650


def test_one_ledger_carries_pretraining_sft_and_rl_against_one_ceiling(tmp_path):
    caps = {"pretrain": 600, "sft": 300, "rl": 200}
    mk = lambda stage: eg.from_config(block(tmp_path, cap=1000, stage=stage, stage_caps=caps), f"{stage}-run")
    pre, sft, rl = mk("pretrain"), mk("sft"), mk("rl")
    pre.reserve(1, 600); pre.record(processed=550, padding=50)                # padding is not counted
    sft.reserve(1, 300); sft.record(processed=290, supervised=120)
    rl.reserve(1, 50, repeats=2); rl.record(processed=40, repeats=2)          # two epochs: 80
    t = pre.totals()
    assert t["processed"] == 920 and t["by_stage"] == {"pretrain": 550, "rl": 80, "sft": 290} and t["padding"] == 50
    assert t["supervised_targets"] == 120                                      # a separate counter, never added to the meter
    with pytest.raises(eg.ExposureRefused):
        rl.reserve(2, 50, repeats=2)                                           # 920 + 100 passes the global cap
    pre.checkpoint("s1"); pre.ledger.rollback(pre._last_ckpt)
    assert pre.totals()["processed"] == 920                                    # a rollback never lowers spent


def _vm_steps(db, fn):
    n = [0]
    db.set_progress_handler(lambda: n.__setitem__(0, n[0] + 1) or 0, 1)
    try:
        fn()
    finally:
        db.set_progress_handler(None, 0)
    return n[0]


def test_per_step_guard_work_does_not_grow_with_the_history(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    costs = []
    for target in (100, 5000):
        cur = g.ledger.totals()["events"]
        with g.ledger._txn():
            for i in range(cur, target):
                g.ledger.db.execute("INSERT INTO events(event_id,stage,source,language,loaded,processed,padding,supervised_targets,tst_members,aux_targets,pending,committed)"
                                    " VALUES(?,?,?,?,0,0,0,0,0,0,0,1)", (f"history:{i}", "rl", "fixture", "en"))
            g.ledger.db.execute("UPDATE meta SET v=? WHERE k='events'", (str(target),))
        costs.append((_vm_steps(g.ledger.db, lambda: g._attempt(99999)), _vm_steps(g.ledger.db, g.summary),
                      _vm_steps(g.ledger.db, lambda: g.checkpoint("t")), _vm_steps(g.ledger.db, lambda: g._release_stale())))
    for small, big in zip(*costs):
        assert big <= small * 1.5 + 50, costs


def test_v5_pk004_a_paid_launch_without_the_campaign_budget_is_refused(monkeypatch):
    import exposure_guard as eg
    monkeypatch.delenv("AXIOM_PAID_LAUNCH", raising=False)
    assert eg.from_config(None, "run") is None                              # a test or sample run keeps the budget off
    with pytest.raises(eg.ExposureRefused):
        eg.from_config(None, "run", paid_launch=True)
    with pytest.raises(eg.ExposureRefused):
        eg.from_config({}, "run", paid_launch=True)
    monkeypatch.setenv("AXIOM_PAID_LAUNCH", "1")                            # the launch profile sets it once for every trainer
    with pytest.raises(eg.ExposureRefused):
        eg.from_config(None, "run")


def test_v5_pk009_a_failed_attempt_before_the_first_checkpoint_stays_spent_but_not_in_the_accepted_lineage(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 30)
    g.fail()                                              # fails with no checkpoint yet: 30 tokens spent, none accepted
    g.reserve(1, 10)                                      # the retry (a new attempt id)
    g.record(processed=10, supervised=4)
    g.checkpoint("c1")
    t = g.totals()
    assert t["processed"] == 40                           # both attempts were spent
    assert t["accepted_lineage"] == 10                    # only the retry is in the model's lineage
    assert t["frontier"].startswith("run:c1.a")


def test_v5_pk009_a_crash_before_the_first_checkpoint_does_not_enter_the_retry_lineage(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 30)
    g.ledger.db.close()                                   # the process dies mid step
    g2 = eg.from_config(block(tmp_path), "run")
    g2.reserve(1, 10)
    g2.record(processed=10, supervised=4)
    g2.checkpoint("c1")
    assert g2.totals()["processed"] == 40 and g2.totals()["accepted_lineage"] == 10


def test_v6_pk007_completed_but_unsaved_work_does_not_enter_the_lineage_after_a_hard_stop(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 30)
    g.record(processed=30, supervised=10)                 # the step completed ...
    g.ledger.db.close()                                   # ... and the process died before any model save
    g2 = eg.from_config(block(tmp_path), "run")
    g2.restore(None)                                      # the restart finds no saved state: the model is the origin
    g2.reserve(1, 20)
    g2.record(processed=20, supervised=8)
    g2.checkpoint("c1")
    t = g2.totals()
    assert t["processed"] == 50 and t["accepted_lineage"] == 20     # 30 spent, only the 20 that the saved model holds are accepted


def test_v6_pk007_a_resume_from_an_older_checkpoint_abandons_the_later_unsaved_work(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 10); g.record(processed=10, supervised=4); g.checkpoint("c1")
    state = g.state()
    g.reserve(2, 15); g.record(processed=15, supervised=6)       # completed after c1, never saved
    g.ledger.db.close()
    g2 = eg.from_config(block(tmp_path), "run")
    g2.restore(state)
    t = g2.totals()
    assert t["processed"] == 25 and t["accepted_lineage"] == 10


REGISTRY = HERE.parents[1] / "02-data-b" / "registry"


def _authority_mods():
    sys.path.insert(0, str(REGISTRY))
    import campaign_authority as ca
    import exposure_ledger as el
    return ca, el


def paid_block(tmp_path, name, allowance, stage="rl", authority="authority.db", grant=True):
    """A paid-launch block whose ledger holds a grant of `allowance` from the campaign authority at tmp_path/authority."""
    ca, el = _authority_mods()
    auth = ca.CampaignAuthority(tmp_path / authority)
    led = el.ExposureLedger(tmp_path / f"{name}.jsonl", allowance, None, "axiom-10t-v1")
    if grant:
        auth.grant(led.ledger_id, stage, allowance)
    led.db.close()
    return {"ledger_path": str(tmp_path / f"{name}.jsonl"), "cap": allowance, "contract": "axiom-10t-v1", "stage": stage, "source": "fixture",
            "language": "en", "authority_path": str(tmp_path / authority)}


def test_v7_pk004_a_paid_launch_needs_a_grant_from_the_campaign_authority(tmp_path):
    ok = paid_block(tmp_path, "a", 10_000_000_000_000)
    assert eg.from_config(ok, "run", paid_launch=True) is not None
    with pytest.raises(eg.ExposureRefused, match="authority"):
        eg.from_config({k: v for k, v in paid_block(tmp_path, "b", 1_000, authority="x.db").items() if k != "authority_path"}, "run", paid_launch=True)
    with pytest.raises(eg.ExposureRefused, match="no grant"):
        eg.from_config(paid_block(tmp_path, "c", 1_000, grant=False), "run", paid_launch=True)
    with pytest.raises(eg.ExposureRefused):                                      # another contract label
        eg.from_config(dict(paid_block(tmp_path, "d", 1_000, authority="y.db"), contract="my-own-contract"), "run", paid_launch=True)
    assert eg.from_config(block(tmp_path / "e"), "run") is not None              # the debug profile keeps its small caps


def test_v7_pk004_two_ledger_files_for_one_campaign_share_one_ten_trillion(tmp_path):
    ca, _ = _authority_mods()
    first = paid_block(tmp_path, "one", 6_000_000_000_000, stage="pretrain")
    assert eg.from_config(first, "p", paid_launch=True) is not None
    with pytest.raises(ca.AuthorityRefused, match="above the campaign total"):
        paid_block(tmp_path, "too_big", 6_000_000_000_000, stage="growth")         # a second 6T on another path: refused at the grant
    second = paid_block(tmp_path, "two", 4_000_000_000_000, stage="growth")      # bounded and disjoint: allowed
    assert eg.from_config(second, "g", paid_launch=True) is not None
    assert ca.CampaignAuthority(tmp_path / "authority.db").granted() == 10_000_000_000_000


def test_v7_pk004_a_grant_is_never_changed_and_must_cover_the_cap(tmp_path):
    ca, el = _authority_mods()
    blk = paid_block(tmp_path, "x", 1_000)
    auth = ca.CampaignAuthority(tmp_path / "authority.db")
    led = el.ExposureLedger(tmp_path / "x.jsonl", 1_000, None, "axiom-10t-v1")
    with pytest.raises(ca.AuthorityRefused, match="never changed"):
        auth.grant(led.ledger_id, "rl", 2_000)
    with pytest.raises(ca.AuthorityRefused, match="asks for a cap"):
        auth.require(led.ledger_id, 2_000)
    assert auth.grant(led.ledger_id, "rl", 1_000) == 1_000                       # the same grant twice is a no-op


def test_v6_pk004_all_stages_spend_from_one_ledger_across_a_retry_and_an_older_checkpoint(tmp_path):
    b = paid_block(tmp_path, "ledger", 10_000_000_000_000)
    pre = eg.from_config(dict(b, stage="pretrain"), "pre", paid_launch=True)
    pre.reserve(1, 100); pre.record(processed=90, padding=10, supervised=40); pre.checkpoint("p1")
    sft = eg.from_config(dict(b, stage="sft"), "sft", paid_launch=True)          # another stage, the same ledger
    sft.reserve(1, 50); sft.fail()                                              # a failed attempt: spent, not accepted
    sft.reserve(1, 30); sft.record(processed=30, supervised=12)
    rl = eg.from_config(dict(b, stage="rl"), "rl", paid_launch=True)
    spent = []
    for guard, n in ((rl, 20), (rl, 20)):
        guard.reserve(len(spent) + 1, n); guard.record(processed=n, supervised=5); spent.append(guard.totals()["processed"])
    assert spent == sorted(spent)                                                # spending never decreases
    rl.restore({"checkpoint": None})                                             # restore an older model: the origin
    t = rl.totals()
    assert t["processed"] >= 90 + 50 + 30 + 40 and t["reserved"] == 0            # nothing refunded by the rollback
