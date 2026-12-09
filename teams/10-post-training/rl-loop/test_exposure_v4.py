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
