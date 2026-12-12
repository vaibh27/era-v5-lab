"""V3-PK-005 in the SFT job: --exposure-budget FILE.json (off by default) reserves the batch's tokens before an update, records what it processed,
checkpoints the ledger with the saved training state and the resume key, rolls a failed update back, and a restart never resets the budget."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "rl-loop")]
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from test_sft_g5_resume import _argv, _die_in_update, _losses, _run, deterministic, standin  # noqa: E402,F401
import exposure_guard as eg  # noqa: E402
import sft_g5  # noqa: E402


def budget(d, **kw):
    return {"ledger_path": str(d / "ledger.jsonl"), "cap": 10**7, "contract": "unit-v1", "stage": "sft", "source": "fx", "language": "en", **kw}


def with_budget(d, name="exp.json", **kw):
    p = d / name
    p.write_text(json.dumps(budget(d, **kw)))
    return ["--exposure-budget", str(p)]


def totals(d, run_id, **kw):
    return eg.from_config(budget(d, **kw), run_id).totals()


def test_off_is_the_default_and_leaves_the_run_and_its_key_unchanged(standin):
    plain = _run(standin, "plain", "full")
    again = _run(standin, "again", "full")
    assert _losses(plain) == _losses(again)
    args = sft_g5.parse_args(_argv(standin, "k", "full"))
    assert args.exposure_budget is None and "exposure_budget" in sft_g5._RESUME_FREE     # the flag's path is not part of the key, its declaration is (when on)
    assert not (standin / "ledger.jsonl").exists() and "exposure" not in plain


def test_on_reserves_before_each_update_and_records_the_real_tokens(standin):
    on = _run(standin, "on", "full", *with_budget(standin))
    plain = _run(standin, "plain", "full")
    assert _losses(on) == _losses(plain)                        # the budget watches, it does not change the training
    t = totals(standin, "on")
    rows = [json.loads(line) for line in (standin / "train.jsonl").read_text().splitlines()]
    assert t["events"] == 7 and t["reserved"] == 0 and 0 < t["processed"] <= 7 * 3 * max(len(r["input_ids"]) for r in rows)
    assert on["exposure"]["spent"] == t["processed"] and on["exposure"]["events"] == 7


def test_the_ledger_is_checkpointed_with_the_saved_state_and_the_key_carries_the_budget(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    restore()
    state = torch.load(standin / "crashed" / "train_state.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 4 and state["exposure"]["checkpoint"].startswith("crashed:state4.a")
    assert json.loads(state["key"])["exposure"]["cap"] == 10**7


def test_a_failed_update_frees_its_hold_and_rolls_the_lineage_back_but_stays_spent(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    restore()
    t = totals(standin, "crashed")
    assert t["reserved"] == 0 and t["frontier"].startswith("crashed:state4.a")
    assert t["accepted_lineage"] < t["processed"]                # update 5 (after the checkpoint) is spent but not accepted


def test_a_restart_continues_the_same_ledger_and_never_resets_the_budget(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    restore()
    before = totals(standin, "crashed")["processed"]
    done = _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    after = totals(standin, "crashed")
    assert done["resumed_from_step"] == 4 and after["processed"] > before and after["reserved"] == 0


def test_a_restart_reads_the_old_log_when_the_database_is_gone(standin):
    first = _run(standin, "one", "full", *with_budget(standin, cap=200))       # the cap stops it after a few updates
    spent = totals(standin, "one", cap=200)["processed"]
    assert first["stopped_early"]["exposure_refused"] and 0 < spent <= 200 and len(first["log"]) >= 1
    again = _run(standin, "two", "full", *with_budget(standin, cap=200))           # the same database: the earlier spend still counts
    assert again["log"] == [] and totals(standin, "two", cap=200)["processed"] >= spent
    (standin / "ledger.jsonl.db").unlink()                                        # only the audit log survives: refused, never a lossy rebuild (V4-PK-006)
    with pytest.raises(Exception, match="cannot recover"):
        _run(standin, "three", "full", *with_budget(standin, cap=200))


def test_a_refused_reservation_stops_cleanly_before_the_update(standin):
    out = _run(standin, "tight", "full", *with_budget(standin, cap=5))
    assert out["stopped_early"]["exposure_refused"] and out["stopped_early"]["after_step"] == 0 and out["log"] == []
    assert totals(standin, "tight", cap=5) ["reserved"] == 0 and totals(standin, "tight", cap=5)["processed"] == 0


def test_resuming_with_another_budget_declaration_is_refused(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "a", "full", "--save-every", "2", *with_budget(standin))
    restore()
    with pytest.raises(Exception, match="belongs to a different run|budget was created"):     # V4-PK-005 refuses at the ledger already
        _run(standin, "a", "full", "--save-every", "2", *with_budget(standin, name="exp2.json", cap=999))


def test_the_original_error_survives_a_failing_fail_in_the_sft_job(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 3)
    monkeypatch.setattr(eg.ExposureGuard, "fail", lambda self: (_ for _ in ()).throw(OSError("ledger is locked")))
    with pytest.raises(KeyboardInterrupt) as e:
        _run(standin, "crashed", "full", *with_budget(standin))
    restore()
    assert isinstance(e.value.exposure_fail_error, OSError)


def test_a_hard_killed_sft_run_does_not_cost_headroom_on_the_restart(standin, monkeypatch):
    real_fail = eg.ExposureGuard.fail
    monkeypatch.setattr(eg.ExposureGuard, "fail", lambda self: None)                    # no fail(): the process is gone
    restore = _die_in_update(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    restore()
    raw = eg._ledger_module().ExposureLedger(standin / "ledger.jsonl", 10**7, None, "unit-v1")   # the ledger itself, no guard (opening one releases)
    assert raw.totals()["reserved"] > 0                                                  # the stale hold of the killed update is still in the ledger
    raw.db.close()
    monkeypatch.setattr(eg.ExposureGuard, "fail", real_fail)
    _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    assert totals(standin, "crashed")["reserved"] == 0


# ---- V9-PT-001: capture is pure, and a durable save confirms its ledger checkpoint -----------------------------------------------------------------
def test_v9_a_durable_local_save_confirms_its_ledger_checkpoint(standin, monkeypatch):
    """Before: the checkpoint was prepared but never confirmed, so a failure rolled the accepted lineage back to nothing although the state file
    on disk was good. Now the update-4 save is the accepted parent: a crash in update 6 keeps updates 1 to 4 accepted and drops update 5."""
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    restore()
    t = totals(standin, "crashed")
    state = torch.load(standin / "crashed" / "train_state.pt", map_location="cpu", weights_only=False)
    assert t["accepted_lineage"] > 0 and t["accepted_lineage"] < t["processed"]
    assert state["exposure"]["parent"] != state["exposure"]["checkpoint"] or state["exposure"]["parent"] is None  # the state names the checkpoint made for it
    again = _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    assert again["resumed_from_step"] == 4


def test_v9_capture_and_next_batch_id_are_pure_and_the_commit_confirms_the_ledger_checkpoint(standin, monkeypatch):
    """Asking for the state or the next batch id twice gives the same answer and prepares no ledger checkpoint (before: each call made a new one, so the
    same row position had a different trainer-state hash). After a Team 7 commit the newest save is the accepted parent."""
    from test_sft_g5_resume_team7 import _t7
    next_id, seen = sft_g5._Team7Resume.next_batch_id, []

    def naming(self):
        before = list(sft_g5._EXPOSURE.prepared())
        first, second = next_id(self), next_id(self)
        assert first == second                                   # the same position and rows give the same trainer-state hash
        assert list(sft_g5._EXPOSURE.prepared()) == before       # and no checkpoint was made by looking
        seen.append(first)
        return first

    monkeypatch.setattr(sft_g5._Team7Resume, "next_batch_id", naming)
    _run(standin, "a", "full", *_t7(standin, "a", 1), *with_budget(standin))
    assert seen
    t = totals(standin, "a")
    assert t["frontier"].startswith("a:final.a") and 0 < t["accepted_lineage"] <= t["processed"]   # V10-PT-002: the final snapshot follows the state6 save and is the parent now
