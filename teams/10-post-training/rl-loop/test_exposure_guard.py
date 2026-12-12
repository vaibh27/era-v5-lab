"""V3-PK-005: the trainers pass training updates through the global exposure budget (registry/exposure_ledger.py) behind a config key that is OFF by
default. Off: nothing changes. On: reserve before a step, record after, checkpoint with the trainer state and the resume identity, roll back a failed step,
import the old log on a restart (the budget never resets), stop cleanly on a refused reservation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exposure_guard as eg  # noqa: E402

BLOCK = {"ledger_path": None, "cap": 1000, "contract": "unit-v1", "stage": "rl", "source": "toy", "language": "en"}


def block(tmp_path, **kw):
    return {**BLOCK, "ledger_path": str(tmp_path / "ledger.jsonl"), **kw}


def test_off_means_no_guard():
    assert eg.from_config(None, "run") is None and eg.from_config({}, "run") is None


@pytest.mark.parametrize("bad", [{"cap": 0}, {"cap": -5}, {"cap": True}, {"cap": "9"}, {"contract": ""}, {"stage": None}, {"unknown_key": 1}, {"ledger_path": ""}])
def test_a_malformed_or_unknown_block_is_refused(tmp_path, bad):
    with pytest.raises(eg.ExposureConfigError):
        eg.from_config(block(tmp_path, **bad), "run")


def test_reserve_then_record_moves_allowance_from_reserved_to_spent(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 300)
    assert g.totals()["reserved"] == 300 and g.totals()["processed"] == 0
    g.record(processed=250, padding=50, supervised=100)
    t = g.totals()
    assert t["reserved"] == 0 and t["processed"] == 250 and t["padding"] == 50 and t["events"] == 1


def test_a_second_attempt_of_the_same_step_has_its_own_id_and_counts_again(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100); g.record(processed=100)
    g.reserve(1, 100); g.record(processed=100)
    assert g.totals()["processed"] == 200 and g.totals()["events"] == 2


def test_a_reservation_past_the_cap_is_refused_and_holds_nothing(tmp_path):
    g = eg.from_config(block(tmp_path, cap=500), "run")
    g.reserve(1, 300); g.record(processed=300)
    with pytest.raises(eg.ExposureRefused):
        g.reserve(2, 300)
    assert g.totals()["reserved"] == 0 and g.totals()["processed"] == 300


def test_a_failed_step_frees_its_hold_abandons_pending_attempts_and_keeps_them_spent(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100); g.record(processed=100)
    g.checkpoint("state1"); g.confirm()                  # the state committed (V8-PK-003: a checkpoint is durable only once confirmed)
    g.reserve(2, 100); g.record(processed=90)          # an update that happened after the last checkpoint
    g.reserve(3, 100)                                    # in flight when the step fails
    g.fail()
    t = g.totals()
    assert t["reserved"] == 0 and t["processed"] == 290 and t["accepted_lineage"] == 100 and t["frontier"].startswith("run:state1.a")


def test_a_failure_before_any_checkpoint_still_releases_the_hold(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100)
    g.fail()                                             # unknown work: the whole reservation is charged, never zero (V4-PK-004)
    assert g.totals()["reserved"] == 0 and g.totals()["processed"] == 100
    g.reserve(2, 100)
    g.fail(charged=0)                                    # the caller knows that no optimizer pass ran
    assert g.totals()["reserved"] == 0 and g.totals()["processed"] == 100


def test_checkpoint_names_the_state_and_a_repeated_tag_is_a_new_attempt(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100); g.record(processed=100)
    assert g.checkpoint("state1") is True
    first = g.state()["checkpoint"]
    assert g.checkpoint("state1") is True and g.state()["checkpoint"] != first         # not idempotent by tag any more: every attempt is its own id
    assert g.totals()["accepted_lineage"] == 100 and first.startswith("run:state1.a")


def test_a_restart_on_the_same_ledger_never_resets_the_budget(tmp_path):
    g = eg.from_config(block(tmp_path, cap=500), "run")
    g.reserve(1, 300); g.record(processed=300)
    del g
    g2 = eg.from_config(block(tmp_path, cap=500), "run")                     # a new process, same ledger path
    assert g2.totals()["processed"] == 300
    with pytest.raises(eg.ExposureRefused):
        g2.reserve(2, 300)                                                    # 300 + 300 passes the cap: the earlier spend counts


def test_a_restart_imports_an_old_jsonl_log_when_the_database_is_gone(tmp_path):
    g = eg.from_config(block(tmp_path, cap=500), "run")
    g.reserve(1, 300); g.record(processed=300)
    del g
    (tmp_path / "ledger.jsonl.db").unlink()
    with pytest.raises(eg.ExposureRefused, match="cannot recover"):       # V4-PK-006: a modern audit log is not a recoverable ledger
        eg.from_config(block(tmp_path, cap=500), "run")


def test_an_older_log_without_seq_lines_is_still_imported(tmp_path):
    import json
    ev = {"event_id": "old:1", "stage": "rl", "source": "s", "language": "en", "loaded": 300, "processed": 300, "padding": 0,
          "supervised_targets": 0, "tst_members": 0, "aux_targets": 0, "event": True}
    (tmp_path / "ledger.jsonl").write_text(json.dumps(ev) + "\n")
    with pytest.raises(eg.ExposureRefused):                                    # V6-PK-006: never silently
        eg.from_config(block(tmp_path, cap=500), "run")
    assert eg.from_config(block(tmp_path, cap=500, adopt_legacy_budget=True), "run").totals()["processed"] == 300


def test_a_different_contract_is_refused_on_reopen(tmp_path):
    eg.from_config(block(tmp_path), "run")
    with pytest.raises(eg.ExposureRefused):
        eg.from_config(block(tmp_path, contract="another"), "run")


def test_identity_is_the_budget_declaration_and_changes_with_it(tmp_path):
    a = eg.from_config(block(tmp_path), "run").identity()
    b = eg.from_config(block(tmp_path), "run").identity()
    assert a == b and set(a) == {"contract", "cap", "stage", "source", "language", "stage_caps"}
    assert eg.identity_of(block(tmp_path, cap=999)) != a


# ---------------------------------------------------------------- review of #1674: hard kills, reused checkpoint ids, the meaning of exposure
def _headroom(g):
    t = g.totals()
    return t["cap"] - t["processed"] - t["reserved"]


def test_a_hard_kill_leaves_no_stale_hold_after_reopen(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    before = _headroom(g)
    g.reserve(1, 300)                                   # in flight when the process dies: no fail(), no record()
    del g
    g2 = eg.from_config(block(tmp_path), "run")
    assert g2.totals()["reserved"] == 0 and g2.totals()["processed"] == 300     # unknown work is charged at its reservation, not zero
    assert _headroom(g2) == before - 300
    g2.reserve(1, 300)                                  # the retry holds its own 300, not 600
    assert _headroom(g2) == before - 600
    g2.record(processed=300)
    assert g2.totals()["processed"] == 600 and g2.totals()["reserved"] == 0


def test_a_killed_process_leaves_no_stale_hold_either(tmp_path):
    import subprocess
    code = ("import sys, os; sys.path.insert(0, %r); import exposure_guard as eg\n"
            "g = eg.from_config(%r, 'run'); g.reserve(1, 300); os._exit(9)\n") % (str(HERE), block(tmp_path))
    assert subprocess.run([sys.executable, "-c", code]).returncode == 9
    g = eg.from_config(block(tmp_path), "run")
    assert g.totals()["reserved"] == 0 and g.totals()["processed"] == 300 and _headroom(g) == 700


def test_reopening_releases_only_this_runs_holds(tmp_path):
    other = eg.from_config(block(tmp_path), "other")
    other.reserve(1, 200)
    mine = eg.from_config(block(tmp_path), "run")
    mine.reserve(1, 100)
    del mine
    eg.from_config(block(tmp_path), "run")
    assert other.totals()["reserved"] == 200                # the other run's hold is not ours to release
    assert eg.from_config(block(tmp_path), "other").totals()["reserved"] == 0   # but a reopen by that run releases its own


def test_a_run_id_with_like_wildcards_cannot_release_another_runs_hold(tmp_path):
    other = eg.from_config(block(tmp_path), "run_a")
    other.reserve(1, 100)
    eg.from_config(block(tmp_path), "run%")                  # '%' and '_' are not wildcards here
    assert other.totals()["reserved"] == 100


def test_a_checkpoint_made_for_a_lost_state_does_not_freeze_the_lineage(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100); g.record(processed=100)
    g.checkpoint("state1"); kept = g.state()
    g.reserve(2, 90); g.record(processed=90)
    g.checkpoint("state2")                               # made, but the state file was never written: the process died
    del g
    g2 = eg.from_config(block(tmp_path), "run")
    g2.restore(kept)                                      # the run resumes from state1
    g2.reserve(2, 90); g2.record(processed=90)            # step 2 is done again
    g2.checkpoint("state2")                               # the same tag again
    t = g2.totals()
    assert t["accepted_lineage"] == 190 and t["processed"] == 280 and t["frontier"] != kept["checkpoint"]
    assert g2.state()["checkpoint"] != "run:state2"       # every attempt has its own id


def test_checkpoint_ids_are_unique_per_attempt_and_survive_a_restart(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    ids = []
    for _ in range(3):
        g.reserve(1, 10); g.record(processed=10)
        g.checkpoint("state1"); ids.append(g.state()["checkpoint"])
        g = eg.from_config(block(tmp_path), "run")        # a restart between every attempt
    assert len(set(ids)) == 3 and all(i.startswith("run:state1") for i in ids)


def test_exposure_means_trained_tokens_and_the_docs_say_so():
    import exposure_guard
    doc = (exposure_guard.__doc__ or "") + (eg.ExposureGuard.record.__doc__ or "")
    assert "learner input exposures" in doc and "dropped" in doc and "never recorded as zero" in doc


def test_fail_cannot_hide_the_original_error(tmp_path, monkeypatch):
    g = eg.from_config(block(tmp_path), "run")
    monkeypatch.setattr(g, "fail", lambda: (_ for _ in ()).throw(RuntimeError("ledger is locked")))
    original = ValueError("scorer died")
    g.fail_quietly(original)                              # does not raise
    assert "ledger is locked" in "".join(getattr(original, "__notes__", [])) and isinstance(original.exposure_fail_error, RuntimeError)
