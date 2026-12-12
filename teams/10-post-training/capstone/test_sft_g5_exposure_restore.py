"""A guarded Team 7 save, then a restore, must give the same next-batch identity (V10-PT-001).

The exposure guard's confirmed parent moves on after a save is published. It describes the live ledger, not the saved
snapshot, so it must not be part of the identity that Team 7 compares at restore. Everything else in the trainer state
still is. These tests use the real Checkpointer on a directory store, the real guard and the tiny CPU model.

    python -m pytest capstone/test_sft_g5_exposure_restore.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "rl-loop")]
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("torch.distributed.checkpoint")
from test_sft_g5_exposure import budget, totals  # noqa: E402
from test_sft_g5_resume import _die_in_update, _losses, _run, _same_saved_model, deterministic, standin  # noqa: E402,F401
from test_sft_g5_resume_team7 import _crash, _t7  # noqa: E402
import exposure_guard as eg  # noqa: E402
import sft_g5  # noqa: E402


def _guard_args(d: Path, name: str) -> list:
    p = d / f"{name}.budget.json"
    p.write_text(json.dumps(budget(d, ledger_path=str(d / f"{name}.ledger.jsonl"))))
    return ["--exposure-budget", str(p)]


def _guarded_resume(d, monkeypatch, update: int, committed: int) -> tuple[dict, dict]:
    whole = _run(d, "whole", "full", *_guard_args(d, "whole"), *_t7(d, "whole"))
    _crash(d, monkeypatch, "crashed", "full", *_guard_args(d, "crashed"), update=update, committed=committed)
    done = _run(d, "crashed", "full", *_guard_args(d, "crashed"), *_t7(d, "crashed"))
    return whole, done


@pytest.mark.parametrize("update,committed", [(4, 2), (6, 4)], ids=["first_save", "later_save"])
def test_guarded_team7_restore_matches_the_uninterrupted_run(standin, monkeypatch, update, committed):
    """Before the fix the restore was refused because the parent inside the saved identity had moved."""
    whole, done = _guarded_resume(standin, monkeypatch, update, committed)
    assert done["resumed_from_step"] == committed
    assert _losses(done) == _losses(whole) and len(done["log"]) == 7
    assert _same_saved_model(standin, "whole", "crashed")
    assert done["optimizer"]["optim_steps"] == whole["optimizer"]["optim_steps"] == 7
    t = totals(standin, "crashed", ledger_path=str(standin / "crashed.ledger.jsonl"))
    assert t["reserved"] == 0 and t["accepted_lineage"] > 0


def test_the_identity_still_changes_with_the_snapshot_itself(standin):
    """The checkpoint a state names, the ledger and the budget declaration remain part of the identity."""
    g = eg.from_config(budget(standin, ledger_path=str(standin / "x.jsonl")), "x")
    g.restore(None)
    g.reserve(1, 10)
    g.record(10)
    g.checkpoint("state1")
    base = {"step": 1, "exposure": g.state(), "rng": 1}
    same_parent_moved = json.loads(json.dumps(base))
    same_parent_moved["exposure"]["parent"] = "other:parent"
    other_ck = json.loads(json.dumps(base))
    other_ck["exposure"]["checkpoint"] = "x:state2.a0"
    other_ledger = json.loads(json.dumps(base))
    other_ledger["exposure"]["ledger_id"] = "elsewhere"
    h = sft_g5._trainer_identity
    assert h(base) == h(same_parent_moved)
    assert h(base) != h(other_ck) and h(base) != h(other_ledger)
    g.ledger.db.close()


def test_guard_disabled_identity_is_unchanged(standin, monkeypatch):
    whole = _run(standin, "whole", "full", *_t7(standin, "whole"))
    _crash(standin, monkeypatch, "crashed", "full")
    done = _run(standin, "crashed", "full", *_t7(standin, "crashed"))
    assert _losses(done) == _losses(whole) and "exposure" not in done
