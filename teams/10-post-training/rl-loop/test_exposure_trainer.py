"""V3-PK-005 in the RL trainer: train.exposure_budget (off by default) reserves before a step, records after, checkpoints with the saved state and
the resume identity, rolls back a failed step, imports the old log on a restart, and stops cleanly on a refused reservation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
torch = pytest.importorskip("torch")
import exposure_guard as eg  # noqa: E402
import train  # noqa: E402

TINY = dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            num_experts=2, num_experts_per_tok=1, max_position_embeddings=32)


def cfg(tmp_path, name="run", steps=2, **extra):
    return {"seed": 1234, "device": "cpu", "out_dir": str(tmp_path / name), "verbose": False,
            "model": {"kind": "tiny_olmoe", "config": dict(TINY)},
            "task": {"kind": "toy", "vocab": 16, "prompt_len": 4, "offset": 3, "n_train": 64, "n_heldout": 8},
            "train": {"algo": "objective_v1", "steps": steps, "prompts_per_step": 4, "k": 8, "max_new": 2, "temperature": 1.0,
                      "lr": 0.01, "eval_every": 100, "eval_k": 2, "state_dir": str(tmp_path / name / "state"), "state_every": 1, **extra}}


def budget(tmp_path, **kw):
    return {"ledger_path": str(tmp_path / "ledger.jsonl"), "cap": 10**6, "contract": "unit-v1", "stage": "rl", "source": "toy", "language": "en", **kw}


def metrics(tmp_path, name="run"):
    return [json.loads(line) for line in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]


def stable(rec):
    return {k: v for k, v in rec.items() if k not in ("times_s", "step_s", "seconds", "rollout_tokens_per_s", "sync_mb", "exposure", "optim_step_s") and not k.startswith("gpu")}


def test_off_is_identical_to_absent_and_the_key_is_allowed(tmp_path):
    import capability_gate
    assert "exposure_budget" in capability_gate.ALLOWED["train"]
    train.train(cfg(tmp_path, "a"))
    train.train(cfg(tmp_path, "b", exposure_budget=None))
    train.train(cfg(tmp_path, "c", exposure_budget={}))
    a = [stable(r) for r in metrics(tmp_path, "a")]
    assert a == [stable(r) for r in metrics(tmp_path, "b")] == [stable(r) for r in metrics(tmp_path, "c")]
    assert all("exposure" not in r for r in metrics(tmp_path, "a"))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_off_leaves_the_resume_identity_unchanged(tmp_path):
    import torch as t
    train.train(cfg(tmp_path, "a", steps=1))
    state = sorted((tmp_path / "a" / "state").glob("*"))[0]
    saved = t.load(state, weights_only=False) if state.suffix == ".pt" else None
    assert saved is None or "exposure" not in saved["identity"]["train"]


def test_on_reserves_before_the_step_records_after_and_checkpoints_with_the_state(tmp_path):
    train.train(cfg(tmp_path, exposure_budget=budget(tmp_path)))
    g = eg.from_config(budget(tmp_path), "run")
    t = g.totals()
    assert t["events"] == 2 and t["reserved"] == 0 and t["processed"] > 0
    assert t["accepted_lineage"] > 0 and t["frontier"].startswith("run:state")
    recs = metrics(tmp_path)
    assert [r["exposure"]["events"] for r in recs] == [1, 2] and recs[-1]["exposure"]["spent"] == t["processed"]
    assert g.ledger.verify() == []


def test_the_saved_state_names_its_ledger_checkpoint_and_the_identity_carries_the_budget(tmp_path):
    import torch as t
    train.train(cfg(tmp_path, steps=1, exposure_budget=budget(tmp_path)))
    files = sorted((tmp_path / "run" / "state").glob("*.pt"))
    saved = t.load(files[-1], weights_only=False)
    assert saved["exposure"]["checkpoint"].startswith("run:state") and saved["identity"]["exposure"]["cap"] == 10**6


def test_resuming_with_another_budget_declaration_is_refused(tmp_path):
    train.train(cfg(tmp_path, steps=1, exposure_budget=budget(tmp_path)))
    with pytest.raises(Exception, match="identity|differs|another|budget was created"):
        train.train(cfg(tmp_path, steps=2, exposure_budget=budget(tmp_path, cap=999)))


def test_a_refused_reservation_stops_the_run_cleanly_before_any_update(tmp_path):
    out = train.train(cfg(tmp_path, exposure_budget=budget(tmp_path, cap=5)))
    assert out["status"] == "EXPOSURE_REFUSED" and out["steps_done"] == 0 and "cap" in out["reason"]
    assert metrics(tmp_path) == []
    g = eg.from_config(budget(tmp_path, cap=5), "run")
    assert g.totals()["reserved"] == 0 and g.totals()["processed"] == 0


def test_a_failed_step_frees_its_hold_and_rolls_the_lineage_back(tmp_path, monkeypatch):
    import tasks
    train.train(cfg(tmp_path, "first", steps=1, exposure_budget=budget(tmp_path)))          # one good step and its checkpoint
    spent_before = eg.from_config(budget(tmp_path), "first").totals()["processed"]
    monkeypatch.setattr(tasks.ToyTask, "reward", lambda self, p, c: (_ for _ in ()).throw(RuntimeError("scorer died")))
    with pytest.raises(RuntimeError, match="scorer died"):
        train.train(cfg(tmp_path, "second", steps=1, exposure_budget=budget(tmp_path)))
    t = eg.from_config(budget(tmp_path), "second").totals()
    assert t["reserved"] == 0 and t["processed"] >= spent_before


def test_a_restart_reads_the_old_ledger_and_never_resets_the_budget(tmp_path):
    train.train(cfg(tmp_path, "first", steps=1, exposure_budget=budget(tmp_path)))
    spent = eg.from_config(budget(tmp_path), "first").totals()["processed"]
    out = train.train(cfg(tmp_path, "second", steps=1, exposure_budget=budget(tmp_path)))     # same database: spent is read back
    assert eg.from_config(budget(tmp_path), "second").totals()["processed"] >= spent
    (tmp_path / "ledger.jsonl.db").unlink()                                                    # only the audit log survives: refused (V4-PK-006)
    with pytest.raises(eg.ExposureRefused, match="cannot recover"):
        train.train(cfg(tmp_path, "third", steps=1, exposure_budget=budget(tmp_path)))


def test_groups_dropped_by_the_policy_are_not_counted_as_trained_tokens(tmp_path, monkeypatch):
    import tasks
    monkeypatch.setattr(tasks.ToyTask, "reward", lambda self, p, c: 0.0)             # every group ties: all dropped, no update
    train.train(cfg(tmp_path, exposure_budget=budget(tmp_path)))
    t = eg.from_config(budget(tmp_path), "run").totals()
    assert t["events"] == 2 and t["processed"] == 0 and t["reserved"] == 0


def test_the_original_error_survives_a_failing_fail(tmp_path, monkeypatch):
    import tasks
    monkeypatch.setattr(tasks.ToyTask, "reward", lambda self, p, c: (_ for _ in ()).throw(RuntimeError("scorer died")))
    monkeypatch.setattr(eg.ExposureGuard, "fail", lambda self: (_ for _ in ()).throw(OSError("ledger is locked")))
    with pytest.raises(RuntimeError, match="scorer died") as e:
        train.train(cfg(tmp_path, exposure_budget=budget(tmp_path)))
    assert isinstance(e.value.exposure_fail_error, OSError)


def test_a_hard_kill_mid_run_does_not_cost_a_step_of_headroom_on_the_restart(tmp_path, monkeypatch):
    import tasks
    real, real_fail, calls = tasks.ToyTask.reward, eg.ExposureGuard.fail, {"n": 0}

    def reward(self, p, c):
        calls["n"] += 1
        if calls["n"] == 40:
            raise SystemExit("simulated hard kill")
        return real(self, p, c)

    monkeypatch.setattr(tasks.ToyTask, "reward", reward)
    monkeypatch.setattr(eg.ExposureGuard, "fail", lambda self: None)                    # the kill gives fail() no chance to run
    with pytest.raises(SystemExit):
        train.train(cfg(tmp_path, "first", exposure_budget=budget(tmp_path)))
    stale = eg.from_config(budget(tmp_path), "other_run").totals()["reserved"]           # another run id reopening does not release it
    assert stale > 0
    monkeypatch.setattr(tasks.ToyTask, "reward", real)
    monkeypatch.setattr(eg.ExposureGuard, "fail", real_fail)
    train.train(cfg(tmp_path, "first", steps=2, exposure_budget=budget(tmp_path)))       # the same run restarts: its own stale hold is released
    assert eg.from_config(budget(tmp_path), "first").totals()["reserved"] == 0


def test_ppo_epochs_2_counts_twice_the_exposure_and_the_optimizer_passes_V4_PK_004(tmp_path, monkeypatch):
    import tasks
    monkeypatch.setattr(tasks.ToyTask, "reward", lambda self, p, c: float(sum(int(x) for x in c) % 3))   # rewards differ inside a group: groups are kept
    passes = []
    sys.path.insert(0, str(HERE.parent / "capstone"))
    import hybrid_optim as ho
    real = ho.HybridOptimizer.step

    def counting(self, *x, **y):
        passes.append(1)
        return real(self, *x, **y)
    ho.HybridOptimizer.step = counting
    try:
        train.train(cfg(tmp_path, "e1", steps=1, ppo_epochs=1, exposure_budget=budget(tmp_path / "l1")))
        n1, passes[:] = len(passes), []
        train.train(cfg(tmp_path, "e2", steps=1, ppo_epochs=2, exposure_budget=budget(tmp_path / "l2")))
        n2 = len(passes)
    finally:
        ho.HybridOptimizer.step = real
    s1 = eg.from_config(budget(tmp_path / "l1"), "e1").totals()
    s2 = eg.from_config(budget(tmp_path / "l2"), "e2").totals()
    assert n2 == 2 * n1 > 0
    assert s1["processed"] > 0 and s2["processed"] == 2 * s1["processed"] and s2["supervised_targets"] == 2 * s1["supervised_targets"]
