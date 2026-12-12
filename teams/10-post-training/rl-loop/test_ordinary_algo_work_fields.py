"""V6-PT-005: every RL algorithm emits the same work record per step, from the optimizer steps actually taken: optimizer_steps, the target tokens
the kept groups trained on, and (through the epochs list) one learner exposure of those targets per step. An ordinary algorithm (grpo, cispo, ...)
with ppo_epochs 3 used to run three optimizer steps and emit none of it, so the profile collector refused the run. A round with no update says so
(optimizer_steps 0); a partial run is counted from what happened, never from the configured epochs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "capstone"))
torch = pytest.importorskip("torch")
import native_profile as npf  # noqa: E402
import tasks  # noqa: E402
import train  # noqa: E402
from test_exposure_trainer import cfg, metrics  # noqa: E402


@pytest.fixture
def differing_rewards(monkeypatch):
    monkeypatch.setattr(tasks.ToyTask, "reward", lambda self, p, c: float(sum(int(x) for x in c) % 3))     # rewards differ inside a group: groups are kept


def run(tmp_path, algo, epochs, steps=2, name="run", **extra):
    c = cfg(tmp_path, name, steps=steps, ppo_epochs=epochs, **extra)
    c["train"]["algo"] = algo
    train.train(c)
    return metrics(tmp_path, name)


@pytest.mark.parametrize("algo", ["grpo", "cispo"])
def test_three_epochs_of_an_ordinary_algorithm_emit_three_steps_and_triple_exposure(tmp_path, differing_rewards, algo):
    rows = run(tmp_path, algo, 3)
    for r in rows:
        assert r["optimizer_stepped"] is True and r["optimizer_steps"] == 3 and len(r["epochs"]) == 3 and r["tokens"] > 0
    c = npf.counts_from_steps(rows, process_peak_gib=1.0)
    assert c["optimizer_steps"] == 6 and c["rollout_rounds"] == 2
    assert c["unique_target_tokens"] == sum(r["tokens"] for r in rows)
    assert c["learner_target_exposures"] == 3 * c["unique_target_tokens"]


def test_one_epoch_is_one_step_with_exposure_equal_to_the_targets(tmp_path, differing_rewards):
    rows = run(tmp_path, "cispo", 1, steps=1)
    assert rows[0]["optimizer_steps"] == 1 and "epochs" not in rows[0]
    c = npf.counts_from_steps(rows, process_peak_gib=1.0)
    assert c["optimizer_steps"] == 1 and c["learner_target_exposures"] == c["unique_target_tokens"] == rows[0]["tokens"]


def test_a_round_with_every_group_dropped_emits_zero_steps_and_no_inferred_epochs(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.ToyTask, "reward", lambda self, p, c: 1.0)                                  # tied groups are dropped
    rows = run(tmp_path, "cispo", 3, steps=1)
    assert rows[0]["optimizer_steps"] == 0 and not rows[0].get("optimizer_stepped") and "epochs" not in rows[0]
    with pytest.raises(npf.ProfileError, match="no optimizer update"):
        npf.counts_from_steps(rows, process_peak_gib=1.0)


def test_the_step_count_is_what_the_optimizer_took_not_the_configuration(tmp_path, differing_rewards, monkeypatch):
    import hybrid_optim as ho
    real, calls = ho.HybridOptimizer.step, []

    def counting(self, *x, **y):
        calls.append(1)
        return real(self, *x, **y)
    monkeypatch.setattr(ho.HybridOptimizer, "step", counting)
    rows = run(tmp_path, "grpo", 3, steps=2)
    assert len(calls) == sum(r["optimizer_steps"] for r in rows) == 6


def test_the_collector_refuses_a_record_whose_step_count_contradicts_its_epochs():
    row = {"optimizer_stepped": True, "tokens": 10, "optimizer_steps": 2, "peak_torch_gb": 1.0, "step_s": 1.0}
    with pytest.raises(npf.ProfileError, match="optimizer_steps"):
        npf.counts_from_steps([row])
    ok = {**row, "epochs": [{}, {}]}
    assert npf.counts_from_steps([ok])["optimizer_steps"] == 2
    with pytest.raises(npf.ProfileError, match="optimizer_steps"):
        npf.counts_from_steps([{**ok, "optimizer_steps": 3}])
    with pytest.raises(npf.ProfileError, match="optimizer_steps"):
        npf.counts_from_steps([{**row, "optimizer_steps": 0}])                                          # stepped but zero steps


def test_the_default_objective_still_emits_the_same_fields(tmp_path, differing_rewards):
    rows = run(tmp_path, "objective_v1", 2, steps=1)
    assert rows[0]["optimizer_steps"] == 2 and len(rows[0]["epochs"]) == 2
    assert npf.counts_from_steps(rows, process_peak_gib=1.0)["learner_target_exposures"] == 2 * rows[0]["tokens"]


# ---------------------------------------------------------------------------------------------------- V7-PT-005: interrupted and resumed runs
def resumable(tmp_path, name, steps, **extra):
    c = cfg(tmp_path, name, steps=steps, ppo_epochs=3, state_every=1, **extra)
    c["train"]["algo"] = "cispo"
    return c


def test_a_paused_and_resumed_ordinary_run_reports_the_counters_of_the_uninterrupted_run(tmp_path, differing_rewards):
    train.train(resumable(tmp_path, "whole", 4))
    split = resumable(tmp_path, "split", 4)
    split["train"]["max_steps_this_call"] = 2
    assert train.train(split)["status"] == "PAUSED_AT_DEADLINE"
    del split["train"]["max_steps_this_call"]
    assert train.train(split)["status"] == "COMPLETE"
    whole, resumed = metrics(tmp_path, "whole"), metrics(tmp_path, "split")
    assert [r["step"] for r in resumed] == [1, 2, 3, 4]
    a, b = npf.counts_from_steps(whole, process_peak_gib=1.0), npf.counts_from_steps(resumed, process_peak_gib=1.0)
    assert {k: a[k] for k in a if k != "peak_memory_gib"} == {k: b[k] for k in b if k != "peak_memory_gib"}
    assert a["optimizer_steps"] == 12 and a["learner_target_exposures"] == 3 * a["unique_target_tokens"]


def test_an_interruption_inside_the_epochs_of_a_step_leaves_no_row_and_the_resumed_counters_match(tmp_path, differing_rewards, monkeypatch):
    import hybrid_optim as ho
    train.train(resumable(tmp_path, "whole", 3))
    real, calls = ho.HybridOptimizer.step, []

    def dying(self, *x, **y):
        calls.append(1)
        if len(calls) == 5:                                   # the second optimizer step of the second round: a partial epoch count
            raise KeyboardInterrupt
        return real(self, *x, **y)
    monkeypatch.setattr(ho.HybridOptimizer, "step", dying)
    with pytest.raises(KeyboardInterrupt):
        train.train(resumable(tmp_path, "cut", 3))
    assert [r["step"] for r in metrics(tmp_path, "cut")] == [1]            # the interrupted round wrote nothing: no count is inferred from the configuration
    monkeypatch.setattr(ho.HybridOptimizer, "step", real)
    train.train(resumable(tmp_path, "cut", 3))
    a, b = (npf.counts_from_steps(metrics(tmp_path, n), process_peak_gib=1.0) for n in ("whole", "cut"))
    assert {k: a[k] for k in a if k != "peak_memory_gib"} == {k: b[k] for k in b if k != "peak_memory_gib"}
