"""RL-14: a retry path with an attempt cap and a per-source/task/language audit that keeps failures in the group statistics."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import retry_ledger as rl  # noqa: E402


class Infra(RuntimeError):
    infrastructure = True


def test_original_group_is_fixed_from_attempt_zero_and_failures_stay():
    L = rl.RetryLedger(attempt_cap=2)
    for s, (o, r) in enumerate([("correct", 1.0), ("incorrect", 0.0), ("incorrect", 0.0), ("timeout", 0.0)]):
        L.record("t1", "src_a", "hi", 0, s, o, r)
    assert sum(L.original_group("t1")) / 4 == 0.25 and L.should_retry("t1")
    for s in range(4):
        L.record("t1", "src_a", "hi", 1, s, "correct", 1.0)       # every retry succeeds
    assert sum(L.original_group("t1")) / 4 == 0.25                  # the original statistics did not move
    assert not L.should_retry("t1")                                 # the cap of 2 attempts stops a third


def test_audit_counts_attempts_retries_failures_and_capped_tasks_by_source_and_language():
    L = rl.RetryLedger(attempt_cap=2)
    for s, o in enumerate(["correct", "incorrect", "incorrect", "timeout"]):
        L.record("t1", "src_a", "hi", 0, s, o, 1.0 if o == "correct" else 0.0)
    for s in range(4):
        L.record("t1", "src_a", "hi", 1, s, "correct", 1.0)
    for s in range(4):
        L.record("t2", "src_b", "en", 0, s, "incorrect", 0.0)
    a = L.audit()
    assert a[("src_a", "hi")] == {"attempts": 8, "retries": 4, "failed": 3, "tasks": 1, "capped_tasks": 1}
    assert a[("src_b", "en")]["attempts"] == 4 and a[("src_b", "en")]["retries"] == 0


def test_a_model_failure_is_never_retried_only_infrastructure_is():
    calls = []

    def score(i):
        calls.append(i)
        return 0.0                                    # a wrong answer: final, not retried

    L = rl.RetryLedger(attempt_cap=3)
    out = rl.score_group(L, "t", "s", "hi", [0, 1, 2, 3], score)
    assert out == [0.0] * 4 and calls == [0, 1, 2, 3] and not any(r["attempt"] for r in L.rows)


def test_an_infrastructure_failure_is_rescored_up_to_the_cap_and_recorded():
    attempts = {1: 0}

    def score(i):
        if i == 1:
            attempts[1] += 1
            if attempts[1] < 2:
                raise Infra("runner down")
        return 1.0

    L = rl.RetryLedger(attempt_cap=3)
    out = rl.score_group(L, "t", "s", "hi", [0, 1], score)
    assert out == [1.0, 1.0]
    first = [r for r in L.rows if r["sample"] == 1]
    assert [(r["attempt"], r["outcome"], r["reward"]) for r in first] == [(0, "infrastructure", None), (1, "correct", 1.0)]
    assert L.original_group("t") == [1.0, None]       # attempt 0 shows the failure, it is not rewritten


def test_infrastructure_past_the_cap_raises_and_is_never_zero():
    def score(i):
        raise Infra("runner down")

    L = rl.RetryLedger(attempt_cap=2)
    with pytest.raises(rl.RetryExhausted) as e:
        rl.score_group(L, "t", "s", "hi", [0], score)
    assert "2 attempts" in str(e.value)
    assert [r["attempt"] for r in L.rows] == [0, 1] and all(r["reward"] is None for r in L.rows)


def test_a_non_infrastructure_exception_propagates_without_a_retry():
    def score(i):
        raise KeyError("bug")

    L = rl.RetryLedger(attempt_cap=3)
    with pytest.raises(KeyError):
        rl.score_group(L, "t", "s", "hi", [0], score)
    assert len(L.rows) == 0


def test_cap_of_one_is_the_old_behaviour():
    def score(i):
        raise Infra("down")

    with pytest.raises(rl.RetryExhausted):
        rl.score_group(rl.RetryLedger(attempt_cap=1), "t", "s", "hi", [0], score)


def test_the_cap_must_be_a_positive_integer():
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError):
            rl.RetryLedger(attempt_cap=bad)


# ---------------------------------------------------------------- the trainer path (toy task, CPU)
def _toy_cfg(tmp_path, name, **train_extra):
    tiny = dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                num_experts=2, num_experts_per_tok=1, max_position_embeddings=32)
    return {"seed": 1234, "device": "cpu", "out_dir": str(tmp_path / name), "verbose": False,
            "model": {"kind": "tiny_olmoe", "config": tiny},
            "task": {"kind": "toy", "vocab": 16, "prompt_len": 4, "offset": 3, "n_train": 64, "n_heldout": 8},
            "train": {"algo": "objective_v1", "steps": 2, "prompts_per_step": 4, "k": 8, "max_new": 2, "temperature": 1.0,
                      "lr": 0.01, "eval_every": 100, "eval_k": 2, **train_extra}}


def test_the_trainer_rescored_infrastructure_failures_and_wrote_the_audit(tmp_path, monkeypatch):
    import json
    import tasks
    import train
    calls = {"n": 0}
    orig = tasks.ToyTask.reward

    def flaky(self, prompt, completion):
        calls["n"] += 1
        if calls["n"] % 11 == 0:
            raise Infra("runner down")
        return orig(self, prompt, completion)

    monkeypatch.setattr(tasks.ToyTask, "reward", flaky)
    s = train.train(_toy_cfg(tmp_path, "retry", retry_attempts=3))
    assert s["steps"] == 2
    rows = [json.loads(line) for line in (tmp_path / "retry" / "metrics.jsonl").read_text().splitlines()]
    audit = rows[-1]["retry_audit"]
    assert sum(v["retries"] for v in audit.values()) >= 1 and all(v["failed"] >= 0 for v in audit.values())


def test_the_default_cap_keeps_the_old_behaviour_an_infrastructure_failure_stops_the_run(tmp_path, monkeypatch):
    import tasks
    import train

    def always(self, prompt, completion):
        raise Infra("runner down")

    monkeypatch.setattr(tasks.ToyTask, "reward", always)
    with pytest.raises(Infra):
        train.train(_toy_cfg(tmp_path, "noretry"))


def test_retry_attempts_is_a_declared_setting_and_a_bad_cap_is_refused(tmp_path):
    import train
    with pytest.raises(ValueError):
        train.train(_toy_cfg(tmp_path, "bad", retry_attempts=0))
