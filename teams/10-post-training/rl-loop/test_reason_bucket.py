"""RL-02: the six-way reward outcome classifier lives in rl/reward.py and train.reason_bucket uses it.
Infrastructure is never scored as 0 and never enters group statistics; the legacy buckets keep their names."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("g10_reward_outcomes", HERE.parent / "rl" / "reward.py")
reward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward)
import train  # noqa: E402

SIX = {"correct", "incorrect", "malformed", "abstain", "timeout", "infrastructure"}


def test_the_table_has_six_outcomes_with_a_version_and_infrastructure_has_no_score():
    assert set(reward.OUTCOMES) == SIX and reward.OUTCOME_VERSION == "reward-outcomes-v1"
    assert reward.OUTCOMES["infrastructure"][:2] == (None, False)
    assert all(reward.OUTCOMES[o][1] for o in SIX - {"infrastructure"})
    assert reward.OUTCOMES["correct"][0] == 1.0 and all(reward.OUTCOMES[o][0] == 0.0 for o in ("incorrect", "malformed", "abstain", "timeout"))


CASES = [
    ("correct", dict(info={"reward": 1, "reason": "all tests passed", "total": 2}), "correct"),
    ("wrong answer", dict(info={"reward": 0, "reason": "wrong answer on a test", "total": 2}), "incorrect"),
    ("runtime error on a test", dict(info={"reward": 0, "reason": "error on a test", "total": 2}), "incorrect"),
    ("no code", dict(info={"reward": 0, "reason": "no code block"}, output="here you go"), "malformed"),
    ("abstain", dict(info={"reward": 0, "reason": "no code block"}, output="I don't know how to solve this."), "abstain"),
    ("candidate timeout", dict(info={"reward": 0, "reason": "timeout on a test", "total": 3}), "timeout"),
    ("outer deadline", dict(info={"reward": 0, "reason": "timeout"}), "infrastructure"),
    ("runner down", dict(info={"reward": 0, "reason": "runner failed: container missing"}), "infrastructure"),
    ("unreadable output", dict(info={"reward": 0, "reason": "no readable result"}), "infrastructure"),
    ("exception while scoring", dict(error=RuntimeError("worker died")), "infrastructure"),
    ("unknown reason with a total fails closed", dict(info={"reward": 0, "reason": "something new", "total": 2}), "infrastructure"),
]


@pytest.mark.parametrize("name,kw,want", CASES, ids=[c[0] for c in CASES])
def test_classify_outcome(name, kw, want):
    assert reward.classify_outcome(**kw) == want


def test_real_checker_results_classify_correct_and_incorrect():
    env = [e for e in reward.list_envs() if e.startswith("indic")][0]
    good, bad = reward.known_outputs(env)
    assert reward.classify_outcome(info=reward.reward(env, good)[1]) == "correct"
    assert reward.classify_outcome(info=reward.reward(env, bad)[1]) in ("incorrect", "malformed")


def test_infrastructure_is_never_scored_as_zero():
    assert reward.outcome_reward({"reward": 1, "total": 1}) == 1.0
    assert reward.outcome_reward({"reward": 0, "reason": "wrong answer on a test", "total": 1}) == 0.0
    for kw in (dict(info={"reward": 0, "reason": "runner failed"}), dict(error=OSError("down")), dict(info={"reward": 0, "reason": "timeout"})):
        with pytest.raises(reward.InfrastructureError):
            reward.outcome_reward(**kw)


def test_group_rewards_refuse_an_infrastructure_member():
    ok = [{"reward": 1, "total": 1}, {"reward": 0, "reason": "wrong answer on a test", "total": 1}]
    assert reward.group_rewards(ok) == [1.0, 0.0]
    with pytest.raises(reward.InfrastructureError):
        reward.group_rewards(ok + [{"reward": 0, "reason": "runner failed"}])


LEGACY = [
    ({"reward": 1}, "pass"),
    ({"reward": 0, "reason": "wrong answer on a test", "total": 2}, "wrong_answer"),
    ({"reward": 0, "reason": "timeout on a test", "total": 2}, "timeout"),
    ({"reward": 0, "reason": "timeout"}, "outer_timeout"),
    ({"reward": 0, "reason": "error on a test", "total": 2}, "runtime_error"),
    ({"reward": 0, "reason": "no code block"}, "no_code"),
    ({"reward": 0, "reason": "runner failed: x"}, "runner_failure"),
    ({"reward": 0, "reason": "no readable result"}, "runner_failure"),
    ({"reward": 0, "reason": "output file missing"}, "runner_failure"),
    ({"reward": 0, "reason": "something new", "total": 2}, "runner_failure"),
]


@pytest.mark.parametrize("info,bucket", LEGACY)
def test_existing_buckets_keep_their_names(info, bucket):
    assert train.reason_bucket(info) == bucket


def test_abstain_is_a_new_bucket_only_when_the_output_is_given():
    info = {"reward": 0, "reason": "no code block"}
    assert train.reason_bucket(info, "I do not know.") == "abstain" and train.reason_bucket(info) == "no_code"


def test_reason_bucket_uses_the_classifier(monkeypatch):
    mod = train._reward_module()
    monkeypatch.setattr(mod, "classify_outcome", lambda *a, **k: "infrastructure")
    assert train.reason_bucket({"reward": 0, "reason": "wrong answer on a test", "total": 2}) == "runner_failure"
