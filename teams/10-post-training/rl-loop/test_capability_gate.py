"""PT-016 (capability gate, exact sampled ids and frozen behaviour identity through a real step) and PT-019 (attempt identity, not
token hash). Run: python -m pytest teams/10-post-training/rl-loop/test_capability_gate.py -q -p no:cacheprovider"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rollout  # noqa: E402
import test_resume_state as R  # noqa: E402
import train  # noqa: E402


def _gate():
    import capability_gate  # noqa: PLC0415  (absent on main: the tests then fail with ImportError)
    return capability_gate


REFUSED = [("train", "multi_turn", True), ("train", "max_turns", 3), ("train", "async", True), ("train", "async_rollouts", True),
           ("train", "replay", True), ("train", "replay_buffer", True), ("train", "off_policy_steps", 2),
           ("train", "max_policy_lag", 1), ("train", "context_compaction", True), ("task", "multi_turn", True),
           ("task", "max_turns", 4), ("task", "environment_loop", True)]


@pytest.mark.parametrize("section,key,value", REFUSED)
def test_a_real_run_refuses_multi_turn_async_and_replay_settings(tmp_path, section, key, value):
    cfg = R.base_cfg(tmp_path / "run", 2)
    cfg[section][key] = value
    with pytest.raises(ValueError, match="single-turn synchronous"):
        train.train(cfg)
    assert not (tmp_path / "run" / "metrics.jsonl").exists()               # refused before any step


def test_other_capability_modes_are_refused_and_the_supported_one_passes(tmp_path):
    g = _gate()
    cfg = R.base_cfg(tmp_path, 2)
    assert g.check_capabilities(cfg) == "single_turn_sync"
    for ok in ({"mode": "single_turn_sync"}, None):
        assert g.check_capabilities({**cfg, **({"capabilities": ok} if ok else {})}) == "single_turn_sync"
    for mode in ("multi_turn", "async", "replay"):
        with pytest.raises(g.CapabilityError):
            g.check_capabilities({**cfg, "capabilities": {"mode": mode}})


def test_a_real_step_records_the_exact_sampled_ids_and_a_frozen_behaviour_identity(monkeypatch, tmp_path):
    g = _gate()
    captured = []
    real_make = train.rollout.make_sampler

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def sample(self, prompts, k, max_new, temperature, generator=None):
            rolls = self.inner.sample(prompts, k, max_new, temperature, generator)
            captured.append(g.sampled_ids_sha256(prompts, rolls))             # recomputed independently from what the sampler returned
            return rolls

        def __getattr__(self, name):
            return getattr(self.inner, name)
    monkeypatch.setattr(train.rollout, "make_sampler", lambda *a, **kw: Spy(real_make(*a, **kw)))
    cfg = R.base_cfg(tmp_path / "run", 3)
    train.train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    train_calls = [c for c in captured]                                      # includes evaluation calls: every recorded hash must be among them
    assert [r["policy_version"] for r in recs] == [0, 1, 2]
    assert all(r["rollout_ids_sha256"] in train_calls for r in recs)
    assert len({r["rollout_ids_sha256"] for r in recs}) == len(recs)         # different steps sample different ids
    assert len({r["behavior_sha256"] for r in recs}) == 1                    # frozen for the run
    cfg2 = R.base_cfg(tmp_path / "run2", 1)
    cfg2["train"]["max_new"] = cfg2["train"]["max_new"] + 1  # temperature other than 1 is refused (PT-005); another sampler setting changes the identity
    train.train(cfg2)
    other = json.loads((tmp_path / "run2" / "metrics.jsonl").read_text().splitlines()[0])
    assert other["behavior_sha256"] != recs[0]["behavior_sha256"]


# --- PT-019
def _traj(attempt, version=5, uses=0):
    import trajectory_gate as tg  # noqa: PLC0415
    return tg.Trajectory(attempt, "g1", version, uses)


def test_two_attempts_with_equal_sampled_ids_both_survive_and_a_redelivery_is_refused():
    import trajectory_gate as tg  # noqa: PLC0415
    kept, rej = tg.gate_trajectories([_traj("a1"), _traj("a2"), _traj("a1")], current_version=5)   # a1, a2 may hold the same ids
    assert [t.attempt_id for t in kept] == ["a1", "a2"] and rej == [("a1", "duplicate_attempt")]


def test_an_invalid_future_record_cannot_invalidate_eligible_ones():
    import trajectory_gate as tg  # noqa: PLC0415
    kept, rej = tg.gate_trajectories([_traj("ok1", 5), _traj("ok2", 5), _traj("future", 9)], current_version=5, single_version=True)
    assert [t.attempt_id for t in kept] == ["ok1", "ok2"] and rej == [("future", "future")]
    kept, rej = tg.gate_trajectories([_traj("new", 5), _traj("old", 4), _traj("stale", 1)], current_version=5, max_lag=2, single_version=True)
    assert [t.attempt_id for t in kept] == ["new"] and sorted(rej) == [("old", "mixed_version"), ("stale", "stale")]


def test_reuse_and_lag_limits():
    import trajectory_gate as tg  # noqa: PLC0415
    kept, rej = tg.gate_trajectories([_traj("fresh", 5), _traj("used", 5, uses=1), _traj("lagging", 4)], current_version=5, max_lag=0)
    assert [t.attempt_id for t in kept] == ["fresh"] and sorted(rej) == [("lagging", "stale"), ("used", "reused")]
