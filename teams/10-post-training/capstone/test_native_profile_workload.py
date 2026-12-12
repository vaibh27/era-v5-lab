"""V6-PT-003: two profiles are compared as the same work only under one immutable workload contract (checkpoint, dictionary, encoder, template, ordered
task split, verifier and stop protocol, prompt and action profile, update schedule, quality thresholds). Only an explicit allowlist of performance
controls may differ. A comparison without a matching contract is refused, or labelled exploratory and unmatched on request."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_profile as np_  # noqa: E402

NAN = float("nan")


def workload(**over):
    w = {"version": "native-workload/2", "checkpoint_sha256": "a" * 64, "dictionary_sha256": "b" * 64, "encoder_sha256": "c" * 64,
         "template_sha256": "d" * 64, "task_split_sha256": "e" * 64, "semantic_config_sha256": "9" * 64, "verifier_version": "verifier-1", "stop_protocol": "im_end or budget",
         "prompt_tokens": 27, "action_tokens": 32, "update_schedule": {"rollout_rounds": 3, "optimizer_epochs": 1, "groups": 2, "k": 2},
         "thresholds": {"min_reward": 0.5, "max_forgetting_bpb_delta": 0.01}}
    w.update(over)
    return w


def raw(**over):
    base = {"valid_vocab_size": 100, "head_vocab_size": 128, "model": "m", "compute_dtype": "bf16", "storage_dtype": "bf16", "context": 512,
            "prompt_tokens": 27, "action_tokens": 32, "groups": 2, "k": 2, "decoder": "policy", "verifier": "v", "optimizer": "adamw",
            "device": "cpu", "phases_s": {p: 1.0 for p in np_.PHASES}, "accepted_target_tokens": 100, "updates": 1, "peak_memory_gib": 2.0,
            "workload": workload(), "controls": {"sampler_max_rows": 128, "micro_rows": 1, "head_checkpoint": False}}
    base.update(over)
    if "run_identity" not in over and base.get("workload") is not None:        # a producer-made profile: the identity receipt names this very workload
        base["run_identity"] = {"workload_sha256": np_.workload_digest(base["workload"]), "receipt_sha256": "f" * 64}
    return base


def build(**over):
    return np_.build_profile(raw(**over))


def test_a_profile_with_a_workload_contract_carries_its_digest():
    p = build()
    assert len(p["workload_sha256"]) == 64 and p["workload_sha256"] == build()["workload_sha256"]
    assert build(workload=workload(verifier_version="verifier-2"))["workload_sha256"] != p["workload_sha256"]


def test_the_reviewers_repro_changed_lengths_and_identities_are_not_a_matched_comparison():
    a = build()
    other = workload(prompt_tokens=256, action_tokens=128, checkpoint_sha256="1" * 64, dictionary_sha256="2" * 64, task_split_sha256="3" * 64,
                     verifier_version="verifier-9")
    b = build(prompt_tokens=256, action_tokens=128, workload=other, phases_s={p: 0.5 for p in np_.PHASES})
    with pytest.raises(np_.ProfileError, match="workload"):
        np_.compare_profiles(a, b)
    loose = np_.compare_profiles(a, b, exploratory=True)
    assert loose["same_work"] is False and "exploratory" in loose["note"] and "unmatched" in loose["note"]
    assert loose["workload_differs_in"] == ["action_tokens", "checkpoint_sha256", "dictionary_sha256", "prompt_tokens", "task_split_sha256",
                                            "verifier_version"]


@pytest.mark.parametrize("key,val", [("checkpoint_sha256", "1" * 64), ("dictionary_sha256", "1" * 64), ("encoder_sha256", "1" * 64),
                                     ("template_sha256", "1" * 64), ("task_split_sha256", "1" * 64), ("semantic_config_sha256", "1" * 64), ("verifier_version", "v2"),
                                     ("stop_protocol", "other"), ("thresholds", {"min_reward": 0.9}),
                                     ("update_schedule", {"rollout_rounds": 4, "optimizer_epochs": 1, "groups": 2, "k": 2})])
def test_every_contract_field_is_part_of_the_match(key, val):
    with pytest.raises(np_.ProfileError, match="workload"):
        np_.compare_profiles(build(), build(workload=workload(**{key: val})))


def test_a_permitted_performance_control_change_under_one_contract_compares_as_the_same_work():
    a = build()
    b = build(decoder="g5_batch", controls={"sampler_max_rows": 32, "micro_rows": 4, "head_checkpoint": True}, phases_s={p: 0.5 for p in np_.PHASES})
    c = np_.compare_profiles(a, b)
    assert c["same_work"] is True and c["outer_time_ratio"] == pytest.approx(2.0) and c["workload_sha256"] == a["workload_sha256"]


def test_a_control_outside_the_allowlist_is_refused():
    with pytest.raises(np_.ProfileError, match="control"):
        build(controls={"learning_rate": 1e-3})


def test_unequal_accepted_work_under_one_contract_is_still_labelled_with_per_exposure_rates():
    a = build(accepted_target_tokens=1280, unique_target_tokens=1280, learner_target_exposures=1280, optimizer_steps=3, rollout_rounds=3, updates=3)
    b = build(decoder="g5_batch", accepted_target_tokens=1024, unique_target_tokens=1024, learner_target_exposures=1024, optimizer_steps=3,
              rollout_rounds=3, updates=3)
    c = np_.compare_profiles(a, b)
    assert c["same_work"] is False and "unequal accepted work" in c["note"] and "per_exposure_rate_ratio" in c


def test_a_profile_without_a_contract_is_refused_for_promotion_and_labelled_when_exploratory():
    bare = {k: v for k, v in raw().items() if k not in ("workload", "controls", "run_identity")}
    a = np_.build_profile(bare)
    with pytest.raises(np_.ProfileError, match="workload"):
        np_.compare_profiles(a, build())
    with pytest.raises(np_.ProfileError, match="workload"):
        np_.compare_profiles(a, np_.build_profile(copy.deepcopy(bare)))
    loose = np_.compare_profiles(a, build(), exploratory=True)
    assert loose["same_work"] is False and "no workload contract" in loose["note"]


def test_the_comparison_carries_the_thresholds_and_the_cold_and_restart_seconds():
    c = np_.compare_profiles(build(), build(decoder="g5_batch"))
    assert c["thresholds"] == workload()["thresholds"]
    assert c["cold_restart_s"] == {"a": 2.0, "b": 2.0}                       # warmup + restart of each side


def test_the_contract_is_validated_and_must_match_the_profiles_own_lengths():
    with pytest.raises(np_.ProfileError, match="prompt_tokens"):
        build(workload=workload(prompt_tokens=28))
    with pytest.raises(np_.ProfileError, match="semantic_config_sha256"):
        build(workload=workload(semantic_config_sha256="short"))
    for bad in ("not-hex", "A" * 64, "a" * 63, None, 5):
        with pytest.raises(np_.ProfileError, match="checkpoint_sha256"):
            build(workload=workload(checkpoint_sha256=bad))
    for key in ("verifier_version", "stop_protocol", "thresholds", "update_schedule", "task_split_sha256", "semantic_config_sha256"):
        w = workload()
        del w[key]
        with pytest.raises(np_.ProfileError, match=key):
            build(workload=w)
    with pytest.raises(np_.ProfileError, match="version"):
        build(workload=workload(version="native-workload/0"))


@pytest.mark.parametrize("key", ["prompt_tokens", "action_tokens", "context", "groups", "k", "valid_vocab_size", "head_vocab_size"])
@pytest.mark.parametrize("bad", [NAN, float("inf"), 0, -1, 2.5, True])
def test_dimensions_are_positive_finite_integers(key, bad):
    over = {key: bad}
    if key in ("prompt_tokens", "action_tokens"):
        over["workload"] = workload(**{key: bad})
    with pytest.raises(np_.ProfileError, match=key):
        build(**over)
