"""V5-PT-005: a profile admits only finite measurements, and counts the optimizer steps the trainer took and every learner exposure of a
target, not the outer rounds. One outer round with two optimizer epochs is two optimizer steps and twice the target exposure."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_profile as np_  # noqa: E402
from test_native_profile_outer_clock import write_run  # noqa: E402
from test_native_profile_workload import workload  # noqa: E402

NAN, INF = float("nan"), float("inf")
STEP = {"step": 1, "optimizer_stepped": True, "tokens": 100, "step_s": 5.0, "peak_torch_gb": 3.5,
        "times_s": {"rollout": 3.0, "reward": 0.1, "old_logprobs": 0.4, "train": 1.5}}


def raw(**over):
    base = {"valid_vocab_size": 100, "head_vocab_size": 128, "model": "m", "compute_dtype": "bf16", "storage_dtype": "bf16", "context": 64,
            "prompt_tokens": 16, "action_tokens": 16, "groups": 2, "k": 2, "decoder": "policy", "verifier": "v", "optimizer": "adamw",
            "device": "cpu", "phases_s": {p: 1.0 for p in np_.PHASES}, "accepted_target_tokens": 100, "updates": 1, "peak_memory_gib": 2.0}
    base.update(over)
    if base.get("workload") is not None and "run_identity" not in over:
        base["run_identity"] = {"workload_sha256": np_.workload_digest(base["workload"]), "receipt_sha256": "f" * 64}
    return base


def test_the_baseline_profile_is_accepted():
    assert np_.build_profile(raw())["measured"] is True


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_a_non_finite_phase_is_refused(bad):
    for ph in np_.PHASES:
        phases = {p: 1.0 for p in np_.PHASES}
        phases[ph] = bad
        with pytest.raises(np_.ProfileError, match=f"phases_s.{ph}"):
            np_.build_profile(raw(phases_s=phases))


@pytest.mark.parametrize("bad", [NAN, INF])
def test_a_non_finite_optional_phase_outer_clock_or_peak_is_refused(bad):
    with pytest.raises(np_.ProfileError, match="config"):
        np_.build_profile(raw(phases_s={**{p: 1.0 for p in np_.PHASES}, "config": bad}))
    with pytest.raises(np_.ProfileError, match="outer_wall_s"):
        np_.build_profile(raw(outer_wall_s=bad))
    with pytest.raises(np_.ProfileError, match="peak_memory_gib"):
        np_.build_profile(raw(peak_memory_gib=bad))


def test_booleans_are_not_measurements():
    with pytest.raises(np_.ProfileError, match="peak_memory_gib"):
        np_.build_profile(raw(peak_memory_gib=True))
    with pytest.raises(np_.ProfileError, match="phases_s.sample"):
        np_.build_profile(raw(phases_s={**{p: 1.0 for p in np_.PHASES}, "sample": True}))
    with pytest.raises(np_.ProfileError, match="outer_wall_s"):
        np_.build_profile(raw(outer_wall_s=True))


def test_a_missing_measurement_stays_an_explicit_refusal_not_a_zero():
    r = raw()
    del r["peak_memory_gib"]
    with pytest.raises(np_.ProfileError, match="peak_memory_gib is required"):
        np_.build_profile(r)


def test_a_non_finite_step_peak_or_time_in_the_step_rows_is_refused(tmp_path):
    for key, bad in (("peak_torch_gb", NAN), ("peak_torch_gb", INF), ("step_s", NAN)):
        rows = [copy.deepcopy(STEP), {**copy.deepcopy(STEP), key: bad}]
        with pytest.raises(np_.ProfileError, match=key):
            np_.counts_from_steps(rows)
    bad_time = {**STEP, "times_s": {**STEP["times_s"], "rollout": NAN}}
    with pytest.raises(np_.ProfileError, match="times_s"):
        write_run(tmp_path, 120.0)
        np_.phases_from_run(tmp_path, [bad_time], 0.0)


def test_a_non_finite_process_peak_is_refused():
    no_dev = {k: v for k, v in STEP.items() if k != "peak_torch_gb"}
    for bad in (NAN, INF):
        with pytest.raises(np_.ProfileError, match="memory"):
            np_.counts_from_steps([no_dev], process_peak_gib=bad)


def test_one_epoch_counts_one_optimizer_step_per_round():
    c = np_.counts_from_steps([STEP, {**STEP, "step": 2}])
    assert (c["optimizer_steps"], c["rollout_rounds"], c["unique_target_tokens"], c["learner_target_exposures"]) == (2, 2, 200, 200)
    assert c["updates"] == 2 and c["accepted_target_tokens"] == 200


def test_two_epochs_in_one_round_are_two_optimizer_steps_and_double_exposure():
    two = {**STEP, "epochs": [{"tokens_inside": 100}, {"tokens_inside": 100}]}
    c = np_.counts_from_steps([two])
    assert c["rollout_rounds"] == 1 and c["optimizer_steps"] == 2 and c["updates"] == 2
    assert c["unique_target_tokens"] == 100 and c["learner_target_exposures"] == 200


def test_mixed_rounds_add_up_each_by_its_own_epochs():
    two = {**STEP, "epochs": [{}, {}]}
    three = {**STEP, "step": 3, "tokens": 50, "epochs": [{}, {}, {}]}
    c = np_.counts_from_steps([two, STEP, three])
    assert c["optimizer_steps"] == 2 + 1 + 3 and c["rollout_rounds"] == 3
    assert c["unique_target_tokens"] == 250 and c["learner_target_exposures"] == 200 + 100 + 150


def test_a_malformed_epochs_field_is_refused_not_guessed():
    for bad in ([], "2", 2, None):
        row = {**STEP, "epochs": bad}
        if bad is None:
            assert np_.counts_from_steps([row])["optimizer_steps"] == 1
            continue
        with pytest.raises(np_.ProfileError, match="epochs"):
            np_.counts_from_steps([row])


def test_a_profile_built_from_two_epoch_counts_rates_optimizer_steps_and_exposures_separately():
    c = np_.counts_from_steps([{**STEP, "epochs": [{}, {}]}])
    p = np_.build_profile(raw(updates=c["updates"], accepted_target_tokens=c["accepted_target_tokens"], optimizer_steps=c["optimizer_steps"],
                               rollout_rounds=c["rollout_rounds"], unique_target_tokens=c["unique_target_tokens"],
                               learner_target_exposures=c["learner_target_exposures"]))
    paid = p["paid_seconds"]
    assert p["optimizer_steps_per_paid_second"] == pytest.approx(2 / paid)
    assert p["learner_target_exposures_per_paid_second"] == pytest.approx(200 / paid)
    assert p["accepted_tokens_per_paid_second"] == pytest.approx(100 / paid)


def test_inconsistent_counters_are_refused():
    with pytest.raises(np_.ProfileError, match="learner_target_exposures"):
        np_.build_profile(raw(updates=2, optimizer_steps=2, rollout_rounds=1, unique_target_tokens=100, learner_target_exposures=100))
    with pytest.raises(np_.ProfileError, match="optimizer_steps"):
        np_.build_profile(raw(updates=1, optimizer_steps=0, rollout_rounds=1, unique_target_tokens=100, learner_target_exposures=100))
    with pytest.raises(np_.ProfileError, match="rollout_rounds"):
        np_.build_profile(raw(optimizer_steps=1, rollout_rounds=NAN, unique_target_tokens=100, learner_target_exposures=100))


def test_a_comparison_of_unequal_accepted_work_is_labelled_not_a_whole_job_speedup():
    a = np_.build_profile(raw(workload=workload(prompt_tokens=16, action_tokens=16), updates=3, accepted_target_tokens=1280, unique_target_tokens=1280, learner_target_exposures=1280, optimizer_steps=3, rollout_rounds=3))
    b = np_.build_profile(raw(decoder="g5_batch", workload=workload(prompt_tokens=16, action_tokens=16), updates=3, accepted_target_tokens=1024, unique_target_tokens=1024, learner_target_exposures=1024,
                              optimizer_steps=3, rollout_rounds=3))
    cmp_ = np_.compare_profiles(a, b)
    assert cmp_["same_work"] is False and "unequal accepted work" in cmp_["note"]
    assert cmp_["per_exposure_rate_ratio"] == pytest.approx(
        (b["learner_target_exposures_per_paid_second"] / a["learner_target_exposures_per_paid_second"]))
    c = np_.build_profile(raw(decoder="g5_batch", workload=workload(prompt_tokens=16, action_tokens=16), updates=3, accepted_target_tokens=1280, unique_target_tokens=1280, learner_target_exposures=1280,
                              optimizer_steps=3, rollout_rounds=3))
    assert np_.compare_profiles(a, c)["same_work"] is True
    with pytest.raises(np_.ProfileError, match="model|device|verifier"):
        np_.compare_profiles(a, np_.build_profile(raw(device="accelerator", workload=workload(prompt_tokens=16, action_tokens=16), updates=3, accepted_target_tokens=1280, unique_target_tokens=1280,
                                                      learner_target_exposures=1280, optimizer_steps=3, rollout_rounds=3)))
