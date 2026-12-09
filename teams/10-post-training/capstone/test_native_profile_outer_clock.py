"""AUDIT-V4 PT-008: a native RL profile accounts for the whole outer run. The adapter-config build is its own timed step, the phases plus a named
residual add up to one outer wall clock, and a run with no update, no trained target or no measured memory cannot become a measured profile."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_profile as np_  # noqa: E402
import rl_job_v1 as job  # noqa: E402

ROWS = [{"step": i, "optimizer_stepped": True, "tokens": 100, "sampled_tokens": 128, "step_s": 5.0, "peak_torch_gb": 3.5,
         "times_s": {"rollout": 3.0, "reward": 0.1, "old_logprobs": 0.4, "train": 1.5, "sync": 0.0}} for i in (1, 2, 3)]


def test_no_update_no_target_or_no_memory_is_an_incomplete_run_not_a_profile():
    assert np_.counts_from_steps(ROWS) == {"updates": 3, "accepted_target_tokens": 300, "peak_memory_gib": 3.5,
                                                    "peak_memory_kind": "device allocator", "optimizer_steps": 3, "rollout_rounds": 3,
                                                    "unique_target_tokens": 300, "learner_target_exposures": 300}
    with pytest.raises(np_.ProfileError, match="update"):
        np_.counts_from_steps([{**r, "optimizer_stepped": False, "tokens": 0} for r in ROWS])
    with pytest.raises(np_.ProfileError, match="target"):
        np_.counts_from_steps([{**r, "tokens": 0} for r in ROWS])
    with pytest.raises(np_.ProfileError, match="memory"):
        np_.counts_from_steps([{k: v for k, v in r.items() if k != "peak_torch_gb"} for r in ROWS])
    with pytest.raises(np_.ProfileError, match="step"):
        np_.counts_from_steps([])


def test_a_run_without_device_memory_may_use_a_measured_process_peak_and_says_so():
    no_dev = [{k: v for k, v in r.items() if k != "peak_torch_gb"} for r in ROWS]
    c = np_.counts_from_steps(no_dev, process_peak_gib=7.25)
    assert c["peak_memory_gib"] == 7.25 and c["peak_memory_kind"] == "process resident set"
    assert np_.counts_from_steps(ROWS, process_peak_gib=7.25)["peak_memory_kind"] == "device allocator"
    with pytest.raises(np_.ProfileError, match="memory"):
        np_.counts_from_steps(no_dev, process_peak_gib=0)


def write_run(out: Path, outer: float, config_s: float = 36.0):
    for name, sec in (("env", 3.0), ("guard", 5.0), ("g5_source", 0.1), ("pins", 0.2), ("pool", 4.0), ("tricks", 50.0), ("adapter_config", config_s),
                      ("plan", 0.0), ("rl", 100.0)):
        (out / f"{name}.json").write_text(json.dumps({"ok": True, "seconds": sec}))
    (out / "summary.json").write_text(json.dumps({"ok": True, "outer_wall_seconds": outer}))


def test_the_phases_include_the_config_build_and_a_named_residual_and_add_up_to_the_outer_clock(tmp_path):
    write_run(tmp_path, outer=210.0)
    ph = np_.phases_from_run(tmp_path, ROWS, state_write_s=10.0)
    assert ph["config"] == 36.0 and ph["restart"] == 10.0 and ph["sample"] == 9.0 and ph["update"] == 4.5
    # the rl step (100 s) is the 3 steps (15 s), 10 s of state writes and 75 s of model load, gate, screen and evaluation: warmup
    assert ph["warmup"] == pytest.approx(3.0 + 5.0 + 0.1 + 0.2 + 4.0 + 50.0 + 0.0 + 75.0)
    assert sum(ph.values()) == pytest.approx(210.0)
    assert ph["overhead"] == pytest.approx(210.0 - (sum(v for k, v in ph.items() if k != "overhead")))


def test_phases_that_exceed_the_outer_wall_clock_are_refused(tmp_path):
    write_run(tmp_path, outer=100.0)
    with pytest.raises(np_.ProfileError, match="outer"):
        np_.phases_from_run(tmp_path, ROWS, state_write_s=10.0)


def test_a_run_without_its_outer_wall_clock_or_a_step_file_is_refused(tmp_path):
    write_run(tmp_path, outer=210.0)
    (tmp_path / "summary.json").write_text(json.dumps({"ok": True}))
    with pytest.raises(np_.ProfileError, match="outer_wall_seconds"):
        np_.phases_from_run(tmp_path, ROWS, state_write_s=0.0)
    write_run(tmp_path, outer=210.0)
    (tmp_path / "adapter_config.json").unlink()
    with pytest.raises(np_.ProfileError, match="adapter_config"):
        np_.phases_from_run(tmp_path, ROWS, state_write_s=0.0)


def test_build_profile_checks_the_phase_sum_against_an_outer_wall_clock_when_given():
    good = {"valid_vocab_size": 1287967, "head_vocab_size": 1288064, "model": {"layers": 2}, "compute_dtype": "bf16", "storage_dtype": "float32",
            "context": 512, "prompt_tokens": 27, "action_tokens": 64, "groups": 4, "k": 4, "decoder": "policy", "verifier": "stand-in", "optimizer": "adamw",
            "device": "dev", "phases_s": {"warmup": 100.0, "sample": 80.0, "verify": 1.0, "rescore": 8.0, "update": 15.0, "restart": 30.0, "config": 36.0, "overhead": 5.0},
            "accepted_target_tokens": 8000, "updates": 10, "peak_memory_gib": 3.8}
    assert np_.build_profile({**good, "outer_wall_s": 275.0})["paid_seconds"] == 275.0
    with pytest.raises(np_.ProfileError, match="outer"):
        np_.build_profile({**good, "outer_wall_s": 400.0})
    assert np_.build_profile(good)["paid_seconds"] == 275.0


def test_the_job_times_the_adapter_config_build_as_a_step_and_records_the_outer_wall_clock(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(job, "guard", lambda a, o: {})
    monkeypatch.setattr(job, "g5_source_step", lambda a, o: {})
    monkeypatch.setattr(job, "pins", lambda a, o: {})
    monkeypatch.setattr(job, "pool_step", lambda a, o: {"status": None, "counts": {"heldout_max_new": 8, "heldout_subset": 1}})
    monkeypatch.setattr(job, "tricks_step", lambda a, o: {})
    monkeypatch.setattr(job, "write_adapter_config", lambda a, o: o / "adapter.yaml")
    monkeypatch.setattr(job, "rl_step", lambda *args: {"status": "ok"})
    a = argparse.Namespace(start_weights=None, sft_arm="none", decode_seconds_per_prompt=1.0, max_new=8, ms_per_decode_step=1.0, screen_n="4",
                           prompts_per_step=1, eval_k=1, k=1, update_seconds=1.0, score_seconds_per_prompt=0.1, updates=1, deadline_minutes=60.0,
                           force_not_enough_time=False, sampler="policy", heldout_max_new=0)
    assert job.run(a, out) == 0
    assert json.loads((out / "adapter_config.json").read_text())["ok"] is True
    summary = json.loads((out / "summary.json").read_text())
    steps = [json.loads((out / f"{n}.json").read_text())["seconds"] for n in ("env", "guard", "adapter_config", "rl")]
    assert summary["outer_wall_seconds"] >= sum(steps) - 0.05 * len(steps)        # each step's seconds are rounded to 0.1


def test_the_evidence_names_the_real_size_of_the_matrix():
    text = (HERE / "native_gpu_evidence.md").read_text(encoding="utf-8")
    assert f"{len(np_.matrix())} cells" in text and "8 cells" not in text
