"""V3-PT-010: a final-native throughput profile is a measured record, never a product of component speedups: its shape is validated, its rates come
from measured seconds, the head-logits arithmetic is explicit, and the matrix plan names the existing supported controls."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_profile as np_  # noqa: E402

GOOD = {
    "valid_vocab_size": 1287967, "head_vocab_size": 1288064, "model": {"layers": 12, "d_model": 768}, "compute_dtype": "bfloat16",
    "storage_dtype": "float32", "context": 4096, "prompt_tokens": 600, "action_tokens": 1536, "groups": 2, "k": 8,
    "decoder": "policy", "verifier": "stdio-docker", "optimizer": "adamw", "device": "gpu-0",
    "phases_s": {"warmup": 30.0, "sample": 100.0, "verify": 20.0, "rescore": 25.0, "update": 40.0, "restart": 5.0},
    "accepted_target_tokens": 24000, "updates": 1, "peak_memory_gib": 21.5,
}


def test_head_logits_arithmetic_is_explicit():
    assert np_.head_logits_gib(1024, 1288064, 4) == pytest.approx(4.91, abs=0.01)
    assert np_.head_logits_gib(512, 1288064, 4) == pytest.approx(2.46, abs=0.01)


def test_a_complete_measured_profile_gets_rates_from_its_seconds_and_keeps_every_phase_visible():
    p = np_.build_profile(dict(GOOD))
    total = sum(GOOD["phases_s"].values())
    assert p["paid_seconds"] == total
    assert p["accepted_tokens_per_paid_second"] == pytest.approx(24000 / total)
    assert p["updates_per_paid_second"] == pytest.approx(1 / total)
    assert set(p["phases_s"]) == set(GOOD["phases_s"]) and p["measured"] is True


@pytest.mark.parametrize("key", sorted(set(GOOD) - {"peak_memory_gib"}) + ["peak_memory_gib"])
def test_every_required_field_is_required(key):
    bad = dict(GOOD)
    del bad[key]
    with pytest.raises(np_.ProfileError, match=key):
        np_.build_profile(bad)


@pytest.mark.parametrize("phase", ["warmup", "verify", "rescore", "restart"])
def test_compilation_warmup_verifier_rescoring_and_restart_costs_cannot_be_dropped(phase):
    bad = json.loads(json.dumps(GOOD))
    del bad["phases_s"][phase]
    with pytest.raises(np_.ProfileError, match=phase):
        np_.build_profile(bad)


@pytest.mark.parametrize("patch", [{"valid_vocab_size": 1288064}, {"head_vocab_size": 1000}, {"updates": 0}, {"accepted_target_tokens": 0},
                                   {"peak_memory_gib": -1}, {"decoder": "vllm"}, {"phases_s": {"warmup": 1, "sample": -1, "verify": 1, "rescore": 1, "update": 1, "restart": 1}},
                                   {"context": 100}, {"extrapolated_from": "b5_proxy"}])
def test_invalid_profiles_are_refused(patch):
    with pytest.raises(np_.ProfileError):
        np_.build_profile({**GOOD, **patch})


def test_the_matrix_is_the_existing_supported_controls_and_nothing_else():
    m = np_.matrix()
    assert {c["decoder"] for c in m} == {"policy", "g5_batch"}
    assert {c["head_checkpoint"] for c in m} == {True, False} and {c["micro_rows"] for c in m} >= {1, 4}
    assert all(set(c) == {"decoder", "sampler_max_rows", "micro_rows", "head_checkpoint"} for c in m)
    assert len({json.dumps(c, sort_keys=True) for c in m}) == len(m)


def test_the_plan_prints_one_command_per_cell_with_the_final_assets_and_no_machine_names(tmp_path):
    cmds = np_.plan_commands(dictionary_dir="DICT", encoder="ENC", out="OUT")
    assert len(cmds) == len(np_.matrix()) and all("rl_job_v1.py" in c and "--native-config" in c for c in cmds)
    assert any("--sampler g5_batch" in c and "--head-checkpoint" in c for c in cmds)
    assert not any("/Users/" in c or "/home/" in c for c in cmds)


def test_a_missing_final_model_is_a_named_blocker_not_a_profile(tmp_path):
    b = np_.blockers(model_checkpoint=None, dictionary_dir=tmp_path, encoder=tmp_path / "e")
    assert "final model checkpoint" in b and any("encoder" in x for x in b) and any("dictionary_dir" in x for x in b)
    (tmp_path / "MANIFEST.json").write_text("{}")
    (tmp_path / "e").write_text("x")
    (tmp_path / "ck.pt").write_text("x")
    assert np_.blockers(model_checkpoint=tmp_path / "ck.pt", dictionary_dir=tmp_path, encoder=tmp_path / "e") == []
