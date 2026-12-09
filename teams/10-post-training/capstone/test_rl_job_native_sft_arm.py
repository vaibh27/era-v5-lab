"""AUDIT-V4 PT-004: the in-job SFT rebuild (--sft-arm a2|a4) makes legacy rows with the tokenizer file and a legacy slice, which the native consumer
refuses; with --native-config it is refused when the arguments are read, before any step, and the supported route is a separately produced
native SFT export given as --start-weights. The ordinary --sft-arm none route and the legacy rebuild keep working."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rl_job_v1 as job  # noqa: E402


def argv(tmp_path: Path, *extra: str) -> list[str]:
    return ["--g5-root", "g", "--run-folder", "r", "--tokenizer", "t", "--byte-table", str(tmp_path / "raw_table_P32.npz"), "--rl-tasks", "cc.jsonl",
            "--train-pool", "tp", "--heldout-pool", "hp", "--device", "cpu", "--out", str(tmp_path / "out"), *extra]


def rebuild(tmp_path: Path) -> list[str]:
    return ["--sft-arm", "a2", "--packs", str(tmp_path / "p.jsonl"), "--heldout", str(tmp_path / "h.jsonl"), "--eval-batch-tokens", "4096"]


def test_a_native_config_with_the_in_job_sft_rebuild_is_refused_before_any_step(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        job.parse_args(argv(tmp_path, *rebuild(tmp_path), "--native-config", str(tmp_path / "native.yaml")))
    err = capsys.readouterr().err
    assert e.value.code == 2 and "--native-config" in err and "--start-weights" in err


def test_the_native_route_still_takes_a_separately_produced_sft_export_as_start_weights(tmp_path):
    a = job.parse_args(argv(tmp_path, *rebuild(tmp_path), "--native-config", str(tmp_path / "native.yaml"), "--start-weights", str(tmp_path / "w.safetensors")))
    assert a.sft_arm == "a2" and a.start_weights is not None
    assert job.parse_args(argv(tmp_path, "--native-config", str(tmp_path / "native.yaml"))).sft_arm == "none"


def test_the_legacy_rebuild_without_a_native_config_is_unchanged(tmp_path):
    assert job.parse_args(argv(tmp_path, *rebuild(tmp_path))).sft_arm == "a2"


def test_sft_rebuild_itself_refuses_a_native_config_before_building_anything(tmp_path):
    ns = argparse.Namespace(native_config=tmp_path / "native.yaml", sft_arm="a2")
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="native"):
        job.sft_rebuild(ns, tmp_path / "out")
    assert not (tmp_path / "out" / "_work").exists() and not (tmp_path / "out" / "adapter.yaml").exists()
