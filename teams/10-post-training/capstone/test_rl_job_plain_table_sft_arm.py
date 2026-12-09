"""rl_job_v1 with the final dictionary's plain byte table folder (#1691) and the in-job SFT rebuild: sft_rebuild makes #587's rows with
the legacy .npz row maker (sft_rows.Retok), which cannot open a folder, so the combination is refused when the arguments are read,
before the pins and pool steps; --start-weights (no rebuild) and --sft-arm none still take the folder."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rl_job_v1 as job  # noqa: E402


def argv(tmp_path: Path, table: Path, *extra: str) -> list[str]:
    return ["--g5-root", "g", "--run-folder", "r", "--tokenizer", "t", "--byte-table", str(table), "--rl-tasks", "cc.jsonl",
            "--train-pool", "tp", "--heldout-pool", "hp", "--device", "cpu", "--out", str(tmp_path / "out"), *extra]


def rebuild_flags(tmp_path: Path) -> list[str]:
    return ["--sft-arm", "a2", "--packs", str(tmp_path / "p.parquet"), "--heldout", str(tmp_path / "h.jsonl"), "--eval-batch-tokens", "4096"]


def test_the_in_job_sft_rebuild_with_a_plain_table_folder_is_refused_before_any_step(tmp_path, capsys):
    folder = tmp_path / "plain"
    folder.mkdir()
    with pytest.raises(SystemExit) as e:
        job.parse_args(argv(tmp_path, folder, *rebuild_flags(tmp_path)))
    assert e.value.code == 2 and "plain byte table folder" in capsys.readouterr().err


def test_a_plain_table_folder_still_runs_from_start_weights_or_the_raw_checkpoint(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    a = job.parse_args(argv(tmp_path, folder, *rebuild_flags(tmp_path), "--start-weights", str(tmp_path / "w.safetensors")))
    assert a.sft_arm == "a2" and a.start_weights is not None
    assert job.parse_args(argv(tmp_path, folder)).sft_arm == "none"


def test_an_npz_table_keeps_the_in_job_rebuild(tmp_path):
    a = job.parse_args(argv(tmp_path, tmp_path / "raw_table_P32.npz", *rebuild_flags(tmp_path)))
    assert a.sft_arm == "a2"
