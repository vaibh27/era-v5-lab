"""`sft_g5.resume_key`: an argument that only names a bound input (the slice receipt, bound by its own hash) is not part of the key, so
the key of a run that never had the flag is the key it had before the flag existed (a state saved by an earlier build still resumes)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "rl-loop", HERE.parent / "sft", HERE.parent / "chat-format"):
    sys.path.insert(0, str(p))
import sft_g5  # noqa: E402
from torch import nn  # noqa: E402


def _args(tmp_path, **extra):
    train = tmp_path / "train.jsonl"
    train.write_text('{"id": "a"}\n')
    return argparse.Namespace(**{"train": train, "steps": 5, "lr": 1e-3, "out": tmp_path / "out", "save_every": 2, **extra})


def test_a_legacy_run_keeps_the_resume_key_it_had_before_the_slice_receipt_flag(tmp_path):
    model = nn.Linear(2, 2)
    old = sft_g5.resume_key(_args(tmp_path), {"block_size": 8}, model)            # an argument set from before the flag
    assert sft_g5.resume_key(_args(tmp_path, slice_receipt=None), {"block_size": 8}, model) == old
    assert "slice_receipt" not in old and "None" not in old
    receipt = tmp_path / "slice.json"
    assert sft_g5.resume_key(_args(tmp_path, slice_receipt=receipt), {"block_size": 8}, model) == old     # bound by its own hash, not here
    assert sft_g5.resume_key(_args(tmp_path, steps=6), {"block_size": 8}, model) != old                     # a real argument still counts
