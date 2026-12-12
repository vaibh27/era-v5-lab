"""Unit tests for capstone/base_self_replay.py (marker exclusion, determinism, KV-cache parity, mixing, schema)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import base_self_replay as bsr  # noqa: E402
import sft_g5  # noqa: E402


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 48, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids, valid):
        return self.head(self.emb(ids))


def test_determinism_marker_exclusion_and_schema():
    torch.manual_seed(0)
    lm = _TinyLM(vocab=48)
    forbidden = {2, 3, 4, 5, 6, 7, 8, 9, 10}
    r1, st1 = bsr.generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=48, forbidden_ids=forbidden,
        n_rows=10, seq_len=16, temperature=1.0, seed=29000, batch_size=4, device="cpu", use_bf16=False,
    )
    r2, _ = bsr.generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=48, forbidden_ids=forbidden,
        n_rows=10, seq_len=16, temperature=1.0, seed=29000, batch_size=4, device="cpu", use_bf16=False,
    )
    assert r1 == r2
    assert st1["chat_marker_hits"] == 0 and st1["n_rows"] == 10 and st1["temperature"] == 1.0
    for row in r1:
        assert len(row["input_ids"]) == 16
        assert row["loss_mask"] == [0] + [1] * 15
        assert row["prompt_len"] == 1 and row["n_tokens"] == 16 and row["n_trained"] == 15
        assert row["split"] == "train"
        assert not (set(row["input_ids"][1:]) & forbidden)


def test_non_unit_temperature_warns_and_invalid_raises():
    lm = _TinyLM(vocab=32)
    with pytest.raises(ValueError):
        bsr.generate_base_self_replay(
            lm, 0, 1, 32, (), n_rows=2, seq_len=8, temperature=0.0, device="cpu", use_bf16=False,
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bsr.generate_base_self_replay(
            lm, 0, 1, 32, (), n_rows=2, seq_len=8, temperature=0.8, device="cpu", use_bf16=False,
        )
    assert any("Study 30" in str(w.message) for w in caught)


def test_seed_prefixes_mask_prefix_and_supervise_continuations():
    torch.manual_seed(3)
    lm = _TinyLM(vocab=48)
    prefixes = [[0, 11, 12], [1, 13, 14]]
    rows, st = bsr.generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=48, forbidden_ids={2, 3},
        n_rows=4, seq_len=10, temperature=1.0, seed=77, batch_size=2, device="cpu", use_bf16=False,
        seed_prefixes=prefixes,
    )
    assert st["prefix_len"] == 3 and st["chat_marker_hits"] == 0
    for i, row in enumerate(rows):
        assert row["input_ids"][:3] == prefixes[i % 2]
        assert row["loss_mask"] == [0, 0, 0] + [1] * 7
        assert row["prompt_len"] == 3 and row["n_trained"] == 7
        assert not (set(row["input_ids"][3:]) & {2, 3})


def test_mix_chat_and_replay_exact_counts_and_sft_g5_preflight(tmp_path: Path):
    chat_rows = [
        {"id": f"chat_{i}", "input_ids": [0, 20, 21, 22, 23], "loss_mask": [0, 0, 1, 1, 1],
         "prompt_len": 2, "n_tokens": 5, "n_trained": 3, "split": "train"}
        for i in range(95)
    ]
    chat_path = tmp_path / "chat.jsonl"
    bsr.write_jsonl(chat_path, chat_rows)

    lm = _TinyLM(vocab=48)
    rep_rows, _ = bsr.generate_base_self_replay(
        lm, 0, 1, 48, {2, 3}, n_rows=10, seq_len=8, temperature=1.0, seed=1, batch_size=5, device="cpu", use_bf16=False,
    )
    mixed_path = tmp_path / "mixed.jsonl"
    meta = bsr.mix_chat_and_replay(chat_path, rep_rows, mixed_path, replay_frac=0.05)
    assert meta["chat_rows"] == 95 and meta["replay_rows"] == 5 and meta["total_rows"] == 100
    assert abs(meta["actual_replay_row_frac"] - 0.05) < 1e-6

    # Verify compatibility with production sft_g5.preflight_rows + read_rows contracts
    sft_g5.preflight_rows(mixed_path, "train", True)
    loaded = sft_g5.read_rows(mixed_path, "train")
    assert len(loaded) == 100
    assert sum(len(r["input_ids"]) for r in loaded) == 95 * 5 + 5 * 8
    assert sum(r["id"].startswith("base_self_replay_") for r in loaded[:50]) in (2, 3)


def test_required_replay_rows_bounds():
    assert bsr.required_replay_rows(3903, 0.05) == 205
    assert bsr.required_replay_rows(3903, 0.20) == 976
    with pytest.raises(ValueError):
        bsr.required_replay_rows(3903, 0.0)
    with pytest.raises(ValueError):
        bsr.required_replay_rows(3903, 1.0)
