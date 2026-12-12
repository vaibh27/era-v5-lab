"""Standalone CPU unit tests for Study 29 (Base Self-Replay generator, mixer, and report verifier)."""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from self_replay_s29 import (  # noqa: E402
    build_mixed_train_file,
    generate_base_self_replay,
    generate_random_token_control,
    write_jsonl,
)
import verify_study29  # noqa: E402


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, 8)
        self.head = nn.Linear(8, vocab, bias=False)

    def forward(self, ids, valid):
        return self.head(self.emb(ids))


def test_base_self_replay_determinism_and_marker_exclusion():
    torch.manual_seed(0)
    lm = _TinyLM(vocab=32)
    forbidden = {2, 3, 4, 5}
    rows1, st1 = generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=32, forbidden_ids=forbidden,
        n_rows=10, seq_len=16, seed=29000, batch_size=4, device="cpu", use_bf16=False,
    )
    rows2, st2 = generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=32, forbidden_ids=forbidden,
        n_rows=10, seq_len=16, seed=29000, batch_size=4, device="cpu", use_bf16=False,
    )
    assert rows1 == rows2
    assert st1["chat_marker_hits"] == 0 and len(rows1) == 10
    for i, r in enumerate(rows1):
        assert len(r["input_ids"]) == 16
        assert r["input_ids"][0] == (0 if i % 2 == 0 else 1)
        assert r["loss_mask"] == [0] + [1] * 15
        assert r["split"] == "train" and r["n_tokens"] == 16 and r["n_trained"] == 15
        assert not (set(r["input_ids"][1:]) & forbidden)


def test_random_token_control_excludes_markers():
    forbidden = {7, 8, 9}
    rows, st = generate_random_token_control(vocab_size=32, forbidden_ids=forbidden, n_rows=8, seq_len=20, seed=29999)
    assert st["chat_marker_hits"] == 0 and len(rows) == 8
    for r in rows:
        assert len(r["input_ids"]) == 20
        assert r["loss_mask"] == [0] + [1] * 19
        assert r["split"] == "train"
        assert not (set(r["input_ids"]) & forbidden)


def test_build_mixed_train_file_exact_ratios_and_matched_chat(tmp_path: Path):
    chat = [{"id": f"chat_{i}", "input_ids": [1, 2, 3, 4, 5], "loss_mask": [0, 0, 1, 1, 1], "split": "train"} for i in range(3903)]
    chat_path = tmp_path / "a4_train.jsonl"
    write_jsonl(chat_path, chat)
    replay = [{"id": f"rep_{i}", "input_ids": [1, 6, 7, 8, 9], "loss_mask": [0, 1, 1, 1, 1], "split": "train"} for i in range(1000)]

    m0 = build_mixed_train_file(chat_path, replay, tmp_path / "m0.jsonl", 0.0)
    assert m0["chat_rows"] == 3903 and m0["replay_rows"] == 0 and m0["total_rows"] == 3903

    m10 = build_mixed_train_file(chat_path, replay, tmp_path / "m10.jsonl", 0.10)
    assert m10["chat_rows"] == 3903 and m10["replay_rows"] == 434 and m10["total_rows"] == 4337
    assert round(270 * 16 * (1.0 - m10["actual_replay_row_frac"])) == 243 * 16

    m20 = build_mixed_train_file(chat_path, replay, tmp_path / "m20.jsonl", 0.20)
    assert m20["chat_rows"] == 3903 and m20["replay_rows"] == 976 and m20["total_rows"] == 4879


def test_study29_bundle_verification():
    res = verify_study29.verify()
    assert res["files_verified"] == 9 and res["arms_verified"] == 8
    assert res["selected_source_arm"] == "Muon_diff_selfreplay20_s1234"
