"""Unit tests for Study 30 temperature-controlled Base Self-Replay and 5%/20% dose ratios."""
from __future__ import annotations

from pathlib import Path
import sys
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
S29 = HERE.parent / "study29_base_self_replay_muon_dr2"
for _p in (HERE, S29):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from replay_temp_s30 import generate_base_self_replay_temp  # noqa: E402
from self_replay_s29 import build_mixed_train_file, write_jsonl  # noqa: E402


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, 8)
        self.head = nn.Linear(8, vocab, bias=False)

    def forward(self, ids, valid):
        return self.head(self.emb(ids))


def test_temp_self_replay_determinism_and_marker_exclusion():
    torch.manual_seed(0)
    lm = _TinyLM(vocab=32)
    forbidden = {2, 3, 4}
    r1, st1 = generate_base_self_replay_temp(
        lm, bos_id=0, eos_id=1, vocab_size=32, forbidden_ids=forbidden,
        temperature=0.8, n_rows=8, seq_len=16, seed=30080, batch_size=4, device="cpu", use_bf16=False,
    )
    r2, _ = generate_base_self_replay_temp(
        lm, bos_id=0, eos_id=1, vocab_size=32, forbidden_ids=forbidden,
        temperature=0.8, n_rows=8, seq_len=16, seed=30080, batch_size=4, device="cpu", use_bf16=False,
    )
    assert r1 == r2 and st1["chat_marker_hits"] == 0 and st1["temperature"] == 0.8
    for row in r1:
        assert len(row["input_ids"]) == 16
        assert row["loss_mask"] == [0] + [1] * 15
        assert row["split"] == "train"
        assert not (set(row["input_ids"][1:]) & forbidden)


def test_lower_temperature_reduces_token_diversity():
    torch.manual_seed(1)
    lm = _TinyLM(vocab=64)
    _, st10 = generate_base_self_replay_temp(
        lm, bos_id=0, eos_id=1, vocab_size=64, forbidden_ids={2, 3},
        temperature=1.0, n_rows=16, seq_len=32, seed=30080, batch_size=8, device="cpu", use_bf16=False,
    )
    _, st05 = generate_base_self_replay_temp(
        lm, bos_id=0, eos_id=1, vocab_size=64, forbidden_ids={2, 3},
        temperature=0.3, n_rows=16, seq_len=32, seed=30080, batch_size=8, device="cpu", use_bf16=False,
    )
    assert st05["mean_unique_ratio"] < st10["mean_unique_ratio"]


def test_five_percent_dose_exact_counts(tmp_path: Path):
    chat = [{"id": f"c_{i}", "input_ids": [1, 2, 3, 4], "loss_mask": [0, 0, 1, 1], "split": "train"} for i in range(3903)]
    cp = tmp_path / "a4_train.jsonl"
    write_jsonl(cp, chat)
    rep = [{"id": f"r_{i}", "input_ids": [1, 5, 6, 7], "loss_mask": [0, 1, 1, 1], "split": "train"} for i in range(980)]
    m5 = build_mixed_train_file(cp, rep, tmp_path / "m5.jsonl", 0.05)
    assert m5["chat_rows"] == 3903 and m5["replay_rows"] == 205 and m5["total_rows"] == 4108
