"""V6-PT-002 on the native route: the valid-vocabulary wrapper forwards the shared dropped correction to a KAS head, states the physical width it
computes, and the chunked loss through it equals the one-piece loss over the valid columns for any chunk size, dropout on or off."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "05-architecture" / "harness"))
try:
    import numpy as np
    from week2.kas_v2 import FIXTURE, KASCodec, KASHead
except Exception as exc:       # the architecture harness is not importable here
    pytest.skip(f"architecture harness not available: {exc}", allow_module_level=True)
import sft_g5  # noqa: E402

bench = sft_g5.bench
VALID_CUT = 7


def make(dropout):
    z = np.load(FIXTURE, allow_pickle=False)
    rows, lengths = torch.from_numpy(z["bytes"].copy()), torch.from_numpy(z["lengths"].copy()).long()
    z.close()
    torch.manual_seed(5)
    head = KASHead(rows, lengths, 32, KASCodec(), tok_dropout=dropout).double().train()
    return head, len(rows), len(rows) - VALID_CUT


def data(vocab_valid):
    g = torch.Generator().manual_seed(3)
    return torch.randn(10, 32, dtype=torch.float64, generator=g), torch.randint(0, vocab_valid, (10,), generator=g)


def loss(head, valid, positions, vocab, h, y, seed=11):
    wrapped = sft_g5._ValidHead(head, valid)
    hh = h.clone().requires_grad_(True)
    torch.manual_seed(seed)
    total, cnt = bench.chunked_head_nll(wrapped, hh, y, budget_bytes=4 * vocab * positions)
    total.backward()
    return total.detach(), hh.grad.clone(), {n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None}, cnt


def test_the_wrapper_states_the_physical_width_and_the_valid_width():
    head, vocab, valid = make(0.3)
    w = sft_g5._ValidHead(head, valid)
    assert w.physical_vocab == vocab and w._valid == valid and bench.head_width(w) == vocab


@pytest.mark.parametrize("dropout", [0.3, 0.0])
def test_the_chunked_loss_through_the_wrapper_equals_the_one_piece_loss_for_any_chunk_size(dropout):
    head, vocab, valid = make(dropout)
    h, y = data(valid)
    ref = loss(head, valid, 10, vocab, h, y)
    for positions in (1, 3, 4):
        head2, _, _ = make(dropout)
        got = loss(head2, valid, positions, vocab, h, y)
        assert got[3] == ref[3] == 10
        assert torch.allclose(got[0], ref[0], rtol=1e-5)
        assert torch.allclose(got[1], ref[1], rtol=1e-4, atol=1e-6)
        for name in ref[2]:
            assert torch.allclose(got[2][name], ref[2][name], rtol=1e-4, atol=1e-6), (positions, name)


def test_the_wrapper_cuts_the_padded_columns_and_matches_a_manual_masked_loss():
    head, vocab, valid = make(0.0)
    h, y = data(valid)
    logits = head(h)[..., :valid]
    manual, _ = bench.masked_nll_sum(logits[None], y[None])
    assert torch.allclose(loss(head, valid, 3, vocab, h, y)[0], manual.detach(), rtol=1e-5)
