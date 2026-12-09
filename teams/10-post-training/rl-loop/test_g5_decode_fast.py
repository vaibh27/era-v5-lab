"""Standalone CPU tests for g5_decode.py KV pre-allocation, RoPE caching and GQA SDPA."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "teams" / "05-architecture" / "harness"))

import g5_decode  # noqa: E402
from week2.model import LanguageModel  # noqa: E402


def _make_model(seed: int = 701, *, n_head: int = 8, n_kv_head: int = 2, rotary_fraction: float = 0.5):
    torch.manual_seed(seed)
    spec = dict(
        n_embd=64,
        n_head=n_head,
        n_kv_head=n_kv_head,
        n_layer=2,
        rope_theta=10000.0,
        rotary_fraction=rotary_fraction,
        norm_eps=1e-5,
        mtp=False,
        vocab_size=128,
        moe=dict(ffn_hidden=32, top_k=2, num_experts=4, num_shared=1, bias=False),
    )
    return LanguageModel(spec, torch.randint(256, (128, 4)), torch.full((128,), 4)).eval()


def test_parity_gqa_and_mha_fp32():
    for nh, nkv, rf in [(8, 2, 0.5), (4, 4, 1.0), (8, 1, 0.25)]:
        lm = _make_model(701 + nh + nkv, n_head=nh, n_kv_head=nkv, rotary_fraction=rf)
        ids = torch.randint(0, 128, (2, 24))
        assert g5_decode.parity(lm, ids, split=9) < 1e-4
        rows = [ids[0, :18].tolist(), ids[1, :11].tolist(), ids[0, :24].tolist()]
        assert g5_decode.parity_many(lm, rows, steps=6) < 1e-4


def test_parity_bf16_autocast():
    lm = _make_model(709)
    ids = torch.randint(0, 128, (2, 20))
    rows = [ids[0, :16].tolist(), ids[1, :10].tolist()]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert g5_decode.parity(lm, ids, split=7) <= 0.0625
        assert g5_decode.parity_many(lm, rows, steps=5) <= 0.0625


def test_plain_empty_cache_auto_grows_and_preserves_prefix_contract():
    lm = _make_model(713)
    ids = torch.randint(0, 128, (2, 25))
    caches = [{} for _ in lm.blocks]
    with torch.no_grad():
        outs = [g5_decode.forward_cached(lm, ids[:, :5], caches, 0)]
        for t in range(5, 25):
            outs.append(g5_decode.forward_cached(lm, ids[:, t:t + 1], caches, t))
            assert caches[0]["k"].shape[2] == t + 1
            assert caches[0]["v"].shape[2] == t + 1
        got = lm.head(torch.cat(outs, dim=1)).float()
        full = lm(ids, torch.ones_like(ids, dtype=torch.bool)).float()
    assert float((got - full).abs().max()) < 1e-4


def test_sample_and_sample_many_greedy_and_stop_ids():
    lm = _make_model(719)
    prompts = [[3, 9, 17, 4, 12], [8, 2, 19], [1, 5, 6, 7, 8, 9, 10]]
    ref = [g5_decode.sample(lm, p, 2, 10, 0.0, None, [-1], 0, "cpu") for p in prompts]
    got = g5_decode.sample_many(lm, prompts, 2, 10, 0.0, None, [-1], 0, "cpu")
    for a, b in zip(ref, got):
        assert torch.equal(a[0], b[0])
        assert torch.equal(a[1], b[1])
        assert a[2] == b[2]

    stop_tok = int(ref[0][0][0, len(prompts[0]) + 2])
    ref_s = [g5_decode.sample(lm, p, 2, 10, 0.0, None, [stop_tok], 0, "cpu") for p in prompts]
    got_s = g5_decode.sample_many(lm, prompts, 2, 10, 0.0, None, [stop_tok], 0, "cpu")
    assert any(r == f"stop:{stop_tok}" for _, _, rs in ref_s for r in rs)
    for a, b in zip(ref_s, got_s):
        assert torch.equal(a[0], b[0])
        assert torch.equal(a[1], b[1])
        assert a[2] == b[2]


def test_rope_cache_survives_inference_mode_then_autograd():
    lm = _make_model(727)
    ids = torch.randint(0, 128, (1, 10))
    with torch.inference_mode():
        g5_decode.forward_cached(lm, ids[:, :6], [{} for _ in lm.blocks], 0)
    lm.train()
    caches = [{} for _ in lm.blocks]
    h0 = g5_decode.forward_cached(lm, ids[:, :6], caches, 0)
    h1 = g5_decode.forward_cached(lm, ids[:, 6:10], caches, 6)
    loss = (h0.sum() + h1.sum())
    loss.backward()
    assert lm.blocks[0].attn.q.weight.grad is not None
    assert torch.isfinite(lm.blocks[0].attn.q.weight.grad).all()
