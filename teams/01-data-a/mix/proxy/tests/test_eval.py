import contextlib
import math

import numpy as np
import pytest
import torch

import eval_proxy as E
from common import discover_shards, load_tokenizer_info, DEFAULT_TOKENIZER, P1536_SHA256
from conftest import BOS, EOS, write_synthetic_shards
from model import ModelConfig, ProxyLM

LN2 = math.log(2)
nullctx = contextlib.nullcontext


class Stub:
    """token_nll = ln 2 per scored position, so bits == number of scored tokens. Records the windows it was given."""
    def __init__(self):
        self.seen = []

    def eval(self):
        return self

    def token_nll(self, x, y):
        self.seen.append((x.clone(), y.clone()))
        return (y != -100).float() * LN2


def test_windows_follow_metric_v1_boundaries():
    ids = list(range(10, 10 + 2500))
    w = E.doc_windows(ids, 1024, BOS)
    assert [len(t) for _, t in w] == [1024, 1024, 452]  # 2 context resets
    assert w[0][0][0] == BOS and w[0][0][1] == 10  # first window: BOS, then the text shifted right
    assert w[1][0][0] == ids[1023] and w[2][0][0] == ids[2047]  # a later window starts from the one previous token
    assert np.array_equal(np.concatenate([t for _, t in w]), ids)  # every text token scored once, no EOS in the stream
    assert all(len(i) == len(t) for i, t in w)


def test_hand_computed_bits_and_bytes_with_stub():
    docs = [list(range(1, 6)), list(range(1, 2501)), [7]]  # 5, 2500 and 1 tokens
    bits, nwin = E.bits_per_doc(Stub(), docs, 1024, BOS, "cpu", nullctx)
    assert list(nwin) == [1, 3, 1]
    assert bits == pytest.approx([5.0, 2500.0, 1.0])  # each token ln2 nats = 1 bit; summed per document, then pooled
    assert float(bits.sum()) / 1234 == pytest.approx(2506 / 1234)  # pooled bits over pooled bytes


def test_real_model_matches_manual_log2_prob():
    torch.manual_seed(0)
    m = ProxyLM(ModelConfig(vocab_size=131072, n_layer=1, d_model=32, n_head=2, ffn_hidden=64)).eval()
    ids = [5, 17, 99, 3, 250, 8]
    bits, _ = E.bits_per_doc(m, [ids], 1024, BOS, "cpu", nullctx)
    x = torch.tensor([[BOS] + ids[:-1]])
    logits = torch.nn.functional.linear(m.hidden(x), m.embed.weight).double()
    ref = -(torch.log_softmax(logits, -1)[0, range(len(ids)), ids]).sum() / LN2
    assert bits[0] == pytest.approx(float(ref.detach()), rel=1e-5)


def test_window_cut_uses_previous_token_only():
    """A long document scored in windows == one pass per window with just the previous token as context."""
    torch.manual_seed(0)
    m = ProxyLM(ModelConfig(vocab_size=131072, n_layer=1, d_model=32, n_head=2, ffn_hidden=64)).eval()
    ids = list(np.random.default_rng(0).integers(1, 900, 70))
    bits, nwin = E.bits_per_doc(m, [ids], 32, BOS, "cpu", nullctx)
    assert nwin[0] == 3
    ref = 0.0
    for s, prev in ((0, BOS), (32, ids[31]), (64, ids[63])):
        tgt = ids[s:s + 32]
        x = torch.tensor([[prev] + tgt[:-1]])
        lp = torch.log_softmax(torch.nn.functional.linear(m.hidden(x), m.embed.weight).double(), -1)
        ref += -float(lp[0, range(len(tgt)), tgt].sum()) / LN2
    assert bits[0] == pytest.approx(ref, rel=1e-5)


def test_no_context_crosses_documents():
    torch.manual_seed(0)
    m = ProxyLM(ModelConfig(vocab_size=131072, n_layer=1, d_model=32, n_head=2, ffn_hidden=64)).eval()
    a, b, c = [3, 4, 5, 6], [10, 11, 12], [20, 21, 22, 23, 24]
    together, _ = E.bits_per_doc(m, [a, b, c], 1024, BOS, "cpu", nullctx)
    for i, d in enumerate([a, b, c]):
        alone, _ = E.bits_per_doc(m, [d], 1024, BOS, "cpu", nullctx)
        assert together[i] == pytest.approx(alone[0], rel=1e-6)
    other, _ = E.bits_per_doc(m, [[99, 98, 97], b, c], 1024, BOS, "cpu", nullctx)  # change a neighbour: b unchanged
    assert other[1] == pytest.approx(together[1], rel=1e-6)


def test_batching_does_not_change_scores():
    torch.manual_seed(0)
    m = ProxyLM(ModelConfig(vocab_size=131072, n_layer=1, d_model=32, n_head=2, ffn_hidden=64)).eval()
    docs = [list(np.random.default_rng(i).integers(1, 900, n)) for i, n in enumerate([3, 50, 130, 7])]
    a, _ = E.bits_per_doc(m, docs, 64, BOS, "cpu", nullctx, max_batch_tokens=64)
    b, _ = E.bits_per_doc(m, docs, 64, BOS, "cpu", nullctx, max_batch_tokens=100000)
    assert a == pytest.approx(b, rel=1e-5)


def test_summaries_pool_bits_over_bytes():
    import pandas as pd
    rows = [(f"d{i}", s, b, n, t) for i, (s, b, n, t) in enumerate(
        [("en", 10, 2, 3), ("en", 30, 8, 3), ("hi", 8, 2, 2), ("bn", 4, 4, 1), ("code", 5, 5, 5)])]
    df = pd.DataFrame(rows, columns=["doc_id", "slice", "bits", "bytes", "tokens"])
    s = E.summarize_h1(df)
    assert s["slices"]["en"]["bpb"] == pytest.approx(40 / 10)  # pooled bits / pooled bytes, not the mean of 5.0 and 3.75
    assert s["lanes"]["indic"]["bpb"] == pytest.approx(12 / 6)  # pooled over hi + bn
    assert s["lanes"]["indic"]["bpb_mean_of_slices"] == pytest.approx((4.0 + 1.0) / 2)  # equal slice weights
    assert s["pooled"]["bpb"] == pytest.approx(57 / 21)  # 10+30+8+4+5 bits over 2+8+2+4+5 bytes


def test_h2_uses_n_raw_bytes_and_skips_eos(tmp_path, synth_tokenizer):
    shards_dir = tmp_path / "val"
    docs = write_synthetic_shards(shards_dir, {"en-a": ("english", 12, 20), "ind-x": ("indic", 8, 20)}, "validation", seed=4)
    tok = load_tokenizer_info(synth_tokenizer, expect_sha=None)
    m = ProxyLM(ModelConfig(vocab_size=131072, n_layer=1, d_model=32, n_head=2, ffn_hidden=64)).eval()
    df = E.score_val_shards(m, discover_shards(shards_dir, "validation"), tok, 16, "cpu", nullctx)
    assert len(df) == 20
    en = df[df["pack"] == "en-a"]
    assert list(en["tokens"]) == [len(d) - 1 for d in docs["en-a"]]  # EOS not scored
    assert list(en["bytes"]) == [7 * (len(d) - 1) + 3 for d in docs["en-a"]]  # n_raw_bytes (stored), not n_bytes (5 per token)
    # bits of a document equal the direct computation
    d0 = docs["en-a"][0][:-1].astype(int).tolist()
    ref, _ = E.bits_per_doc(m, [d0], 16, BOS, "cpu", nullctx)
    assert en["bits"].iloc[0] == pytest.approx(ref[0], rel=1e-6)
    s = E.summarize_h2(df)
    assert s["lanes"]["indic"]["bytes"] == int(df[df["lane"] == "indic"]["bytes"].sum())
    assert s["packs"]["en-a"]["bpb"] == pytest.approx(en["bits"].sum() / en["bytes"].sum())


@pytest.mark.skipif(DEFAULT_TOKENIZER is None or not DEFAULT_TOKENIZER.exists() or not (E.HELDOUT_DIR / "heldout_v1.jsonl").exists(), reason="needs the frozen p1536 and heldout_v1")
def test_heldout_v1_totals_match_metric_v1():
    tok = load_tokenizer_info()
    for L, resets in ((2048, 66), (1024, None)):
        sc = E.HeldoutScorer(E.HELDOUT_DIR, tok, L)
        assert int(sc.tokens.sum()) == 549_042 and int(sc.bytes.sum()) == 3_775_551 and sc.totals_checked
        assert len(sc.recs) == 1059 and len(set(sc.slices)) == 15
        if resets:
            assert sc.resets == resets
    assert sc.resets == 216  # at 1,024 tokens (metric_v1's 66 is at 2,048)
