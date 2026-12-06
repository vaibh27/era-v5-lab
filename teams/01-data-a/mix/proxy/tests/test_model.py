import math

import pytest
import torch

from model import ModelConfig, ProxyLM

SMALL = ModelConfig(vocab_size=300, n_layer=2, d_model=64, n_head=4, ffn_hidden=128)


def test_param_count_of_the_proxy():
    m = ProxyLM(ModelConfig())  # L=8, d=512, 8 heads, vocab 131,072
    n = m.n_params()
    print("params", n)
    assert 49e6 <= n["total"] <= 100e6
    assert abs(n["total"] - 92.0e6) < 0.3e6  # plan: ~92M total
    assert abs(n["non_embedding"] - 25e6) < 1e6  # plan: ~25M non-embedding
    assert n["embedding"] == 131072 * 512
    assert not hasattr(m, "lm_head")  # tied: the embedding is the head


def test_initial_loss_is_ln_vocab_not_486():
    torch.manual_seed(0)
    m = ProxyLM(ModelConfig(vocab_size=131072, n_layer=2, d_model=128, n_head=4, ffn_hidden=320))
    x = torch.randint(1, 900, (4, 64))
    nll, n = m.loss_sum(x, x.roll(-1, 1), None)
    assert n == 256
    assert abs(float(nll.detach()) / n - math.log(131072)) < 0.5  # ~11.8, a default N(0,1) embedding gives ~486


def test_no_attention_across_segments():
    torch.manual_seed(0)
    m = ProxyLM(SMALL).eval()
    x = torch.randint(0, 300, (1, 24))
    seg = torch.tensor([[0] * 10 + [1] * 14])
    h1 = m.hidden(x, seg)
    x2 = x.clone()
    x2[0, :10] = torch.randint(0, 300, (10,))  # change segment 0 entirely
    h2 = m.hidden(x2, seg)
    assert torch.allclose(h1[0, 10:], h2[0, 10:], atol=1e-6)  # segment 1 is unaffected
    assert not torch.allclose(h1[0, :10], h2[0, :10])
    # without the segment mask the later positions do depend on the earlier ones
    assert not torch.allclose(m.hidden(x, None)[0, 10:], m.hidden(x2, None)[0, 10:], atol=1e-6)


def test_causal_inside_a_segment():
    torch.manual_seed(0)
    m = ProxyLM(SMALL).eval()
    x = torch.randint(0, 300, (1, 16))
    seg = torch.zeros(1, 16, dtype=torch.long)
    x2 = x.clone()
    x2[0, 10:] = torch.randint(0, 300, (6,))
    assert torch.allclose(m.hidden(x, seg)[0, :10], m.hidden(x2, seg)[0, :10], atol=1e-6)


def test_segment_mask_equals_separate_forward():
    """Two documents packed in one row score the same as each alone (RoPE is relative)."""
    torch.manual_seed(1)
    m = ProxyLM(SMALL).eval()
    a, b = torch.randint(0, 300, (1, 9)), torch.randint(0, 300, (1, 13))
    packed = torch.cat([a, b], 1)
    seg = torch.tensor([[0] * 9 + [1] * 13])
    hp = m.hidden(packed, seg)
    assert torch.allclose(hp[0, :9], m.hidden(a, None)[0], atol=1e-5)
    assert torch.allclose(hp[0, 9:], m.hidden(b, None)[0], atol=1e-5)


def test_chunked_loss_equals_plain_loss_and_backprops():
    torch.manual_seed(2)
    m = ProxyLM(SMALL)
    x, y = torch.randint(0, 300, (2, 20)), torch.randint(0, 300, (2, 20))
    y[0, :3] = -100
    nll, n = m.loss_sum(x, y, None, chunk=7)
    logits = torch.nn.functional.linear(m.hidden(x, None), m.embed.weight)
    ref = torch.nn.functional.cross_entropy(logits.reshape(-1, 300), y.reshape(-1), ignore_index=-100, reduction="sum")
    assert n == 37 and torch.allclose(nll, ref, rtol=1e-5)
    nll.backward()
    assert m.embed.weight.grad is not None and torch.isfinite(m.embed.weight.grad).all()


def test_eval_head_is_fp32_even_under_autocast():
    """token_nll must not round logits to bf16: under cpu bf16 autocast the head's matmul stays fp32 (hidden states are bf16
    but promoted), so the result equals an explicit fp32 head on the same hidden states."""
    torch.manual_seed(0)
    m = ProxyLM(SMALL).eval()
    x = torch.randint(1, 290, (2, 40))
    y = x.roll(-1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        nll = m.token_nll(x, y)
        h = m.hidden(x, None).reshape(-1, SMALL.d_model)
        seen = m._head_fp32(h)
        assert seen.dtype == torch.float32  # F.linear under autocast would be bf16
    ref = torch.nn.functional.cross_entropy(seen, y.reshape(-1), reduction="none").reshape(y.shape)
    assert torch.equal(nll, ref) and nll.dtype == torch.float32


def test_segment_mask_selftest_passes_on_cpu_and_catches_a_wrong_mask(monkeypatch):
    from model import segment_mask_selftest
    r = segment_mask_selftest("cpu", ModelConfig(vocab_size=500, n_layer=2, d_model=64, n_head=4, ffn_hidden=128, init_std=0.1),
                              seg_lens=(30, 40, 26))
    assert r["pass"] and r["fp32_max_abs_logit_diff"] < 1e-4 and r["sdpa"]["selected"] == "n/a"
    assert r["bf16_max_abs_logit_diff"] <= r["bf16_tolerance"] and "bf16_loss_diff" in r
    # a model that ignores the segment mask (plain causal attention) must fail the test
    orig = ProxyLM.hidden
    monkeypatch.setattr(ProxyLM, "hidden", lambda self, x, seg=None: orig(self, x, None))
    assert segment_mask_selftest("cpu", ModelConfig(vocab_size=500, n_layer=2, d_model=64, n_head=4, ffn_hidden=128, init_std=0.1),
                                 seg_lens=(30, 40, 26))["pass"] is False
