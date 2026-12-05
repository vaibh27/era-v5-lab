"""CPU tests of check_head_runtime.py's pure parts (no server): python -m pytest teams/12-quantization/scripts/test_check_head_runtime.py -v"""
import math, sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_head_runtime as ch  # noqa: E402


def test_the_reference_is_cap_tanh_of_the_biased_logits_log_softmaxed():
    g = torch.Generator().manual_seed(0)
    W, h, b = torch.randn(9, 4, generator=g) * 3, torch.randn(4, generator=g) * 2, torch.linspace(-8, 0, 9)
    lp = ch.reference_logprobs(h, W, b, 15.0)
    z = 15 * torch.tanh((W @ h + b) / 15)
    assert torch.allclose(lp, z.log_softmax(-1), atol=1e-6) and lp.exp().sum() == pytest.approx(1.0, abs=1e-5)
    plain = ch.reference_logprobs(h, W, None, None)
    assert torch.allclose(plain, (W @ h).log_softmax(-1), atol=1e-6)


def test_the_head_bias_and_the_cap_each_change_the_logprobs_when_logits_are_large():
    g = torch.Generator().manual_seed(1)
    W, h, b = torch.randn(30, 6, generator=g) * 6, torch.randn(6, generator=g) * 3, torch.linspace(-12, 0, 30)
    exact, no_bias, no_cap = ch.reference_logprobs(h, W, b, 15.0), ch.reference_logprobs(h, W, None, 15.0), ch.reference_logprobs(h, W, b, None)
    assert (exact - no_bias).abs().max() > 0.1 and (exact - no_cap).abs().max() > 0.05


def test_compare_reports_the_largest_difference_and_the_top1_agreement():
    logp = torch.log(torch.tensor([0.5, 0.3, 0.1, 0.06, 0.04]))
    top = [dict(id=i, logprob=float(logp[i])) for i in range(5)]
    c = ch.compare(top, logp)
    assert c["max_abs"] == pytest.approx(0) and c["same_top1"]
    top[1]["logprob"] += 0.2; top[0], top[1] = top[1], top[0]
    c = ch.compare(top, logp)
    assert c["max_abs"] == pytest.approx(0.2, abs=1e-6) and not c["same_top1"]


def test_summarize_counts_windows_over_the_a3_limit():
    rows = [dict(max_abs=0.01, mean_abs=0.005, same_top1=True), dict(max_abs=0.2, mean_abs=0.1, same_top1=False)]
    s = ch.summarize(rows)
    assert s == dict(windows=2, same_top1=1, max_abs_logprob_diff=0.2, mean_abs_logprob_diff=0.0525, windows_over_0_05=1)
