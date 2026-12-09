"""fp64 derivation checks and direct parity with the pinned layer-attention."""

import sys
from pathlib import Path

import pytest
import torch

from timing.bench_fused_lattn import compare_tensors, effective_rn_eps
from timing.fused_lattn_oracle import manual_backward, reference_mix

pytestmark = pytest.mark.no_kronecker

TEAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM_ROOT / "kegram_gate"))
from lattn_gate import load_lattn  # noqa: E402


def _fp64_inputs(width=3, k=3):
    torch.manual_seed(817)
    x = torch.randn(1, 2, width, dtype=torch.float64, requires_grad=True)
    deltas = [
        (torch.randn_like(x) * 0.3).requires_grad_()
        for _ in range(k)
    ]
    upstream = torch.randn_like(x)
    return x, deltas, upstream


@pytest.mark.parametrize("width,k", [(3, 3), (37, 3), (3, 1), (37, 1)])
def test_manual_backward_matches_autograd_in_fp64(width, k):
    x, deltas, upstream = _fp64_inputs(width, k)
    eps = 1e-12
    output = reference_mix(x, deltas, eps)
    autograd_grads = torch.autograd.grad(output, (x, *deltas), upstream)
    manual_grads = manual_backward(x, deltas, upstream, eps)

    assert output.dtype == torch.float64
    for actual, expected in zip(manual_grads, autograd_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("width,k", [(3, 3), (37, 1)])
def test_reference_mix_passes_fp64_gradcheck(width, k):
    x, deltas, _ = _fp64_inputs(width, k)
    eps = 1e-12
    assert torch.autograd.gradcheck(
        lambda query, *past: reference_mix(query, past, eps),
        (x, *deltas),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("width,k", [(3, 3), (37, 1)])
def test_fp32_oracle_matches_pinned_lattn_mix(width, k):
    pinned, _ = load_lattn(TEAM_ROOT / "kegram_gate/v5_pin")
    x, deltas, upstream = _fp64_inputs(width, k)
    x = x.float().requires_grad_(True)
    deltas = [delta.detach().float().requires_grad_(True) for delta in deltas]
    upstream = upstream.float()
    eps = torch.finfo(torch.float32).eps

    oracle_out = reference_mix(x, deltas, eps)
    pinned_out = pinned.lattn_mix(x, deltas)
    torch.testing.assert_close(pinned_out, oracle_out, rtol=2e-6, atol=2e-7)

    oracle_grads = torch.autograd.grad(
        (oracle_out * upstream).sum(), (x, *deltas), retain_graph=True
    )
    pinned_grads = torch.autograd.grad(
        (pinned_out * upstream).sum(), (x, *deltas)
    )
    for actual, expected in zip(pinned_grads, oracle_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def test_error_report_uses_combined_absolute_and_relative_tolerance():
    reference = torch.tensor([2.0, 0.0], dtype=torch.float32)
    candidate = torch.tensor([2.03125, 0.03], dtype=torch.bfloat16)

    report = compare_tensors("candidate_vs_fp32", candidate, reference)

    assert report["max_abs_error"] == pytest.approx(0.03125)
    # At magnitude 2, atol + rtol * |reference| is 0.06, so 0.03125 passes.
    # At zero, the allowed error is only atol (0.02), so 0.03 fails.
    assert report["bad_elements"] == 1


@pytest.mark.parametrize(
    "configured,expected",
    [(None, torch.finfo(torch.float32).eps), (1e-12, 1e-12)],
)
def test_fused_epsilon_tracks_pinned_reference_setting(configured, expected):
    assert effective_rn_eps(configured) == expected
