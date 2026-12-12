"""Unit tests for Study 31: Top-k Score Centering, CISPO, FP32 lm_head, and StepMatchedMuonH."""
from __future__ import annotations

from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_CAP = HERE.parents[1] / "capstone"
for p in (HERE, REPO_CAP):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import hybrid_optim as ho  # noqa: E402
from muonh_learner_s31 import StepMatchedMuonH  # noqa: E402
from score_centering_s31 import (  # noqa: E402
    TopKScoreCapture,
    cispo_token_loss,
    fp32_lm_head_context,
    mismatch_telemetry,
    score_centered_tis_loss,
    tis_token_loss,
)


def test_score_centering_zero_bias_on_policy_and_zero_drift_off_policy():
    """Verify two exact theorems:
    1. On-policy (mu == pi, full vocab k=V): E_{y~pi}[grad L_SC] == E_{y~pi}[grad L_PG] (zero bias).
    2. Off-policy mismatch (mu != pi, constant adv=1, full vocab k=V):
       E_{y~mu}[grad L_PG] != 0 (pure mismatch drift), while E_{y~mu}[grad L_SC] == 0 identically.
    """
    torch.manual_seed(0)
    V = 12
    logits = torch.randn(1, 1, V, requires_grad=True)
    pi = torch.softmax(logits.detach(), dim=-1).squeeze()
    mu = torch.softmax(logits.detach() + 0.7 * torch.randn(1, 1, V), dim=-1).squeeze()

    top_idx = torch.arange(V, dtype=torch.int32).view(1, 1, V)
    valid = torch.ones((1, 1), dtype=torch.bool)
    tis_w = torch.ones((1, 1))
    denom = torch.tensor(1.0)
    adv = torch.tensor([1.0])

    rewards = torch.linspace(-1.0, 1.0, V)
    grad_pg_on = torch.zeros(V)
    grad_sc_on = torch.zeros(V)
    for v in range(V):
        logits.grad = None
        lsm = F.log_softmax(logits, dim=-1)
        lp = lsm[0, 0, v].view(1, 1)
        loss_pg, _ = tis_token_loss(lp, lp.detach(), rewards[v : v + 1], valid, tis_w, denom)
        loss_pg.backward()
        grad_pg_on += pi[v] * logits.grad.squeeze()

        logits.grad = None
        lsm = F.log_softmax(logits, dim=-1)
        loss_sc, _, _ = score_centered_tis_loss(
            lsm, torch.tensor([[v]]), lsm[0, 0, v].detach().view(1, 1),
            rewards[v : v + 1], valid, tis_w, top_idx, pi.view(1, 1, V), denom,
        )
        loss_sc.backward()
        grad_sc_on += pi[v] * logits.grad.squeeze()
    assert torch.allclose(grad_pg_on, grad_sc_on, atol=1e-5), (grad_pg_on, grad_sc_on)

    grad_pg_drift = torch.zeros(V)
    grad_sc_drift = torch.zeros(V)
    for v in range(V):
        logits.grad = None
        lsm = F.log_softmax(logits, dim=-1)
        lp = lsm[0, 0, v].view(1, 1)
        loss_pg, _ = tis_token_loss(lp, lp.detach(), adv, valid, tis_w, denom)
        loss_pg.backward()
        grad_pg_drift += mu[v] * logits.grad.squeeze()

        logits.grad = None
        lsm = F.log_softmax(logits, dim=-1)
        real_tis = (pi[v] / mu[v]).clamp(max=2.0).view(1, 1)
        loss_sc, _, _ = score_centered_tis_loss(
            lsm, torch.tensor([[v]]), lsm[0, 0, v].detach().view(1, 1),
            adv, valid, real_tis, top_idx, mu.view(1, 1, V), denom,
        )
        loss_sc.backward()
        grad_sc_drift += mu[v] * logits.grad.squeeze()
    assert grad_pg_drift.norm().item() > 0.1, "expected nonzero PG execution-mismatch drift"
    assert grad_sc_drift.norm().item() < 1e-5, f"expected zero SC drift, got {grad_sc_drift.norm().item()}"


def test_topk_score_capture_early_eos_and_exact_fp32():
    """Verify TopKScoreCapture returns exact FP32 logprobs and handles early EOS (n_gen < horizon)."""
    torch.manual_seed(1)
    cap = TopKScoreCapture(temperature=0.7, top_k=4, capture_topk=True)
    scores_t0 = torch.randn(2, 10)
    scores_t1 = torch.randn(2, 10)
    prompt = torch.tensor([[9], [8]])
    cap(prompt, scores_t0)
    after_t0 = torch.tensor([[9, 2], [8, 1]])
    cap(after_t0, scores_t1)
    seq = torch.tensor([[9, 2, 5], [8, 1, 7]])
    lp, idx, probs = cap.finish(seq, width=1, horizon=5)
    assert lp.shape == (2, 2) and idx.shape == (2, 2, 4) and probs.shape == (2, 2, 4)
    expected_0 = F.log_softmax(scores_t0 / 0.7, dim=-1)[0, 2]
    expected_1 = F.log_softmax(scores_t1 / 0.7, dim=-1)[1, 7]
    assert abs(lp[0, 0].item() - expected_0.item()) < 1e-5
    assert abs(lp[1, 1].item() - expected_1.item()) < 1e-5
    assert torch.allclose(probs.float().sum(dim=-1), torch.ones(2, 2), atol=5e-3)
    tel = mismatch_telemetry(lp, lp + 0.05, torch.ones(2, 2, dtype=torch.bool))
    assert tel["tokens"] == 4 and abs(tel["mean_abs_lp_diff"] - 0.05) < 1e-5 and tel["lp_corr"] > 0.999


def test_cispo_and_fp32_lm_head_context():
    lp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    old_lp = torch.tensor([[-1.0, -2.5]])
    adv = torch.tensor([1.0])
    valid = torch.ones((1, 2), dtype=torch.bool)
    tis_w = torch.ones((1, 2))
    loss, clipped = cispo_token_loss(lp, old_lp, adv, valid, tis_w, torch.tensor(2.0), eps_high=0.28)
    loss.backward()
    assert clipped.item() == 1 and lp.grad is not None and torch.isfinite(lp.grad).all()

    class _Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(8, 16, bias=False).to(torch.bfloat16)

    m = _Dummy()
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    with fp32_lm_head_context(m, True):
        y = m.lm_head(x)
        assert y.dtype == torch.float32
    y_after = m.lm_head(x)
    assert y_after.dtype == torch.bfloat16


def test_step_matched_muonh_exact_sphere_and_tangent_parity():
    torch.manual_seed(7)
    w0 = torch.randn(16, 32)
    p_std = nn.Parameter(w0.clone())
    p_h = nn.Parameter(w0.clone())
    g = torch.randn_like(w0)
    p_std.grad = g.clone()
    p_h.grad = g.clone()

    lr = 1e-3
    ho.Muon([p_std], lr=lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0, skip_zero_grad=True).step()
    StepMatchedMuonH([p_h], lr=lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0, skip_zero_grad=True).step()

    n0 = w0.norm().item()
    nh = p_h.detach().norm().item()
    rel_drift = abs(nh - n0) / n0
    assert rel_drift < 1e-6, f"sphere drift {rel_drift}"

    d_std = (p_std.detach() - w0).norm().item()
    d_h = (p_h.detach() - w0).norm().item()
    assert 0.85 <= d_h / d_std <= 1.05, f"step mismatch: d_h={d_h} vs d_std={d_std}"
