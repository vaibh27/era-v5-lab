"""Unit tests for Study 32: deepseek_v4 pinning NS, Headwise Muon norm parity, and mechanism diagnostics."""
from __future__ import annotations

from pathlib import Path
import sys
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
CAP = HERE.parent.parent / "capstone"
for _p in (HERE, CAP):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hybrid_optim as ho  # noqa: E402
from muon_s32 import (  # noqa: E402
    DEEPSEEK_V4_COEFFS,
    attn_head_partition,
    compute_mechanism_diagnostics,
    make_study32_muon,
    zeropower_coeffs_batched,
    zeropower_headwise_batched,
)


def test_deepseek_v4_pinning_tightens_singular_values():
    torch.manual_seed(0)
    G = torch.randn(4, 32, 64)
    U_keller = ho.zeropower_batched(G, 5).float()
    U_dsv4 = zeropower_coeffs_batched(G, DEEPSEEK_V4_COEFFS).float()
    err_keller = (torch.linalg.svdvals(U_keller) - 1.0).abs().mean().item()
    err_dsv4 = (torch.linalg.svdvals(U_dsv4) - 1.0).abs().mean().item()
    assert err_dsv4 < err_keller and err_dsv4 < 0.02, (err_dsv4, err_keller)


def test_headwise_muon_orthogonality_and_frobenius_parity():
    torch.manual_seed(1)
    for shape, n_h, s_dim in (((2, 64, 64), 8, 0), ((2, 16, 64), 2, 0), ((2, 64, 64), 8, 1)):
        G = torch.randn(*shape)
        U_unpart = ho.zeropower_batched(G, 5).float()
        U_head = zeropower_headwise_batched(G, n_h, s_dim, lambda X: ho.zeropower_batched(X, 5)).float()
        ratio = U_head.norm().item() / U_unpart.norm().item()
        assert 0.85 <= ratio <= 1.25, f"shape={shape} ratio={ratio}"
        U_unpart_d = zeropower_coeffs_batched(G, DEEPSEEK_V4_COEFFS).float()
        U_head_d = zeropower_headwise_batched(G, n_h, s_dim, lambda X: zeropower_coeffs_batched(X, DEEPSEEK_V4_COEFFS)).float()
        ratio_d = U_head_d.norm().item() / U_unpart_d.norm().item()
        assert 0.92 <= ratio_d <= 1.08, f"deepseek_v4 shape={shape} ratio_d={ratio_d}"
        cos = float((U_head * U_unpart).sum() / (U_head.norm() * U_unpart.norm()))
        assert cos < 0.99, f"shape={shape} cos={cos}"


def test_study32_muon_zero_extra_state_and_attention_partitions():
    assert attn_head_partition("blocks.0.attn.q.weight", 8, 2) == (8, 0)
    assert attn_head_partition("blocks.0.attn.k.weight", 8, 2) == (2, 0)
    assert attn_head_partition("blocks.0.attn.o.weight", 8, 2) == (8, 1)
    assert attn_head_partition("blocks.0.moe.experts.0.gate.weight", 8, 2) is None

    torch.manual_seed(2)
    p_q = nn.Parameter(torch.randn(64, 64))
    p_m = nn.Parameter(torch.randn(32, 64))
    p_q.grad = torch.randn_like(p_q)
    p_m.grad = torch.randn_like(p_m)
    cls = make_study32_muon(ho)
    opt = cls(
        [
            {"params": [p_q], "lr": 4e-4, "ns_schedule": "keller", "head_partition": (8, 0)},
            {"params": [p_m], "lr": 4e-3, "ns_schedule": "deepseek_v4", "head_partition": None},
        ],
        lr=4e-3, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.1, skip_zero_grad=True,
    )
    opt.step()
    assert all(set(st.keys()) == {"buf"} for st in opt.state.values())
    assert torch.isfinite(p_q).all() and torch.isfinite(p_m).all()


def test_mechanism_diagnostics_detects_orthogonal_subspace():
    g = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    d0 = {"blocks.0.moe.experts.0.w": torch.tensor([[3.0, 0.0], [0.0, 0.0]])}
    dr = {"blocks.0.moe.experts.0.w": torch.tensor([[0.0, 3.0], [0.0, 0.0]])}
    res = compute_mechanism_diagnostics(d0, dr, [{"blocks.0.moe.experts.0.w": g}])
    assert abs(res["alignment_all"]["norm_ratio"] - 1.0) < 1e-6
    assert abs(res["alignment_all"]["cosine_global"]) < 1e-6
    assert res["fisher_0pct"]["mean_fisher_energy"] == 9.0
    assert res["fisher_replay"]["mean_fisher_energy"] == 0.0
    assert res["fisher_energy_ratio_replay_over_0pct"] == 0.0
