"""Tests for production Muon RLVR controls: CISPO objective, MuonLRScaleWarning, and opt-in freeze_shared_experts.

CPU-only unit and end-to-end tiny-model fixtures (no training data).
"""
from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo  # noqa: E402
import router  # noqa: E402
import train  # noqa: E402


PROTOCOL = {"test_fixture": True}


def cfg_for(out: Path, steps: int = 3, **train_kw) -> dict:
    cfg = yaml.safe_load((HERE / "config" / "smoke_objective_v1.yaml").read_text())
    cfg["out_dir"] = str(out)
    cfg["verbose"] = False
    cfg["train"].update(steps=steps, eval_every=steps, state_every=steps, state_dir=str(out / "state"), **train_kw)
    return cfg


def test_cispo_advantages_and_exact_gradient():
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    adv = grpo.advantages(rewards, "cispo")
    assert torch.allclose(adv, torch.tensor([0.5, -0.5, 0.5, -0.5]))
    assert grpo.advantages(torch.ones(4), "cispo") is None

    torch.manual_seed(0)
    new_lp = torch.randn(4, 6, requires_grad=True)
    old_lp = new_lp.detach() + torch.tensor([[0.5, -0.5, 0.05, 0.0, 0.8, -0.8]] * 4)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]] * 4, dtype=torch.bool)
    is_w = torch.full((4, 6), 1.5)

    loss, stats = grpo.policy_loss(new_lp, old_lp, adv, mask, "cispo", clip_eps=0.2, is_weight=is_w)
    loss.backward()

    with torch.no_grad():
        ratio = torch.exp((new_lp - old_lp) * mask.float())
        expected_weight = ratio.clamp(0.8, 1.2) * is_w * adv[:, None] * mask.float()
        expected_grad = -expected_weight / (4 * 6)
    assert torch.allclose(new_lp.grad, expected_grad, atol=1e-6)
    assert 0.0 <= stats["clip_frac"] <= 1.0 and stats["ratio_mean"] > 0.0


def test_cispo_runs_end_to_end_in_trainer(tmp_path):
    summary = train.train(cfg_for(tmp_path / "cispo", steps=2, algo="cispo", clip_eps=0.2))
    assert summary["algo"] == "cispo" and summary["router_unchanged"] is True


def test_muon_lr_scale_warning_omitted_and_low(tmp_path):
    with pytest.warns(train.MuonLRScaleWarning, match="muon_lr"):
        train.train(cfg_for(tmp_path / "omit", steps=1, optimizer="hybrid_muon", lr=1e-5))

    with pytest.warns(train.MuonLRScaleWarning, match="muon_lr"):
        train.train(cfg_for(tmp_path / "low", steps=1, optimizer="hybrid_muon", lr=1e-5, muon_lr=1e-5))


def test_muon_lr_scale_warning_silent_when_explicit_or_adamw(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train.train(cfg_for(tmp_path / "ok", steps=1, optimizer="hybrid_muon", lr=1e-5, muon_lr=2e-4))
        train.train(cfg_for(tmp_path / "adamw", steps=1, optimizer="adamw", lr=1e-5))
    assert not [w for w in caught if issubclass(w.category, train.MuonLRScaleWarning)]


class _TinySharedMoE(nn.Module):
    """Minimal fixture matching both Team 5 (`moe.shared.0`) and HF (`mlp.shared_expert`) naming."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].moe = nn.Module()
        self.blocks[0].moe.router = nn.Linear(4, 2, bias=False)
        self.blocks[0].moe.shared = nn.ModuleList([nn.Linear(4, 4, bias=False)])
        self.blocks[0].moe.experts = nn.ModuleList([nn.Linear(4, 4, bias=False)])
        self.mlp = nn.Module()
        self.mlp.shared_expert = nn.Linear(4, 4, bias=False)
        self.mlp.shared_expert_gate = nn.Linear(4, 1, bias=False)


def test_shared_expert_freeze_and_checksum():
    m = _TinySharedMoE()
    before = router.shared_expert_checksum(m)
    assert before is not None
    frozen = router.freeze_shared_experts(m)
    assert set(frozen) == {
        "blocks.0.moe.shared.0.weight",
        "mlp.shared_expert.weight",
        "mlp.shared_expert_gate.weight",
    }
    assert not m.blocks[0].moe.shared[0].weight.requires_grad
    assert not m.mlp.shared_expert.weight.requires_grad
    assert not m.mlp.shared_expert_gate.weight.requires_grad
    assert m.blocks[0].moe.experts[0].weight.requires_grad
    assert router.shared_expert_checksum(m) == before

    with torch.no_grad():
        m.mlp.shared_expert.weight.add_(1.0)
    assert router.shared_expert_checksum(m) != before


def test_freeze_shared_experts_identity_and_trainer_roundtrip(tmp_path):
    cfg = cfg_for(Path("/nonexistent"), steps=2)
    named = [("w", torch.zeros(2, 2))]
    base_id = train.state_identity(cfg, named, protocol=PROTOCOL)
    cfg["train"]["freeze_shared_experts"] = False
    assert train.state_identity(cfg, named, protocol=PROTOCOL) == base_id
    cfg["train"]["freeze_shared_experts"] = True
    assert train.state_identity(cfg, named, protocol=PROTOCOL) != base_id

    # End-to-end run with freeze_shared_experts=True and a custom pattern matching a layer in tiny_olmoe
    run_cfg = cfg_for(tmp_path / "fs", steps=2, freeze_shared_experts=True, optimizer="hybrid_muon", muon_lr=0.02)
    run_cfg["shared_expert_patterns"] = [r"layers\.0\.self_attn\.q_proj\.weight$"]
    summary = train.train(copy.deepcopy(run_cfg))
    assert summary["freeze_shared_experts"] is True
    assert len(summary["shared_experts_frozen"]) == 1
    assert summary["shared_checksum_before"] is not None
    assert summary["shared_unchanged"] is True
