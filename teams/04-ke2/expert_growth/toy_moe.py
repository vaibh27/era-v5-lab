"""A small MoE language model in the production parameter layout, for the C16 CPU proof.

The production model code is not public, so the proof needs a model whose parameters classify exactly like production under
v5/optim/groups.py: `<block>.moe.experts.W_gate` and `W_up` [E, d, h] and `W_down` [E, h, d] (3-D stacks, Muon batched),
`<block>.moe.router.gate.weight` [E, d] (AdamW, no decay), 2-D matrices (Muon) and 1-D gains (AdamW, no decay). Routing is top-k
with a softmax over the selected router logits. Sizes are inputs (ToyConfig); nothing here is a production scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ToyConfig:
    vocab: int = 64
    d_model: int = 16
    hidden: int = 8
    n_blocks: int = 2
    n_experts: int = 96
    top_k: int = 2
    seq: int = 8
    batch: int = 4


class Router(nn.Module):
    def __init__(self, d: int, n_experts: int):
        super().__init__()
        self.gate = nn.Linear(d, n_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.05 / d**0.5)


class Experts(nn.Module):
    """E expert MLPs stored as three stacked tensors: the production layout (R03 M3 in groups.py)."""

    def __init__(self, d: int, h: int, n_experts: int):
        super().__init__()
        self.W_gate = nn.Parameter(torch.randn(n_experts, d, h) * 0.02)
        self.W_up = nn.Parameter(torch.randn(n_experts, d, h) * 0.02)
        self.W_down = nn.Parameter(torch.randn(n_experts, h, d) * 0.02)

    def forward(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x [T, d]; idx [T, k] expert ids; w [T, k] routing weights -> [T, d]."""
        xk = x[:, None, :].expand(-1, idx.shape[1], -1)
        g = torch.einsum("tkd,tkdh->tkh", xk, self.W_gate[idx])
        u = torch.einsum("tkd,tkdh->tkh", xk, self.W_up[idx])
        y = torch.einsum("tkh,tkhd->tkd", F.silu(g) * u, self.W_down[idx])
        return (y * w[..., None]).sum(1)


class MoE(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.top_k = cfg.top_k
        self.router = Router(cfg.d_model, cfg.n_experts)
        self.experts = Experts(cfg.d_model, cfg.hidden, cfg.n_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router.gate(x)
        top = logits.topk(self.top_k, dim=-1)
        return self.experts(x, top.indices, torch.softmax(top.values, dim=-1))


class Block(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.norm = nn.Parameter(torch.ones(cfg.d_model))
        self.moe = MoE(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (x.shape[-1],), self.norm, eps=1e-6)
        return x + self.moe(h.flatten(0, -2)).view_as(x)


class ToyMoE(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Parameter(torch.randn(cfg.vocab, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.head = nn.Parameter(torch.randn(cfg.vocab, cfg.d_model) * 0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed[ids]
        for block in self.blocks:
            x = block(x)
        return x @ self.head.t()


def loss_sum(model: nn.Module, batch: dict) -> torch.Tensor:
    """Summed next-token NLL over scored positions (y == -100 is ignored): the scorer shape Team 5's gate expects."""
    logits = model(batch["x"])
    return F.cross_entropy(
        logits.flatten(0, 1).float(),
        batch["y"].flatten(),
        ignore_index=-100,
        reduction="sum",
    )


def make_batches(cfg: ToyConfig, n: int, seed: int) -> list[dict]:
    """Seeded batches from a learnable process, not i.i.d. uniform tokens.

    The first token is uniform; each next token is (7 * tok + 3) % vocab with probability 0.8, otherwise uniform. The
    next-token entropy is finite and learnable (about 0.2 * ln(V) + H(0.8) nats, ~1.3 nats at V = 64), so eval loss can
    fall well below ln(V) and a recovery trace means something. With uniform tokens the held-out loss floor is ln(V) and
    a trained model can only overfit. Train and eval batches come from the same process with different seeds.
    y is x shifted left with -100 in the last column (not scored).
    """
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.empty(cfg.batch, cfg.seq, dtype=torch.long)
        x[:, 0] = torch.randint(0, cfg.vocab, (cfg.batch,), generator=g)
        for t in range(1, cfg.seq):
            follow = torch.rand(cfg.batch, generator=g) < 0.8
            noise = torch.randint(0, cfg.vocab, (cfg.batch,), generator=g)
            x[:, t] = torch.where(follow, (7 * x[:, t - 1] + 3) % cfg.vocab, noise)
        y = torch.cat([x[:, 1:], torch.full((cfg.batch, 1), -100, dtype=x.dtype)], dim=1)
        out.append({"x": x, "y": y})
    return out


def optimizer_config() -> dict:
    """Toy learning rates for the production build_optimizers; ns_dtype fp32 keeps the CPU Newton-Schulz well conditioned."""
    return {
        "muon_lr": 0.02,
        "adamw_lr": 1e-3,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
        "weight_decay": 0.0,
        "muon_wd": 0.0,
        "ns_dtype": "fp32",
    }


def train_step(model: nn.Module, opt, batch: dict) -> float:
    model.train()
    opt.zero_grad(set_to_none=True)
    tokens = int((batch["y"] != -100).sum())
    loss = loss_sum(model, batch) / tokens
    loss.backward()
    opt.step()
    return float(loss.detach())
