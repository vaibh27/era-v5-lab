"""TEMPORARY stand-ins for three production files that production mtp.py imports and no review repo has yet
(v5/model/block.py SwiGLUMLP, v5/model/rope.py RotaryEmbedding, v5/model/gsa.py use_sdpa). They arrive with the
Sat 5 Dec release; then test_r3_production_mtp.py loads the real files and these are not used.

They implement only the interface mtp.py calls, in the textbook way:
    SwiGLUMLP(d_model, d_ffn, down_std)        down(silu(gate(x)) * up(x)), three bias-free Linear layers
    RotaryEmbedding(head_dim, base)            .tables(T, device) -> (cos, sin) [T, head_dim/2]; .apply(x [B,T,H,hd], cos, sin)
    use_sdpa(x)                                which attention path SlidingWindowGQA takes; USE_SDPA[0] switches it
No test checks a stand-in's own numbers: the tests check what mtp.py does with them (shapes, masks, depths, sharing).
"""
import torch
import torch.nn.functional as F
from torch import nn


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, down_std: float = 0.02):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.up_proj = nn.Linear(d_model, d_ffn, bias=False)
        self.down_proj = nn.Linear(d_ffn, d_model, bias=False)
        for m in (self.gate_proj, self.up_proj):
            nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.down_proj.weight, std=down_std)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        self.head_dim, self.base = head_dim, base

    def tables(self, T, device):
        inv = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
        return ang.cos(), ang.sin()

    @staticmethod
    def apply(x, cos, sin):
        x1, x2 = x[..., ::2], x[..., 1::2]
        c, s = cos[None, :, None, :], sin[None, :, None, :]
        out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
        return out.flatten(-2)


USE_SDPA = [False]


def use_sdpa(x):
    return USE_SDPA[0]
