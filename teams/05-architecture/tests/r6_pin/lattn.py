"""V5 layer attention (lattn): parameter-free, content-based attention over depth, ADDED to the residual.  DEFAULT OFF.

SOURCE: the lab depth-attention backbone (dense_mode "add", dense_fn "lattn"), used by the lab arms kg-g3 and dense-lattn*.
Rule (lab, single head): for block k >= 1 with input x_k and earlier deltas delta_j = block_j(x_j) - x_j (j < k):
    w = softmax_j( rn(x_k) . rn(delta_j) / sqrt(d) ),  mix = sum_j w_j delta_j,  block output y_k += alpha * rn(mix),  alpha = 1 / sqrt(2 L) (fixed),  rn = fp32 RMS-normalisation.
NEW (X35): n_heads H: the width is split into H slices; each head h has its own softmax over depth from rn(x_k)[slice h] . rn(delta_j)[slice h] / sqrt(d/H); mix is the concatenation
of the per-head weighted sums, then rn over the full width and the fixed alpha as before. n_heads = 1 takes the lab's exact code path (same einsum strings), so it is bit-identical to the lab
(our gate calls the lab's own backbone). No parameters at any H. (Arm f of X35, a learned zero-init query, is not in this file.)
OPEN: what the per-layer "delta" is in the 4-stream mHC + midpoint stack is not defined yet; this module takes plain [B, T, d] tensors, model.py decides.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

# In the full model this comes from v5.model.norms: eps of the parameter-free rms_norm, process-global, None = F.rms_norm default (the dtype eps).
# Standalone here, so the file runs without the rest of the model.
RN_EPS = [None]


def rn(t: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(t.float(), (t.size(-1),), eps=RN_EPS[0]).to(t.dtype)


def rn_slices(t: torch.Tensor, n_heads: int) -> torch.Tensor:
    """RMS-normalise each of the n_heads width slices separately."""
    return rn(t.reshape(*t.shape[:-1], n_heads, t.shape[-1] // n_heads)).reshape(t.shape)


def lattn_mix(x: torch.Tensor, deltas: Sequence[torch.Tensor], n_heads: int = 1, per_slice_norm: bool = False) -> torch.Tensor:
    """x [B,T,d] block input; deltas: list of k tensors [B,T,d]. Returns mix [B,T,d] (before rn and alpha). per_slice_norm (R10): query and keys are RMS-normalised per head slice
    instead of over the full width (default False = lab behaviour; only differs for n_heads > 1)."""
    K = torch.stack(list(deltas), dim=2)                                  # (B,T,k,d)
    d = x.size(-1)
    if n_heads == 1:                                                      # lab code path, same einsum strings
        qn, kn = rn(x), rn(K)
        w = torch.softmax(torch.einsum("btd,btkd->btk", qn.float(), kn.float()) / math.sqrt(d), dim=-1)
        return torch.einsum("btk,btkd->btd", w.to(K.dtype), K)
    if d % n_heads:
        raise ValueError("width must be divisible by n_heads")
    dh = d // n_heads
    nrm = (lambda t: rn_slices(t, n_heads)) if per_slice_norm else rn
    qn, kn = nrm(x).float().view(*x.shape[:2], n_heads, dh), nrm(K).float().view(*K.shape[:3], n_heads, dh)
    w = torch.softmax(torch.einsum("bthd,btkhd->bthk", qn, kn) / math.sqrt(dh), dim=-1)            # per-head softmax over depth
    return torch.einsum("bthk,btkhd->bthd", w.to(K.dtype), K.view(*K.shape[:3], n_heads, dh)).reshape(*x.shape)


class LayerAttention(nn.Module):
    def __init__(self, n_layers: int, n_heads: int = 1, per_slice_norm: bool = False):
        super().__init__()
        self.n_heads, self.per_slice_norm, self.alpha = n_heads, per_slice_norm, 1.0 / math.sqrt(2 * n_layers)

    def forward(self, y: torch.Tensor, x: torch.Tensor, deltas: Sequence[torch.Tensor]) -> torch.Tensor:
        """y = block output; returns y + alpha * rn(mix) (unchanged when there is no earlier delta)."""
        if not deltas:
            return y
        mix = lattn_mix(x, deltas, self.n_heads, self.per_slice_norm)
        return y + self.alpha * (rn_slices(mix, self.n_heads) if self.per_slice_norm else rn(mix))
