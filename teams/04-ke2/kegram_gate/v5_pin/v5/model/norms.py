"""V5 RMSNorm and RMSNorm-swish-gate.  [v5prod/v5/model/norms.py]

SOURCES: V4 recurrence_model_3b_moe.py RMSNorm 700-733 and FusedRMSNormSwishGate 847-867 (read-only copy in _v4_ref/models/).
CHANGES: (1) statistics AND the normalisation are computed in fp32 and cast back once; V4's torch fallback computed the variance in fp32 but cast it
to the input dtype before rsqrt and multiplied the bf16 input (rsqrt in bf16), which differs from V4's own Triton kernel (fp32 internally).
(2) the gain is applied in the input dtype after the cast (a fp32 gain under a bf16 model is cast, never promotes the activation).
The Triton kernel (V4 kernels/triton_rmsnorm.py, 495 lines) is NOT wired yet: it needs the GPU for its gate (forward and backward vs this file).
INIT: weight = ones (V4, standard RMSNorm).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


RN_EPS = [None]   # eps of the parameter-free rms_norm used by KE-gram, lattn and the KAS input residual; None = F.rms_norm default (dtype eps). PROCESS-GLOBAL: set from V5Config.rn_eps.


def set_rn_eps(eps) -> None:
    RN_EPS[0] = None if eps is None else float(eps)


def set_norm_eps(model: nn.Module, eps: float) -> int:
    """Set the eps of every RMSNorm in the model (block norms, mHC coefficient norm, embed/final norm, MTP norms). All of them compute in fp32 (x.float()), so 1e-12 is representable.
    X24 / arXiv 2606.17945: eps 1e-12 is one of the two fixes (with a gated attention) without which the small-init gain fades with size."""
    n = 0
    for m in model.modules():
        if isinstance(m, (RMSNorm, nn.LayerNorm)):                    # LayerNorm: the Memory Stream memory_ln (the lead 30 Nov: RMSNorm/LN eps 1e-12); autocast runs it in fp32
            m.eps = float(eps); n += 1
    return n


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return self.weight.to(x.dtype) * y


class RMSNormSwishGate(nn.Module):
    """g * silu(RMSNorm(x)) (official Gated DeltaNet output gate)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(dim, eps)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return g * F.silu(self.norm(x))
