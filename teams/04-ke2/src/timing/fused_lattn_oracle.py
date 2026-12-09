"""Pure-fp64 reference and hand-derived backward for the layer-attention mix.

No fp32 casts or low-precision operations are used here. This module is a
CPU mathematical oracle; CUDA Triton parity is checked separately against the
pinned ``v5.model.lattn.lattn_mix`` implementation.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS-normalize the last dimension, retaining the input dtype."""
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def reference_mix(
    x: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    """Pure-dtype implementation of the single-head layer-attention mix."""
    if not deltas:
        return x.clone()
    width = x.shape[-1]
    query = rms_norm(x, eps)
    keys = [rms_norm(delta, eps) for delta in deltas]
    scores = torch.stack(
        [(query * key).sum(dim=-1) / math.sqrt(width) for key in keys], dim=-1
    )
    weights = torch.softmax(scores, dim=-1)
    values = torch.stack(tuple(deltas), dim=-2)
    return (weights.unsqueeze(-1) * values).sum(dim=-2)


def _rms_norm_backward(
    x: torch.Tensor,
    grad_y: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Analytic gradient of ``rms_norm`` in the input dtype."""
    inv = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    correction = (x * grad_y).mean(dim=-1, keepdim=True)
    return inv * grad_y - x * inv.pow(3) * correction


def manual_backward(
    x: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    grad_output: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, ...]:
    """Return the pure-dtype manual gradients for ``x`` and each delta."""
    width = x.shape[-1]
    query = rms_norm(x, eps)
    keys = [rms_norm(delta, eps) for delta in deltas]
    scores = torch.stack(
        [(query * key).sum(dim=-1) / math.sqrt(width) for key in keys], dim=-1
    )
    probs = torch.softmax(scores, dim=-1)
    grad_p = torch.stack(
        [(grad_output * delta).sum(dim=-1) for delta in deltas], dim=-1
    )
    grad_scores = probs * (grad_p - (probs * grad_p).sum(dim=-1, keepdim=True))

    grad_query = sum(
        (grad_scores[..., i, None] / math.sqrt(width)) * keys[i]
        for i in range(len(deltas))
    )
    grad_x = _rms_norm_backward(x, grad_query, eps)

    grad_deltas = []
    for i, delta in enumerate(deltas):
        grad_key = (grad_scores[..., i, None] / math.sqrt(width)) * query
        grad_from_score = _rms_norm_backward(delta, grad_key, eps)
        grad_direct = probs[..., i, None] * grad_output
        grad_deltas.append(grad_direct + grad_from_score)
    return (grad_x, *grad_deltas)
