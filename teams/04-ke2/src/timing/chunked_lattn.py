"""Sequence-chunked adapter for a position-wise layer-attention mix.

This prototype calls the supplied reference ``lattn_mix`` independently on
contiguous slices of the sequence. It does not implement layer attention or
change its formula. It is valid only when the reference operation does not
mix information across sequence positions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.utils.checkpoint import checkpoint

LayerMix = Callable[[torch.Tensor, Sequence[torch.Tensor], int, bool], torch.Tensor]


def chunked_lattn_mix(
    x: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    reference_mix: LayerMix,
    chunk_size: int,
    *,
    n_heads: int,
    per_slice_norm: bool,
    recompute: bool,
) -> torch.Tensor:
    """Apply a position-wise reference mix in sequence chunks.

    ``n_heads``, ``per_slice_norm`` and ``recompute`` have no default: ``n_heads`` is a stage value, and every stage value
    is given by the caller (TSAI, 6 Dec). ``recompute`` is the switch the R1 comparison measures.

    The sequence is split once per tensor with ``torch.split``. Slicing each chunk out of a tensor would cost a
    full-size zero gradient for every chunk of every delta in the backward (``SliceBackward0``); one ``SplitBackward0``
    per tensor concatenates the chunk gradients once.

    Args:
        x: Query tensor with shape ``[batch, sequence, width]``.
        deltas: Earlier-layer tensors, each with the same shape as ``x``.
        reference_mix: Callable with the ``lattn_mix(x, deltas, n_heads,
            per_slice_norm)`` interface. It must operate independently at each
            sequence position.
        chunk_size: Maximum sequence positions passed to one reference call.
        n_heads: Head count passed unchanged to ``reference_mix``.
        per_slice_norm: Normalization mode passed unchanged to
            ``reference_mix``.
        recompute: Checkpoint each chunk so backward recomputes its temporary
            activations. This reduces saved activations; the chunk size is what
            bounds the temporary tensors created by each reference call.

    Returns:
        The concatenated mix tensor with shape ``[batch, sequence, width]``.

    Raises:
        ValueError: If ``chunk_size`` is not positive, ``deltas`` is empty, or
            a delta shape differs from ``x``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not deltas:
        raise ValueError("at least one delta is required")
    if x.ndim != 3:
        raise ValueError(f"x must have shape [batch, sequence, width], got {x.shape}")
    if any(delta.shape != x.shape for delta in deltas):
        raise ValueError("every delta must have the same shape as x")
    if x.shape[1] == 0:
        return x.clone()

    def mix_chunk(query: torch.Tensor, *past: torch.Tensor) -> torch.Tensor:
        return reference_mix(query, past, n_heads, per_slice_norm)

    queries = torch.split(x, chunk_size, dim=1)
    pasts = [torch.split(delta, chunk_size, dim=1) for delta in deltas]
    outputs = []
    for i, query in enumerate(queries):
        chunk_args = (query, *(pieces[i] for pieces in pasts))
        if recompute and torch.is_grad_enabled():
            out = checkpoint(mix_chunk, *chunk_args, use_reentrant=False)
        else:
            out = mix_chunk(*chunk_args)
        outputs.append(out)
    return torch.cat(outputs, dim=1)
