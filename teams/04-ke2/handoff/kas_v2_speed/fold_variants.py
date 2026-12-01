"""Two memory variants of the folded KAS v2 head, written for exactness checks (TSAI's head-speed task, 30 Nov / 1 Dec).

TSAI's open targets include "W_fold in bf16 with fp32 accumulation, or a fold chunked over V". Both are plain torch
here, so their numbers can be checked on any machine; the timing and the peak-memory rows are Team 6's, on a GPU.

bf16_inputs_fp32_acc_logits(folded, h, keep)
    The GEMM of the fold with h and W_fold rounded to bf16 and the products accumulated in fp32 (what a bf16 tensor-core
    GEMM with fp32 accumulation computes, up to summation order), and the bias added in fp32. The fold itself, the
    cross-entropy and the backward stay in fp32.

kernel_numerics_logits(head, h, keep)
    The arithmetic of TSAI's fused kernel (1 Dec) in plain torch, no Triton: the cell table Q [8192, d] from W_out and
    G; cell scores = bf16(h) @ bf16(Q)^T accumulated in fp32; each token's byte sum, beta[L] / sqrt(L) and the
    rank-64 term (bf16 inputs, fp32 accumulation) added in fp32; unigram in fp32. No softcap (the reference KASHead
    has none). A Triton implementation of the same design should match this to summation-order noise, and the
    referee (check_determinism.py) reports whether it is bit-equal twice.

chunked_fold_ce(folded, h, y, keep, chunk, ignore_index=-100, recompute=True)
    Mean cross-entropy without a full [V, d] W_fold or [N, V] logits in memory at once: the vocabulary is folded
    ``chunk`` rows at a time (``fold_slice``), each chunk's logits feed a running logsumexp and the target logit, and
    with ``recompute`` each chunk is rebuilt in the backward (torch.utils.checkpoint), so only the running [N] sums are
    kept between chunks. The result equals F.cross_entropy(folded(h, keep=keep), y) with the same mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CODE_CHANNELS, CODE_POSITIONS, BYTES = 64, 32, 256


def cell_table(head):
    """Q [32 * 256, d]: the per-(position, byte) rows of the fold, from W_out and the byte codebook G."""
    W_out = head.W_out
    d = head.in_features
    G = head.codec.G.to(W_out.dtype)
    return torch.einsum("dcp,bc->pbd", W_out.view(d, CODE_CHANNELS, CODE_POSITIONS), G).reshape(
        CODE_POSITIONS * BYTES, d
    )


def masked_tok_u(head, keep, lo, hi):
    """Rows lo:hi of tok_u under the mask ``keep`` (training only), as kas_fold.fold_kas_head applies it."""
    tok_u = head.tok_u[lo:hi]
    if head.training and head.tok_dropout > 0 and keep is not None:
        tok_u = tok_u * keep.reshape(-1, 1)[lo:hi].to(tok_u.dtype) / (1.0 - head.tok_dropout)
    return tok_u


def fold_slice(head, Q, keep, lo, hi):
    """(W_fold[lo:hi], unigram[lo:hi]) built from the bytes of tokens lo:hi only."""
    offsets = head.offsets[lo : hi + 1]
    first = offsets[0]
    indices = head.indices[first : offsets[-1]]
    lengths = head.lengths[lo:hi]
    beta = head.beta.to(torch.float64)[lengths.repeat_interleave(lengths)]
    per_byte = (head.scales[first : offsets[-1]].to(torch.float64) * beta).to(Q.dtype)
    byte_weight = F.embedding_bag(
        indices, Q, offsets - first, mode="sum", per_sample_weights=per_byte, include_last_offset=True
    )
    return torch.addmm(byte_weight, masked_tok_u(head, keep, lo, hi), head.tok_c), head.unigram[lo:hi]


def bf16_inputs_fp32_acc_logits(folded, h, keep=None):
    """logits = bf16(h) @ bf16(W_fold)^T accumulated in fp32, + unigram in fp32."""
    weight, bias = folded.fold(keep)
    hb = h.to(torch.bfloat16).to(torch.float32)
    wb = weight.to(torch.bfloat16).to(torch.float32)
    return F.linear(hb, wb, bias.to(torch.float32))


def chunked_fold_ce(folded, h, y, keep=None, chunk=4096, ignore_index=-100, recompute=True):
    """Mean cross-entropy over the targets y != ignore_index, the vocabulary folded ``chunk`` rows at a time."""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    V = folded.out_features
    Q = cell_table(folded)
    valid = y != ignore_index
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    lse = torch.full((h.shape[0],), float("-inf"), dtype=h.dtype, device=h.device)
    target = torch.zeros(h.shape[0], dtype=h.dtype, device=h.device)

    def piece(Q_, h_, lo, hi):
        weight, bias = fold_slice(folded, Q_, keep, lo, hi)
        logits = F.linear(h_, weight, bias)
        in_chunk = (y_safe >= lo) & (y_safe < hi)
        local = torch.where(in_chunk, y_safe - lo, torch.zeros_like(y_safe))
        picked = logits.gather(1, local[:, None]).squeeze(1) * in_chunk.to(logits.dtype)
        return torch.logsumexp(logits, dim=1), picked

    for lo in range(0, V, chunk):
        hi = min(lo + chunk, V)
        if recompute and torch.is_grad_enabled():
            m, t = checkpoint(piece, Q, h, lo, hi, use_reentrant=False)
        else:
            m, t = piece(Q, h, lo, hi)
        lse = torch.logaddexp(lse, m)
        target = target + t
    per_token = (lse - target) * valid.to(h.dtype)
    return per_token.sum() / valid.sum().clamp_min(1).to(h.dtype)


def _bf16_round(t):
    return t.to(torch.bfloat16).to(torch.float32)


def kernel_numerics_logits(head, h, keep=None):
    """TSAI's kernel arithmetic in plain torch: bf16 GEMM inputs, fp32 accumulation and fp32 per-token sums."""
    Q = cell_table(head).to(torch.float32)
    cells = F.linear(_bf16_round(h), _bf16_round(Q))  # [N, 8192], fp32 accumulation of bf16 products
    beta = head.beta.to(torch.float64)[head.lengths.repeat_interleave(head.lengths)]
    per_byte = (head.scales.to(torch.float64) * beta).to(torch.float32)
    scores = F.embedding_bag(
        head.indices, cells.t().contiguous(), head.offsets, mode="sum", per_sample_weights=per_byte,
        include_last_offset=True,
    ).t()  # [N, V]: sum over the token's bytes of beta[L] / sqrt(L) * cell
    ctx = F.linear(_bf16_round(h), _bf16_round(head.tok_c.to(torch.float32)))  # [N, 64]
    tok_u = masked_tok_u(head, keep, 0, head.out_features).to(torch.float32)
    correction = F.linear(_bf16_round(ctx), _bf16_round(tok_u))  # [N, V]
    return scores + head.unigram.to(torch.float32) + correction
