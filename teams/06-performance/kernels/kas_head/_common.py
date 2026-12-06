"""Shared pieces of the fused KAS head (v10.py): vocabulary order and per-row metadata, the transposed cell table,
the effective low-rank rows, and the fp32 reference loss the kernel is checked against. The leading underscore keeps
this module out of the package's version list (kernels/kas_head/__init__.py).

The KAS v2 head (models/kas_v2.py, Team 4's #765 contract), for N hidden states h and w_v = beta[L_v] / sqrt(L_v):

    Q[p*256 + b] = sum_c G[b, c] W_out[:, c*32 + p]                       [8192, d]   (Team 4's fold, #1069)
    S^T          = Q h^T                                                  [8192, N]   cell scores, one GEMM
    hc           = h tok_c^T                                              [N, 64]
    z[n, v]      = w_v * sum_{p < L_v} S^T[p*256 + b_vp, n] + unigram[v] + hc[n] . u[v]
    loss         = mean_n ( LSE_v(zc[n, :]) - zc[n, y_n] ),   zc = cap * tanh(z / cap)   (no cap: zc = z)

u = tok_u with the head's row dropout (keep / 0.95), drawn as the fold draws it. S^T, hc and u are built here with
torch ops, so autograd carries dS^T -> dh, dQ -> dW_out, dhc -> dh, dtok_c and du -> dtok_u; the kernel only has to
return dS^T, dhc, du, dunigram and dbeta.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from models.kas_v2 import correction_row_dropout

POSITIONS, BYTES = 32, 256          # the codec's channel count C comes from the head (codec_channels)
CELLS = POSITIONS * BYTES          # 8192
RANK = 64
ORDERS = ("length_bytes", "bytes", "none")


@dataclass
class VocabMeta:
    """Rows in kernel order. perm[i] = original id of sorted row i; inv[original id] = sorted row."""
    perm: torch.Tensor            # [V] int64
    inv: torch.Tensor             # [V] int64
    cells: torch.Tensor           # [V, 32] int32, cell p*256 + byte of each position (0 past the length)
    lengths: torch.Tensor         # [V] int32
    rsqrt: torch.Tensor           # [V] fp32, 1 / sqrt(L)
    tile_maxlen: torch.Tensor     # [ceil(V / block_v)] int32, longest row of each tile
    len_values: torch.Tensor      # lengths present, int64
    len_starts: torch.Tensor      # segment bounds of each length in len_order (for a deterministic dbeta)
    len_ends: torch.Tensor
    len_order: torch.Tensor       # sorted rows ordered by length (stable)
    block_v: int
    order: str
    cache: dict = field(default_factory=dict, repr=False)   # tables derived from this metadata (v10: tile cells, CSR)


_CACHE_ATTR = "_kas_meta_cache"   # per-head cache, stored on the head itself: it lives and dies with the head


def vocab_meta(head, *, block_v: int = 128, order: str = "length_bytes") -> VocabMeta:
    """Kernel-order metadata of a KASHead's byte table, built once on the CPU and cached on the head (per device,
    tile and order). The cache is an attribute of the head, not a global keyed by id(head): a freed head's id can be
    reused by a new head, which would then get stale metadata. An entry is rebuilt when the head's byte table
    (lengths, indices, offsets) is replaced or written in place after it was built."""
    if order not in ORDERS:
        raise ValueError(f"order {order!r} not in {ORDERS}")
    dev = head.lengths.device
    cache = head.__dict__.setdefault(_CACHE_ATTR, {})
    key = (str(dev), block_v, order)
    # F7: the entry is valid only for the byte-table tensors it was built from. Holding them keeps their storage
    # alive (no address reuse), and _version moves on every in-place write, so a replaced or edited table rebuilds.
    src = ((head.lengths, head.row_bytes, head._off) if hasattr(head, "row_bytes")
           else (head.lengths, head.indices, head.offsets))
    stamp = tuple(t._version for t in src)
    hit = cache.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], src)) and hit[1] == stamp:
        return hit[2]
    L = head.lengths.detach().cpu().numpy().astype(np.int64)
    idx = head.indices.detach().cpu().numpy().astype(np.int64)
    off = head.offsets.detach().cpu().numpy().astype(np.int64)
    V = len(L)
    rows = np.repeat(np.arange(V), L)
    pos = np.arange(len(idx)) - np.repeat(off[:-1], L)
    cells = np.zeros((V, POSITIONS), np.int32)
    cells[rows, pos] = idx
    byts = np.full((V, POSITIONS), -1, np.int16)             # -1 past the length: shorter prefixes sort first
    byts[rows, pos] = idx % BYTES
    if order == "none":
        perm = np.arange(V)
    else:
        keys = tuple(byts[:, k] for k in range(POSITIONS - 1, -1, -1))    # np.lexsort: last key is primary
        perm = np.lexsort(keys + ((L,) if order == "length_bytes" else ()))
    inv = np.empty(V, np.int64)
    inv[perm] = np.arange(V)
    L_s = L[perm]
    pad = (-V) % block_v
    tile_maxlen = np.concatenate([L_s, np.zeros(pad, np.int64)]).reshape(-1, block_v).max(1)
    len_order = np.argsort(L_s, kind="stable")
    vals, starts, counts = np.unique(L_s[len_order], return_index=True, return_counts=True)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)   # noqa: E731
    meta = VocabMeta(
        perm=t(perm, torch.int64), inv=t(inv, torch.int64), cells=t(cells[perm], torch.int32),
        lengths=t(L_s, torch.int32), rsqrt=t(1.0 / np.sqrt(L_s.astype(np.float64)), torch.float32),
        tile_maxlen=t(tile_maxlen, torch.int32), len_values=t(vals, torch.int64),
        len_starts=t(starts, torch.int64), len_ends=t(starts + counts, torch.int64),
        len_order=t(len_order, torch.int64), block_v=block_v, order=order)
    cache[key] = (src, stamp, meta)
    return meta


def segment_dbeta(meta: VocabMeta, dw: torch.Tensor, n_beta: int) -> torch.Tensor:
    """dbeta[L] = sum_{rows of length L} dL/dw_v / sqrt(L), in float64 by prefix sums (fixed order, no atomics)."""
    # 1/sqrt(L) as the forward used it: fp32 on the bf16 / fp32 paths, exact on the fp64 path (v10._forward)
    rs = meta.lengths.double().rsqrt() if dw.dtype == torch.float64 else meta.rsqrt.double()
    contrib = (dw.double() * rs)[meta.len_order]
    cs = torch.cat([contrib.new_zeros(1), contrib.cumsum(0)])
    out = torch.zeros(n_beta, dtype=torch.float64, device=dw.device)
    out[meta.len_values] = cs[meta.len_ends] - cs[meta.len_starts]
    return out


def codec_channels(head) -> int:
    """The head's codec channel count C: its G is [256, C], and W_out must be [d, C * 32] (C = 64 for the V2 codec)."""
    C = head.codec.G.shape[1]
    if head.W_out.shape[1] != C * POSITIONS:
        raise ValueError(f"W_out is [{head.in_features}, {head.W_out.shape[1]}], expected [d, {C} * {POSITIONS}] "
                         f"for a codec with {C} channels")
    return C


def cell_scores_t(head, h: torch.Tensor, dtype: torch.dtype):
    """(S^T [8192, N], hc [N, 64]): the cell table transposed (S^T = Q h^T, the same GEMM written the other way), so
    one cell's scores over consecutive tokens are contiguous. Autograd flows to h, W_out, tok_c."""
    d = head.in_features
    W_out = head.W_out
    Q = torch.einsum("dcp,bc->pbd", W_out.view(d, codec_channels(head), POSITIONS),
                     head.codec.G.to(W_out.dtype)).reshape(CELLS, d)
    hb = h.reshape(-1, d).to(dtype)
    return Q.to(dtype) @ hb.t(), hb @ head.tok_c.to(dtype).t()


def effective_tok_u(head, keep=None) -> torch.Tensor:
    """tok_u with the head's row dropout, as kas_fold.fold_kas_head draws or applies it."""
    if keep is None:
        return correction_row_dropout(head.tok_u, probability=head.tok_dropout, training=head.training)
    if head.training and head.tok_dropout > 0:
        return head.tok_u * keep.reshape(-1, 1).to(head.tok_u.dtype) / (1.0 - head.tok_dropout)
    return head.tok_u


def softcap_fn(z: torch.Tensor, cap: float | None) -> torch.Tensor:
    return z if not cap else cap * torch.tanh(z / cap)


def reference_ce(head, h, y, *, softcap: float | None, chunks: int = 8, ignore_index: int = -100):
    """The fp32 gather head (KASHead.forward, autocast off) + softcap + mean CE, in checkpointed position chunks."""
    h, y = h.reshape(-1, head.in_features), y.reshape(-1)

    def piece(hc, yc):
        with torch.autocast(device_type=hc.device.type, enabled=False):
            z = softcap_fn(head(hc.float()).contiguous().float(), softcap)
        return F.cross_entropy(z, yc, reduction="sum", ignore_index=ignore_index)

    total = sum(torch.utils.checkpoint.checkpoint(piece, hc, yc, use_reentrant=False)
                for hc, yc in zip(h.chunk(chunks), y.chunk(chunks)))
    return total / (y != ignore_index).sum().clamp_min(1)
