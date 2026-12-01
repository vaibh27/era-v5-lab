"""v10: fused KAS v2 head + softcapped cross-entropy (Triton), forward and backward, deterministic.

TSAI's 30 Nov head-speed task: beat their fused kernel at N 8,192 tokens, V 131,072 (79 ms at d 768, 100 ms at
d 4096 on their GPU; 0.627x / 0.218x dense), within loss 1e-4 and gradients 3e-2 of the fp32 head; open items a
deterministic backward, no 27 ms atomic scatter, one table build for the main head and the 3 MTP heads, peak below
1.43 GiB. The KAS head and the notation are in _common.py.

Forward
  cell table   S^T = Q h^T [8192, N] (one GEMM; Q [8192, d] from W_out and the codec, Team 4's fold #1069), stored
               transposed so one cell's scores over consecutive tokens are contiguous.
  byte sums    the vocabulary is sorted by length, then bytes; one program per 128-row vocab tile, looping over
               128-token tiles. Rows of a tile share most cells (0.11 distinct cells per (row, byte) on the p1536
               table), so each tile loads each of its distinct cells once and forms
                   byte[BV, BN] = A[BV, cells] @ S^T[cells, BN]        (tl.dot, fp32 accumulate)
               with A the 0/1 incidence (row v holds that cell; a row holds a cell at most once), kept as one int32
               bitmask per (32 cells, row) and expanded in registers.
  logits       z = w_v byte + unigram_v + hc . u_v; softcap zc = cap tanh(z / cap).
  softmax      |zc| <= cap, so exp(zc - cap) cannot overflow or underflow in fp32 (e^-30 at cap 15): no running
               max, one cross-warp reduction per tile, lse = cap + log(sum). The target logit is computed by torch
               from the target row's cells (the same fp32 maths). Without a softcap, or with cap > 40
               (MAX_SHIFT_CAP: e^(-2 cap) would near fp32's smallest normal): online (max, sum of exp).
  No [N, V] logits and no [V, d] weight ever exist.

Backward (per chunk of chunk_n tokens)
  recompute    the tile's zc as in the forward; g = (softmax - onehot) * (1 - (zc/cap)^2) * scale_n.
  per vocab    dunigram, dw (hence dbeta) and du = g^T hc in registers of the one program owning those rows,
               added chunk after chunk.
  dS^T         g is written to a [V, chunk] buffer (bf16), then dS^T[cell, n] = sum over the rows v holding the cell
               of w_v g[v, n], as a cell-major sum over a host-built CSR in a fixed order (long cells split into
               items of `seg` rows, then the items summed in order).
  dhc          g^T u, one GEMM per chunk.
  GEMMs in autograd turn dS^T, dhc into dh, dW_out, dtok_c.
  No atomics anywhere, so the backward is bit-exact run to run.

Main head + MTP heads: kas_head_ce_multi(head, [(h, y, w), ...]) stacks every head's tokens into one pass. The cell
table (Q and one S^T GEMM) is built once for all heads, and each token's gradient scale is its head's w / count.

Measured on Modal, N 8,192, fwd + bwd, median of 20, softcap 15, as a ratio to dense_cached in the same run on the
same GPU (results/kas_head/v10.md, logs in the gist linked there):
    A100-SXM4-40GB          34.9 ms (0.378x) at d 768,  41.3 ms (0.183x) at d 4096,  peak 1.35 GiB at d 4096
    RTX PRO 6000 Blackwell  18.0 ms (0.230x) at d 768,  21.8 ms (0.124x) at d 4096,  peak 1.37 GiB at d 4096
    main + 3 MTP heads (A100, one table build): 136.2 ms (0.367x) at d 768, 158.8 ms (0.173x) at d 4096
Loss within 2e-6 / 5e-5 of the fp32 gather reference, gradients within 6e-3 relative.

Precision: S^T, hc, u, g in bf16 (fp32 accumulation everywhere). cell_dtype=torch.float32 gives the exact-maths path
used by the tests (fp32 tables, IEEE dots, 64-token tiles: 128 do not fit Blackwell sm_120's shared memory in fp32).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from kernels.kas_head._common import (CELLS, RANK, cell_scores_t, effective_tok_u, segment_dbeta, softcap_fn,
                                      vocab_meta)

try:
    import triton
    import triton.language as tl
except ImportError:          # CPU-only environments import the module; the kernels need CUDA + Triton
    triton = None
    tl = None


# The fixed-shift forward sums exp(zc - cap) with |zc| <= cap, so each term is >= e^(-2 cap). fp32's smallest normal is
# 1.2e-38 = e^-87.3, so the shift is safe up to cap 43.6; above MAX_SHIFT_CAP the forward uses the online (max, sum of
# exp) kernel, as without a softcap.
MAX_SHIFT_CAP = 40.0


@dataclass(frozen=True)
class Config:
    softcap: float | None = 15.0
    block_n: int = 128         # tokens per tile (64 on the fp32 exact path, see _fit)
    block_v: int = 128         # vocabulary rows per program
    block_u: int = 32          # distinct cells per dot (the bits of one int32 mask)
    warps_fwd: int = 4
    warps_bwd: int = 8
    order: str = "length_bytes"
    cell_dtype: torch.dtype = torch.bfloat16
    chunk_n: int = 1024        # tokens per backward chunk: the g buffer is V x chunk_n (bf16: 256 MiB at V 131k)
    seg: int = 256             # most rows one cell-sum program reads (longer cells are split, then summed in order)
    block_k: int = 32          # rows per load in the cell sum
    block_c: int = 256         # tokens per cell-sum program
    warps_cell: int = 4


# ------------------------------------------------------------------------------ host-side tables (cached)

@dataclass
class TileCells:
    ucells: torch.Tensor       # [blocks * BU] int32: distinct cells of each tile, BU per block (padding: cell 0)
    umask: torch.Tensor        # [blocks * BV] int32: bit j of (block, row) set when the row holds the block's cell j
    blk_off: torch.Tensor      # [tiles] int32: first block of each tile
    blk_cnt: torch.Tensor      # [tiles] int32


@dataclass
class CellCSR:
    ent_row: torch.Tensor      # [sum L] int32: kernel-order rows, grouped by cell (ascending rows within a cell)
    item_start: torch.Tensor   # [items] int32: entry range of each item
    item_end: torch.Tensor
    cell_item: torch.Tensor    # [8193] int32: item range of each cell


def _entries(meta):
    """(row, cell) of every (row, position < L) entry, rows in kernel order."""
    L = meta.lengths.cpu().numpy().astype(np.int64)
    cells = meta.cells.cpu().numpy().astype(np.int64)
    rows = np.repeat(np.arange(len(L)), L)
    pos = np.arange(len(rows)) - np.repeat(np.cumsum(L) - L, L)
    return len(L), rows, cells[rows, pos]


def tile_cells(meta, block_u: int) -> TileCells:
    """Each vocab tile's distinct cells in blocks of block_u, and the row-by-cell incidence as bitmasks."""
    if block_u > 32:
        raise ValueError("block_u must be <= 32 (one int32 mask per row and block)")
    key = ("tile_cells", block_u)                        # cached on the metadata (itself cached on the head)
    if key in meta.cache:
        return meta.cache[key]
    BV, BU = meta.block_v, block_u
    V, rows, cell = _entries(meta)
    n_t = -(-V // BV)
    tile = rows // BV
    ukeys, inv = np.unique(tile * CELLS + cell, return_inverse=True)    # sorted by (tile, cell)
    utile = ukeys // CELLS
    first = np.searchsorted(utile, np.arange(n_t))                       # first distinct key of each tile
    blk_cnt = -(-np.bincount(utile, minlength=n_t) // BU)
    blk_off = np.concatenate([[0], np.cumsum(blk_cnt)[:-1]])
    n_blk = int(blk_cnt.sum())
    j = np.arange(len(ukeys)) - first[utile]                             # index of the distinct cell in its tile
    ucells = np.zeros(n_blk * BU, np.int64)
    ucells[(blk_off[utile] + j // BU) * BU + j % BU] = ukeys % CELLS
    ej = j[inv]                                                          # each entry's distinct index
    umask = np.zeros(n_blk * BV, np.int64)
    np.bitwise_or.at(umask, (blk_off[tile] + ej // BU) * BV + rows % BV, np.left_shift(1, ej % BU))
    dev = meta.lengths.device
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)   # noqa: E731
    tc = TileCells(t(ucells.astype(np.int32)), torch.as_tensor(umask.astype(np.uint32).view(np.int32), device=dev),
                   t(blk_off), t(blk_cnt))
    meta.cache[key] = tc
    return tc


def cell_csr(meta, seg: int) -> CellCSR:
    """Rows of each cell in kernel order, split into items of at most `seg` rows."""
    key = ("cell_csr", seg)
    if key in meta.cache:
        return meta.cache[key]
    _, rows, cell = _entries(meta)
    order = np.argsort(cell, kind="stable")                 # stable: rows stay ascending within a cell
    counts = np.bincount(cell, minlength=CELLS)
    starts = np.concatenate([[0], np.cumsum(counts)])
    n_items = -(-counts // seg)                             # ceil; 0 for an unused cell
    item_start = np.concatenate([starts[c] + seg * np.arange(n_items[c]) for c in range(CELLS)]).astype(np.int64)
    item_end = np.minimum(item_start + seg, np.repeat(starts[1:], n_items))
    dev = meta.lengths.device
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)   # noqa: E731
    csr = CellCSR(t(rows[order]), t(item_start), t(item_end), t(np.concatenate([[0], np.cumsum(n_items)])))
    meta.cache[key] = csr
    return csr


# ------------------------------------------------------------------------------ kernels

if triton is not None:

    @triton.jit
    def _softcap(z, CAP: tl.constexpr):
        x = z / CAP
        t = tl.exp(-2.0 * tl.abs(x))
        th = (1.0 - t) / (1.0 + t)
        return CAP * tl.where(x >= 0, th, -th)

    @triton.jit
    def _dot(a, b, F32: tl.constexpr):
        if F32:
            out = tl.dot(a, b, input_precision="ieee")
        else:
            out = tl.dot(a, b)
        return out

    @triton.jit
    def _tile(ST, st_stride, HC, UCELLS, UMASK, b0, nb, u, offs_n, nmask, w, uni,
              R: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_U: tl.constexpr,
              HAS_CAP: tl.constexpr, CAP: tl.constexpr, F32: tl.constexpr):
        """(byte [BV, BN] fp32, hc [BN, R], capped logits [BV, BN]): byte = sum over blocks of A @ S^T[cells]."""
        offs_u = tl.arange(0, BLOCK_U)
        offs_lv = tl.arange(0, BLOCK_V)
        byte = tl.zeros((BLOCK_V, BLOCK_N), tl.float32)
        for b in range(b0, b0 + nb):
            uc = tl.load(UCELLS + b * BLOCK_U + offs_u)
            bits = tl.load(UMASK + b * BLOCK_V + offs_lv)
            s = tl.load(ST + uc[:, None].to(tl.int64) * st_stride + offs_n[None, :], mask=nmask[None, :], other=0.0)
            a = ((bits[:, None] >> offs_u[None, :]) & 1).to(s.dtype)
            byte = _dot(a, s, F32) + byte
        offs_r = tl.arange(0, R)
        hc = tl.load(HC + offs_n[:, None] * R + offs_r[None, :], mask=nmask[:, None], other=0.0)
        z = byte * w[:, None] + uni[:, None] + _dot(u, tl.trans(hc), F32)
        zc = z
        if HAS_CAP:
            zc = _softcap(z, CAP)
        return byte, hc, zc

    @triton.jit
    def _fwd_kernel_cap(ST, st_stride, HC, U, UNI, W, UCELLS, UMASK, BLK_OFF, BLK_CNT, PART_S, N, V,
                        R: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_U: tl.constexpr,
                        HAS_CAP: tl.constexpr, CAP: tl.constexpr, F32: tl.constexpr):
        """PART_S[tile, n] = sum over the tile's rows of exp(zc - CAP) (softcap: |zc| <= CAP)."""
        vt = tl.program_id(0)
        offs_v = vt * BLOCK_V + tl.arange(0, BLOCK_V)
        vmask = offs_v < V
        w = tl.load(W + offs_v, mask=vmask, other=0.0)
        uni = tl.load(UNI + offs_v, mask=vmask, other=0.0)
        u = tl.load(U + offs_v[:, None] * R + tl.arange(0, R)[None, :], mask=vmask[:, None], other=0.0)
        b0 = tl.load(BLK_OFF + vt)
        nb = tl.load(BLK_CNT + vt)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < N
            byte, hc, zc = _tile(ST, st_stride, HC, UCELLS, UMASK, b0, nb, u, offs_n, nmask, w, uni,
                                 R, BLOCK_N, BLOCK_V, BLOCK_U, HAS_CAP, CAP, F32)
            e = tl.where(vmask[:, None], tl.exp(zc - CAP), 0.0)
            tl.store(PART_S + vt * N + offs_n, tl.sum(e, axis=0), mask=nmask)

    @triton.jit
    def _fwd_kernel_nocap(ST, st_stride, HC, U, UNI, W, UCELLS, UMASK, BLK_OFF, BLK_CNT, Y, PART_M, PART_S, ZT, N, V,
                          R: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_U: tl.constexpr,
                          HAS_CAP: tl.constexpr, CAP: tl.constexpr, F32: tl.constexpr):
        """No softcap: online (max, sum of exp) per (tile, token) and the target logit."""
        vt = tl.program_id(0)
        offs_v = vt * BLOCK_V + tl.arange(0, BLOCK_V)
        vmask = offs_v < V
        w = tl.load(W + offs_v, mask=vmask, other=0.0)
        uni = tl.load(UNI + offs_v, mask=vmask, other=0.0)
        u = tl.load(U + offs_v[:, None] * R + tl.arange(0, R)[None, :], mask=vmask[:, None], other=0.0)
        b0 = tl.load(BLK_OFF + vt)
        nb = tl.load(BLK_CNT + vt)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < N
            byte, hc, zc = _tile(ST, st_stride, HC, UCELLS, UMASK, b0, nb, u, offs_n, nmask, w, uni,
                                 R, BLOCK_N, BLOCK_V, BLOCK_U, HAS_CAP, CAP, F32)
            zm = tl.where(vmask[:, None], zc, float("-inf"))
            m = tl.max(zm, axis=0)
            s = tl.sum(tl.exp(zm - m[None, :]), axis=0)
            tl.store(PART_M + vt * N + offs_n, m, mask=nmask)
            tl.store(PART_S + vt * N + offs_n, s, mask=nmask)
            y = tl.load(Y + offs_n, mask=nmask, other=-1)
            hit = offs_v[:, None] == y[None, :]
            zt = tl.sum(tl.where(hit, zc, 0.0), axis=0)
            has = tl.sum(hit.to(tl.int32), axis=0) > 0
            tl.store(ZT + offs_n, zt, mask=nmask & has)          # exactly one vocab tile holds each target

    @triton.jit
    def _grad_kernel(ST, st_stride, HC, U, UNI, W, UCELLS, UMASK, BLK_OFF, BLK_CNT, Y, LSE, SCALE,
                     G, g_stride, DUNI, DW, DU, c0, c1, V,
                     R: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_U: tl.constexpr,
                     HAS_CAP: tl.constexpr, CAP: tl.constexpr, F32: tl.constexpr, FIRST: tl.constexpr):
        """Tokens [c0, c1): g tile by tile into G [V, chunk]; per-vocab grads added to DUNI, DW, DU (owned rows)."""
        vt = tl.program_id(0)
        offs_v = vt * BLOCK_V + tl.arange(0, BLOCK_V)
        vmask = offs_v < V
        offs_r = tl.arange(0, R)
        w = tl.load(W + offs_v, mask=vmask, other=0.0)
        uni = tl.load(UNI + offs_v, mask=vmask, other=0.0)
        u = tl.load(U + offs_v[:, None] * R + offs_r[None, :], mask=vmask[:, None], other=0.0)
        b0 = tl.load(BLK_OFF + vt)
        nb = tl.load(BLK_CNT + vt)
        acc_uni = tl.zeros((BLOCK_V,), tl.float32)
        acc_w = tl.zeros((BLOCK_V,), tl.float32)
        acc_u = tl.zeros((BLOCK_V, R), tl.float32)
        for n0 in range(c0, c1, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < c1
            byte, hc, zc = _tile(ST, st_stride, HC, UCELLS, UMASK, b0, nb, u, offs_n, nmask, w, uni,
                                 R, BLOCK_N, BLOCK_V, BLOCK_U, HAS_CAP, CAP, F32)
            lse = tl.load(LSE + offs_n, mask=nmask, other=0.0)
            sc = tl.load(SCALE + offs_n, mask=nmask, other=0.0)
            y = tl.load(Y + offs_n, mask=nmask, other=-1)
            prob = tl.exp(zc - lse[None, :])
            g = (prob - (offs_v[:, None] == y[None, :]).to(tl.float32)) * sc[None, :]
            if HAS_CAP:
                th = zc / CAP
                g = g * (1.0 - th * th)
            g = tl.where(vmask[:, None], g, 0.0)
            acc_uni += tl.sum(g, axis=1)
            acc_w += tl.sum(g * byte, axis=1)                    # dL/dw_v (w_v multiplies the byte sum)
            gd = g.to(hc.dtype)
            acc_u += _dot(gd, hc, F32)                           # [BV, BN] @ [BN, R]
            tl.store(G + offs_v[:, None].to(tl.int64) * g_stride + (offs_n - c0)[None, :], gd,
                     mask=vmask[:, None] & nmask[None, :])
        if not FIRST:
            acc_uni += tl.load(DUNI + offs_v, mask=vmask, other=0.0)
            acc_w += tl.load(DW + offs_v, mask=vmask, other=0.0)
            acc_u += tl.load(DU + offs_v[:, None] * R + offs_r[None, :], mask=vmask[:, None], other=0.0)
        tl.store(DUNI + offs_v, acc_uni, mask=vmask)
        tl.store(DW + offs_v, acc_w, mask=vmask)
        tl.store(DU + offs_v[:, None] * R + offs_r[None, :], acc_u, mask=vmask[:, None])

    @triton.jit
    def _cell_items(G, g_stride, W, ENT_ROW, ITEM_START, ITEM_END, PART, part_stride, nc,
                    BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr):
        """PART[item, n] = sum over the item's rows (fixed order) of w_v g[v, n]; lanes along tokens."""
        it = tl.program_id(0)
        offs_n = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        nmask = offs_n < nc
        s = tl.load(ITEM_START + it)
        e = tl.load(ITEM_END + it)
        acc = tl.zeros((BLOCK_C,), tl.float32)
        for k0 in range(s, e, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            km = ks < e
            rows = tl.load(ENT_ROW + ks, mask=km, other=0)
            wv = tl.load(W + rows, mask=km, other=0.0)
            gt = tl.load(G + rows[:, None].to(tl.int64) * g_stride + offs_n[None, :],
                         mask=km[:, None] & nmask[None, :], other=0.0)
            acc += tl.sum(gt.to(tl.float32) * wv[:, None], axis=0)
        tl.store(PART + it.to(tl.int64) * part_stride + offs_n, acc, mask=nmask)

    @triton.jit
    def _cell_reduce(PART, part_stride, CELL_ITEM, DS, ds_stride, c0, nc, BLOCK_C: tl.constexpr):
        """dS^T[cell, c0 + n] = sum of the cell's item partials, in item order (0 for an unused cell)."""
        c = tl.program_id(0)
        offs_n = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        nmask = offs_n < nc
        a = tl.load(CELL_ITEM + c)
        b = tl.load(CELL_ITEM + c + 1)
        acc = tl.zeros((BLOCK_C,), tl.float32)
        for it in range(a, b):
            acc += tl.load(PART + it.to(tl.int64) * part_stride + offs_n, mask=nmask, other=0.0)
        tl.store(DS + c.to(tl.int64) * ds_stride + c0 + offs_n, acc.to(DS.dtype.element_ty), mask=nmask)


# ------------------------------------------------------------------------------ autograd

def _kargs(cfg, f32: bool):
    cap = float(cfg.softcap) if cfg.softcap else 1.0
    return dict(R=RANK, BLOCK_N=cfg.block_n, BLOCK_V=cfg.block_v, BLOCK_U=cfg.block_u,
                HAS_CAP=bool(cfg.softcap), CAP=cap, F32=f32)


def target_logit(ST, hc, u_s, uni_s, w_s, y_s, meta, cap):
    """zc[n, y_n] in fp32 by torch (0 where y is ignored): the target row's cells of S^T, unigram and hc . u."""
    N = ST.shape[1]
    yc = y_s.clamp_min(0).long()
    cells = meta.cells[yc].long()                                             # [N, 32]
    pos = torch.arange(cells.shape[1], device=ST.device)
    live = pos[None, :] < meta.lengths[yc].long()[:, None]
    s = ST[cells, torch.arange(N, device=ST.device)[:, None]].float()
    z = (w_s[yc] * torch.where(live, s, 0.0).sum(1) + uni_s[yc]
         + (hc.float() * u_s[yc].float()).sum(1))
    return torch.where(y_s >= 0, softcap_fn(z, cap), 0.0)


def _forward(ST, hc, u_s, uni_s, beta, y_s, meta, cfg):
    """(ST, hc, u_s, uni_s, w_s contiguous, lse [N], target logit [N])."""
    ST, hc, u_s = ST.contiguous(), hc.contiguous(), u_s.contiguous()
    uni_s = uni_s.float().contiguous()
    w_s = (beta.float()[meta.lengths.long()] * meta.rsqrt).contiguous()
    tc = tile_cells(meta, cfg.block_u)
    N, V = ST.shape[1], u_s.shape[0]
    n_vt = triton.cdiv(V, cfg.block_v)
    args = _kargs(cfg, ST.dtype == torch.float32)
    part_s = torch.empty((n_vt, N), dtype=torch.float32, device=ST.device)
    if cfg.softcap and cfg.softcap <= MAX_SHIFT_CAP:
        _fwd_kernel_cap[(n_vt,)](ST, ST.stride(0), hc, u_s, uni_s, w_s, tc.ucells, tc.umask, tc.blk_off, tc.blk_cnt,
                                 part_s, N, V, num_warps=cfg.warps_fwd, **args)
        lse = float(cfg.softcap) + torch.log(part_s.sum(0))
        zt = target_logit(ST, hc, u_s, uni_s, w_s, y_s, meta, cfg.softcap)
    else:
        part_m = torch.empty_like(part_s)
        zt = torch.zeros(N, dtype=torch.float32, device=ST.device)
        _fwd_kernel_nocap[(n_vt,)](ST, ST.stride(0), hc, u_s, uni_s, w_s, tc.ucells, tc.umask, tc.blk_off,
                                   tc.blk_cnt, y_s, part_m, part_s, zt, N, V, num_warps=cfg.warps_fwd, **args)
        M = part_m.max(0).values
        lse = M + torch.log((part_s * torch.exp(part_m - M)).sum(0))
    return ST, hc, u_s, uni_s, w_s, lse, zt


def _backward(ctx, grad_out):
    """(dS^T, dhc, du, dunigram, dbeta): per-chunk recompute, fixed-order cell sum, dhc by GEMM; no atomics."""
    ST, hc, u_s, uni_s, w_s, y_s, lse, scale = ctx.saved_tensors
    meta, cfg = ctx.meta, ctx.cfg
    N, V = ST.shape[1], u_s.shape[0]
    dev, f32 = ST.device, ST.dtype == torch.float32
    csr = cell_csr(meta, cfg.seg)
    tc = tile_cells(meta, cfg.block_u)
    scale = (scale * grad_out.float()).contiguous()
    nc = min(cfg.chunk_n, N)
    n_items = csr.item_start.shape[0]
    G = torch.empty((V, nc), dtype=ST.dtype, device=dev)
    part = torch.empty((max(n_items, 1), nc), dtype=torch.float32, device=dev)
    dS = torch.empty((CELLS, N), dtype=ST.dtype, device=dev)
    dhc = torch.empty((N, RANK), dtype=hc.dtype, device=dev)
    duni = torch.empty(V, dtype=torch.float32, device=dev)
    dw = torch.empty(V, dtype=torch.float32, device=dev)
    du = torch.empty((V, RANK), dtype=torch.float32, device=dev)
    n_vt = triton.cdiv(V, cfg.block_v)
    for c0 in range(0, N, nc):
        c1 = min(c0 + nc, N)
        m = c1 - c0
        _grad_kernel[(n_vt,)](ST, ST.stride(0), hc, u_s, uni_s, w_s, tc.ucells, tc.umask, tc.blk_off, tc.blk_cnt,
                              y_s, lse, scale, G, G.stride(0), duni, dw, du, c0, c1, V,
                              num_warps=cfg.warps_bwd, **_kargs(cfg, f32), FIRST=c0 == 0)
        _cell_items[(n_items, triton.cdiv(m, cfg.block_c))](
            G, G.stride(0), w_s, csr.ent_row, csr.item_start, csr.item_end, part, part.stride(0), m,
            BLOCK_K=cfg.block_k, BLOCK_C=cfg.block_c, num_warps=cfg.warps_cell)
        _cell_reduce[(CELLS, triton.cdiv(m, cfg.block_c))](
            part, part.stride(0), csr.cell_item, dS, dS.stride(0), c0, m, BLOCK_C=cfg.block_c,
            num_warps=cfg.warps_cell)
        torch.mm(G[:, :m].t(), u_s, out=dhc[c0:c1])
    dbeta = segment_dbeta(meta, dw, ctx.beta_shape).to(ctx.beta_dtype)
    return dS, dhc, du.to(u_s.dtype), duni.to(ctx.uni_dtype), dbeta


class _KASCE(torch.autograd.Function):
    """loss = sum over tokens of tok_scale[n] * (lse_n - zc[n, y_n]) (tok_scale = w / count of the token's head)."""

    @staticmethod
    def forward(ctx, ST, hc, u_s, uni_s, beta, y_s, tok_scale, meta, cfg: Config, report=None):
        ST, hc, u_s, uni_s, w_s, lse, zt = _forward(ST, hc, u_s, uni_s, beta, y_s, meta, cfg)
        tok_scale = torch.where(y_s >= 0, tok_scale.float(), 0.0).contiguous()
        per_token = tok_scale * torch.where(y_s >= 0, lse - zt, 0.0)
        loss = per_token.sum()
        if report is not None:                        # (bounds, out): each head's weighted mean CE, as floats
            bounds, out = report
            out.extend(float(per_token[a:b].sum()) for a, b in bounds)
        ctx.save_for_backward(ST, hc, u_s, uni_s, w_s, y_s, lse, tok_scale)
        ctx.meta, ctx.cfg, ctx.beta_shape, ctx.beta_dtype = meta, cfg, beta.shape[0], beta.dtype
        ctx.uni_dtype = uni_s.dtype                   # the head's unigram dtype (the kernel works in fp32)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        return (*_backward(ctx, grad_out), None, None, None, None, None)


# ------------------------------------------------------------------------------ API

def _fit(cfg):
    """The fp32 exact path (tests) with 128-token tiles needs 128 KiB of shared memory, over Blackwell sm_120's
    99 KiB: it runs 64-token tiles. The bf16 speed path is unchanged."""
    if cfg.cell_dtype == torch.float32 and cfg.block_n > 64:
        return dataclasses.replace(cfg, block_n=64)
    return cfg


def kas_head_ce_multi(head, pairs, *, softcap: float | None = 15.0, keep=None, ignore_index: int = -100,
                      cfg: Config | None = None, on_table_build=None, head_losses: list | None = None):
    """sum_k w_k * mean softcapped CE of head k, for pairs [(h_k, y_k, w_k), ...] (main head + MTP heads; V4 uses
    one output head for NTP and every MTP depth): ONE cell-table build (Q from W_out and one GEMM over all heads'
    tokens stacked) and one kernel pass. The row dropout `keep` is shared by all heads, as one fold per forward
    shares it. on_table_build() is called once per table build (the bench counts them). If head_losses is a list,
    each head's w_k * mean CE is appended to it (floats; a host sync: for exactness checks, not timed runs)."""
    if triton is None or pairs[0][0].device.type != "cuda":
        raise RuntimeError("kas_head v10 needs CUDA and Triton")
    cfg = _fit(cfg or Config(softcap=softcap))           # a cfg passed in wins (it carries its own softcap)
    d = head.in_features
    with torch.autocast(device_type=pairs[0][0].device.type, enabled=False):
        meta = vocab_meta(head, block_v=cfg.block_v, order=cfg.order)
        ST, hc = cell_scores_t(head, torch.cat([h.reshape(-1, d) for h, _, _ in pairs]), cfg.cell_dtype)
        if on_table_build is not None:
            on_table_build()
        u_s = effective_tok_u(head, keep)[meta.perm].to(cfg.cell_dtype)
        uni_s = head.unigram[meta.perm]
        ys, scales = [], []
        for _, y, w in pairs:
            y = y.reshape(-1)
            valid = y != ignore_index
            ys.append(torch.where(valid, meta.inv[torch.where(valid, y, 0)], -1).to(torch.int32))
            scales.append(valid.float() * (float(w) / valid.sum().clamp_min(1)))
        report = None
        if head_losses is not None:
            ends = torch.tensor([y.numel() for y in ys]).cumsum(0).tolist()
            report = (list(zip([0] + ends[:-1], ends)), head_losses)
        return _KASCE.apply(ST, hc, u_s, uni_s, head.beta, torch.cat(ys), torch.cat(scales), meta, cfg, report)


def kas_head_ce(head, h, y, *, softcap: float | None = 15.0, keep=None, ignore_index: int = -100,
                cfg: Config | None = None):
    """Mean softcapped CE of the KAS head on h [N, d] (or [..., d]) and targets y; autograd to h and the head."""
    return kas_head_ce_multi(head, [(h, y, 1.0)], softcap=softcap, keep=keep, ignore_index=ignore_index, cfg=cfg)
