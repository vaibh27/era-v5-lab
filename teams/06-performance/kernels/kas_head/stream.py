"""KAS v2 head + (softcapped) CE that never builds the [V, d] fold or the [N, V] logits: K2 (memory) and K3 (one table
build shared by the main head and the MTP heads) of TSAI's KAS head-speed task (1 Dec 2026). PyTorch only, no atomics.

The KAS logits are linear in h (TSAI, 30 Nov 22:36, point 1), so for a vocabulary chunk c

    W_c = embedding_bag(bytes of c, Q, per_byte = beta[L_v] / sqrt(L_v)) + tok_u[c] @ tok_c      [Vc, d]
    z_c = h @ W_c^T + unigram[c]                                                                    [N, Vc]

with Q [32 * 256, d] the cell table built once from W_out and the codec's G (models/kas_fold.py's Q, Team 4 #1069).
The forward streams over the chunks with an online (max, sum-exp) and keeps only lse [N]; the backward recomputes each
chunk from lse (softmax = exp(z - lse), no second normalisation; the Cut Cross-Entropy scheme, Wijmans et al. 2024,
arXiv:2411.09009 sec. 4) and accumulates dh, dQ, dper_byte, dtok_u, dtok_c, dunigram chunk by chunk. Peak extra memory
is a few [N, Vc] and [Vc, d] buffers, not [V, d].

Determinism: no atomics. dQ and dper_byte come from embedding_bag's sum-mode backward (sort + segmented reduce;
PyTorch lists only mode='max' as non-deterministic), the rest from GEMMs and plain reductions in a fixed chunk order.

K3: kas_head_ce_multi() takes the main head and the MTP heads' (h, y, weight) together. Q and per_byte are built once,
and each chunk's W_c once, for all heads: their tokens are concatenated, so one streamed pass serves every head.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

CODE_POSITIONS, BYTES = 32, 256              # the codec's channel count C comes from the head's G
IGNORE_INDEX = -100


@dataclass
class Config:
    softcap: float | None = 15.0              # V4's EXP_SOFTCAP; None = plain CE
    compute_dtype: torch.dtype = torch.bfloat16   # the two [N, Vc] x d GEMMs; reductions and gradients stay fp32
    vocab_chunk: int | None = None            # None: about 2**25 / N rows (128 MiB of fp32 logits): 4096 at N 8192
    compiled: bool = True                     # fuse the per-chunk elementwise work with torch.compile (CUDA only)
    ignore_index: int = IGNORE_INDEX


TABLE_BUILDS = 0                               # counted for the K3 test (one build per kas_head_ce_multi call)


def build_table(head):
    """(Q [8192, d], per_byte [sum L]) of a KASHead, with autograd to W_out and beta. Built once per call."""
    global TABLE_BUILDS
    TABLE_BUILDS += 1
    d, dtype = head.in_features, head.W_out.dtype
    G = head.codec.G.to(dtype)                   # [256, C]: C is the codec's channel count (64 for the V2 codec)
    C = G.shape[1]
    if head.W_out.shape[1] != C * CODE_POSITIONS:
        raise ValueError(f"W_out is [{d}, {head.W_out.shape[1]}], expected [d, {C} * {CODE_POSITIONS}] "
                         f"for a codec with {C} channels")
    Q = torch.einsum("dcp,bc->pbd", head.W_out.view(d, C, CODE_POSITIONS), G)
    beta = head.beta.to(torch.float64)[head.lengths.repeat_interleave(head.lengths)]
    per_byte = (head.scales.to(torch.float64) * beta).to(dtype)
    return Q.reshape(CODE_POSITIONS * BYTES, d), per_byte


def _tok_u(head, keep):
    """The low-rank rows with the head's vocabulary dropout: one mask, passed in or drawn as models/kas_fold.py does."""
    if not head.training or head.tok_dropout == 0:
        return head.tok_u
    if keep is None:
        keep = torch.rand((head.out_features, 1), device=head.tok_u.device) >= head.tok_dropout
    return head.tok_u * keep.reshape(-1, 1).to(head.tok_u.dtype) / (1.0 - head.tok_dropout)


def _chunk_weight(Q, per_byte, tok_u, tok_c, indices, offsets, v0, v1, b0, b1):
    pw = per_byte[b0:b1]
    if pw.dtype != Q.dtype:           # embedding_bag needs ONE dtype for the table and the weights (a bf16 table with fp32 weights raised on the CPU path); equal dtypes: untouched
        pw = pw.to(Q.dtype)
    bag = F.embedding_bag(indices[b0:b1], Q, offsets[v0:v1 + 1] - b0, mode="sum", per_sample_weights=pw, include_last_offset=True)
    tu, tc = tok_u[v0:v1], tok_c
    if tu.dtype != bag.dtype or tc.dtype != bag.dtype:      # no autocast on the CPU path: addmm wants one dtype (what autocast does on the GPU path); equal dtypes: untouched
        tu, tc = tu.to(bag.dtype), tc.to(bag.dtype)
    return torch.addmm(bag, tu, tc)


def _fwd_tail(z, unigram, m, s, target, y_local, inside, cap: float):
    """One chunk of the forward after the GEMM: bias, softcap, online (max, sum-exp), the target logit."""
    z = z + unigram
    if cap:
        z = torch.tanh(z / cap) * cap
    m_new = torch.maximum(m, z.amax(1))
    s = s * torch.exp(m - m_new) + torch.exp(z - m_new[:, None]).sum(1)
    t = torch.gather(z, 1, y_local[:, None]).squeeze(1)
    return m_new, s, torch.where(inside, t, target)


def _bwd_tail(z, unigram, lse, y_local, inside, gw, cap: float, out_dtype: torch.dtype):
    """One chunk of the backward after the GEMM: dL/dz = gw * (softmax - onehot) * softcap'(z), from the saved lse."""
    z = z + unigram
    if cap:
        t = torch.tanh(z / cap)
        p = torch.exp(t * cap - lse[:, None])
    else:
        p = torch.exp(z - lse[:, None])
    onehot = (torch.arange(z.shape[1], device=z.device)[None, :] == y_local[:, None]) & inside[:, None]
    p = (p - onehot.to(p.dtype)) * gw[:, None]
    if cap:
        p = p * (1.0 - t * t)
    return p.to(out_dtype), p.sum(0)            # dL/dz for the two GEMMs (compute dtype) and dL/dunigram (fp32)


_TAILS = {}


def _tails(compiled: bool):
    """The two elementwise tails, fused by torch.compile (one kernel each per chunk) when compiled, else eager."""
    if compiled not in _TAILS:
        _TAILS[compiled] = ((torch.compile(_fwd_tail, dynamic=False), torch.compile(_bwd_tail, dynamic=False))
                            if compiled else (_fwd_tail, _bwd_tail))
    return _TAILS[compiled]


def _mm(a, b, dtype):
    if dtype in (torch.float32, torch.float64):
        return torch.mm(a.to(dtype), b.to(dtype))
    return torch.mm(a.to(dtype), b.to(dtype)).float()


class _StreamedKASCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, y, w, Q, per_byte, tok_u, tok_c, unigram, indices, offsets, cap, chunk, dtype, compiled):
        n, V = h.shape[0], unigram.numel()
        acc = torch.float64 if dtype == torch.float64 else torch.float32
        fwd_tail = _tails(compiled)[0]
        bounds = offsets.tolist()                      # one sync per call, then plain ints per chunk
        hc = h.to(dtype)
        m = torch.full((n,), float("-inf"), dtype=acc, device=h.device)
        s = torch.zeros(n, dtype=acc, device=h.device)
        target = torch.zeros(n, dtype=acc, device=h.device)
        with torch.no_grad():
            for v0 in range(0, V, chunk):
                v1 = min(V, v0 + chunk)
                W = _chunk_weight(Q, per_byte, tok_u, tok_c, indices, offsets, v0, v1, bounds[v0], bounds[v1])
                inside = (y >= v0) & (y < v1)
                m, s, target = fwd_tail(_mm(hc, W.t(), dtype), unigram[v0:v1].to(acc), m, s, target,
                                        (y - v0).clamp(0, v1 - v0 - 1), inside, cap or 0.0)
        lse = m + torch.log(s)
        ctx.save_for_backward(h, y, w, Q, per_byte, tok_u, tok_c, unigram, indices, offsets, lse)
        ctx.cfg = (cap, chunk, dtype, bounds, compiled)
        return (w.to(acc) * (lse - target)).sum()

    @staticmethod
    def backward(ctx, g):
        h, y, w, Q, per_byte, tok_u, tok_c, unigram, indices, offsets, lse = ctx.saved_tensors
        cap, chunk, dtype, bounds, compiled = ctx.cfg
        acc = torch.float64 if dtype == torch.float64 else torch.float32
        bwd_tail = _tails(compiled)[1]
        n, V = h.shape[0], unigram.numel()
        need = ctx.needs_input_grad
        leaves = [t.detach().requires_grad_(r) for t, r in
                  ((Q, need[3]), (per_byte, need[4]), (tok_u, need[5]), (tok_c, need[6]))]
        hc = h.to(dtype)
        dh = torch.zeros(h.shape, dtype=acc, device=h.device)
        dunigram = torch.zeros(V, dtype=acc, device=h.device)
        gw = (g * w).to(acc)
        for v0 in range(0, V, chunk):
            v1 = min(V, v0 + chunk)
            with torch.enable_grad():
                W = _chunk_weight(*leaves, indices, offsets, v0, v1, bounds[v0], bounds[v1])
            Wd = W.detach()
            inside = (y >= v0) & (y < v1)
            Wc = Wd.to(dtype)
            p, dunigram[v0:v1] = bwd_tail(_mm(hc, Wc.t(), dtype), unigram[v0:v1].to(acc), lse,
                                          (y - v0).clamp(0, v1 - v0 - 1), inside, gw, cap or 0.0, dtype)
            dh.add_(_mm(p, Wc, dtype))
            if any(need[3:7]):
                W.backward(_mm(p.t(), hc, dtype).to(W.dtype))  # dW_c [Vc, d] into dQ, dper_byte, dtok_u, dtok_c
        grads = [leaf.grad if r else None for leaf, r in zip(leaves, need[3:7])]
        return (dh.to(h.dtype) if need[0] else None, None, None, *grads,
                dunigram.to(unigram.dtype) if need[7] else None, None, None, None, None, None, None)


def kas_head_ce_multi(head, items, cfg: Config = Config(), keep=None):
    """sum_k weight_k * mean CE of head on (h_k, y_k): the main head and the MTP heads in ONE streamed pass, with one
    table build (Q, per_byte) and one W_c per vocabulary chunk for all of them. items: [(h [..., d], y [...], weight)]."""
    acc = torch.float64 if cfg.compute_dtype == torch.float64 else torch.float32
    hs, ys, ws, bad = [], [], [], []
    for h, y, weight in items:
        h2, y2 = h.reshape(-1, head.in_features), y.reshape(-1)
        valid = y2 != cfg.ignore_index
        bad.append((valid & ((y2 < 0) | (y2 >= head.out_features))).any())
        hs.append(h2)
        ys.append(torch.where(valid, y2, -1))         # -1 never falls in a chunk: no target, weight 0
        # the count in acc: an integer count divided by a float rounds to fp32 (3e-8 relative on the fp64 path)
        ws.append(valid.to(acc) * (float(weight) / valid.sum().clamp_min(1).to(acc)))
    # TSAI F1: a target that is neither ignore_index nor in [0, V) would otherwise count as a token with no target
    # (-1 is the internal "no target" marker). One host sync per call, as offsets.tolist() already costs.
    if bool(torch.stack(bad).any()):
        raise ValueError(f"targets must be {cfg.ignore_index} or in [0, {head.out_features})")
    h, y, w = (hs[0], ys[0], ws[0]) if len(items) == 1 else (torch.cat(hs), torch.cat(ys), torch.cat(ws))
    Q, per_byte = build_table(head)
    chunk = cfg.vocab_chunk or max(512, min(head.out_features, (2 ** 25 // max(1, h.shape[0])) // 512 * 512))
    with torch.autocast(device_type=h.device.type, enabled=False):
        return _StreamedKASCE.apply(h, y, w, Q, per_byte, _tok_u(head, keep), head.tok_c, head.unigram,
                                    head.indices, head.offsets, cfg.softcap, chunk, cfg.compute_dtype,
                                    cfg.compiled and h.is_cuda)


def kas_head_ce(head, h, y, cfg: Config = Config(), keep=None):
    """Mean (softcapped) CE of the KAS head on (h, y): the bench's kas_<version> interface."""
    return kas_head_ce_multi(head, [(h, y, 1.0)], cfg, keep)
