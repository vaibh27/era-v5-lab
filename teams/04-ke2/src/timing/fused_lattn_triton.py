"""Experimental stack-free Triton layer-attention mix (CUDA only).

This prototype implements the single-head, full-width RMS path used by the
current R1 measurements. It accepts a list of earlier deltas without stacking
them into a ``[K, B, T, D]`` tensor. CUDA correctness and performance are not
claimed until the accompanying Kaggle notebook completes its gates.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from collections.abc import Sequence

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # allows the CPU-only oracle and benchmark file to import
    triton = None
    tl = None


MAX_D = 4096
MAX_INT32_OFFSET = 2**31 - 1
_PROFILE_EVENTS = None


@contextmanager
def capture_kernel_events():
    """Collect CUDA-event timings for each launch stage in one call."""
    global _PROFILE_EVENTS
    if _PROFILE_EVENTS is not None:
        raise RuntimeError("nested kernel profiling is not supported")
    _PROFILE_EVENTS = []
    try:
        yield _PROFILE_EVENTS
    finally:
        _PROFILE_EVENTS = None


def _profiled(name, fn):
    if _PROFILE_EVENTS is None:
        return fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    _PROFILE_EVENTS.append((name, start, end))
    return result


def _check_int32_span(shape, strides, label):
    span = sum((size - 1) * stride for size, stride in zip(shape, strides, strict=True))
    if span > MAX_INT32_OFFSET:
        raise ValueError(f"{label} element offset exceeds signed int32 addressing")


if triton is not None:

    @triton.jit
    def _inv_rms(X, INV, N, T: tl.constexpr, D: tl.constexpr,
                 SB: tl.constexpr, ST: tl.constexpr, SD: tl.constexpr,
                 EPS: tl.constexpr, BD: tl.constexpr):
        n = tl.program_id(0)
        b, t = n // T, n % T
        d = tl.arange(0, BD)
        offset = b * SB + t * ST + d * SD
        x = tl.load(X + offset, d < D, 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        tl.store(INV + n, inv)


    @triton.jit
    def _scores(X, DELTA_PTRS, XINV, DINV, SCORES,
                N, T: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                XSB: tl.constexpr, XST: tl.constexpr, XSD: tl.constexpr,
                DSB: tl.constexpr, DST: tl.constexpr, DSD: tl.constexpr,
                BD: tl.constexpr, SQRT_D: tl.constexpr, EPS: tl.constexpr):
        n = tl.program_id(0)
        k = tl.program_id(1)
        b, t = n // T, n % T
        d = tl.arange(0, BD)
        xoff = b * XSB + t * XST + d * XSD
        doff = b * DSB + t * DST + d * DSD
        delta_base = tl.load(DELTA_PTRS + k).to(tl.pointer_type(X.dtype.element_ty))
        x = tl.load(X + xoff, d < D, 0).to(tl.float32)
        delta = tl.load(delta_base + doff, d < D, 0).to(tl.float32)
        inv_x = tl.load(XINV + n)
        inv_delta = tl.rsqrt(tl.sum(delta * delta, 0) / D + EPS)
        q = (x * inv_x).to(X.dtype.element_ty).to(tl.float32)
        key = (delta * inv_delta).to(X.dtype.element_ty).to(tl.float32)
        score = tl.sum(q * key, 0) / SQRT_D
        tl.store(DINV + n * K + k, inv_delta)
        tl.store(SCORES + n * K + k, score)


    @triton.jit
    def _softmax(SCORES, PROBS, N, K: tl.constexpr,
                 BK: tl.constexpr):
        n = tl.program_id(0)
        k = tl.arange(0, BK)
        score = tl.load(SCORES + n * K + k, k < K, other=-float("inf"))
        p = tl.softmax(score, 0)
        tl.store(PROBS + n * K + k, p, k < K)


    @triton.jit
    def _mix(DELTA_PTRS, PROBS, OUT,
             N, T: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
             DSB: tl.constexpr, DST: tl.constexpr, DSD: tl.constexpr,
             BD: tl.constexpr, BK: tl.constexpr):
        n = tl.program_id(0)
        tile_d = tl.program_id(1)
        b, t = n // T, n % T
        k = tl.arange(0, BK)
        d = tile_d * BD + tl.arange(0, BD)
        p = tl.load(PROBS + n * K + k, k < K, 0).to(OUT.dtype.element_ty).to(tl.float32)
        bases = tl.load(DELTA_PTRS + k, k < K, 0).to(tl.pointer_type(OUT.dtype.element_ty))
        offsets = b * DSB + t * DST + d * DSD
        values = tl.load(bases[:, None] + offsets[None, :],
                         (k[:, None] < K) & (d[None, :] < D), 0).to(tl.float32)
        out = tl.sum(p[:, None] * values, 0)
        tl.store(OUT + n * D + d, out, d < D)


    @triton.jit
    def _grad_p(G, DELTA_PTRS, GP,
                N, T: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                DSB: tl.constexpr, DST: tl.constexpr, DSD: tl.constexpr,
                BD: tl.constexpr):
        n = tl.program_id(0)
        k = tl.program_id(1)
        b, t = n // T, n % T
        d = tl.arange(0, BD)
        # G is flattened to [B*T,D], so use n (not t) for batches after 0.
        goff = n * D + d
        doff = b * DSB + t * DST + d * DSD
        delta_base = tl.load(DELTA_PTRS + k).to(tl.pointer_type(G.dtype.element_ty))
        g = tl.load(G + goff, d < D, 0).to(tl.float32)
        delta = tl.load(delta_base + doff, d < D, 0).to(tl.float32)
        tl.store(GP + n * K + k, tl.sum(g * delta, 0))


    @triton.jit
    def _grad_scores(PROBS, GP, GS,
                     N, K: tl.constexpr, BK: tl.constexpr):
        n = tl.program_id(0)
        k = tl.arange(0, BK)
        p = tl.load(PROBS + n * K + k, k < K, 0)
        gp = tl.load(GP + n * K + k, k < K, 0)
        center = tl.sum(p * gp, 0)
        tl.store(GS + n * K + k, p * (gp - center), k < K)


    @triton.jit
    def _grad_delta(X, G, DELTA_PTRS, GRAD_PTRS, XINV, DINV, PROBS, GS,
                    N, T: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                    XSB: tl.constexpr, XST: tl.constexpr, XSD: tl.constexpr,
                    DSB: tl.constexpr, DST: tl.constexpr, DSD: tl.constexpr,
                    BD: tl.constexpr, SQRT_D: tl.constexpr):
        n = tl.program_id(0)
        k = tl.program_id(1)
        b, t = n // T, n % T
        d = tl.arange(0, BD)
        xoff = b * XSB + t * XST + d * XSD
        # G is flattened to [B*T,D]; this must include the batch in n.
        goff = n * D + d
        doff = b * DSB + t * DST + d * DSD
        delta_base = tl.load(DELTA_PTRS + k).to(tl.pointer_type(X.dtype.element_ty))
        grad_base = tl.load(GRAD_PTRS + k).to(tl.pointer_type(X.dtype.element_ty))
        x = tl.load(X + xoff, d < D, 0).to(tl.float32)
        g = tl.load(G + goff, d < D, 0).to(tl.float32)
        delta = tl.load(delta_base + doff, d < D, 0).to(tl.float32)
        inv_x = tl.load(XINV + n)
        inv_delta = tl.load(DINV + n * K + k)
        q = (x * inv_x).to(X.dtype.element_ty).to(tl.float32)
        gs = tl.load(GS + n * K + k)
        p = tl.load(PROBS + n * K + k).to(X.dtype.element_ty).to(tl.float32)
        grad_key = (gs / SQRT_D) * q
        correction = tl.sum(delta * grad_key, 0) / D
        grad_norm = inv_delta * grad_key - delta * (inv_delta * inv_delta * inv_delta) * correction
        grad_direct = p * g
        tl.store(grad_base + n * D + d, grad_direct + grad_norm, d < D)


    @triton.jit
    def _grad_x(X, DELTA_PTRS, XINV, DINV, GS, GX,
                N, T: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                XSB: tl.constexpr, XST: tl.constexpr, XSD: tl.constexpr,
                DSB: tl.constexpr, DST: tl.constexpr, DSD: tl.constexpr,
                BD: tl.constexpr, SQRT_D: tl.constexpr):
        n = tl.program_id(0)
        b, t = n // T, n % T
        d = tl.arange(0, BD)
        xoff = b * XSB + t * XST + d * XSD
        x = tl.load(X + xoff, d < D, 0).to(tl.float32)
        inv_x = tl.load(XINV + n)
        grad_q = tl.full((BD,), 0, tl.float32)
        for k in tl.static_range(K):
            base = tl.load(DELTA_PTRS + k).to(tl.pointer_type(X.dtype.element_ty))
            doff = b * DSB + t * DST + d * DSD
            delta = tl.load(base + doff, d < D, 0).to(tl.float32)
            inv_delta = tl.load(DINV + n * K + k)
            key = (delta * inv_delta).to(X.dtype.element_ty).to(tl.float32)
            gs = tl.load(GS + n * K + k)
            grad_q += (gs / SQRT_D) * key
        correction = tl.sum(x * grad_q, 0) / D
        grad_x = inv_x * grad_q - x * (inv_x * inv_x * inv_x) * correction
        tl.store(GX + n * D + d, grad_x, d < D)


class _FusedMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, *deltas: torch.Tensor):
        if triton is None:
            raise RuntimeError("Triton is required for fused_lattn_mix on CUDA")
        if not deltas:
            return x.clone()
        if x.device.type != "cuda" or any(delta.device != x.device for delta in deltas):
            raise ValueError("fused_lattn_mix requires CUDA tensors on one device")
        if x.dtype not in (torch.float32, torch.bfloat16) or any(d.dtype != x.dtype for d in deltas):
            raise TypeError("prototype supports matching fp32 or bf16 inputs only")
        if x.ndim != 3 or any(d.shape != x.shape for d in deltas):
            raise ValueError("expected x and every delta to have shape [B,T,D]")
        if any(size < 1 for size in x.shape):
            raise ValueError("batch, sequence length, and width must be positive")
        if x.stride(-1) != 1 or any(d.stride(-1) != 1 for d in deltas):
            raise ValueError("last dimension must be contiguous")
        if len({d.stride() for d in deltas}) != 1:
            raise ValueError("all deltas must have matching strides")
        b, t, d = x.shape
        k, n = len(deltas), b * t
        xsb, xst, xsd = x.stride()
        dsb, dst, dsd = deltas[0].stride()
        xf = x
        if d > MAX_D:
            raise ValueError(f"D={d} exceeds the single-block limit of {MAX_D}")
        _check_int32_span(x.shape, x.stride(), "x")
        _check_int32_span(deltas[0].shape, deltas[0].stride(), "delta")
        if n * d - 1 > MAX_INT32_OFFSET:
            raise ValueError("flattened output offset exceeds signed int32 addressing")
        delta_ptrs = _profiled(
            "forward.pointer_table",
            lambda: torch.tensor([v.data_ptr() for v in deltas], dtype=torch.int64, device=x.device),
        )
        x_inv = torch.empty((n,), device=x.device, dtype=torch.float32)
        d_inv = torch.empty((n, k), device=x.device, dtype=torch.float32)
        scores = torch.empty((n, k), device=x.device, dtype=torch.float32)
        probs = torch.empty_like(scores)
        out = torch.empty((n, d), device=x.device, dtype=x.dtype)
        bd, bk = triton.next_power_of_2(d), triton.next_power_of_2(k)
        _profiled("forward.inv_rms", lambda: _inv_rms[(n,)](
            xf, x_inv, n, t, d, xsb, xst, xsd, eps, bd, num_warps=8))
        _profiled("forward.scores", lambda: _scores[(n, k)](
            xf, delta_ptrs, x_inv, d_inv, scores, n, t, k, d,
            xsb, xst, xsd, dsb, dst, dsd, bd, math.sqrt(d), eps, num_warps=8))
        _profiled("forward.softmax", lambda: _softmax[(n,)](
            scores, probs, n, k, bk, num_warps=4))
        _profiled("forward.mix", lambda: _mix[(n, triton.cdiv(d, 128))](
            delta_ptrs, probs, out, n, t, k, d, dsb, dst, dsd, 128, bk, num_warps=4))
        ctx.save_for_backward(x, *deltas, x_inv, d_inv, probs, delta_ptrs)
        ctx.k = k
        ctx.shape = (b, t, d)
        ctx.strides = ((xsb, xst, xsd), (dsb, dst, dsd))
        ctx.eps = float(eps)
        return out.view(b, t, d)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        k = ctx.k
        x, deltas = saved[0], saved[1 : 1 + k]
        x_inv, d_inv, probs, delta_ptrs = saved[1 + k :]
        b, t, d = ctx.shape
        (xsb, xst, xsd), (dsb, dst, dsd) = ctx.strides
        n = b * t
        grad_out = grad_out.contiguous().view(n, d)
        grad_ptrs = [torch.empty((n, d), device=x.device, dtype=x.dtype) for _ in range(k)]
        grad_ptr_table = _profiled(
            "backward.pointer_table",
            lambda: torch.tensor([v.data_ptr() for v in grad_ptrs], dtype=torch.int64, device=x.device),
        )
        gp = torch.empty((n, k), device=x.device, dtype=torch.float32)
        gs = torch.empty_like(gp)
        grad_x = torch.empty((n, d), device=x.device, dtype=x.dtype)
        bd, bk = triton.next_power_of_2(d), triton.next_power_of_2(k)
        _profiled("backward.grad_p", lambda: _grad_p[(n, k)](
            grad_out, delta_ptrs, gp, n, t, k, d, dsb, dst, dsd, bd, num_warps=8))
        _profiled("backward.grad_scores", lambda: _grad_scores[(n,)](
            probs, gp, gs, n, k, bk, num_warps=4))
        _profiled("backward.grad_delta", lambda: _grad_delta[(n, k)](
            x, grad_out, delta_ptrs, grad_ptr_table, x_inv, d_inv,
            probs, gs, n, t, k, d, xsb, xst, xsd,
            dsb, dst, dsd, bd, math.sqrt(d), num_warps=8))
        _profiled("backward.grad_x", lambda: _grad_x[(n,)](
            x, delta_ptrs, x_inv, d_inv, gs, grad_x, n, t, k, d,
            xsb, xst, xsd, dsb, dst, dsd, bd, math.sqrt(d), num_warps=8))
        return (grad_x.view(b, t, d), None, *(g.view(b, t, d) for g in grad_ptrs))


def fused_lattn_mix(
    x: torch.Tensor,
    deltas: Sequence[torch.Tensor] | torch.Tensor,
    *,
    n_heads: int,
    per_slice_norm: bool,
    eps: float,
) -> torch.Tensor:
    """Mix deltas without stacking them into a depth-major activation tensor.

    Supports the production single-head, full-width normalization path only.
    Each delta is passed as a separate autograd input; the Triton kernels use
    a small device-side pointer table to read inputs and write their gradients.
    Width is limited to 4096 (one block), and computed element offsets must fit
    signed int32. ``n_heads`` and ``per_slice_norm`` are required to make the
    supported architecture explicit at the call site.
    """
    if n_heads != 1 or per_slice_norm:
        raise NotImplementedError("prototype supports the production one-head norm path only")
    if eps is None:
        raise ValueError("eps must be resolved from the pinned reference before calling")
    values = (deltas,) if isinstance(deltas, torch.Tensor) else tuple(deltas)
    if not values:
        return x.clone()
    return _FusedMix.apply(x, eps, *values)
