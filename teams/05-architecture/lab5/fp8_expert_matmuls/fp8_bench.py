"""bf16 against fp8 for the expert matmuls (Team 5, Lab 5 design task 8).

Arms, for one expert linear y = x @ W.T (x: [M, d_in] tokens routed to the expert, W: [d_out, d_in]):

  bf16            torch.mm / F.linear in bf16 (cuBLAS).
  fp8_tensor      e4m3, one scale per tensor (torch._scaled_mm; torchao Float8Linear "tensorwise").
  fp8_row         e4m3, one scale per row of each operand along the contraction (torchao "rowwise").
  fp8_block       e4m3, DeepSeek-V3 blocks: 1x128 tiles for activations and gradients, 128x128 blocks for
                  weights (torchao.prototype.blockwise_fp8_training: Triton quantizers, cuBLAS GEMM).
  fp8_block_triton  the same, with torchao's Triton GEMM instead of cuBLAS.

Three measurements (rows of the JSONL output, field "level"):

  gemm      one GEMM with operands already quantized: forward (x W^T), input gradient (dY W) and weight
            gradient (dY^T x, the contraction runs over the M tokens). Time only; the pure speed ceiling.
  linear    one training step of the linear: forward + backward with every quantize, transpose and scale
            included, as a trainer would run it. This decides where fp8 wins.
  numerics  error of y, dx and dW against an fp32 reference computed from the same bf16 inputs (TF32 off).

The reference quantizers below run on any device (CPU tests use them); the GPU arms use torchao's kernels.
Run on one cloud GPU with FP8 tensor cores:

  python fp8_bench.py --out raw/class-a-run.jsonl     # full sweep
  python fp8_bench.py --out raw/smoke.jsonl --smoke    # two shapes, a few seconds
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F

from fp8_diagnostics import public_diagnostic

E4M3 = torch.float8_e4m3fn
E5M2 = torch.float8_e5m2
FP8_MAX = float(torch.finfo(E4M3).max)  # 448
EPS = 1e-12
BLOCK = 128

# --------------------------------------------------------------------------------------------------------------
# Shapes. (d, h): model width and expert width. Each expert has an up-type linear d -> h (gate and up have the
# same shape) and a down linear h -> d. Published configs (config.json on the Hugging Face Hub, read 28 Nov 2026) and
# Team 5's two design proposals (#906); pass --shapes to add more.
# --------------------------------------------------------------------------------------------------------------
REFERENCE_SHAPES = {  # ordered by expert width, then model width
    "T2-dryrun2": (512, 768),          # teams/05-architecture/configs/arms/t2.yaml (dry run 2 model)
    "Qwen3-30B-A3B": (2048, 768),      # Qwen/Qwen3-30B-A3B: hidden 2048, moe_intermediate 768, 128 experts, top-8
    # Team 5's design proposals for TSAI's review (#906, 28 Nov; provisional):
    "A1-design": (3072, 768),          # design A1: 32 layers, d 3072, 128 experts, top-8, expert width 768
    "B3-design": (4096, 768),          # design B3: 40 layers, d 4096, 256 experts, top-6, expert width 768
    "MiniMax-M2": (3072, 1536),        # MiniMaxAI/MiniMax-M2: hidden 3072, expert 1536, 256 experts, top-8
    "Qwen3-235B-A22B": (4096, 1536),   # Qwen/Qwen3-235B-A22B: hidden 4096, moe_intermediate 1536, 128, top-8
    "DeepSeek-V3": (7168, 2048),       # deepseek-ai/DeepSeek-V3: hidden 7168, moe_intermediate 2048, 256, top-8
}
# Tokens per expert per GEMM call. Multiples of 128 (the blockwise weight gradient contracts over M in 1x128
# tiles; routed counts are padded up to 128 in practice).
M_SWEEP = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
# The current Team 5 trainer (harness/week2/model.py, MoE.forward) runs every expert on every token: gate and up
# are one [T, 512] x [512, 16 * 768] product each, with T = 2,048 tokens per micro-batch in dry run 2.
DENSE_FASTPATH = {"name": "T2-dense-fastpath", "d_in": 512, "d_out": 16 * 768, "M": [2048, 16384]}
NUMERICS_M = 2048
DISTRIBUTIONS = ("gauss", "outlier", "rowscale")


# --------------------------------------------------------------------------------------------------------------
# Reference quantizers (dequantization scale convention: x ~= q.float() * s).
# --------------------------------------------------------------------------------------------------------------
def _fmax(dtype) -> float:
    return float(torch.finfo(dtype).max)  # e4m3fn 448, e5m2 57344


def _cast(x: torch.Tensor, s: torch.Tensor, dtype=E4M3) -> torch.Tensor:
    return (x.float() / s).clamp(-_fmax(dtype), _fmax(dtype)).to(dtype)


def quant_tensorwise(x: torch.Tensor, dtype=E4M3):
    """One scale for the whole tensor. Returns (q, s) with s a 0-d fp32 tensor."""
    s = x.abs().amax().float().clamp(min=EPS) / _fmax(dtype)
    return _cast(x, s, dtype), s


def quant_rowwise(x: torch.Tensor, dtype=E4M3, pow2: bool = False):
    """One scale per row (along the last dim, the contraction dim). Returns (q, s) with s [rows, 1].

    pow2: as torchao's rowwise recipe (round_scales_to_power_of_2): the multiplier fp8_max / amax is rounded
    down to a power of 2 (torchao 0.18 float8/float8_utils.py, amax_to_scale), so s = 1 / that multiplier.
    """
    amax = x.abs().amax(dim=-1, keepdim=True).double().clamp(min=EPS)
    if pow2:
        mult = (_fmax(dtype) / amax).float()
        s = 1.0 / torch.exp2(torch.floor(torch.log2(mult)))
    else:
        s = (amax / _fmax(dtype)).float()
    return _cast(x, s, dtype), s


def quant_1x128(x: torch.Tensor, dtype=E4M3):
    """1 x 128 tiles along the last dim (activations, gradients). Returns (q, s) with s [rows, cols / 128]."""
    m, k = x.shape
    if k % BLOCK:
        raise ValueError(f"last dim {k} is not a multiple of {BLOCK}")
    xv = x.float().reshape(m, k // BLOCK, BLOCK)
    s = xv.abs().amax(dim=-1).clamp(min=EPS) / _fmax(dtype)
    q = (xv / s[..., None]).clamp(-_fmax(dtype), _fmax(dtype)).to(dtype).reshape(m, k)
    return q, s


def quant_128x128(w: torch.Tensor, dtype=E4M3):
    """128 x 128 blocks (weights). Returns (q, s) with s [rows / 128, cols / 128]."""
    n, k = w.shape
    if n % BLOCK or k % BLOCK:
        raise ValueError(f"shape {tuple(w.shape)} is not a multiple of {BLOCK} in both dims")
    wv = w.float().reshape(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    s = wv.abs().amax(dim=(1, 3)).clamp(min=EPS) / _fmax(dtype)
    q = (wv / s[:, None, :, None]).clamp(-_fmax(dtype), _fmax(dtype)).to(dtype).reshape(n, k)
    return q, s


def dequant(q: torch.Tensor, s: torch.Tensor, kind: str) -> torch.Tensor:
    """Inverse of the quantizers above (fp32)."""
    qf = q.float()
    if kind in ("tensor", "row"):
        return qf * s
    if kind == "1x128":
        m, k = q.shape
        return (qf.reshape(m, k // BLOCK, BLOCK) * s[..., None]).reshape(m, k)
    if kind == "128x128":
        n, k = q.shape
        return (qf.reshape(n // BLOCK, BLOCK, k // BLOCK, BLOCK) * s[:, None, :, None]).reshape(n, k)
    raise ValueError(kind)


QUANT = {"tensor": quant_tensorwise, "row": quant_rowwise, "1x128": quant_1x128, "128x128": quant_128x128}


def emulated_gemm(a: torch.Tensor, bt: torch.Tensor, kind_a: str, kind_b: str, dtype_a=E4M3,
                  dtype_b=E4M3, pow2: bool = False) -> torch.Tensor:
    """C = A @ Bt.T with both operands quantized as fp8 and the product taken in fp32.

    This is the exact value an fp8 GEMM with fp32 accumulation computes (up to summation order). Hardware
    "fast accumulation" on supported GPUs can add error on top of this; the GPU numerics rows measure that.
    pow2 rounds row scales to powers of 2 (only used with kind "row").
    """
    qa, sa = quant_rowwise(a, dtype_a, pow2) if kind_a == "row" else QUANT[kind_a](a, dtype_a)
    qb, sb = quant_rowwise(bt, dtype_b, pow2) if kind_b == "row" else QUANT[kind_b](bt, dtype_b)
    return dequant(qa, sa, kind_a) @ dequant(qb, sb, kind_b).T


def recipe_pow2(arm: str) -> bool:
    """torchao's rowwise recipe rounds its scales to powers of 2; the others use exact amax scales."""
    return arm == "fp8_row"


def recipe_dtypes(arm: str, role: str):
    """fp8 formats of (A, Bt) for each role, as the GPU arms use them.

    torchao's "tensorwise" recipe (Float8LinearConfig() defaults, torchao 0.18 float8/config.py) casts the
    output gradient to e5m2 and everything else to e4m3: so dY in dgrad and dY.T in wgrad are e5m2. Its
    "rowwise" recipe and the blockwise recipe use e4m3 everywhere.
    """
    if arm == "fp8_tensor" and role in ("dgrad", "wgrad"):
        return E5M2, E4M3
    return E4M3, E4M3


def recipe_kinds(arm: str, role: str):
    """Quantization of (A, Bt) for each GEMM role, with A [m, k] and Bt [n, k] both contracting over k.

    fwd   : A = x [M, d_in],      Bt = W [d_out, d_in]
    dgrad : A = dY [M, d_out],    Bt = W.T [d_in, d_out]
    wgrad : A = dY.T [d_out, M],  Bt = x.T [d_in, M]       (contraction over the M tokens)
    DeepSeek-V3: weights in 128x128 blocks (one quantized copy serves fwd and dgrad), activations and
    gradients in 1x128 tiles along the contraction; in wgrad both operands are activations.
    """
    if arm == "fp8_tensor":
        return "tensor", "tensor"
    if arm == "fp8_row":
        return "row", "row"
    if arm in ("fp8_block", "fp8_block_triton"):
        return ("1x128", "1x128") if role == "wgrad" else ("1x128", "128x128")
    raise ValueError(arm)


def gemm_operands(role: str, x: torch.Tensor, w: torch.Tensor, g: torch.Tensor):
    """(A, Bt) in the [m, k] / [n, k] convention for each role (see recipe_kinds)."""
    if role == "fwd":
        return x, w
    if role == "dgrad":
        return g, w.t().contiguous()
    if role == "wgrad":
        return g.t().contiguous(), x.t().contiguous()
    raise ValueError(role)


def make_inputs(m: int, d_in: int, d_out: int, dist: str, seed: int, device, dtype=torch.bfloat16):
    """x [m, d_in], W [d_out, d_in], dY [m, d_out].

    gauss    : x, dY ~ N(0, 1); W ~ N(0, 1/d_in).
    outlier  : as gauss, plus 1% of the d_in channels of x scaled by 30 (activation outlier channels).
    rowscale : as gauss, each token row of x and of dY scaled by 2^u, u ~ U(-8, 8): tokens whose magnitudes
               differ by up to 2^16 (gradients of scored and nearly-unscored tokens, for example).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, d_in, generator=gen)
    w = torch.randn(d_out, d_in, generator=gen) / math.sqrt(d_in)
    g = torch.randn(m, d_out, generator=gen)
    if dist == "outlier":
        n_out = max(1, d_in // 100)
        idx = torch.randperm(d_in, generator=gen)[:n_out]
        x[:, idx] *= 30.0
    elif dist == "rowscale":
        x *= torch.exp2(torch.empty(m, 1).uniform_(-8, 8, generator=gen))
        g *= torch.exp2(torch.empty(m, 1).uniform_(-8, 8, generator=gen))
    elif dist != "gauss":
        raise ValueError(dist)
    return x.to(device, dtype), w.to(device, dtype), g.to(device, dtype)


def rel_fro(y: torch.Tensor, ref: torch.Tensor) -> float:
    ref = ref.double()
    return float((y.double() - ref).norm() / ref.norm().clamp(min=1e-300))


def max_abs_rel(y: torch.Tensor, ref: torch.Tensor) -> float:
    """Largest absolute error, divided by the largest |ref| entry."""
    ref = ref.double()
    return float((y.double() - ref).abs().max() / ref.abs().max().clamp(min=1e-300))


def worst_row_rel(y: torch.Tensor, ref: torch.Tensor) -> float:
    """Largest row-relative error ||y_i - ref_i|| / ||ref_i|| over the rows (tokens, for y and dx).

    The whole-tensor error is dominated by the largest rows; this one sees a small token losing its precision.
    """
    ref = ref.double()
    return float(((y.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-300)).max())


WIN = 1.05  # a speedup counts as a win only above this (single-GPU timings move by a few % run to run)


def crossover_m(points, threshold: float = WIN):
    """points: [(M, speedup)]. Smallest M from which fp8 is faster than `threshold` at that M and at every
    larger M measured.

    Returns None when the largest M measured is not above the threshold. Robust to one noisy win at a small M.
    """
    pts = sorted(points)
    best = None
    for m, s in reversed(pts):
        if s is None or s <= threshold:
            break
        best = m
    return best


# --------------------------------------------------------------------------------------------------------------
# GPU timing.
# --------------------------------------------------------------------------------------------------------------
def time_cuda(fn, *, trials: int = 7, target_ms: float = 4.0, warmup: int = 3):
    """Median, min and max milliseconds per call of fn over `trials` trials.

    Each trial times a loop of n calls between two CUDA events, with n chosen so a trial lasts about target_ms
    (single small GEMMs take microseconds, below the event resolution). The loop includes any CPU launch gaps,
    as an eager trainer would see them. Operands stay the same, so they can sit in L2 for small shapes.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    one = max(start.elapsed_time(end), 1e-3)
    n = max(1, min(2000, int(target_ms / one)))
    per_call = []
    for _ in range(trials):
        start.record()
        for _ in range(n):
            fn()
        end.record()
        torch.cuda.synchronize()
        per_call.append(start.elapsed_time(end) / n)
    return statistics.median(per_call), min(per_call), max(per_call), n


def capture(fn, calls: int):
    """(graph, last_output, None): `calls` calls of fn captured in one CUDA graph; or (None, None, error).

    last_output is what the last captured call returned; every replay writes into that same tensor.

    fn first runs 3 times on a side stream, the warm-up CUDA graphs need. A module whose parameters were
    already used eagerly cannot be captured (its AccumulateGrad holds a stale stream), so the linear level
    captures a fresh copy of each module. A CUDA graph does not keep the tensors it reads alive: the caller
    must hold fn (and everything fn closes over) until the last replay.
    """
    try:
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        last = None
        with torch.cuda.graph(graph):
            for _ in range(calls):
                last = fn()
        graph.replay()
        torch.cuda.synchronize()
        return graph, last, None
    except Exception as e:  # noqa: BLE001
        torch.cuda.synchronize()
        return None, None, f"{type(e).__name__}: {str(e)[:200]}"


def interleaved_rounds(graphs: dict, calls: int, rounds: int, reps: int = 3) -> dict:
    """{key: [ms per call, one value per round]}.

    Each round replays every captured graph in turn (the order rotates each round), `reps` times, and keeps
    the median. Replay launches every kernel from the GPU side, so the time has no host launch gaps but does
    include the GPU's own gaps between kernels; every arm, bf16 included, is timed this same way, and a slow
    stretch of the GPU (clocks, temperature) lands on all arms of a round alike.
    """
    keys = list(graphs)
    out = {k: [] for k in keys}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for r in range(rounds):
        order = keys[r % len(keys):] + keys[:r % len(keys)] if keys else []
        for k in order:
            times = []
            for _ in range(reps):
                start.record()
                graphs[k].replay()
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end) / calls)
            out[k].append(statistics.median(times))
    return out


def _replay_ms(graph, calls: int, reps: int = 3) -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / calls)
    return statistics.median(times)


def rotating_rounds(makers: dict, calls: int, rounds: int, check=None):
    """({key: [ms per call, one per round]}, {key: error}, {key: check value}) with one CUDA graph alive at a time.

    makers[key]() builds a fresh callable (and anything it needs). Each round, for every key in turn (the order
    rotates each round): build, capture, replay 3 times (median), drop. Same timing as interleaved_rounds, but no
    two graphs are ever alive together (holding several at once crashed one shape with an illegal address).
    check(key, fn, last_output) runs in the last round, before the graph is dropped.
    """
    keys = list(makers)
    out, errs, checks = {k: [] for k in keys}, {}, {}
    for r in range(rounds):
        order = keys[r % len(keys):] + keys[:r % len(keys)] if keys else []
        for k in order:
            if k in errs:
                continue
            fn = makers[k]()
            graph, last, err = capture(fn, calls)
            if graph is None:
                errs[k] = err
                continue
            out[k].append(_replay_ms(graph, calls))
            if check is not None and r == rounds - 1:
                checks[k] = check(k, fn, last)
            del graph, last, fn
    return {k: v for k, v in out.items() if v and k not in errs}, errs, checks


def graph_fields(rounds_ms, flop):
    """Row fields from the per-round times of one arm."""
    med = statistics.median(rounds_ms)
    return {"gpu_ms": med, "gpu_ms_rounds": rounds_ms, "gpu_ms_source": "cuda_graph",
            "gpu_tflops": flop / (med * 1e-3) / 1e12}


def kernel_ms(fn, calls: int = 10):
    """(ms, kernels) per call: the summed duration of the GPU kernels and copies one call launches.

    Read from torch.profiler (CUPTI). It leaves out the host launch gaps and also the GPU's gaps between
    kernels, so it is a lower bound that favours arms with many small kernels; it is used only for kernel
    counts and as a fallback when a CUDA graph cannot be captured.
    """
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    total_us = sum(e.time_range.elapsed_us() for e in events)
    if not events or total_us <= 0:
        return None, 0
    return total_us / calls / 1000.0, len(events) / calls


def peak_mb(fn) -> float:
    """Extra memory (MB) one call of fn allocates at its peak, above what was allocated before it."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


# --------------------------------------------------------------------------------------------------------------
# GEMM level: operands prepared once, then only the GEMM is timed.
# --------------------------------------------------------------------------------------------------------------
def gemm_calls(arm: str, role: str, a: torch.Tensor, bt: torch.Tensor, fast_accum: bool):
    """A zero-argument callable that runs the GEMM C[m, n] = A @ Bt.T for one arm, operands pre-quantized."""
    if arm == "bf16":
        b = bt.t()
        return lambda: torch.mm(a, b)
    if arm in ("fp8_tensor", "fp8_row"):
        (ka, kb), (da, db) = recipe_kinds(arm, role), recipe_dtypes(arm, role)
        qa, sa = QUANT[ka](a, da)
        qb, sb = QUANT[kb](bt, db)
        if arm == "fp8_row":
            sb = sb.t().contiguous()  # [1, n]
        b8 = qb.t()
        return lambda: torch._scaled_mm(qa, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16,
                                        use_fast_accum=fast_accum)
    if arm in ("fp8_block", "fp8_block_triton"):
        from torchao.prototype.blockwise_fp8_training import kernels as K
        from torchao.prototype.blockwise_fp8_training.linear import _run_blockwise_mm

        use_triton = arm == "fp8_block_triton"
        if role == "wgrad":
            # a = dY.T [d_out, M] row-major, quantized 1x128 along M; b = x [M, d_in] column-major with 128x1
            # groups along M (torchao's act_quant_rhs on x, which is bt.T).
            qa, sa = K.triton_fp8_blockwise_act_quant_lhs(a.contiguous(), BLOCK)
            qb, sb = K.triton_fp8_blockwise_act_quant_rhs(bt.t().contiguous(), BLOCK)
            kern = K.triton_fp8_gemm_1x128_128x1
            kw = dict(scale_a=sa, scale_recipe_a=K.BLOCKWISE_1X128_SCALING_TYPE, scale_b=sb.transpose(-1, -2),
                      scale_recipe_b=K.BLOCKWISE_1X128_SCALING_TYPE, triton_scale_b=sb)
        else:
            qa, sa = K.triton_fp8_blockwise_act_quant_lhs(a.contiguous(), BLOCK)
            # Bt [n, k] row-major -> quantize Bt.T [k, n] as the column-major RHS with 128x128 blocks.
            qb, sb = K.triton_fp8_blockwise_weight_quant_transposed_rhs(bt.contiguous(), block_size=BLOCK)
            kern = K.triton_fp8_gemm_1x128_128x128
            kw = dict(scale_a=sa, scale_recipe_a=K.BLOCKWISE_1X128_SCALING_TYPE, scale_b=sb,
                      scale_recipe_b=K.BLOCKWISE_128X128_SCALING_TYPE)
        return lambda: _run_blockwise_mm(use_triton=use_triton, triton_kernel=kern, mat_a=qa, mat_b=qb,
                                         out_dtype=torch.bfloat16, **kw)
    raise ValueError(arm)


# --------------------------------------------------------------------------------------------------------------
# Linear level: forward + backward of one expert linear, every cast included.
# --------------------------------------------------------------------------------------------------------------
class _BlockwiseLinear(torch.nn.Module):
    """torchao's fp8_blockwise_mm (the DeepSeek-V3 recipe) without Float8BlockwiseLinear's hardware assertion."""

    def __init__(self, weight: torch.nn.Parameter, use_triton: bool):
        super().__init__()
        self.weight = weight
        self.use_triton = use_triton

    def forward(self, x):
        from torchao.prototype.blockwise_fp8_training.linear import fp8_blockwise_mm

        return fp8_blockwise_mm.apply(x, self.weight, BLOCK, torch.bfloat16, self.use_triton)


COMPILE_MODES = ("auto", "dynamic", "static", "none")


def build_linear(arm: str, w: torch.Tensor, compile_mode: str = "dynamic"):
    """(module, compile mode or False). The module's weight is a bf16 Parameter equal to w.

    compile_mode for torchao's Float8Linear (the other arms are never compiled):
      auto    torch.compile default: static first, then only the dims that change (M) become dynamic.
      dynamic torch.compile(dynamic=True): every dim symbolic.
      static  torch.compile(dynamic=False): one compile per shape and M.
      none    eager.
    """
    lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
    with torch.no_grad():
        lin.weight.copy_(w)
    if arm == "bf16":
        return lin, False
    if arm in ("fp8_tensor", "fp8_row"):
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        recipe = "tensorwise" if arm == "fp8_tensor" else "rowwise"
        mod = convert_to_float8_training(torch.nn.Sequential(lin), config=Float8LinearConfig.from_recipe_name(recipe))
        if compile_mode == "none":
            return mod, False
        # torchao's float8 casts are meant to be fused by torch.compile.
        dyn = {"auto": None, "dynamic": True, "static": False}[compile_mode]
        return torch.compile(mod, dynamic=dyn), compile_mode
    if arm in ("fp8_block", "fp8_block_triton"):
        return _BlockwiseLinear(lin.weight, use_triton=arm == "fp8_block_triton"), False
    raise ValueError(arm)


def linear_step(mod, x: torch.Tensor, g: torch.Tensor):
    """One forward + backward. Returns a callable and the dict where each call leaves y, dx and dW.

    The gradients come from torch.autograd.grad (the same kernels as .backward(), without accumulating into
    .grad between calls).
    """
    weight = next(mod.parameters())
    state = {}

    def step():
        xi = x.detach().requires_grad_(True)
        y = mod(xi)
        dx, dw = torch.autograd.grad(y, (xi, weight), g)
        state["y"], state["dx"], state["dw"] = y, dx, dw

    return step, state


def _state_relerr(a, b) -> float:
    """Largest relative Frobenius difference of y, dx and dW between two linear-step states."""
    return max(rel_fro(a[k].nan_to_num(), b[k].nan_to_num()) for k in ("y", "dx", "dw"))


def grad_coverage(state) -> dict:
    """TSAI's lab rule 6 (28 Nov): after one forward and backward, each trainable parameter's gradient is
    'covered', 'none' or 'zero'. One expert linear has one trainable parameter, the weight; dx is listed too."""
    out = {}
    for name, key in (("weight", "dw"), ("input", "dx")):
        t = state.get(key)
        out[name] = "none" if t is None else ("zero" if not bool((t != 0).any()) else "covered")
    return out


def all_finite(state) -> bool:
    """True when y, dx and dW of the last step hold no NaN or inf."""
    return all(bool(torch.isfinite(state[k]).all()) for k in ("y", "dx", "dw"))


# --------------------------------------------------------------------------------------------------------------
# Driver.
# --------------------------------------------------------------------------------------------------------------
ARMS = ["bf16", "fp8_tensor", "fp8_row", "fp8_block", "fp8_block_triton"]
ROLES = ["fwd", "dgrad", "wgrad"]


def _sha256(path) -> str:
    import hashlib

    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        return "unavailable"


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(), "fp8_bench_sha256": _sha256(__file__)}
    try:
        import torchao
        info["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        info["torchao"] = f"unavailable: {public_diagnostic(str(e))}"
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        info["triton"] = None
    info["gpu_telemetry"] = gpu_telemetry()
    return info


def gpu_telemetry():
    """Driver, clocks, power and temperature without the device inventory."""
    q = "driver_version,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable: {type(e).__name__}"


def linear_shapes(args):
    """[(shape_name, linear_kind, d_in, d_out, [M...])]."""
    shapes = dict(REFERENCE_SHAPES)
    for spec in args.shapes or []:
        name, d, h = spec.split(":")
        shapes[name] = (int(d), int(h))
    if args.smoke:
        shapes = {"T2-dryrun2": shapes["T2-dryrun2"], "Qwen3-30B-A3B": shapes["Qwen3-30B-A3B"]}
    ms = [256, 2048] if args.smoke else M_SWEEP
    if getattr(args, "ms", None):
        ms = [int(v) for v in args.ms.split(",")]
    out = []
    for name, (d, h) in shapes.items():
        out.append((name, "up", d, h, ms))     # gate and up: d -> h
        out.append((name, "down", h, d, ms))   # down: h -> d
    if not args.smoke:
        fp = DENSE_FASTPATH
        out.append((fp["name"], "gate_up_all_experts", fp["d_in"], fp["d_out"], fp["M"]))
    only = getattr(args, "only", None)
    if only:
        keep = set(only.split(","))
        out = [s for s in out if s[0] in keep]
    return out


def run(args) -> int:
    if not torch.cuda.is_available():
        print("no CUDA device: the GPU arms need one cloud GPU with FP8 support", file=sys.stderr)
        return 2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    env = env_info()
    out = open(args.out, "w")
    t0 = time.time()

    def emit(row):
        for key in ("error", "graph_error", "trace"):
            if key in row:
                row[key] = public_diagnostic(row[key])
        row = {**row, "gpu": "one cloud GPU"}
        out.write(json.dumps(row) + "\n")
        out.flush()

    emit({"level": "env", **env})
    arms = args.arms.split(",") if args.arms else ARMS
    fast_accums = [False, True] if args.fast_accum_both else [False]

    compile_mode = "none" if args.no_compile else args.compile
    # Every Float8Linear shares one forward code object; a high limit keeps Dynamo from silently falling back
    # to eager after 8 recompiles, and a reset per shape keeps a graph compiled for one width from being reused
    # for another.
    torch._dynamo.config.cache_size_limit = 512
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 512
    emit({"level": "config", "compile_mode": compile_mode, "dynamo_reset_per_shape": not args.no_dynamo_reset,
          "arms": arms, "trials": args.trials, "rounds": args.rounds, "graph_calls": args.graph_calls,
          "graph_mode": args.graph_mode,
          "dynamo_cache_size_limit": torch._dynamo.config.cache_size_limit,
          "win_threshold": WIN})

    if args.coverage_only:
        # Lab rule 6 only: one forward + backward per arm, shape and M; no timing.
        for shape_name, kind, d_in, d_out, ms in linear_shapes(args):
            torch._dynamo.reset()
            for m in ms:
                x, w, g = make_inputs(m, d_in, d_out, "gauss", seed=1234, device=dev)
                for arm in arms:
                    row = {"shape": shape_name, "linear": kind, "d_in": d_in, "d_out": d_out, "M": m,
                           "level": "coverage", "arm": arm}
                    try:
                        mod, compiled = build_linear(arm, w, compile_mode)
                        step, st = linear_step(mod, x, g)
                        step()
                        torch.cuda.synchronize()
                        row.update(status="ok", compiled=compiled, grad_coverage=grad_coverage(st),
                                   finite_first=all_finite(st))
                    except Exception as e:  # noqa: BLE001
                        row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
                    emit(row)
            print(f"[{time.time() - t0:7.1f}s] {shape_name} {kind} coverage done", flush=True)
        emit({"level": "env_end", "elapsed_s": time.time() - t0, "gpu_telemetry_end": gpu_telemetry()})
        out.close()
        return 0

    for shape_name, kind, d_in, d_out, ms in linear_shapes(args):
        compiled_mods = {}
        if not args.no_dynamo_reset:
            torch._dynamo.reset()
        for m in ms:
            x, w, g = make_inputs(m, d_in, d_out, "gauss", seed=1234, device=dev)
            base = {"shape": shape_name, "linear": kind, "d_in": d_in, "d_out": d_out, "M": m}
            # GEMM level
            if not args.skip_gemm:
                for role in ROLES:
                    a, bt = gemm_operands(role, x, w, g)
                    mm, kk, nn = a.shape[0], a.shape[1], bt.shape[0]
                    flop = 2.0 * mm * kk * nn
                    rows_g, graphs, keep = {}, {}, {}
                    for arm in arms:
                        for fa in (fast_accums if arm in ("fp8_tensor", "fp8_row") else [False]):
                            row = {**base, "level": "gemm", "role": role, "m": mm, "k": kk, "n": nn,
                                   "arm": arm, "fast_accum": fa}
                            try:
                                fn = gemm_calls(arm, role, a, bt, fa)
                                med, lo, hi, n = time_cuda(fn, trials=args.trials)
                                row.update(status="ok", ms=med, ms_min=lo, ms_max=hi, inner=n,
                                           tflops=flop / (med * 1e-3) / 1e12,
                                           finite=bool(torch.isfinite(fn()).all()))
                                gr = None
                                if args.graph_mode == "alive":
                                    gr, gout, gerr = capture(fn, args.graph_calls)
                                    if gr is not None:
                                        graphs[(arm, fa)] = gr
                                        keep[(arm, fa)] = (fn, gout)  # the graph reads fn's operands: keep them alive
                                    else:
                                        row["graph_error"] = gerr
                                if args.profile_all or (args.graph_mode == "alive" and gr is None):
                                    kms, nk = kernel_ms(fn)
                                    row.update(kernel_ms=kms, kernels=nk)
                            except Exception as e:  # noqa: BLE001
                                row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
                            rows_g[(arm, fa)] = row
                    if args.graph_mode == "alive":
                        timed = interleaved_rounds(graphs, args.graph_calls, args.rounds)
                        checks = {key: rel_fro(keep[key][1], keep[key][0]()) for key in timed}
                    else:
                        del graphs, keep  # rotate: rebuild and capture one arm at a time
                        graphs, keep = {}, {}
                        makers = {key: (lambda key=key: gemm_calls(key[0], role, a, bt, key[1]))
                                  for key, row in rows_g.items() if row.get("status") == "ok"}
                        timed, errs, checks = rotating_rounds(
                            makers, args.graph_calls, args.rounds,
                            check=lambda key, fn, last: rel_fro(last, fn()))
                        for key, e in errs.items():
                            rows_g[key]["graph_error"] = e
                    for key, row in rows_g.items():
                        if key in timed:
                            row.update(graph_fields(timed[key], flop))
                            # Self-check: the replayed graph's output against an eager call on the same operands.
                            row["graph_check_relerr"] = checks.get(key)
                        elif row.get("status") == "ok":
                            if not row.get("kernel_ms"):
                                kms, nk = kernel_ms(gemm_calls(key[0], role, a, bt, key[1]))
                                row.update(kernel_ms=kms, kernels=nk)
                            row.update(gpu_ms=row["kernel_ms"], gpu_ms_source="profiler")
                        emit(row)
                    del graphs, keep
            # Linear level (forward + backward, all casts)
            flop3 = 3 * 2.0 * m * d_in * d_out
            rows_l, graphs, gstates, keep = {}, {}, {}, {}
            for arm in arms:
                row = {**base, "level": "linear", "arm": arm}
                try:
                    if arm not in compiled_mods:
                        compiled_mods[arm] = build_linear(arm, w, compile_mode)
                    mod, compiled = compiled_mods[arm]
                    with torch.no_grad():
                        next(mod.parameters()).copy_(w)
                    step, st = linear_step(mod, x, g)
                    tc = time.time()
                    step()  # first call compiles for the compiled arms
                    torch.cuda.synchronize()
                    first_s = time.time() - tc
                    finite_first = all_finite(st)
                    coverage = grad_coverage(st)
                    med, lo, hi, n = time_cuda(step, trials=args.trials)
                    row.update(finite_first=finite_first, finite_last=all_finite(st), grad_coverage=coverage)
                    row.update(status="ok", compiled=compiled, ms=med, ms_min=lo, ms_max=hi, inner=n,
                               first_call_s=first_s, tflops=flop3 / (med * 1e-3) / 1e12, peak_mb=peak_mb(step))
                    # GPU time: a fresh module, never run eagerly, captured in a CUDA graph.
                    gr = None
                    if args.graph_mode == "alive":
                        gmod, _ = build_linear(arm, w, compile_mode)
                        gstep, gst = linear_step(gmod, x, g)
                        gr, _, gerr = capture(gstep, args.graph_calls)
                        if gr is not None:
                            graphs[arm], gstates[arm] = gr, gst
                            keep[arm] = (gmod, gstep, st)  # the graph reads gmod's weight: keep it alive
                        else:
                            row["graph_error"] = gerr
                    else:
                        keep[arm] = (None, None, st)  # the eager step's outputs, for the self-check
                    if args.profile_all or m == NUMERICS_M or (args.graph_mode == "alive" and gr is None):
                        kms, nk = kernel_ms(step)
                        row.update(kernel_ms=kms, kernels=nk)
                except Exception as e:  # noqa: BLE001
                    row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}",
                               trace=traceback.format_exc()[-800:])
                rows_l[arm] = row
            if args.graph_mode == "alive":
                timed = interleaved_rounds(graphs, args.graph_calls, args.rounds)
                checks = {arm: (all_finite(gstates[arm]), _state_relerr(gstates[arm], keep[arm][2])) for arm in timed}
            else:
                def make(arm):
                    gmod, _ = build_linear(arm, w, compile_mode)  # fresh: never run eagerly
                    gstep, gst = linear_step(gmod, x, g)
                    gstep.keep = (gmod, gst)  # the graph reads gmod's weight: alive as long as gstep
                    return gstep

                def check(arm, gstep, _last):
                    gst = gstep.keep[1]
                    return (all_finite(gst), _state_relerr(gst, keep[arm][2]))

                makers = {arm: (lambda arm=arm: make(arm)) for arm, row in rows_l.items() if row.get("status") == "ok"}
                timed, errs, checks = rotating_rounds(makers, args.graph_calls, args.rounds, check=check)
                for arm, e in errs.items():
                    rows_l[arm]["graph_error"] = e
            for arm, row in rows_l.items():
                if arm in timed:
                    fin, rel = checks.get(arm, (None, None))
                    row.update(graph_fields(timed[arm], flop3), finite_graph=fin)
                    # Self-check: the graph's last y, dx and dW against the eager module's (same weights and inputs).
                    row["graph_check_relerr"] = rel
                elif row.get("status") == "ok":
                    if not row.get("kernel_ms"):
                        mod, _ = compiled_mods[arm]
                        kms, nk = kernel_ms(linear_step(mod, x, g)[0])
                        row.update(kernel_ms=kms, kernels=nk)
                    row.update(gpu_ms=row["kernel_ms"], gpu_ms_source="profiler")
                emit(row)
            del graphs, gstates, keep
            # Numerics at one M per linear shape
            if m == NUMERICS_M and not args.skip_numerics:
                for dist in DISTRIBUTIONS:
                    xn, wn, gn = make_inputs(m, d_in, d_out, dist, seed=4321, device=dev)
                    x32, w32, g32 = xn.float(), wn.float(), gn.float()
                    ref = {"y": x32 @ w32.t(), "dx": g32 @ w32, "dw": g32.t() @ x32}
                    for arm in arms:
                        row = {**base, "level": "numerics", "arm": arm, "dist": dist}
                        try:
                            mod, compiled = compiled_mods.get(arm) or build_linear(arm, wn, compile_mode)
                            with torch.no_grad():
                                next(mod.parameters()).copy_(wn)
                            step, st = linear_step(mod, xn, gn)
                            step()
                            torch.cuda.synchronize()
                            row.update(status="ok", compiled=compiled, finite=all_finite(st))
                            for key in ("y", "dx", "dw"):
                                row[f"relfro_{key}"] = rel_fro(st[key], ref[key])
                                row[f"maxrel_{key}"] = max_abs_rel(st[key], ref[key])
                                if key != "dw":  # rows are tokens
                                    row[f"worstrow_{key}"] = worst_row_rel(st[key], ref[key])
                        except Exception as e:  # noqa: BLE001
                            row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
                        emit(row)
                    # The quantized math without the hardware (fp32 products of dequantized operands).
                    xe, we, ge = xn, wn, gn
                    for arm in ("fp8_tensor", "fp8_row", "fp8_block"):
                        row = {**base, "level": "numerics", "arm": arm + "_emulated", "dist": dist, "status": "ok"}
                        try:
                            for key, role in (("y", "fwd"), ("dx", "dgrad"), ("dw", "wgrad")):
                                a, bt = gemm_operands(role, xe, we, ge)
                                ka, kb = recipe_kinds(arm, role)
                                val = emulated_gemm(a, bt, ka, kb, *recipe_dtypes(arm, role), pow2=recipe_pow2(arm))
                                row[f"relfro_{key}"] = rel_fro(val, ref[key])
                                row[f"maxrel_{key}"] = max_abs_rel(val, ref[key])
                                if key != "dw":
                                    row[f"worstrow_{key}"] = worst_row_rel(val, ref[key])
                        except Exception as e:  # noqa: BLE001
                            row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
                        emit(row)
            del x, w, g
            torch.cuda.empty_cache()
        print(f"[{time.time() - t0:7.1f}s] {shape_name} {kind} done", flush=True)
    emit({"level": "env_end", "elapsed_s": time.time() - t0, "gpu_telemetry_end": gpu_telemetry()})
    out.close()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="JSONL output path")
    p.add_argument("--smoke", action="store_true", help="two shapes, M in {256, 2048}")
    p.add_argument("--arms", default=None, help=f"comma list from {ARMS}")
    p.add_argument("--shapes", nargs="*", help="extra (name:d:h) expert shapes, e.g. design30B:2560:1024")
    p.add_argument("--trials", type=int, default=7, help="eager timing trials")
    p.add_argument("--rounds", type=int, default=3, help="interleaved CUDA-graph timing rounds")
    p.add_argument("--graph-calls", type=int, default=10, help="calls captured per CUDA graph")
    p.add_argument("--graph-mode", choices=("rotate", "alive"), default="rotate",
                   help="rotate: capture, replay and drop one arm's graph at a time each round (default); "
                        "alive: capture every arm once and keep the graphs alive through the rounds")
    p.add_argument("--compile", choices=COMPILE_MODES, default="dynamic",
                   help="torch.compile mode for torchao Float8Linear (see build_linear)")
    p.add_argument("--no-compile", action="store_true", help="same as --compile none")
    p.add_argument("--no-dynamo-reset", action="store_true",
                   help="keep Dynamo caches across shapes (the first smoke run's behaviour; for debugging)")
    p.add_argument("--fast-accum-both", action="store_true", help="also time use_fast_accum=True GEMMs")
    p.add_argument("--skip-gemm", action="store_true")
    p.add_argument("--skip-numerics", action="store_true")
    p.add_argument("--coverage-only", action="store_true",
                   help="only lab rule 6: one forward + backward per arm, shape and M, gradient coverage, no timing")
    p.add_argument("--only", default=None, help="comma list of shape names to run (default: all)")
    p.add_argument("--ms", default=None, help="comma list of M values (default: the full sweep)")
    p.add_argument("--profile-all", action="store_true",
                   help="also read the profiler's kernel sum on every row (slow; by default only at M = 2048)")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
