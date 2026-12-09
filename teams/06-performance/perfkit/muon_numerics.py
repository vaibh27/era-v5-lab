"""Numerical and shape-based arithmetic audit of the lab Muon implementations.

Classic: production NS transform. Polar: complete production Muon update with
fresh state, momentum=0 and weight_decay=0; includes equilibration and variance
scaling. Its effective NS-GEMM TFLOP/s is not isolated polynomial throughput.
No optimizer implementation is changed.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import operator
import statistics
import time

import torch

from models.optim import MuonAdamW, zeropower_via_newtonschulz5, zeropower_via_newtonschulz5_batched

# Independent reference constants, intentionally not imported from models.optim.
_CLASSIC = (3.4445, -4.7750, 2.0315)
_POLAR = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _integer(value, name, minimum):
    try:
        result = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer >= {minimum}") from None
    if isinstance(value, bool) or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _shape(shape):
    shape = tuple(_integer(v, "shape dimension", 1) for v in shape)
    if len(shape) not in (2, 3):
        raise ValueError("shape must be [rows, cols] or [batch, rows, cols]")
    return shape


def ns_gemm_flops(shape, steps):
    """Cubic GEMMs only: steps * batch * (4*m*m*n + 2*m*m*m), m <= n.

    One multiply-add counts as two FLOPs. Normalization, copies, elementwise
    operations, stacking, momentum and variance operations are excluded.
    """
    shape = _shape(shape)
    steps = _integer(steps, "steps", 1)
    m, n = sorted(shape[-2:])
    batch = shape[0] if len(shape) == 3 else 1
    return batch * steps * (4 * m * m * n + 2 * m * m * m)


def _validate(g, kind, steps):
    _shape(g.shape)
    steps = _integer(steps, "steps", 1)
    if kind not in ("classic", "polar"):
        raise ValueError("kind must be classic or polar")
    if kind == "polar" and steps > len(_POLAR):
        raise ValueError("Polar Express has only five coefficient triplets")
    if g.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("input must be fp32 or bf16")
    if g.device.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    return steps


@contextmanager
def reference_precision():
    """Hold TF32 off for reference arithmetic; restore the caller's setting."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _reference_one(g, kind, steps):
    x = g.detach().double().clone()
    rows, cols = x.shape
    if kind == "classic":
        transposed = rows > cols
        if transposed:
            x = x.T
        x = x / (torch.linalg.vector_norm(x) + 1e-7)
        coefficients = [_CLASSIC] * steps
    else:
        transposed = False
        target = torch.linalg.vector_norm(x) / math.sqrt(rows)
        x = x * (target / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(1e-6))
        x = x / (torch.linalg.vector_norm(x) * 1.01 + 1e-6)
        coefficients = _POLAR[:steps]
    for a, b, c in coefficients:
        if kind == "polar" and rows > cols:
            gram = x.T @ x
            x = a * x + x @ (b * gram + c * (gram @ gram))
        else:
            gram = x @ x.T
            x = a * x + (b * gram + c * (gram @ gram)) @ x
    if kind == "classic":
        return x.T if transposed else x
    # The observed Polar output is the full update, including normalization and
    # first-step factored variance. Compare the same pipeline in fp64.
    x = x * (math.sqrt(min(rows, cols)) / torch.linalg.vector_norm(x).clamp_min(1e-6))
    axis = -1 if rows >= cols else -2
    variance = x.square().mean(dim=axis, keepdim=True)
    second = 0.05 * variance
    scale = second.clamp_min(1e-10).rsqrt()
    norm = (variance.sum() * x.size(axis)).sqrt()
    new_norm = (variance * x.size(axis) * scale.square()).sum().sqrt()
    return x * scale * (norm / new_norm.clamp_min(1e-10))


def fp64_reference(g, kind, steps):
    """Independent per-matrix equations on the identical supplied input values."""
    steps = _validate(g, kind, steps)
    with torch.no_grad(), reference_precision():
        return (_reference_one(g, kind, steps) if g.ndim == 2 else
                torch.stack([_reference_one(matrix, kind, steps) for matrix in g]))


def make_transform(g, kind, impl, steps):
    """Prepare a repeatable production call; input/state setup is outside timing.

    Polar resets its preallocated state and parameters on every call, so timing
    includes resets and the whole update. Nothing is claimed as pure PE NS time.
    """
    steps = _validate(g, kind, steps)
    if impl not in ("loop", "batched"):
        raise ValueError("impl must be loop or batched")
    matrices = g.unsqueeze(0) if g.ndim == 2 else g
    if kind == "classic":
        def call():
            with torch.no_grad():
                result = (torch.stack([zeropower_via_newtonschulz5(x, steps) for x in matrices])
                          if impl == "loop" else zeropower_via_newtonschulz5_batched(matrices, steps))
                return result[0] if g.ndim == 2 else result
        return call

    rows, cols = g.shape[-2:]
    params = [torch.nn.Parameter(torch.zeros_like(x, dtype=torch.float32), requires_grad=False)
              for x in matrices]
    for p, x in zip(params, matrices):
        p.grad = x.float().clone()
    axis_shape = (rows, 1) if rows >= cols else (1, cols)
    states = [dict(momentum_buffer=torch.zeros_like(p),
                   second_momentum_buffer=torch.zeros(axis_shape, device=p.device, dtype=p.dtype))
              for p in params]
    # Cancel the optimizer's shape scaling, making -parameter equal its update.
    group = dict(momentum=0.0, beta2=0.95, ns_steps=steps, weight_decay=0.0,
                 lr=1.0 / math.sqrt(max(1.0, rows / cols)))

    def call():
        with torch.no_grad():
            for p, state in zip(params, states):
                p.zero_()
                for value in state.values():
                    value.zero_()
            if impl == "loop":
                for p, state in zip(params, states):
                    MuonAdamW._muon_step(p, p.grad, state, group)
            else:
                MuonAdamW._muon_step_batched(params, states, group)
            result = torch.stack([-p.detach() for p in params])
            return result[0] if g.ndim == 2 else result
    return call


def _gram(x):
    x = x.double()
    return x @ x.mT if x.shape[-2] <= x.shape[-1] else x.mT @ x


def gram_statistics(x):
    """Small-side Gram; off-diagonal RMS excludes the diagonal.

    This is a diagnostic, not a promise that a finite polynomial or a
    variance-scaled Polar update has exactly unit singular values.
    """
    gram = _gram(x)
    width = gram.shape[-1]
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    off = gram - torch.diag_embed(diagonal)
    batch = gram.shape[0] if gram.ndim == 3 else 1
    count = batch * width * (width - 1)
    return dict(off_diagonal_gram_rms=math.sqrt(float(off.square().sum()) / count) if count else 0.0,
                diagonal_identity_rms=float((diagonal - 1).square().mean().sqrt()))


def compare_output(actual, reference):
    if actual.shape != reference.shape:
        raise ValueError("output shapes differ")
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(reference).all()):
        raise ValueError("non-finite transform output")
    delta = actual.double() - reference.double()
    gram_delta = _gram(actual) - _gram(reference)
    return dict(
        output_relative_frobenius=float(delta.norm() / reference.norm().clamp_min(1e-30)),
        output_relative_max=float(delta.abs().max() / reference.abs().max().clamp_min(1e-30)),
        gram_difference_rms=float(gram_delta.square().mean().sqrt()),
        actual_gram=gram_statistics(actual),
        fp64_gram=gram_statistics(reference),
    )


def _time(call, device, warmup, repeats):
    warmup = _integer(warmup, "warmup", 0)
    repeats = _integer(repeats, "repeats", 1)
    for _ in range(warmup):
        call()
    samples = []
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(repeats):
                start.record()
                call()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
    else:
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            samples.append((time.perf_counter() - start) * 1000)
    if not all(math.isfinite(v) and v > 0 for v in samples):
        raise ValueError("timing must be finite and positive")
    return samples


def audit_case(g, *, kind, impl, steps, warmup, repeats):
    """Time the same production call used for the numerical comparison."""
    if not bool(torch.isfinite(g).all()):
        raise ValueError("input contains non-finite values")
    call = make_transform(g, kind, impl, steps)
    with reference_precision(), torch.no_grad():
        actual = call()
        reference = fp64_reference(g, kind, steps)
        comparison = compare_output(actual, reference)
        samples = _time(call, g.device, warmup, repeats)
    ms = statistics.median(samples)
    flops = ns_gemm_flops(actual.shape, steps)
    m, n = sorted(actual.shape[-2:])
    matrix_count = actual.shape[0] if actual.ndim == 3 else 1
    # PE's CPU implementation deliberately uses fp32, even for a bf16 input.
    from models.optim import _native_bf16
    compute = (actual.dtype if kind == "classic" else
               torch.bfloat16 if g.is_cuda and _native_bf16() else torch.float32)
    return dict(
        kind=kind, impl=impl, input_shape=list(g.shape), output_shape=list(actual.shape),
        input_dtype=str(g.dtype), compute_dtype=str(compute), output_dtype=str(actual.dtype),
        device=g.device.type, steps=steps, warmup=warmup, repeats=repeats,
        timing_scope=("classic_ns_transform_with_stack" if kind == "classic" else
                      "polar_full_update_with_resets_and_output_stack"),
        matrix_count=matrix_count, m=m, n=n, gemm_flops_per_matrix=flops // matrix_count,
        gemm_flops_per_call=flops, median_ms=ms, samples_ms=samples,
        probe_settings=(dict(momentum=0.0, beta2=0.95, weight_decay=0.0,
                             state_dtype="torch.float32", fresh_state_each_call=True,
                             lr_cancels_shape_scaling=True) if kind == "polar" else None),
        effective_ns_gemm_tflops_per_s=(flops / (ms * 1e9) if g.is_cuda else None),
        **comparison,
    )
