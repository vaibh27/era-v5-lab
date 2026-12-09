"""Parity and timing driver for the experimental fused layer-attention mix."""
from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch


def compare_tensors(name: str, got: torch.Tensor, ref: torch.Tensor,
                    rtol: float = 2e-2, atol: float = 2e-2) -> dict:
    """Summarize absolute error and elementwise tolerance failures on CPU or device."""
    got_f, ref_f = got.float(), ref.float()
    diff = (got_f - ref_f).abs()
    close = torch.isclose(got_f, ref_f, rtol=rtol, atol=atol)
    worst = torch.unravel_index(diff.argmax(), diff.shape)
    worst_index = tuple(int(v) for v in worst)
    return {
        "name": name,
        "max_abs_error": float(diff.max()),
        "bad_elements": int((~close).sum()),
        "numel": got.numel(),
        "worst_index": list(worst_index),
        "got_at_worst": float(got_f[worst_index]),
        "ref_at_worst": float(ref_f[worst_index]),
    }


def effective_rn_eps(configured_eps: float | None) -> float:
    """Resolve the pinned FP32 RMSNorm default or preserve its configured epsilon."""
    if configured_eps is None:
        return float(torch.finfo(torch.float32).eps)
    return float(configured_eps)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab-root", type=Path, required=True)
    p.add_argument("--mode", choices=("parity", "time"), required=True)
    p.add_argument("--arm", choices=("native", "chunked", "fused_chunked"), required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--seq-len", type=int, required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--heads", type=int, required=True)
    p.add_argument("--chunk-size", type=int)
    p.add_argument("--reference-chunked", action="store_true",
                   help="compare parity against the public chunked reference adapter")
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--profile-kernels", action="store_true",
                   help="capture CUDA-event time per fused forward/backward launch stage")
    p.add_argument("--block", type=int, help="one block index; omit to time all blocks")
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--json", type=Path, required=True)
    a = p.parse_args()
    if a.width < 1 or a.seq_len < 1 or a.rows < 1 or a.layers < 2 or a.heads < 1:
        p.error("width, sequence, rows, heads must be positive and layers >= 2")
    if a.width % a.heads:
        p.error("width must be divisible by heads")
    if a.mode == "time" and (a.warmup < 0 or a.steps < 1):
        p.error("timing needs warmup >= 0 and steps >= 1")
    if a.mode == "time" and a.arm == "fused_chunked" and a.warmup < 1:
        p.error("fused timing requires at least one warm-up so compilation is excluded")
    if a.profile_kernels and (a.mode != "time" or a.arm != "fused_chunked"):
        p.error("--profile-kernels requires --mode time --arm fused_chunked")
    if a.arm != "native" and (a.chunk_size is None or a.chunk_size < 1):
        p.error("chunked arms require a positive --chunk-size")
    if a.arm == "fused_chunked" and (a.heads != 1):
        p.error("fused prototype currently supports one layer-attention head")
    if a.reference_chunked and a.mode != "parity":
        p.error("--reference-chunked is only used for parity mode")
    if a.block is not None and not 1 <= a.block < a.layers:
        p.error("block must be in [1, layers-1]")
    return a


def main() -> int:
    a = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs GPU run: CUDA is unavailable")
    team = a.lab_root.resolve(strict=True) / "teams/04-ke2"
    sys.path[:0] = [str(team / "kegram_gate"), str(team / "src"), str(team / "kegram_gate")]
    from lattn_gate import load_lattn
    from timing.chunked_lattn import chunked_lattn_mix
    from fused_lattn_triton import capture_kernel_events, fused_lattn_mix

    source_root = team / "kegram_gate/v5_pin"
    lattn, _ = load_lattn(source_root)
    reference_mix = lattn.lattn_mix
    configured_rn_eps = lattn.RN_EPS[0]
    fused_rn_eps = effective_rn_eps(configured_rn_eps)
    n, d, k_all = a.rows * a.seq_len, a.width, a.layers - 1
    device, dtype = torch.device("cuda"), torch.bfloat16
    g = torch.Generator().manual_seed(a.seed)
    x = torch.randn(a.rows, a.seq_len, d, generator=g).to(device, dtype)
    y = torch.randn(a.rows, a.seq_len, d, generator=g).to(device, dtype)
    upstream = torch.randn(a.rows, a.seq_len, d, generator=g).to(device, dtype)
    deltas = [(torch.randn(a.rows, a.seq_len, d, generator=g) * 0.3).to(device, dtype)
              for _ in range(k_all)]

    if a.arm != "native" and a.chunk_size > a.seq_len:
        raise SystemExit("chunk size cannot exceed sequence length")

    def make_chunked_mix(operation):
        def mix(query, past, n_heads, per_slice_norm):
            return chunked_lattn_mix(query, past, reference_mix=operation,
                                     chunk_size=a.chunk_size, n_heads=n_heads,
                                     per_slice_norm=per_slice_norm, recompute=a.checkpoint)
        return mix

    def fused_operation(query, past, n_heads, per_slice_norm):
        return fused_lattn_mix(
            query, past, n_heads=n_heads, per_slice_norm=per_slice_norm,
            eps=fused_rn_eps,
        )

    lattn.lattn_mix = reference_mix if a.arm == "native" else make_chunked_mix(
        fused_operation if a.arm == "fused_chunked" else reference_mix
    )

    module = lattn.LayerAttention(a.layers, a.heads)

    def call_block(k: int, capture: bool = False, dtype=torch.bfloat16):
        xs = x.detach().to(dtype).clone().requires_grad_(True)
        ys = y.detach().to(dtype).clone().requires_grad_(True)
        ds = [v.detach().to(dtype).clone().requires_grad_(True) for v in deltas[:k]]
        out = module(ys, xs, ds)
        loss = (out.float() * upstream.to(dtype).float()).sum()
        if capture:
            grads = torch.autograd.grad(loss, (xs, ys, *ds))
            return out.detach(), tuple(t.detach() for t in grads)
        loss.backward()

    if a.mode == "parity":
        if a.arm != "fused_chunked":
            raise SystemExit("parity mode is for fused_chunked")
        k = a.block if a.block is not None else a.layers - 1
        # Offload each reference result before evaluating the next arm. For the
        # largest shape, keeping all reference gradients on-device can exhaust
        # the allocator cap even when the chunked/checkpointed operator fits.
        lattn.lattn_mix = make_chunked_mix(reference_mix) if a.reference_chunked else reference_mix
        ref_out_device, ref_grads_device = call_block(k, capture=True, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        ref_out = ref_out_device.cpu()
        ref_grads = tuple(grad.cpu() for grad in ref_grads_device)
        del ref_out_device, ref_grads_device
        torch.cuda.empty_cache()

        ref_fp32_out_device, ref_fp32_grads_device = call_block(k, capture=True, dtype=torch.float32)
        torch.cuda.synchronize()
        ref_fp32_out = ref_fp32_out_device.cpu()
        ref_fp32_grads = tuple(grad.cpu() for grad in ref_fp32_grads_device)
        del ref_fp32_out_device, ref_fp32_grads_device
        torch.cuda.empty_cache()
        reference_precision = [compare_tensors("output_bf16_vs_fp32", ref_out, ref_fp32_out)]
        reference_precision.extend(compare_tensors(f"grad_{name}_bf16_vs_fp32", bf, fp)
                                   for name, bf, fp in zip(
                                       ["x", "y", *(f"delta_{i}" for i in range(k))],
                                       ref_grads, ref_fp32_grads, strict=True))
        # Reinstall the candidate wrapper after evaluating the reference.
        lattn.lattn_mix = make_chunked_mix(fused_operation)
        got_out_device, got_grads_device = call_block(k, capture=True)
        torch.cuda.synchronize()
        got_out = got_out_device.cpu()
        got_grads = tuple(grad.cpu() for grad in got_grads_device)
        del got_out_device, got_grads_device
        torch.cuda.empty_cache()
        comparisons = [compare_tensors("output", got_out, ref_out)]
        comparisons.extend(compare_tensors(name, got, ref) for name, got, ref in zip(
            ["grad_x", "grad_y", *(f"grad_delta_{i}" for i in range(k))],
            got_grads, ref_grads, strict=True,
        ))
        fused_vs_fp32 = [compare_tensors("output_bf16_vs_fp32", got_out, ref_fp32_out)]
        fused_vs_fp32.extend(compare_tensors(f"grad_{name}_bf16_vs_fp32", got, ref)
                             for name, got, ref in zip(
                                 ["x", "y", *(f"delta_{i}" for i in range(k))],
                                 got_grads, ref_fp32_grads, strict=True))
        parity_pass = all(item["bad_elements"] == 0 for item in comparisons)
        out_abs = comparisons[0]["max_abs_error"]
        grad_abs = max(item["max_abs_error"] for item in comparisons[1:])
        out2_device, grads2_device = call_block(k, capture=True)
        torch.cuda.synchronize()
        deterministic = torch.equal(got_out, out2_device.cpu()) and all(
            torch.equal(u, v.cpu()) for u, v in zip(got_grads, grads2_device, strict=True)
        )
        result = {"mode": "parity", "arm": a.arm, "seed": a.seed,
                  "reference": "chunked" if a.reference_chunked else "native",
                  "block": k, "chunk_size": a.chunk_size,
                  "checkpoint": a.checkpoint, "bf16_rtol": 2e-2, "bf16_atol": 2e-2,
                  "max_output_abs_error": out_abs, "max_gradient_abs_error": grad_abs,
                  "parity_pass": parity_pass, "comparisons": comparisons,
                  "reference_bf16_vs_fp32": reference_precision,
                  "fused_bf16_vs_fp32": fused_vs_fp32,
                  "reference_rn_eps_configured": configured_rn_eps,
                  "effective_rn_eps": fused_rn_eps,
                  "repeat_bit_equal": deterministic}
        print(json.dumps(result, indent=2))
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if not parity_pass:
            raise AssertionError("fused/reference parity failed; see per-tensor comparisons in JSON above")
        if not deterministic:
            raise AssertionError("fused output or gradients were not bit-repeatable")
        del ref_fp32_out, ref_fp32_grads
        return 0

    blocks = [a.block] if a.block is not None else list(range(1, a.layers))
    per_block, peaks, block_status = {}, {}, {}
    kernel_profile = None
    for k in blocks:
        torch.cuda.reset_peak_memory_stats(device)
        try:
            for _ in range(a.warmup):
                call_block(k)
            samples = []
            for _ in range(a.steps):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                call_block(k)
                torch.cuda.synchronize(device)
                samples.append((time.perf_counter() - t0) * 1000)
            if a.profile_kernels and k == blocks[-1]:
                # Warm-up above compiles every specialization; CUDA event timing below
                # excludes first-call compilation and profiles one additional step.
                torch.cuda.synchronize(device)
                with capture_kernel_events() as events:
                    call_block(k)
                torch.cuda.synchronize(device)
                grouped = {}
                for name, start, end in events:
                    grouped.setdefault(name, []).append(float(start.elapsed_time(end)))
                kernel_profile = {
                    name: {"calls": len(values), "device_ms_total": sum(values),
                           "device_ms_per_call": sum(values) / len(values)}
                    for name, values in sorted(grouped.items())
                }
            per_block[str(k)] = statistics.median(samples)
            peaks[str(k)] = torch.cuda.max_memory_allocated(device) / 2**20
            block_status[str(k)] = "ok"
            print(f"block={k} median_ms={per_block[str(k)]:.3f} peak_mib={peaks[str(k)]:.1f}", flush=True)
        except torch.OutOfMemoryError:
            block_status[str(k)] = "oom"
            peaks[str(k)] = torch.cuda.max_memory_allocated(device) / 2**20
            print(f"block={k} status=OOM peak_mib={peaks[str(k)]:.1f}", flush=True)
            torch.cuda.empty_cache()
            break

    result = {"mode": "time", "arm": a.arm, "seed": a.seed,
              "device_type": "GPU", "torch": torch.__version__,
              "dtype": "bf16", "scope": "layer-attention forward and backward only",
              "reference_rn_eps_configured": configured_rn_eps,
              "effective_rn_eps": fused_rn_eps,
              "config": {"width": d, "seq_len": a.seq_len, "rows": a.rows, "layers": a.layers,
                         "heads": a.heads, "chunk_size": a.chunk_size, "checkpoint": a.checkpoint},
              "warmup": a.warmup, "steps": a.steps, "blocks_requested": blocks,
              "compile_time_included": False,
              "kernel_profile_note": ("CUDA event time for 4 Triton launches plus pointer-table transfer per direction, per chunk; event-captured extra step, excluded from wall-time samples" if a.profile_kernels else None),
              "kernel_profile": kernel_profile,
              "block_status": block_status,
              "ms_per_block_median": per_block, "sum_block_medians_ms": sum(per_block.values()),
              "peak_mib_per_block": peaks, "peak_mib": max(peaks.values())}
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
