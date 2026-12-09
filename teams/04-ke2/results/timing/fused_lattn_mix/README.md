# Fused layer-attention mix prototype

This experiment evaluates a stack-free Triton implementation of the single-head, full-width RMS `lattn_mix` path. The pinned reference stacks earlier deltas as `[B,T,K,D]`; the candidate reads deltas directly through a device pointer table and fuses normalization, score, softmax and weighted mixing. It runs through the sequence-chunking adapter and does not change the surrounding residual or training model.

## Validation

- The CPU oracle keeps computations in fp64. Its manually derived backward is checked against autograd, `torch.autograd.gradcheck` checks the reference formula, and a separate test compares with pinned `lattn_mix`.
- The updated CUDA run passed fused-BF16 versus reference-BF16 output and gradient parity in all six cases; each repeated fused result was bit-equal. The new run directly compares fused BF16 and reference BF16 against the FP32 reference for the output and every input gradient.
- The reported maxima below are absolute errors. Zero tolerance failures can coexist with a maximum above 0.02 because `torch.isclose` allows `atol + rtol * abs(reference)`; the allowed error grows with the reference magnitude.
- Parity compares the output and every input gradient: `grad_x`, `grad_y`, and `grad_delta_i` for each earlier-layer delta. These checks run in the parity jobs; the timing runs measure speed and memory.
- The native reference OOMed at s8192, so both s8192 parity cases use the chunked reference with checkpointing, once at chunk size 128 and once at the timed chunk size 512. The s8192 FP32 comparisons use the same chunked reference path. Other parity cases use the native reference. Outputs and gradients are moved to CPU between evaluations to stay under the allocator cap.

Direct FP32 comparison summary (output max error / maximum over input-gradient errors):

| Shape | Parity chunks | Reference BF16 vs FP32 | Fused BF16 vs FP32 | Failed elements, reference / fused |
|---|---|---:|---:|---:|
| s4096 | 512 | 0.01757 / 0.02763 | 0.01757 / 0.02348 | 0 / 0 |
| s8192 | 128, 512 | 0.01738 / 0.03426 | 0.01738 / 0.03426 | 6 / 2 |
| w2048_s2048_r4 | 512 | 0.01866 / 0.03517 | 0.01866 / 0.02809 | 0 / 0 |

At s8192, the six reference and two fused tolerance failures are in `grad_delta_19`. They are the total failed elements in that tensor under the combined `rtol=0.02, atol=0.02` check; the recorded maximum absolute error is equal for the two BF16 paths. These are diagnostics against FP32, separate from the passing fused-BF16/reference-BF16 parity gate.

## Timing and memory

Times are sums of per-block medians for the full sequence of blocks. Peak values are peak allocated memory. Speed and memory comparisons use the chunked reference as baseline.

The CUDA run used synthetic BF16 inputs, seed 0 (the default in benchmark source SHA `636b949b`), 40 warm-ups and 20 measured steps, with a 90% allocator cap. Compilation is excluded. The native s8192 reference OOMed at block 15; the chunked and fused arms completed.

| Shape | Arm | Time (ms) | Speed vs chunked | Peak allocated (MiB) | Peak vs chunked | Coverage |
|---|---|---:|---:|---:|---:|---|
| s4096 | Native reference | 2638.08 | 1.02x | 8432.63 | 42.5% more | 23/23 |
| s4096 | Chunked reference | 2681.28 | 1.00x | 5917.10 | baseline | 23/23 |
| s4096 | Fused chunked | 792.89 | 3.38x | 2496.18 | 57.8% less | 23/23 |
| s4096 | Fused chunked + recompute | 978.85 | 2.74x | 2496.18 | 57.8% less | 23/23 |
| s8192 | Native reference | 2224.09 partial | - | 11088.72 (block 14; block 15 OOM) | - | OOM at block 15; 14/23 |
| s8192 | Chunked reference | 5365.32 | 1.00x | 11474.11 | baseline | 23/23 |
| s8192 | Fused chunked | 1581.22 | 3.39x | 4992.18 | 56.5% less | 23/23 |
| s8192 | Fused chunked + recompute | 1935.44 | 2.77x | 4992.18 | 56.5% less | 23/23 |
| w2048_s2048_r4 | Native reference | 1236.74 | 1.04x | 5616.75 | 32.7% more | 15/15 |
| w2048_s2048_r4 | Chunked reference | 1282.65 | 1.00x | 4233.28 | baseline | 15/15 |
| w2048_s2048_r4 | Fused chunked | 390.34 | 3.29x | 1736.48 | 59.0% less | 15/15 |
| w2048_s2048_r4 | Fused chunked + recompute | 487.92 | 2.63x | 1736.48 | 59.0% less | 15/15 |

The recompute arm was 22.4% to 25.0% slower than fused chunking and did not reduce peak allocation further. It is retained as a negative control, not recommended by these measurements.

## Per-chunk launch profile

CUDA-event mean time per invocation in milliseconds, profiled at the deepest block for each shape. Each kernel stage runs once per chunk; the call count is shown. Pointer-table setup/copy is reported separately from the four Triton kernels in each direction.

| Shape | Calls | Fwd pointer | Fwd inv_rms | Fwd scores | Fwd softmax | Fwd mix | Bwd pointer | Bwd grad_p | Bwd grad_scores | Bwd grad_delta | Bwd grad_x |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s4096 | 8 | 0.0432 | 0.0625 | 0.7522 | 0.0072 | 0.4944 | 0.0380 | 0.7756 | 0.0065 | 1.5310 | 0.4190 |
| s8192 | 16 | 0.0417 | 0.0622 | 0.7520 | 0.0076 | 0.4931 | 0.0407 | 0.7758 | 0.0075 | 1.5244 | 0.4253 |
| w2048_s2048_r4 | 4 | 0.0413 | 0.0808 | 0.9605 | 0.0122 | 0.6282 | 0.0578 | 0.9483 | 0.0108 | 1.9330 | 0.5691 |

## Scope and reproduction

This is a synthetic-input CUDA prototype of one layer-attention mix, not a model-quality measurement or the fused KAS v2 output head. No held-out loss result is claimed. The run used PyTorch 2.11.0+cu130, generic CUDA GPU hardware, pinned public lab commit `e07341f6b6f5ddbf78a3dc6f54acd38071e9ebc5`, and chunk size 512 for timing arms. The pinned module's `RN_EPS[0]` was `None`; the benchmark resolved that to FP32 epsilon `1.1920928955078125e-07` and passed it to the fused function. The new JSON records both the configured and effective values.

The CUDA run checks repeatability twice within one process. It does not establish cross-process determinism, cover a sequence shorter than a Triton tile, or provide a proof mapping the experimental backward kernel to the production KAS v2 head. Those production-kernel checks are outside this prototype's scope. The per-case JSON reports output and all input-gradient comparisons plus per-kernel event times. Local log paths and device-capacity details are omitted from the shareable JSON.

Open `teams/04-ke2/jobs/fused_lattn_cuda.ipynb` in a CUDA notebook runtime and run all cells from the top. The notebook installs its embedded benchmark helper into the pinned checkout before collecting the oracle tests. The sanitized output is `teams/04-ke2/results/timing/fused_lattn_mix/cuda_summary.json`.

The CUDA summary records the hashes of the exact sources used for that run, including benchmark SHA `636b949b`. The notebook now embeds the current benchmark, which requires explicit `--warmup`, `--steps` and `--seed` values and records the seed in each result. The CPU oracle suite passes locally: `11 passed` with PyTorch 2.14.0. The summary contains the refreshed CUDA comparisons and timings; its JSON omits temporary logs, local paths and device-capacity details.
