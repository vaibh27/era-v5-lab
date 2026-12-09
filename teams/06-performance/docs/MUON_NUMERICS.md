# Muon numerical and per-shape arithmetic audit

This checks the lab optimizer in models/optim.py, not the separate v5/optim release.
It adds no optimizer rule or arithmetic change.

## Plan and scope

1. Compare the actual loop/batched transforms to independent per-matrix FP64 equations.
2. Report the small-side Gram matrix's off-diagonal RMS and diagonal deviation from identity.
3. Compute cubic GEMM FLOPs from the tensor shape and iteration count that actually ran.
4. Time the same call and report its scope, median, samples and CUDA-only effective NS-GEMM TFLOP/s.

Classic Muon exposes its NS transform directly. Polar Express is inline in MuonAdamW:
the audit calls the real update with fresh/reset FP32 state, zero parameters,
momentum=0, weight_decay=0 and an LR that cancels shape scaling. Its output includes
row equilibration, the polynomial, norm correction and factored variance scaling.
The FP64 reference includes the same pipeline. Polar's Gram is the full update's
Gram, not the raw polynomial's. Its timing includes state resets and output
stacking; the GEMM FLOP estimate excludes those operations. The resulting rate is
an effective NS-GEMM throughput over that broader scope, not pure polynomial time.

The helper is shared by tests and the command. No copied implementation is used
as the fast path. Reference coefficients are independent literals so changing
production coefficients cannot change both sides of the test silently.

## Numerical interpretation

Inputs are generated on CPU, rounded to BF16, returned to FP32 and moved to the
selected device. Both paths see identical values. This isolates arithmetic from
input quantization and models an FP32 caller; it is not a production gradient trace.
The reference evaluates the same recurrence, not an exact SVD.

Classic uses the production BF16 policy on CPU and supported CUDA devices. Polar
uses FP32 on CPU and BF16 on native-BF16 CUDA, just as the optimizer does. The report
records compute and output dtypes separately. TF32 is disabled and restored.

Tests use explicit tiny shapes. BF16 relative Frobenius and Gram-difference RMS
bounds are 0.12; the CPU Polar FP32 bound is 1e-5. These are finite-polynomial
diagnostic bounds, not correctness.framework FP32 output/gradient tolerances.
Zeroed-coefficient and permutation controls demonstrate error sensitivity.
No absolute orthogonality guarantee is asserted for the finite-step polynomial
or the variance-scaled Polar update.

For an output U with rows <= cols the Gram is U U^T; otherwise it is U^T U.
Off-diagonal RMS excludes the diagonal and is zero when the smaller axis is one.
The report also records RMS of the full Gram difference against the FP64 result.

## Run

From teams/06-performance, every run value is explicit. For example, these are
small validation fixtures, not production settings:

    python -B jobs/run_muon_numerics.py --shape 4x32x64 --shape 2x64x32 --kind classic polar --impl loop batched --device cpu --steps 5 --warmup 2 --repeats 10 --seed 211 --out audit_cpu.json
    python -B jobs/run_muon_numerics.py --shape 4x32x64 --shape 2x64x32 --kind classic polar --impl loop batched --device cuda --steps 5 --warmup 2 --repeats 10 --seed 211 --out audit_cuda.json

CUDA uses event timing on the current stream; CPU timings are functional diagnostics
and have no TFLOP/s field value. The FLOP convention counts multiply-add as two FLOPs:
iterations * batch * (4*m*m*n + 2*m^3), with m=min(rows,cols), n=max(rows,cols).
No activation batch/sequence label is substituted for matrix dimensions.
Polar rejects more than its five available coefficient triplets.

From repository root:

    python -B -m pytest teams/06-performance/correctness/test_muon_numerics.py --all-configs -k "not cuda" -q -rs -p no:cacheprovider
    python -B -m pytest teams/06-performance/correctness/test_muon_numerics.py --all-configs -k cuda -q -rs -p no:cacheprovider
    python -B -m pytest teams/06-performance/correctness/test_muon_numerics.py --all-configs -q -rs -p no:cacheprovider

The CPU command includes device-independent reference, accounting and CLI controls.
CUDA skips must be reported; an unavailable CUDA run is not PASS.

Reports identify the source revision, working-tree state and LF-normalized source
hashes. They contain no hardware model or personal directory names. No synthetic
fixture rate may be substituted into a launch plan; use a matched benchmark on
the final training configuration and hardware.

## Basis

G6 matched-benchmark request: direct BF16 NS versus FP64, Gram RMS, actual matrix
shapes and arithmetic rates. Classical NS and Polar Express equations follow the
lab optimizer's contracts; its Polar Express implementation cites nanochat:
https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py

## Local validation

Base: 0445c9274107e25a4ea8ed2e2d4bbf88f47cc0d3. Tests and audit source were uncommitted during validation; reports record LF-normalized source hashes.

Python 3.12.12, PyTorch 2.6.0+cu118, four CPU Torch threads. No selected skips.

| Run | Result |
| --- | --- |
| CPU-only, including device-independent controls | 38 passed, 22 deselected in 1.18s |
| CUDA-only | 22 passed, 38 deselected in 4.12s |
| Combined | 60 passed in 8.97s |

Both CLI commands also completed: eight rows per device, with explicit shapes 4x32x64 and 2x64x32, seed 211, five iterations, two warmups and ten repeats. These timings only exercise reporting on tiny fixtures.

CUDA CLI snapshot (effective NS-GEMM throughput; Polar scope includes its full update/reset):

| Shape | Kind | Impl | Median ms | Effective TFLOP/s | Output relative Frobenius error |
| --- | --- | --- | ---: | ---: | ---: |
| 4x32x64 | classic | loop | 13.451776 | 0.000487 | 3.317692e-02 |
| 4x32x64 | classic | batched | 3.658752 | 0.001791 | 3.317692e-02 |
| 4x32x64 | polar | loop | 26.662912 | 0.000246 | 5.136958e-02 |
| 4x32x64 | polar | batched | 5.570048 | 0.001177 | 1.807033e-02 |
| 2x64x32 | classic | loop | 7.194112 | 0.000455 | 3.629168e-02 |
| 2x64x32 | classic | batched | 3.241984 | 0.001011 | 3.629168e-02 |
| 2x64x32 | polar | loop | 11.884544 | 0.000276 | 4.912307e-02 |
| 2x64x32 | polar | batched | 6.807040 | 0.000481 | 1.805155e-02 |

Full JSON reports are generated by the command and can be attached to the PR; no raw text logs or hardware model names are added to the repository. These are not production performance rows.

