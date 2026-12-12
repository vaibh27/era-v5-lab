# Design task 8: bf16 against fp8 for the expert matmuls

Team 12 contributed the kernel benchmarks during its rotation with Team 5. Team 5 owns design task 8 and requested a separate PR for the kernel benchmarks to support its trainer-side work.

**Status: for review.** These are proxy results, not a production claim. The main results come from two synthetic single-expert benchmark runs on one cloud GPU (class A) on 29 Nov 2026, with torch 2.14.1+cu130 and torchao 0.18.0. They measure a forward and backward pass of individual expert linears. The findings also draw on earlier runs, identified where used. See the [raw release asset](#raw-data-release-asset), the [tables](tables.md), and the [reproduction commands](#reproduce).

The runs recorded the hash of the benchmark script that ran (`6af37b48...`). The `fp8_bench.py` in this folder (sha256 `a31ca68fe86c87a8...`) has the same measurement code; it uses neutral labels and sanitizes what it records. See [execution provenance](#execution-provenance).

## The answer

**On one cloud GPU (class A), for experts 768 wide, as in the dry run 2 model, in Qwen3-30B-A3B and in both design examples A1 and B3 (#906), fp8 does not speed up the measured expert forward and backward pass at any token count up to 16,384, with any of the four torchao fp8 arms, in either compile mode tested. fp8 wins only for wider experts with many tokens per call, and how much depends on how the casts are compiled.**

One whole expert (gate + up + down), forward + backward, every cast included, one cloud GPU (class A). bf16 time / fp8 time for the best fp8 arm; above 1 fp8 is faster, and only above 1.05x counts as a win. Range over the 3 timing rounds in brackets.

| expert (model width d, expert width h) | d·h/(d+h) | GEMMs only, per-tensor, M = 16,384 | full step, static compile, M = 8,192 | full step, static compile, M = 16,384 | full step, dynamic compile, M = 16,384 |
|---|---:|---:|---:|---:|---:|
| T2 / dry run 2 (512, 768) | 307 | 1.32x | 0.62x (block) | 0.65x (block) | 0.40x (block) |
| Qwen3-30B-A3B (2,048, 768) | 559 | 1.67x | 0.81x (per-tensor) | 0.88x (per-tensor) | 0.74x (block) |
| design example A1, #906 (3,072, 768) | 614 | 1.67x | 0.82x (per-tensor) | 0.89x (per-tensor) | 0.59x (block) |
| design example B3, #906 (4,096, 768) | 647 | 1.62x | 0.83x (per-tensor) | 0.88x (per-tensor) | 0.73x (block) |
| MiniMax-M2 (3,072, 1,536) | 1,024 | 1.72x | 1.00x (per-tensor) | **1.08x** (1.07-1.08, per-tensor) | 0.87x (block) |
| Qwen3-235B-A22B (4,096, 1,536) | 1,117 | 1.75x | **1.053x** (1.04-1.05, per-tensor; borderline) | **1.12x** (1.11-1.14, per-tensor) | 0.91x (block) |
| DeepSeek-V3 (7,168, 2,048) | 1,593 | 1.78x | **1.22x** (1.19-1.24, per-tensor) | **1.32x** (1.30-1.43, per-tensor) | **1.28x** (1.16-1.30, block) |

- **"GEMMs only"** is the three GEMMs of each linear with operands already in fp8, `use_fast_accum` as torchao runs them (on in the per-tensor and per-row forward GEMMs). **"Full step"** is the forward + backward of each linear through torchao 0.18, every quantize, transpose and scale included. Only the per-tensor and per-row arms are compiled (`torch.compile`, default mode); bf16 and both block arms never are, so for them the two columns differ only in the process they ran in. **Static compile** (`dynamic=False`, one fresh process per expert shape and `M`, so every compile and Triton autotuning is done for that size) is the best case measured here, as for a trainer that pads every expert to a fixed capacity. **Dynamic compile** (`dynamic=True`, all `M` in ascending order in one process per shape) is one case a trainer with varying expert loads can hit: compiled and tuned once at the first, smallest `M` (128) and reused at every larger `M`.
- **At the DeepSeek-V3 width, M = 16,384, bf16 itself differs by about 10% to 17% between the two containers** (up linear: 2.18 ms in the dynamic-compile container, 1.86 ms in the static one; everywhere else bf16 agrees within about 5%), so compare the two right-hand columns with care there: the dynamic block 1.28x against the static block 1.18x is mostly the bf16 difference, and the dynamic per-tensor 1.12x (rounds 1.00-1.13) is within it.
- **Where fp8 starts to win.** GEMMs alone: per-tensor fp8 wins (above 1.05x) for a whole expert from M = 128 tokens per expert at every model width from 2,048 up (1.08x to 1.27x at M = 128, 1.62x to 1.78x at 16,384), except MiniMax-M2 (0.995x at 128, 1.22x from 256), and from M = 2,048 at the T2 width (1.12x; 1.03x to 1.05x below). A full step with static compile: from **M = 4,096 at the DeepSeek-V3 width** (per-tensor 1.13x, block 1.09x), from M = 16,384 at the MiniMax-M2 width (1.08x), and from M = 8,192 at the Qwen3-235B width (1.053x, range 1.04-1.05, borderline; 1.12x at 16,384, where block also wins, 1.057x). With dynamic compile only DeepSeek-V3 wins (block from 8,192, 1.11x; per-tensor at 16,384, 1.12x, range 1.00-1.13). Per-row and torchao's Triton block GEMM never win a full step.
- **Class B reached a speedup on A1.** Team 5 ran the original benchmark script (static compile) on one cloud GPU (class B) for #1030 (the trainer side of task 8; rows in the `pr1015/` folder of its `results/` for 29 Nov): per-tensor fp8 gives 1.099x for the whole A1 expert at M = 16,384, and 1.437x and 1.373x for DeepSeek-V3 at M = 4,096 and 16,384. So where fp8 starts to win depends on the GPU class: the class A numbers do not carry over to class B, and A1's experts do win there at 16,384 tokens per expert.
- **Why the width decides** (an inference from the tables, not a separate test): the casts move data in proportion to `M x (d + h)`, the GEMMs work in proportion to `M x d x h`, so the saving fp8 can bring per byte cast grows with `d·h/(d+h)`. In these tables fp8 wins a full step only where that value is about 1,000 or more; it is 307 to 647 for the 768-wide experts.
- **The casts, measured** as step time minus the step's three GEMMs, both CUDA-graph timed (the static steps come from the static-compile container and the GEMMs from the dynamic-compile one; the same subtraction for bf16 gives 0.84x to 1.25x of its GEMMs over all rows of one container, so read the cast times to about ±20%). T2 up linear, M = 16,384: the fp8 GEMMs take 0.060 ms (per-tensor) and 0.071 ms (block) against 0.080 ms in bf16 (bf16 step: 0.080 ms dynamic, 0.077 ms static, so this cell's control is within 4%). With static compile the casts add about 0.065 ms (per-tensor) and 0.050 ms (block), close to what an unfused cast moves: about 171 MB and 128 MB (counting, for `x`, `dY` and `W`, one read of the bf16 tensor per fp8 copy plus one write of the copy, two copies each, and for per-tensor one more read for the scale), which would take 0.057 and 0.043 ms assuming 3 TB/s of effective bandwidth. The casts alone are most of the bf16 step. With dynamic compile the per-tensor casts take about 0.59 ms, about nine times as long. At the DeepSeek-V3 width (up linear, M = 16,384, static compile; bf16 step 1.86 ms against 1.83 ms of bf16 GEMMs) the per-tensor GEMMs take 1.03 ms and the casts about 0.38 ms, so fp8 wins; there the casts take less than the same byte count suggests (1.33 GB, 0.44 ms at 3 TB/s), so read it as an upper bound.
- **Accuracy.** One-step relative error of e4m3 fp8 is about 3.7e-2 against 1.7e-3 for bf16. torchao's per-tensor recipe casts the output gradient to e5m2: 5.9e-2 on dx and dW. With token magnitudes spread over 2^16, per-tensor scaling loses the smallest tokens (worst token row of y: 0.41); per-row and block scaling keep them (0.044). The GPU kernels match the same quantized math emulated in fp32 to within 0.6% of its Frobenius error (1.3% on the worst-row error).
- **Memory.** No saving at this level: one fp8 forward + backward peaks at 1.15x to 1.95x of bf16's peak (extra fp8 and transposed copies; torchao keeps `x` in bf16 for the backward). A saving needs fp8 activations kept between layers; not measured.
- **Gradient coverage (TSAI's lab rule 6).** After one forward and backward, the weight gradient and the input gradient are present and not all zero for every arm, bf16 and fp8 alike, in every linear row of both runs: every shape at every M measured (940 rows; `grad_coverage` in the rows, table in `tables.md`). A single linear has no other trainable parameter, and `torch.autograd.grad` on explicit inputs cannot return None, so here the check can only catch an all-zero gradient; the rule matters most at the trainer's MoE layer, the trainer side of this task.
- **Run to run.** An earlier run on the cloud GPU (class A) with the same compile mode (`class-a-full-v3-20261128-234246.jsonl`, in the release asset: 4 shapes, every arm's CUDA graph alive at once, finding 5) differs from the dynamic-compile run by 2.9% at the median, 8.0% at the 90th percentile and 15% at most over 128 whole-expert cells, and 127 of them give the same win or no-win; the one that changed is DeepSeek-V3 per-tensor at M = 16,384 (0.97x then, 1.12x now). A separate static-compile check (`class-a-static-check-20261129-135107.jsonl`, in the release asset) gave 1.45x for the DeepSeek-V3 up linear at M = 16,384 where this run gives 1.32x. Single cells can move by 10% to 17% between containers; the pattern above holds in both.

**What this may mean for the designs** (readings of these tables, not tested in training; Team 5 and TSAI decide): with experts 768 wide, as in both #906 proposals, these torchao kernels give no speed-up from fp8 for the expert matmuls at this level on class A; on class B, A1 reaches 1.099x at 16,384 tokens per expert (above). A gate/up linear fused into one (`x` cast once, not measured here) would bring the 768-wide cells to about parity at M = 16,384 at best (a rough estimate from the cast times above: 0.99x to 1.01x per-tensor with static compile, 0.91x to 0.94x at M = 8,192), so bf16 stays the default for those two proposals unless fused casts or the unmeasured all-to-all saving change it. fp8 starts to pay only for experts about 1,536 to 2,048 wide on a 3,072- to 7,168-wide model, with at least about 4,096 to 16,384 tokens per expert per call, and then by 1.05x to 1.3x, to weigh against the accuracy cost and the untested training stability. With expert parallelism over 8 GPUs (see the `M` table below) and 256 experts at top-8, M = 4,096 per expert needs about 16k tokens per GPU per micro-step and M = 16,384 about 64k. Precision is still open in `configs/config_v1.yaml`.

## What was measured

One expert linear, `y = x @ W.T`, with `x` the `M` tokens routed to the expert (`[M, d_in]`) and `W` the expert weight (`[d_out, d_in]`). Each expert has two "up" linears of the same shape (gate and up, `d -> h`) and one "down" linear (`h -> d`). A training step runs three GEMMs per linear:

| GEMM | product | shape (m x k x n) | what is quantized |
|---|---|---|---|
| forward | `x W^T` | `M x d_in x d_out` | `x`, `W` |
| input gradient | `dY W` | `M x d_out x d_in` | `dY`, `W` |
| weight gradient | `dY^T x` | `d_out x M x d_in` (the contraction runs over the tokens) | `dY`, `x` |

Arms (fp8 values are e4m3 unless said otherwise):

| arm | scaling | kernels |
|---|---|---|
| `bf16` | none | `torch.mm` / `F.linear` (cuBLAS) |
| `fp8_tensor` | one scale per tensor | torchao `Float8Linear`, recipe `tensorwise` (its default): **the output gradient is cast to e5m2**, the rest to e4m3; `torch._scaled_mm`, `use_fast_accum=True` in the forward GEMM (torchao's default) |
| `fp8_row` | one scale per row of each operand along the contraction | torchao `Float8Linear`, recipe `rowwise`: e4m3 everywhere, scales rounded to powers of 2, fast accumulation in the forward GEMM |
| `fp8_block` | DeepSeek-V3 granularity: 1x128 tiles for activations and gradients, 128x128 blocks for weights | torchao `blockwise_fp8_training` (`fp8_blockwise_mm`): Triton quantizers, cuBLAS GEMM via `F.scaled_mm`; not compiled |
| `fp8_block_triton` | the same | the same, with torchao's Triton GEMM |

`fp8_block` is torchao's recipe at DeepSeek-V3's block granularity, not DeepSeek-V3's own kernels: torchao saves `x` in bf16 for the backward and quantizes it again there, uses exact `fp8_max / amax` scales, and neither keeps activations in fp8 between layers nor fuses the casts into neighbouring ops, which DeepSeek-V3 does (its report, section 3.3). torchao's blockwise weight gradient requires `M` to be a multiple of 128 (it asserts it); a trainer would pad the routed tokens, which is not measured here.

Three levels, all in the raw `*.jsonl` files of the release asset:

- **gemm**: one GEMM with operands already quantized (with `use_fast_accum` off, and on for per-tensor and per-row). It is the speed of the GEMM itself; for block scaling cuBLAS also pads the 128x128 scale layout when `K / 128` is not a multiple of 4 (torchao `kernels.py`), which is counted.
- **linear**: forward + backward of one linear, every quantize, transpose and scale included, as a trainer runs it. This decides where fp8 wins.
- **numerics**: error of `y`, `dx` and `dW` against fp32 products of the same bf16 inputs (TF32 off), for three input kinds (Gaussian; 1% of input channels scaled by 30; token rows scaled by 2^u, u uniform in -8..8), at M = 2,048, plus the same quantized math emulated in fp32 (`*_emulated`) as a check on the kernels.

**Timing.** For every arm, bf16 included, 10 calls are captured in one CUDA graph and replayed; the linear level captures a fresh copy of the module that never ran eagerly. The arms are timed in 3 interleaved rounds (the order rotates each round; each round is the median of 3 replays, and only one arm's graph is alive at a time). Each linear's time is its median over the rounds; the whole-expert ratio uses those medians, and the bracket is the range of the per-round whole-expert ratios. Graph replay leaves out host launch gaps but keeps the GPU's own gaps between kernels; a fixed per-replay cost, if any, would pull small-`M` ratios toward 1. After the rounds, each graph's output (the GEMM output, or `y`, `dx` and `dW` of a linear step) is compared with an eager call on the same inputs: `graph_check_relerr` is 0 in every row. Eager time (`ms`: CUDA events around a loop of eager calls, 7 trials of about 4 ms) is in every row as well; it adds the host launch gaps of eager PyTorch: at most about 0.3 ms per bf16 step and, depending on the fp8 arm, at most 0.7 to 1.8 ms per fp8 step here. The operands stay the same between calls, so small shapes can sit in L2. A speedup counts as a win only above **1.05x** (`tables.md` prints three decimals near it).

**A whole expert** is two up linears (gate and up, each timed on its own, so `x` is quantized twice; no gate/up fusion) plus one down linear; the SwiGLU elementwise product and the routing are not included.

## Shapes

| name | d (model width) | h (expert width) | experts, top-k | source |
|---|---:|---:|---|---|
| T2-dryrun2 | 512 | 768 | 16 + 1 shared, top-2 | `configs/arms/t2.yaml` (dry run 2) |
| Qwen3-30B-A3B | 2,048 | 768 | 128, top-8 | `Qwen/Qwen3-30B-A3B` config.json |
| A1-design | 3,072 | 768 | 128, top-8 | design example A1, #906 at `c51e38f5` (a proposal for TSAI's review) |
| B3-design | 4,096 | 768 | 256, top-6 | design example B3, #906 at `c51e38f5` (a proposal for TSAI's review) |
| MiniMax-M2 | 3,072 | 1,536 | 256, top-8 | `MiniMaxAI/MiniMax-M2` config.json |
| Qwen3-235B-A22B | 4,096 | 1,536 | 128, top-8 | `Qwen/Qwen3-235B-A22B` config.json |
| DeepSeek-V3 | 7,168 | 2,048 | 256 + 1 shared, top-8 | `deepseek-ai/DeepSeek-V3` config.json |
| T2-dense-fastpath | 512 | 16 x 768 | all 16 experts on every token | `harness/week2/model.py`, `MoE.forward` |

The published configs were read from the Hugging Face Hub on 28 Nov 2026; `--shapes name:d:h` adds any shape.

`M` runs over 128, 256, ..., 16,384 tokens per expert per call (the static pass: 512, 2,048, 4,096, 8,192 and 16,384). With expert parallelism over 8 GPUs, each micro-step sends `8 x tokens_per_gpu x top_k` token copies to `E` experts, so on average `M = 8 x tokens_per_gpu x top_k / E`:

| design like | E, top-k | 2,048 tokens per GPU | 4,096 | 8,192 | 16,384 |
|---|---|---:|---:|---:|---:|
| A1, Qwen3-30B-A3B | 128, 8 | 1,024 | 2,048 | 4,096 | 8,192 |
| B3 | 256, 6 | 384 | 768 | 1,536 | 3,072 |
| MiniMax-M2, DeepSeek-V3 | 256, 8 | 512 | 1,024 | 2,048 | 4,096 |
| T2 routed | 16, 2 | 2,048 | 4,096 | 8,192 | 16,384 |

Routed counts vary per expert (dry run 2 had experts at 0 tokens and others near twice the even share).

**The current trainer does not route the expert matmuls.** `harness/week2/model.py` (`MoE.forward`, the execution-only fast path) runs every expert on every token and then keeps the top-2: in dry run 2, gate and up are each one `[2048 x 512] x [512 x 12,288]` product and down is 16 batched `[2048 x 768] x [768 x 512]` products, `M = 2,048` for every expert. The `T2-dense-fastpath` row measures the gate/up product of that path (the batched down product is not measured); with 16 experts and top-2 the path does 8 times the routed expert work. On the cloud GPU (class A) that product's three GEMMs are 1.41x to 1.83x faster in per-tensor fp8 (`use_fast_accum` as torchao runs it), but its full step is at best 0.68x to 0.69x (block, M = 2,048) and 0.80x to 0.84x (M = 16,384) in either compile mode. (Its static M = 16,384 rows ran after M = 2,048 in the same process, so they are not from a fresh process.)

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="fp8_speedup-dark.svg">
  <img alt="fp8 speedup over bf16 for one expert, forward and backward, against tokens per expert, one panel per expert shape, for dynamic compile and for static compile on one cloud GPU (class A). The 768-wide experts stay below 1x in both; only the wider experts cross 1x at large token counts." src="fp8_speedup-light.svg">
</picture>

[`tables.md`](tables.md) holds every table, for both runs (rows labelled "one cloud GPU (class A), dynamic compile" and "one cloud GPU (class A), static compile, fresh process per M"), made by `fp8_report.py`:

- one whole expert, full step and GEMMs only (with `use_fast_accum` as torchao runs it, and off everywhere), every arm and M, with the round ranges;
- each linear, full step, in GPU time and in eager time;
- each GEMM: the M from which fp8 wins and the best speedup, with and without `use_fast_accum` (`use_fast_accum` changes a per-tensor GEMM by 0.96x to 1.47x, median 1.06x; the extremes are microsecond-scale GEMMs at small M);
- gradient coverage, peak memory at M = 2,048, and the numerical error for each input kind.

## Raw data (release asset)

The [lab release](https://github.com/theschoolofai/era-v5-lab/releases/tag/fp8-expert-matmuls-evidence) is the distribution point for `fp8_expert_matmuls_raw.tar.gz`. The sanitized archive is 950,781 bytes and contains nine JSONL files (10,441 records) and seven logs. It was sanitized after measurement. Compared with the files as measured, exactly these things changed:

- the file names carry a class label instead of a device name, and the `gpu` field of every row holds the class label;
- `cc` is removed from all rows that had it (every row except the `nan_repro.py` rows, which never had it);
- `sm_count` and `total_mem_gb` are removed from the 66 `env` rows;
- `nvidia_smi` and `nvidia_smi_end` are renamed `gpu_telemetry` and `gpu_telemetry_end`, and the card name that began each line is dropped;
- in the `error` and `trace` fields and in the logged `stderr` text, machine paths are relative, profiler process ids are removed, and one capability token (in the cuBLAS block-scaling error) reads "a compatible GPU".

Every timing, ratio, flag and shape is unchanged. Driver version, clocks, power and temperature are preserved; the SM count and the memory size are not.

To download, verify and unpack the sanitized asset, run the following commands from `teams/05-architecture/lab5/fp8_expert_matmuls/`. The asset extracts to `raw/`.

```bash
curl -fL -o fp8_expert_matmuls_raw.tar.gz "https://github.com/theschoolofai/era-v5-lab/releases/download/fp8-expert-matmuls-evidence/fp8_expert_matmuls_raw.tar.gz" && \
    echo "81cdde036a2438c5d93e71451927c83e9705a72445f4fb8aa7b39b90098be845  fp8_expert_matmuls_raw.tar.gz" | shasum -a 256 -c - && \
    tar xzf fp8_expert_matmuls_raw.tar.gz
```

On Linux, `sha256sum -c -` also verifies the checksum. The two inputs for the tables and charts have these sanitized SHA-256 values:

| Member | SHA-256 |
|---|---|
| `raw/class-a-final-20261129-135107.jsonl` | `ee213afdebee92d6a83eb0121b25eb0327d1aceb472f422362c299409fb79194` |
| `raw/class-a-static-20261129-162928.jsonl` | `8d98019b8e2c545ce888f79307be52f1d66556eb1bd81384291b151d4142468d` |

### Execution provenance

The historical `fp8_bench_sha256` in the original measurements is `6af37b48ca4b05e6a2055ddc8472bd90fda70e84ea3a08f60733317e3fc55542`. It identifies `fp8_bench.py` at commit `d3655b90`, the script that ran (`git show d3655b90:teams/05-architecture/lab5/fp8_expert_matmuls/fp8_bench.py | shasum -a 256`). `d3655b90` is a commit on this PR's branch, so it will not be on `main` after a squash merge; it stays reachable through the PR's head on GitHub (`pull/1015/head`).

The `fp8_bench.py` in this folder has sha256 `a31ca68fe86c87a8bd547f2978db215a24cfc946d6bfe7adb405284201d5a0d7`, and a new run records that hash. Its measurement code is identical to the version that ran; only what it records changed (the GPU fields, the sanitized diagnostics, the telemetry row and the message printed when no GPU is found). I checked this by comparing the syntax trees, docstrings ignored: every function is identical except `env_info`, the new `gpu_telemetry` and `run`, and the changes in `run` are only the rows it writes and that message. The checksums above verify the sanitized release artifact and report inputs.

### Archive members

| file in the release asset | what |
|---|---|
| `raw/class-a-final-20261129-135107.jsonl` | one cloud GPU (class A), dynamic compile: all 8 shapes, every M, GEMM, linear and numerics levels (one container, 8 processes, 1,953 s of process wall time; `tables.md` prints 1,887 s, the time inside the benchmark); needed to regenerate `tables.md` |
| `raw/class-a-static-20261129-162928.jsonl` | one cloud GPU (class A), static compile, linear level, one process per shape and M (one container, 37 processes, 2,482 s of process wall time; `tables.md`: 2,312 s); the dense fast path ignores `--ms`, so both its M ran in each of its two processes and the rows of the second process are used; needed to regenerate `tables.md` |
| `raw/class-a-static-check-20261129-135107.jsonl` | the first static-compile check (T2 and DeepSeek-V3, M = 16,384) |
| `raw/class-b-full-20261128-200733.jsonl` | one cloud GPU (class B): kernel support; its full-step times came from an earlier timer (the profiler's kernel sum), which favours fp8, so they are not compared |
| `raw/class-b-smoke-20261128-132216.jsonl` | smoke run on the cloud GPU (class B) with the NaN rows of finding 3 |
| `raw/class-a-full-20261128-194532.jsonl` | first run on the cloud GPU (class A) (superseded), finding 4 |
| `raw/class-a-full-v3-20261128-234246.jsonl` | a run on the cloud GPU (class A) with every arm's CUDA graph alive at once (superseded), finding 5 |
| `raw/nan-repro-class-c-20261129-120115.jsonl`, `raw/nan-repro-class-c-20261129-145634.jsonl` | two `nan_repro.py` runs on one cloud GPU (class C), finding 3 (the two files have the same sha256: the rows carry no timestamps and both runs found nothing) |
| `raw/*.log` | the asset holds 9 `.jsonl` and 7 `.log` files; each `.log` has the name of its `.jsonl`, and the two `nan-repro-class-c-*` runs have no `.log` |

## Findings along the way

1. **The compile mode moves the fp8 result more than the scaling recipe does.** At M = 16,384 the per-tensor step runs 5x to 7x faster with a static compile than with `torch.compile(dynamic=True)` at the T2 width, and 1.3x faster at the DeepSeek-V3 width (`class-a-static-check-20261129-135107.jsonl` against the dynamic run, both in the release asset); per-row 1.6x to 2.2x. The uncompiled block arm is also faster in a fresh process (1.6x at the T2 width), which points at torchao's Triton autotuning: in one process the kernels tuned at the first, smallest `M` are reused at larger `M` (torchao 0.18's blockwise activation quantizers autotune on `key=["K"]`, without `M`; in the dynamic run the block arm's first call takes 19 s at M = 128 at the T2 width and 0 s at every later `M`). A trainer that compiles fp8 linears with dynamic shapes, or tunes on one size, gives most of fp8's GEMM gain back.
2. **cuBLAS block scaling was supported on class A.** On the cloud GPU (class B), `F.scaled_mm` with (1x128, 128x128) scales raises `NotImplementedError` for unsupported hardware. torchao's Triton block GEMM runs on both GPU classes; on the cloud GPU (class A) it never beats bf16 in a full step.
3. **Compiled per-tensor fp8 sometimes returned non-finite dW on classes B and C.** Classes B and C share one GPU architecture; class A is a newer one. On the cloud GPU (class B) of the smoke and full runs, torchao's tensorwise `Float8Linear` under `torch.compile` gave NaN in dW for some linear shapes in a busy process (`class-b-smoke-20261128-132216.jsonl`: the dW error is NaN in the numerics rows of T2 up and Qwen3-30B-A3B up; `class-b-full-20261128-200733.jsonl`: MiniMax-M2 down at every M); it never happened in any run on the cloud GPU (class A). In debug runs (rows not kept) the same modules run alone gave finite results. A deliberate test, `nan_repro.py` (fill PyTorch's caching allocator with NaN or inf, free it, then build and run the module in a fresh process), gave non-finite dW in one scratch run on one cloud GPU (class C) (two of its cases, NaN and inf poison: static compile, 512 -> 768, M = 128, 24,576 of 393,216 entries; that run's output was not kept) and in none of 36 cases in two runs of the committed script (`nan-repro-class-c-*.jsonl`). Team 5's run of the original benchmark script on one cloud GPU (class B) for #1030 hit it again (A1 at M = 4,096, up linear: `finite_first`, `finite_last` and `finite_graph` all false), so it does come back on class B. It is still not deterministic, and the cause is not pinned down; a kernel reading memory it did not write first would fit, but that is not proven. A trainer that compiles fp8 linears would need a finite check on the gradients. Every row here records finiteness (`finite`, `finite_first`, `finite_last`, `finite_graph`), and the tables leave out non-finite rows. A row's `status` only says whether the call ran: a non-finite row still has `status: "ok"`, so check the `finite_*` fields (Team 5 pointed this out). (My earlier explanation, Dynamo's recompile limit, was wrong: the full run on the cloud GPU (class B) set the limit to 512 and the NaN came back; the limit is logged in the config rows from the final runs on.)
4. **Two timers can disagree by more than the effects measured.** In the first run on the cloud GPU (class A) (`class-a-full-20261128-194532.jsonl`) the profiler's kernel sum for bf16 was up to 13% above the eager time of the same step at some deciding points. For the whole DeepSeek-V3 expert with block scaling at M = 4,096 that is the difference between 1.13x (profiler sum for both arms) and 1.04x (bf16's eager time against fp8's profiler sum). Hence one timer for all arms, interleaved rounds and the 1.05x threshold.
5. **Holding several CUDA graphs alive at once crashed once.** `class-a-full-v3-20261128-234246.log`: with every arm's graph alive and replayed in turn, one shape (MiniMax-M2) failed with `CUDA error: an illegal memory access`. The final runs capture, replay and drop one arm's graph at a time (`--graph-mode rotate`).
6. **torchao's default per-tensor recipe uses e5m2 for gradients** (`Float8LinearConfig()` defaults, torchao 0.18 `float8/config.py`); its row-wise recipe uses e4m3 everywhere with power-of-2 scales (`round_scales_to_power_of_2`). Both run the forward GEMM with `use_fast_accum=True` (`gemm_config_output`).

## What runs where

| Arm | Cloud GPU class A | Cloud GPU class B | Cloud GPU class C |
|---|---|---|---|
| bf16 | yes | yes | unmeasured |
| fp8 per-tensor (`_scaled_mm`, torchao `tensorwise`) | yes | yes, with occasional non-finite dW under compilation (finding 3) | yes; non-finite dW in one scratch run, none in the two kept runs |
| fp8 per-row (`_scaled_mm` rowwise, torchao `rowwise`) | yes | yes | unmeasured |
| fp8 block, cuBLAS (`F.scaled_mm` 1x128 / 128x128) | yes | unsupported | unmeasured |
| fp8 block, torchao Triton GEMM | yes | yes | unmeasured |

## What this test cannot tell

- **Single-GPU scope.** No all-to-all, no expert parallelism, no overlap of communication with the GEMMs. fp8 halves the bytes an all-to-all of activations would move; that saving is not measured.
- **Single expert linears, not a grouped MoE kernel.** A real layer runs `E / 8` experts per GPU with uneven `M`; a grouped GEMM changes both the launch overhead and the efficiency at small `M` (Team 5 is testing one).
- **Training stability is not tested.** The numerics rows are one-step errors on synthetic inputs, not real activations or gradients of our model.
- **No MXFP8.** MXFP8 uses 1x32 block scaling and was outside this sweep.
- **Software versions matter.** torch 2.14.1+cu130, torchao 0.18.0; cuBLAS block scaling, torchao's kernels and torch.compile change between releases. A cast fused into neighbouring ops (as in DeepSeek-V3) could do better than the static-compile rows; the GEMMs-only ratio is the ceiling if casts were free (at the DeepSeek-V3 width, M = 16,384: 1.78x per-tensor and 1.44x block, against 1.32x and 1.18x measured with static compile).
- **Containers differ.** Single cells moved by up to 17% between containers on the cloud GPU (class A) (see "Run to run"); read the tables to about that precision.

## Reproduce

From `teams/05-architecture/lab5/fp8_expert_matmuls/`, on one cloud GPU with FP8 support and the pinned versions (Python 3.12, torch 2.14.1+cu130, torchao 0.18.0). Install: `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 && pip install torchao==0.18.0 numpy`. The plain command for one process is `mkdir -p raw && python fp8_bench.py --out raw/class-a-run.jsonl` (`--smoke` for two shapes; `--only`, `--ms`, `--compile`, `--skip-gemm` to narrow it). [`run_fp8_bench.py`](run_fp8_bench.py) runs the same script once per shape (with `--ms-each`, once per shape and M, so each M gets a fresh compile), so a crash loses one shape (or one shape and M), then joins the parts into `raw/<run_id>.jsonl` (the start of the run id and of the file name is `--prefix`: a neutral run label, here `class-a`) and writes the per-process log to `raw/<run_id>.log`. Each process writes its part under `raw/<run_id>.parts/` as it goes, so a run that stops half way keeps every row written so far. The runner uses the GPU assigned to the process. The two kept runs on the cloud GPU (class A) were made by an earlier driver script that split the sweep into processes the same way (it is not in this folder; the benchmark, `fp8_bench.py`, is the one described in [execution provenance](#execution-provenance)); with this file they are these commands (`run_fp8_bench.py` itself has only run on a CPU, with a stand-in benchmark. The commands use the archived shape order and combine the newest static runs by timestamp):

```bash
SHAPES=T2-dryrun2,Qwen3-30B-A3B,A1-design,B3-design,MiniMax-M2,Qwen3-235B-A22B,DeepSeek-V3
python run_fp8_bench.py --prefix class-a --tag final --compile-mode dynamic --fast-accum-both \
    --only $SHAPES,T2-dense-fastpath                                                    # one process per shape, ~33 min
python run_fp8_bench.py --prefix class-a --tag static-main --compile-mode static --skip-gemm --skip-numerics \
    --ms-each 512,2048,4096,8192,16384 --only $SHAPES                                    # one process per shape and M, 35 processes, ~40 min
python run_fp8_bench.py --prefix class-a --tag static-fastpath --compile-mode static --skip-gemm --skip-numerics \
    --ms-each 2048,16384 --only T2-dense-fastpath                                        # 2 processes
static_main=(raw/class-a-static-main-*.jsonl)
static_fastpath=(raw/class-a-static-fastpath-*.jsonl)
main_run=${static_main[${#static_main[@]}-1]%.jsonl}
fastpath_run=${static_fastpath[${#static_fastpath[@]}-1]%.jsonl}
combined=raw/class-a-static-$(date +%Y%m%d-%H%M%S)
cat "$main_run.jsonl" "$fastpath_run.jsonl" > "$combined.jsonl"  # later rows win
python -c "import json, sys; json.dump(sum((json.load(open(f)) for f in sys.argv[1:3]), []), open(sys.argv[3], 'w'), indent=1)" \
    "$main_run.log" "$fastpath_run.log" "$combined.log"
```

For finding 3, use `python run_fp8_bench.py --nan-repro --prefix class-c`.

To reproduce the checked-in tables and charts on CPU, unpack the [sanitized release asset](#raw-data-release-asset) and run the following commands with the pinned torch version.

```bash
python fp8_report.py raw/class-a-final-20261129-135107.jsonl raw/class-a-static-20261129-162928.jsonl \
    --label "class-a-final-20261129-135107.jsonl:one cloud GPU (class A), dynamic compile" \
            "class-a-static-20261129-162928.jsonl:one cloud GPU (class A), static compile, fresh process per M" > tables.md
python fp8_chart.py raw/class-a-final-20261129-135107.jsonl raw/class-a-static-20261129-162928.jsonl \
    --label "class-a-final-20261129-135107.jsonl:one cloud GPU (class A), dynamic compile" \
            "class-a-static-20261129-162928.jsonl:one cloud GPU (class A), static compile, fresh process per M" --out fp8_speedup
```

CPU tests of the quantizers, layouts, scale contract, timing loops (with fake CUDA events and graphs), report, chart and the run script (with a stand-in `fp8_bench.py` and a fake `subprocess.run`), from the repository root (48 tests; the graph-versus-eager self-check runs only on a GPU; they need the pinned torch, 2.14.1: with an older torch `GemmLayoutTests::test_scale_shapes_meet_the_scaled_mm_contract` fails, because its meta check for `_scaled_mm` accepts only tensorwise and rowwise scales):

```bash
python -m pytest teams/05-architecture/tests/test_fp8_expert_matmuls.py -q
```
