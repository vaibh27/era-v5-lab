# R1: layer attention bit-equal across separate processes

Production resumes from checkpoints and must reproduce the same bits, so a layer-attention implementation must give
bit-equal output and gradients in two SEPARATE processes, not only twice inside one process. The merged R1 work checked
repeatability within one process only:

- `results/timing/r1_lattn_chunked/README.md` (#1637): the chunked arm "and its rerun" are bit-equal, both in one process.
- `results/timing/fused_lattn_mix/README.md` (#1684, #1692): "It does not establish cross-process determinism."

`src/timing/lattn_two_process.py` closes that gap. It is the referee of `handoff/kas_v2_speed/check_determinism.py`
(bit-equal twice, under torch's default algorithms and under `torch.use_deterministic_algorithms(True)`, the setting
Team 5's trainer runs with) applied to the layer-attention arms, with every repeat in a fresh child process. The parent
starts `--runs` children per arm and mode; each builds the same inputs from `--seed`, runs one forward and backward of
block `--block`, and writes the output and every input gradient (x, y and each delta) to a temporary `.pt` file with a
sha256 per tensor. The parent compares the first process with every other one with `torch.equal` and the sha256 (so
`-0.0` against `0.0` counts as different bits), and reports bit-equal yes/no and the largest absolute difference when
not. Per child it records torch's version, the device type as a generic word (`cpu` or `cuda gpu`), the thread count
and the deterministic flag. The `.pt` files are temporary and not kept.

The arms are `bench_lattn_chunked.py`'s (`unchunked`, `chunked`, `chunked_ckpt`: its `Bench` builds the inputs and
points the pinned module's `lattn_mix` at the arm's mix; nothing is copied) and `fused` (the Triton prototype of
`fused_lattn_triton.py`, wired through the chunked adapter as `bench_fused_lattn.py` wires it). `fused` is CUDA only:
without a GPU it is reported as `needs GPU run`, not skipped silently and not an error. A test plants a candidate arm
that adds `torch.rand` noise from a per-process seed and checks the referee reports it as not bit-equal.

## How it was run (CPU)

| Item | Value |
|---|---|
| Code | 6d64daaf. Every log names it on its second line |
| Hardware type | one CPU, 6 torch threads in every child (recorded per child in the JSON); torch 2.14.1, python 3.11.4 |
| Sources | `lattn.py` 7d32fb36 from `kegram_gate/v5_pin` (matches the pin); `chunked_lattn.py` 2f9bad29 |
| Shape values given | width 64, 6 layers, batch 2, seq 32, block 5 (the deepest: 5 deltas), chunk 8, seed 0, 3 processes per arm and mode |
| Heads given | 1 with per-slice norm off, and 4 with per-slice norm on |
| dtypes given | fp32 and bf16 |
| Arms given | `unchunked chunked chunked_ckpt fused` |
| Files | `cpu_<dtype>_h1.json` / `.log` and `cpu_<dtype>_h4_slice.json` / `.log`, one JSON report and one log per run |

Every value above was given on the command line; the script has no default for any of them. The four commands (from
the lab root; the first line of each log):

```
python -B teams/04-ke2/src/timing/lattn_two_process.py --review teams/04-ke2/kegram_gate/v5_pin --device cpu --dtype fp32 --d-model 64 --n-layer 6 --batch 2 --seq 32 --n-heads 1 --per-slice-norm off --block 5 --chunk-size 8 --seed 0 --runs 3 --arms unchunked chunked chunked_ckpt fused --out teams/04-ke2/results/timing/lattn_two_process/cpu_fp32_h1.json
python -B teams/04-ke2/src/timing/lattn_two_process.py --review teams/04-ke2/kegram_gate/v5_pin --device cpu --dtype fp32 --d-model 64 --n-layer 6 --batch 2 --seq 32 --n-heads 4 --per-slice-norm on --block 5 --chunk-size 8 --seed 0 --runs 3 --arms unchunked chunked chunked_ckpt fused --out teams/04-ke2/results/timing/lattn_two_process/cpu_fp32_h4_slice.json
python -B teams/04-ke2/src/timing/lattn_two_process.py --review teams/04-ke2/kegram_gate/v5_pin --device cpu --dtype bf16 --d-model 64 --n-layer 6 --batch 2 --seq 32 --n-heads 1 --per-slice-norm off --block 5 --chunk-size 8 --seed 0 --runs 3 --arms unchunked chunked chunked_ckpt fused --out teams/04-ke2/results/timing/lattn_two_process/cpu_bf16_h1.json
python -B teams/04-ke2/src/timing/lattn_two_process.py --review teams/04-ke2/kegram_gate/v5_pin --device cpu --dtype bf16 --d-model 64 --n-layer 6 --batch 2 --seq 32 --n-heads 4 --per-slice-norm on --block 5 --chunk-size 8 --seed 0 --runs 3 --arms unchunked chunked chunked_ckpt fused --out teams/04-ke2/results/timing/lattn_two_process/cpu_bf16_h4_slice.json
```

## Results (CPU): bit-equal across 3 processes, output and every input gradient

Each cell: bit-equal across the three processes (yes/no), for the output, grad_x, grad_y and grad_delta_0..4 together.
Where it reads `yes`, the largest absolute difference is 0 for every tensor, and every tensor's sha256 is the same in
all three processes (the JSON lists them).

### unchunked (the pinned module as it is)

| mode | fp32, 1 head | fp32, 4 heads, per-slice norm | bf16, 1 head | bf16, 4 heads, per-slice norm |
|---|---|---|---|---|
| default algorithms | yes | yes | yes | yes |
| `use_deterministic_algorithms(True)` | yes | yes | yes | yes |

### chunked (#1627's mix in sequence chunks of 8, no recompute)

| mode | fp32, 1 head | fp32, 4 heads, per-slice norm | bf16, 1 head | bf16, 4 heads, per-slice norm |
|---|---|---|---|---|
| default algorithms | yes | yes | yes | yes |
| `use_deterministic_algorithms(True)` | yes | yes | yes | yes |

### chunked_ckpt (chunks of 8, each chunk checkpointed and recomputed in the backward)

| mode | fp32, 1 head | fp32, 4 heads, per-slice norm | bf16, 1 head | bf16, 4 heads, per-slice norm |
|---|---|---|---|---|
| default algorithms | yes | yes | yes | yes |
| `use_deterministic_algorithms(True)` | yes | yes | yes | yes |

### fused (Triton prototype, CUDA only)

| mode | fp32, 1 head | fp32, 4 heads, per-slice norm | bf16, 1 head | bf16, 4 heads, per-slice norm |
|---|---|---|---|---|
| default algorithms | needs GPU run | needs GPU run | needs GPU run | needs GPU run |
| `use_deterministic_algorithms(True)` | needs GPU run | needs GPU run | needs GPU run | needs GPU run |

Without CUDA the referee reports the fused arm as `needs GPU run` in all four files. On a GPU the two 4-head runs would
be reported `not supported` instead, since the prototype takes one head with the full-width norm only; the 1-head runs
are the ones a GPU run answers.

## GPU rows: needs GPU run

One row per R1 stage of `results/timing/r1_rerun/stages_used.json`. The stage values below are the values that file
gives (width, seq_len, rows, layers, lattn_heads); they are typed on the command line, the script has no default for
any of them. The per-slice norm is off, as `r1_rerun.py`'s FIXED_CONFIG and #1637's run have it; the block is the
deepest (layers - 1); chunk 512 is the chunk size #1637 and #1692 timed; bf16 is the R1 dtype; 3 processes. The review
checkout is the one at 402885f (its `lattn.py` matches the pin). Run from the lab root on a machine with one GPU.

| stage | width | seq_len | rows | layers | heads | block | result |
|---|---:|---:|---:|---:|---:|---:|---|
| s4096 | 4096 | 4096 | 1 | 24 | 1 | 23 | needs GPU run |
| s8192 | 4096 | 8192 | 1 | 24 | 1 | 23 | needs GPU run |
| w2048_s2048_r4 | 2048 | 2048 | 4 | 16 | 1 | 15 | needs GPU run |

```
python -B teams/04-ke2/src/timing/lattn_two_process.py --review <review checkout at 402885f> --device cuda --dtype bf16 --d-model 4096 --n-layer 24 --batch 1 --seq 4096 --n-heads 1 --per-slice-norm off --block 23 --chunk-size 512 --seed 0 --runs 3 --arms unchunked chunked chunked_ckpt fused --out teams/04-ke2/results/timing/lattn_two_process/cuda_bf16_s4096.json
python -B teams/04-ke2/src/timing/lattn_two_process.py --review <review checkout at 402885f> --device cuda --dtype bf16 --d-model 4096 --n-layer 24 --batch 1 --seq 8192 --n-heads 1 --per-slice-norm off --block 23 --chunk-size 512 --seed 0 --runs 3 --arms unchunked chunked chunked_ckpt fused --out teams/04-ke2/results/timing/lattn_two_process/cuda_bf16_s8192.json
python -B teams/04-ke2/src/timing/lattn_two_process.py --review <review checkout at 402885f> --device cuda --dtype bf16 --d-model 2048 --n-layer 16 --batch 4 --seq 2048 --n-heads 1 --per-slice-norm off --block 15 --chunk-size 512 --seed 0 --runs 3 --arms unchunked chunked chunked_ckpt fused --out teams/04-ke2/results/timing/lattn_two_process/cuda_bf16_w2048_s2048_r4.json
```

Notes for the GPU run:

- Under the deterministic mode a CUDA child gets `CUBLAS_WORKSPACE_CONFIG=:4096:8` when unset, as the trainer does, and
  torch raises on an operation with no deterministic implementation; such a child is reported as an `error` for that
  arm and mode, with the message, and the other arms still run.
- The children do not run under `src/run_capped.py`. At s8192 the unchunked arm did not fit under the 90% cap on the
  R1 card (#1637); without the cap it may fail with out of memory (reported as an `error` for that arm) or, on a card
  that spills to system memory, run slowly. The chunked and fused arms fit there.
- `bench_fused_lattn.py` ran the fused prototype in bf16 only; the bf16 commands above match that.

## What this does not show

- **CPU only, at a small shape.** Bit-equality across processes on one CPU at width 64 and seq 32 does not establish it
  on a GPU at the R1 stages: GPU reductions and library kernel choices are the usual source of cross-process
  differences, and none of that ran here. The GPU rows above are open.
- **The same machine, the same thread count, the same torch build in every process.** Every child here had 6 threads.
  A resume on a different machine, with a different thread count or a different torch version, is not covered; the
  JSON records all three per child so such a comparison can be read off when the files come from different runs.
- **One block's layer attention, not a training step.** The inputs x, y and the deltas are random tensors from one seed;
  the check is the layer attention's computation, not the trainer's data pipeline, optimizer or checkpoint format.
- **The fused arm did not run.** It is reported as `needs GPU run`; its cross-process determinism on a GPU is exactly
  what #1692's README left open, and this run does not change that.
- **Deterministic mode on CPU hit no operation without a deterministic implementation.** On CUDA it may; the referee
  then reports an error for that arm, which is a finding, not a pass.
- **No timing.** This referee measures bits, not time or memory; those are #1637's and #1692's tables.
