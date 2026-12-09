# T04 R1: KE-gram and layer-attention gates at the production config (CPU), and the per-step timers

Production readiness task 1 (TSAI, 3 Dec): *KE-gram g2 and g3 and layer attention: a CPU test in era-v5-lab that checks shapes,
dtypes and gradients at the production config, and a speed number per step on one GPU.* This folder holds the KE-gram gate and, since 3 Dec
evening, the gate for the production layer attention (`v5/model/lattn.py`, published by TSAI at `402885f`; the lab DepthAttention
arm in #1303 is a different module). It adds to #1303 (Avnish), which holds the two-rank mask check and a first set of KE-gram checks
at a small synthetic table; the two do not overlap in files. What this folder adds:

- **numbers, not only shapes**: memory, gate increment and every gradient are compared with an independent float64 implementation
  of the formula in the `kegram.py` docstring (advanced indexing, no `embedding_bag`), and five positions are re-derived with plain
  Python loops;
- **the production table and codec**: the p1536 raw byte table (131,072 ids, 32 byte positions, sha256 `e19a6cae…`) and
  onehot8192 (G = I(256), Phi = I(32), D = 8,192), not a toy table;
- **self-contained**: a read-only pinned copy of the published `kegram.py` (`v5_pin/`, sha256 in `PIN.json`, commit `f4af28c`) runs
  when no review checkout is set, so the test never skips; set `KE2_V5_REVIEW` to test a live checkout instead;
- **the join**: `block_input()` is the `pre_spread` interface model.py needs (block in `kegram_layers` → `h + gate(h, memory)`,
  every other block → `h`), and the gate checks that only block 1 changes;
- **a timer that also runs on CPU** (`bench_kegram_step.py`), so the GPU run is one command.

Production settings used (TSAI, 3 Dec): `kegram_n=3`, `kegram_layers=(1,)`, `kegram_join="pre_spread"`, `hash_slots=0`.
Width and depth are **inputs** (`--d-model`, `--n-layer`; the briefing on 5 Dec sets them). The runs below use 1,024 and 16 as
placeholders.

## Files

| File | What |
|---|---|
| `kegram_gate.py` | the gate: `run(GateConfig) -> report`, CLI with `--json`; `block_input()` = the pre_spread join |
| `lattn_gate.py` | the layer-attention gate: `run(LattnConfig) -> report`, CLI with `--json`; float64 reference of the lattn.py docstring |
| `bench_lattn_step.py` | ms per block and per step (sum over blocks 1..L-1) of layer attention, forward and backward, `--device cuda` or `cpu` |
| `bench_kegram_step.py` | ms per KE-gram step (memory + gate, forward and backward) on `--device cuda` or `cpu`; `needs GPU run` without CUDA; reports the hardware type only (GPU memory class), `--device-name` adds the product name |
| `v5_pin/` | pinned copies of `v5/model/kegram.py`, `norms.py` (`f4af28c`) and `lattn.py` (`402885f`) from `theschoolofai/era-v5-review-team-04`, read-only fallback |
| `results/kegram_gate_p1536_d1024_cpu.json` | the full report of the run below |
| `results/bench_kegram_step_cpu_d1024.json` | the CPU timing below |
| `results/lattn_gate_d1024_cpu.json`, `results/bench_lattn_step_cpu_d1024.json` | the layer-attention report and CPU timing below |
| `../tests/test_lattn_gate.py` | pytest: layer attention with 1 and 4 heads at `KE2_LATTN_D_MODEL` / `KE2_LATTN_N_LAYER` |
| `../tests/test_kegram_gate.py` | pytest: n = 2 and 3 at a synthetic table, and the p1536 table at `KE2_KEGRAM_D_MODEL` / `KE2_KEGRAM_N_LAYER` |

## Checks

| Check | Passes when |
|---|---|
| `source` | which `kegram.py` ran, its sha256, whether it equals the pin; the table and its sha256 |
| `config` | n, L, C = 256, D = 8,192, no hash parameters, `scale = 1/sqrt(2 n_layer)` |
| `shapes` | `tables.cell`, `tables.w` [V, 32]; `cells()` [n·256·32, d]; memory, increment, block input [B, T, d]; all finite |
| `dtype_fp32` | int64 cells, fp32 weights, memory, increment, parameters |
| `dtype_bf16_model` | after `model.to(bf16)`: parameters bf16, `tables.w` **fp32**, `cells()` and memory **fp32**, increment bf16 |
| `dtype_autocast` | CPU autocast bf16 with fp32 parameters: memory fp32 and bitwise equal to the plain run; increment in the hidden dtype |
| `grads_fp32`, `grads_bf16_model` | every parameter (G, Phi, W, Wk, s) and the hidden state get a finite, non-zero gradient |
| `parity_memory`, `parity_gate`, `parity_grads` | relative error vs the float64 reference < 1e-4 (observed 1e-7 to 1e-5); loops vs vectorised reference < 1e-9 |
| `doc_reset` | a packed row [doc A \| doc B] is bitwise equal to the two documents run separately; without `doc_ids` it differs |
| `placement` | with `kegram_layers=(1,)` only block 1 changes its input, by exactly the gate increment, in the hidden dtype |
| `determinism` | two identical forward calls are bitwise equal |
| `edges` | T = 1, T < n, B = 1, the largest id: right shape, finite, parity < 1e-4; **T = 0 is reported, not gated** (raises at f4af28c, fixed in review PR #1) |
| `speed_cpu` | informational: ms per step on this CPU |

## Run

```sh
RUN="uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python"
$RUN teams/04-ke2/kegram_gate/kegram_gate.py --d-model 1024 --n-layer 16 --batch 2 --seq 256 \
     --json teams/04-ke2/kegram_gate/results/kegram_gate_p1536_d1024_cpu.json
$RUN -m pytest teams/04-ke2/tests/test_kegram_gate.py -q
$RUN teams/04-ke2/kegram_gate/bench_kegram_step.py --device cpu --dtype fp32 --d-model 1024 --n-layer 16 --kegram-n 3 --hash-slots 0 \
     --batch 2 --seq 256 --table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --warmup 3 --steps 10   # CPU dry check
$RUN teams/04-ke2/kegram_gate/bench_kegram_step.py --device cuda --dtype bf16 --d-model <width> --n-layer <depth> --kegram-n <n> \
     --hash-slots <slots> --batch <rows> --seq <length> --table <raw byte table .npz> --warmup <w> --steps <s>   # needs GPU run
```

## Output (CPU, torch 2.14.1, 3 Dec)

```text
PASS source            {"source": "pinned copy (v5_pin)", "kegram_sha256": "259c8be8…a4500c", "pin_commit": "f4af28c", "matches_pin": true, "table": "raw_table_P32.npz", "sha256": "e19a6cae…a39b0", "V": 131072, "P": 32}
PASS config            {"d_model": 1024, "n_layer": 16, "kegram_n": 3, "kegram_layers": [1], "kegram_join": "pre_spread", "hash_slots": 0, "L": 32, "batch": 2, "seq": 256, "D": 8192, "has_hash_params": false, "scale": 0.1767766952966369}
PASS shapes            {"tables.cell": [131072, 32], "tables.w": [131072, 32], "cells": [24576, 1024], "memory": [2, 256, 1024], "increment": [2, 256, 1024], "block_input": [2, 256, 1024]}
PASS dtype_fp32        {"tables.cell": "torch.int64", "tables.w": "torch.float32", "cells": "torch.float32", "memory": "torch.float32", "increment": "torch.float32"}
PASS grads_fp32        {"h_grad": "torch.float32"}
PASS parity_memory     {"rel_err": 3.44e-07, "loop_vs_vectorised_abs": 2.08e-17, "positions_checked_by_loops": [[0, 0], [0, 1], [1, 255], [0, 128], [0, 129]], "tol": 0.0001}
PASS parity_gate       {"rel_err": 4.34e-07, "rn_eps": 1.1920928955078125e-07, "tol": 0.0001}
PASS parity_grads      {"rel_err": {"G": 4.53e-06, "Phi": 1.42e-05, "W": 4.62e-07, "s": 2.60e-07, "Wk.weight": 9.52e-07, "hidden": 1.24e-07}, "tol": 0.0001}
PASS doc_reset         {"packed_equals_separate_bitwise": true, "max_abs": 0.0, "without_doc_ids_differs": true, "first_token_of_doc_B_reads_only_itself": true}
PASS placement         {"blocks_changed": [1], "kegram_layers": [1], "join": "pre_spread"}
PASS determinism       {"memory_bitwise": true, "increment_bitwise": true}
PASS dtype_bf16_model  {"tables.w": "torch.float32", "cells": "torch.float32", "memory": "torch.float32", "increment": "torch.bfloat16", "memory_rel_err_vs_fp32": 0.00203, "increment_rel_err_vs_fp32": 0.00634}
PASS grads_bf16_model  {"h_grad": "torch.bfloat16"}
PASS dtype_autocast    {"memory": "torch.float32", "increment_for_fp32_hidden": "torch.float32", "increment_for_bf16_hidden": "torch.bfloat16", "memory_rel_err_vs_no_autocast": 0.0}
PASS edges             {"T=1": [2, 1, 1024], "T<n": [2, 2, 1024], "B=1": [1, 256, 1024], "largest_id": [1, 3, 1024], all finite, parity < 4e-7; "T=0": raises at f4af28c (informational)}
INFO speed_cpu         {"hardware": "cpu, 6 threads", "torch": "2.14.1", "tokens_per_step": 512, "ms_per_step_median": 101.1, "cells_build_ms_forward_only": 37.5}
KEGRAM_GATE_PASS
```

pytest: `3 passed` (n = 2 and n = 3 at the synthetic table; the p1536 table at width 256, depth 8 by default).

The same gate run with `--review` pointed at review PR #1's head (`41b6262`): `KEGRAM_GATE_PASS`, and T = 0 then returns `[2, 0, d]`.

## Speed

| Hardware type | Mode | Tokens per step | ms per KE-gram step (median of 10) | of which cell-table build (forward) |
|---|---|---:|---:|---:|
| CPU, 6 threads | fp32 | 512 | 102.2 | 36.0 |
| GPU | bf16 | production batch | **needs GPU run** | |

Scope: KE-gram memory + gate at one block, forward and backward; not a full model or optimizer step. The cell-table build
(`cells()`: two einsums over G, Phi, W, about 2·3·256·256·32·d flops) is paid once per step whatever the token count, so at the
production tokens per step it amortises; at 512 tokens it is a third of the time.

## Layer attention (lattn.py)

In plain terms: block k may look back at what every earlier block changed (its *delta*, output minus input), weigh those changes by how
well they match its own input, and add a small normalised mix to its output. No learned parameters; `alpha = 1/sqrt(2 L)`.

| Check | Passes when |
|---|---|
| `config` | `alpha = 1/sqrt(2 n_layer)`, no parameters, block index in range |
| `identity`, `one_delta` | no deltas → `y` unchanged; one delta → `mix == delta_0` bitwise |
| `parity_h1`, `parity_hH_full_norm`, `parity_hH_slice_norm` | output, mix and the gradients to x, y and every delta vs a float64 loop implementation < 1e-4 (observed < 1e-6) |
| `head_independence` | with per-slice norm, head 0 ignores the other slices (bitwise); with full-width norm it does not, as the interface note says |
| `dtypes` | fp32 in → fp32 out; bf16 in → bf16 out and mix, within 2e-2 of float64 (fp32 softmax, weights cast to the delta dtype) |
| `grads`, `determinism` | x, y and every delta get finite non-zero gradients; two calls are bitwise equal |
| `eps_seam` | **informational**: `lattn.py` keeps its own `RN_EPS`, so `norms.set_rn_eps()` does not reach it (fix in review PR #5) |

```sh
$RUN teams/04-ke2/kegram_gate/lattn_gate.py --d-model 1024 --n-layer 16 --n-heads 1 --batch 2 --seq 256 --json teams/04-ke2/kegram_gate/results/lattn_gate_d1024_cpu.json
$RUN -m pytest teams/04-ke2/tests/test_lattn_gate.py -q
$RUN teams/04-ke2/kegram_gate/bench_lattn_step.py --device cpu --dtype fp32 --d-model 1024 --n-layer 16 --n-heads 1 --batch 1 --seq 512 \
     --warmup 2 --steps 5 --all-blocks
$RUN teams/04-ke2/kegram_gate/bench_lattn_step.py --device cuda --dtype bf16 --d-model <width> --n-layer <depth> --n-heads <heads> \
     --batch <rows> --seq <length> --warmup <w> --steps <s> --all-blocks   # needs GPU run
```

Output (CPU, torch 2.14.1, width 1,024, depth 16, deepest block = 15 deltas, 512 tokens): `LATTN_GATE_PASS`; parity out 6.8e-8 /
1.1e-7 / 8.7e-8, mix 4.2e-7 / 5.8e-7 / 4.4e-7, gradients < 6e-7 for the three head settings; bf16 output 4.9e-3 from float64;
`eps_seam`: own list changes the output, the norms list does not. pytest: `2 passed`.

| Hardware type | Mode | Tokens | ms, deepest block (15 deltas) | ms, block 1 | ms per step, sum over blocks 1..15 |
|---|---|---:|---:|---:|---:|
| CPU, 6 threads | fp32 | 512 | 35.0 | 5.0 | 325.7 |
| GPU | bf16 | 4,096 | **needs GPU run** | | |

Memory grows with depth: block k stacks k deltas of [B, T, d] (`torch.stack`), which is why layer attention at 24 layers fits
4,096 tokens on a 16 GB card at width 4,096 where KE-gram fits 32,768 (Yasir, 3 Dec).

## Where layer attention's extra memory goes (5 Dec follow-up)

TSAI's status of Sat 5 Dec: at d_model 1536, 12 layers, bf16, 4 heads, 8,192 tokens, reversible mode, layer attention costs +2.65 GiB and
+6.7% per step on its stack; the saved deltas are only 0.28 GiB, "the rest is temporary work inside the mix", and it "can run per head
slice if memory matters at production size". `lattn_saved_bytes.py` counts, with `torch.autograd.graph.saved_tensors_hooks`, the bytes
one block's layer attention keeps for the backward pass beyond its inputs (x, y, the k deltas), on any device, for three ways of
computing the same block output, and checks them against each other. It is an exact count of retained bytes, not a peak measurement
(the GPU peak also holds transient temporaries; `bench_lattn_step.py --json` records `peak_memory_mib`).

Reading of the pinned `lattn_mix` (402885f): `torch.stack` copies the k deltas into one `[B, T, k, d]` tensor; `rn` runs `F.rms_norm`
on `.float()` of it, and rms_norm keeps that fp32 copy for its backward; the fp32 normalised stack is kept by the score einsum; the
stacked deltas are kept by the value einsum. Three k-deep copies per block, at 2 + 4 + 4 bytes per element in bf16.

```text
python teams/04-ke2/kegram_gate/lattn_saved_bytes.py --d-model 1536 --n-layer 12 --n-heads 4 --seq 8192 --dtype bf16 --all-blocks --json teams/04-ke2/kegram_gate/results/lattn_saved_bytes_cpu_d1536_l12_h4_s8192_bf16.json
```

Kept for backward beyond the inputs, MiB (CPU, bf16, torch 2.14.1; one delta is 24 MiB, all 11 deltas 264 MiB):

| block k | production | per head slice | recompute (checkpoint) | three k-deep stacks, analytic |
|---|---|---|---|---|
| 1 | 264 | 264 | 48 | 120 |
| 4 | 625 | 625 | 48 | 480 |
| 8 | 1106 | 1106 | 48 | 960 |
| 11 | 1466 | 1466 | 48 | 1320 |
| sum over blocks 1..11 (a stored stack keeps all at once) | 9519 | 9519 | 528 | |

- Deepest block: production keeps 1466 MiB (1.43 GiB) for 264 MiB of deltas, about 5.6x; the three k-deep
  stacks account for 1320 MiB and the rest is O(B T d) (the fp32 x, its normalised copy, the mix and its rn).
  In a reversible stack this is what one block holds during its backward, which is the scale of TSAI's +2.65 GiB once transient
  temporaries and gradients of these copies are added.
- Per head slice (TSAI's suggestion), implemented like for like, keeps exactly the same bytes: slicing by head shrinks the transient
  working set to about 1/H of production's but not what autograd retains. Output within one bf16 ulp of production (max abs diff
  0.03125), not bit-identical.
- Recompute (the production mix under `torch.utils.checkpoint`, bit-identical output) keeps 48 MiB at the deepest block,
  only the rn(mix) tail, and recomputes the mix in backward (the mix is +6.7% of the step, so the recompute is bounded by that).

Tests: `teams/04-ke2/tests/test_lattn_saved_bytes.py` (production keeps the three stacks, recompute keeps only the depth-independent
tail, alternatives match production, `measure_block` frees what it counts, `--allocator-check` refuses without CUDA): `6 passed`, none
skipped (`results/test_lattn_saved_bytes_cpu.log`).

### GPU run at the same shape (one 16 GB GPU)

Code: era-v5-lab `c5d47fc3`, clean tree. Review checkout at `402885f`, `lattn.py` sha256 equal to the pin; torch 2.14.1+cu130. Each JSON
has its log next to it in `results/`
(same name, `.log`: the command, the exit code, the full output).

**The count holds on the GPU** (`lattn_saved_bytes.py --device cuda --allocator-check`,
`results/lattn_saved_bytes_gpu_d1536_l12_h4_s8192_bf16.json`). The GPU counts equal the CPU counts above for every block and arm, and
so does the parity. For each arm, every block's forward runs with the graphs kept; the allocator's requested bytes, less the 11 block
outputs (264 MiB), grow by exactly the summed count:

| arm | counted, bytes | allocator, bytes |
|---|---:|---:|
| production | 9,981,526,016 (9,519.1 MiB) | 9,981,526,016 |
| per head slice | 9,981,526,016 | 9,981,526,016 |
| recompute | 554,008,576 (528.3 MiB) | 554,008,576 |

Fix found on the way: `SavedCounter.pack` returned the saved tensor itself. For a tensor that is the output of the op saving it
(softmax, rms_norm) that makes a reference cycle through autograd's graph, which Python's gc cannot free, so every measured graph stayed
in memory: with `--device cuda --all-blocks` at this shape the run went out of memory on the 16 GB card. It now returns `t.detach()`
(same storage, same count); the new test fails on the old line and passes on the new one.

**The timer** (`bench_lattn_step.py --all-blocks --warmup 40`, through `src/run_capped.py`,
`results/bench_lattn_step_gpu_d1536_l12_h4_s8192.json`): layer attention only, forward and backward. Blocks 1 to 11 sum to 324.6 ms;
block 11 takes 47.1 ms. Peak 3,160.6 MiB, at the deepest block. Across the 11 block shapes the caching allocator reserved 13.06 GiB,
which is why `--all-blocks` runs under the cap on a 16 GB card. These ms are this card's; they are not comparable with TSAI's step time.

Against TSAI's +2.65 GiB: the timer's peak includes x, y and the upstream gradient (3 x 24 MiB), which the model holds with lattn off
too, and the timer's own copies of x, y and the 11 deltas (13 x 24 MiB), which the model does not make. Less those 384 MiB it is
2,776.6 MiB, 2.71 GiB, within 0.06 GiB of TSAI's +2.65 GiB. The peak comes in the backward pass; it combines the deltas (264 MiB), what
the deepest block keeps for its backward (1,466 MiB, above) and the backward's own working memory.

**11 deltas against TSAI's 12** (TSAI, #1439 review). Block k sees k deltas, so with 12 layers the deepest block reads 11: 264 MiB,
0.258 GiB at this shape. TSAI's 0.28 GiB of saved deltas is 12 x 24 MiB. The timer, this count and #1327's gate 5 all hold 11 (L - 1).
The 1.43 GiB above is retained bytes, not a peak; the timer's 3,160.6 MiB is the GPU peak.

The gate at this shape: `KE2_LATTN_D_MODEL=1536 KE2_LATTN_N_LAYER=12` with `tests/test_lattn_gate.py`, `2 passed`
(`results/test_lattn_gate_d1536_l12.log`).

```text
export KE2_V5_REVIEW=<review checkout at 402885f>
python -B teams/04-ke2/src/run_capped.py teams/04-ke2/kegram_gate/lattn_saved_bytes.py --device cuda --allocator-check --d-model 1536 --n-layer 12 --n-heads 4 --seq 8192 --dtype bf16 --all-blocks --json teams/04-ke2/kegram_gate/results/lattn_saved_bytes_gpu_d1536_l12_h4_s8192_bf16.json
python -B teams/04-ke2/src/run_capped.py teams/04-ke2/kegram_gate/bench_lattn_step.py --device cuda --d-model 1536 --n-layer 12 --n-heads 4 --batch 1 --seq 8192 --dtype bf16 --all-blocks --warmup 40 --steps 10 --json teams/04-ke2/kegram_gate/results/bench_lattn_step_gpu_d1536_l12_h4_s8192.json
KE2_LATTN_D_MODEL=1536 KE2_LATTN_N_LAYER=12 python -B -m pytest -p no:cacheprovider -q teams/04-ke2/tests/test_lattn_gate.py
python -B -m pytest -p no:cacheprovider -q teams/04-ke2/tests/test_lattn_saved_bytes.py
```

## Not covered

The fused CUDA kernels and the model's own `pre_spread` code are not in the review repository; `block_input()` is the interface
the KE-gram gate assumes. What a block's *delta* is in the 4-stream mHC stack is open in `lattn.py` itself; the gate uses plain
`[B, T, d]` tensors as the module does.
