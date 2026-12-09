# R1: layer attention in sequence chunks, measured (#1627 follow-up)

#1627 added `src/timing/chunked_lattn.py`, which calls the pinned `lattn_mix` on sequence chunks, and asked for a CUDA
comparison at the three R1 stages of #1526: unchunked, chunked, and chunked with checkpointing, under the same memory
cap. This folder holds that comparison.

## What changed in the adapter first

Two changes to `chunked_lattn_mix`, made before the run (commit b89488af):

1. **One split per tensor.** #1627 cut each chunk with `delta[:, start:stop]`. In the backward, every slice gives a
   `SliceBackward0`, which builds a full-size zero gradient for its input. That is one full-size tensor per chunk and per
   delta. The adapter now splits each tensor once with `torch.split`; one `SplitBackward0` per tensor concatenates the
   chunk gradients once. A test checks the backward graph: no `SliceBackward0`, one `SplitBackward0` per tensor.
2. **No defaults.** `n_heads`, `per_slice_norm` and `recompute` are keyword-only and required. `n_heads` is a stage
   value (TSAI, 6 Dec), and `recompute` is the switch this comparison measures.

The maths is unchanged: the mix normalises and reduces over width and depth, never across sequence positions, so a chunk
computes what the whole sequence computes for those positions.

## How it was run

| Item | Value |
|---|---|
| Code | b89488af. Every timer log names it on its second line |
| Command | `python -B teams/04-ke2/src/r1_lattn_chunked.py --review-root <review checkout at 402885f> --out teams/04-ke2/results/timing/r1_lattn_chunked --stages teams/04-ke2/results/timing/r1_rerun/stages_used.json --dtype bf16 --chunk-sizes 512 1024 2048 --warmup 40 --steps 20 --seed 0` |
| Stages | `r1_rerun/stages_used.json`, #1526's stage list, unchanged |
| Sources | review repo 402885f: `lattn.py` 7d32fb36, which matches the pin in `kegram_gate/v5_pin`; `chunked_lattn.py` 10e9e904 (the file at b89488af) |
| Hardware type | one GPU; torch 2.14.1+cu130 |
| GPU description | at TSAI's request (#1637 review), these files do not state the GPU's memory size. After the run, the GPU description was edited in every JSON, log and report here: `one GPU` and `cuda gpu`, and run_capped's `device_total_gib` reads `not stated`. No measurement changed |
| Cap | every process ran under `src/run_capped.py`, PyTorch's allocator capped at 90% of the card, as in #1526 |
| Scope | the layer attention of each block, forward and backward, in bf16. Not the block's own compute, not a model step |
| Report | `r1_lattn_chunked.md` and `.json`. The `.md` was rebuilt from the `.json` at 17cd6d61, which changed the number format only |

The timer is `src/timing/bench_lattn_chunked.py`. Its inputs and its step are those of `kegram_gate/bench_lattn_step.py`
(#1321), the timer of #1526's bf16 arm. The chunked arms point the loaded module's `lattn_mix` at the adapter, in their
own process. `lattn.py` is not copied or edited.

## Results

Median ms per forward and backward step, summed over blocks 1 to L-1 and for the deepest block, and the peak memory
allocated. The full tables, with every arm's peak under the cap, are in `r1_lattn_chunked.md`.

| stage | arm | chunk | sum, ms | deepest block, ms | peak MiB |
|---|---|---:|---:|---:|---:|
| s4096 | unchunked | | 1,375.9 | 103.6 | 8,433 |
| s4096 | chunked | 512 | 1,315.6 | 103.3 | 5,917 |
| s4096 | chunked | 1024 | 1,343.1 | 103.7 | 6,281 |
| s4096 | chunked | 2048 | 1,356.1 | 104.0 | 7,009 |
| s4096 | chunked + checkpoint | 512 | 1,704.4 | 136.4 | 3,224 |
| s4096 | chunked + checkpoint | 1024 | 1,746.5 | 136.8 | 3,968 |
| s4096 | chunked + checkpoint | 2048 | 1,763.5 | 137.8 | 5,456 |
| s8192 | unchunked | | OOM | | |
| s8192 | chunked | 512 | 2,640.7 | 207.6 | 11,474 |
| s8192 | chunked | 1024 | 2,699.2 | 208.5 | 11,818 |
| s8192 | chunked | 2048 | 2,725.4 | 208.6 | 12,546 |
| s8192 | chunked + checkpoint | 512 | 3,416.5 | 273.4 | 6,416 |
| s8192 | chunked + checkpoint | 1024 | 3,505.7 | 274.4 | 6,432 |
| s8192 | chunked + checkpoint | 2048 | 3,542.1 | 274.5 | 7,920 |
| w2048_s2048_r4 | unchunked | | 642.0 | 71.0 | 5,617 |
| w2048_s2048_r4 | chunked | 512 | 634.9 | 71.0 | 4,233 |
| w2048_s2048_r4 | chunked | 1024 | 641.7 | 71.3 | 4,705 |
| w2048_s2048_r4 | chunked | 2048 | 646.5 | 71.2 | 5,617 |
| w2048_s2048_r4 | chunked + checkpoint | 512 | 819.4 | 93.4 | 2,688 |
| w2048_s2048_r4 | chunked + checkpoint | 1024 | 823.4 | 93.3 | 3,665 |
| w2048_s2048_r4 | chunked + checkpoint | 2048 | 832.9 | 93.6 | 5,617 |

The unchunked s8192 arm ran out of memory under the cap at 10.8 GiB allocated, as in #1526.

**What the numbers show, on this card and at these shapes:**

- **Chunking alone lowers the peak at no extra time.** At s4096 the peak falls from 8,433 to 5,917 MiB (chunk 512). The
  summed time stays within 5% of the unchunked arm, and the deepest block within 0.5 ms.
- **Chunking alone makes s8192 fit.** Every chunked arm runs where the unchunked arm stops, at 11.2 to 12.2 GiB
  allocated under the 90% cap.
- **Checkpointing each chunk lowers the peak further and adds time.** Against chunking alone at the same chunk size, it
  adds 28% to 30% to the summed time at every stage. At s8192, chunk 512, the peak falls from 11,474 to 6,416 MiB.
- **Smaller chunks give lower peaks, and 512 was not slower than 1024 or 2048.** With one chunk for the whole sequence
  (w2048_s2048_r4, chunk 2048), chunking and checkpointing give the unchunked peak, as expected.

## Parity

For the deepest block, `parity` runs the chunked arm, the chunked arm again, the chunked arm with checkpointing, and the
unchunked arm on the same inputs. It compares the output and every input gradient (x, y and each of the deltas).

- s4096 and w2048_s2048_r4, every chunk size: **the output and every gradient are bit-equal** to the unchunked arm's,
  with and without checkpointing.
- s8192, deepest block (23): the unchunked arm does not fit, so there is no unchunked reference at that block on this
  card. The chunked arm, its rerun and the checkpointed arm are bit-equal to each other.
- s8192, block 17, the deepest block where the unchunked arm fits: **the output and every gradient are bit-equal** to the
  unchunked arm's, for every chunk size, with and without checkpointing.

The s8192 block-17 check is `src/r1_lattn_parity_fit.py`, run at 26458f63 (report: `parity_fit.md` and `.json`; logs
in `s8192/`):

```
python -B teams/04-ke2/src/r1_lattn_parity_fit.py --review-root <review checkout at 402885f> --out teams/04-ke2/results/timing/r1_lattn_chunked --stages teams/04-ke2/results/timing/r1_rerun/stages_used.json --only s8192 --dtype bf16 --chunk-sizes 512 1024 2048 --seed 0
```

It bisects the blocks with one untimed step of the unchunked arm per probe, each in its own process under the cap:
block 23 runs out of memory, 11 fits, 17 fits, 20 and 18 run out of memory, so block 17 (17 deltas) is the deepest that
fits. A probe that runs out of memory records what was allocated when the next allocation failed, so its peak can read
lower than a probe that fits. Parity then runs at block 17 for every chunk size, in its own process under the cap.

Bit-equality is what these shapes gave. It is not guaranteed for every shape: the GPU library may choose a different
matrix kernel for a smaller chunk, which can change the last bits. The parity check reports the largest difference when
it is not zero.

## Every difference from #1526, written down

The unchunked arm repeats #1526's bf16 layer attention arm:

| stage | | #1526 | this run |
|---|---|---:|---:|
| s4096 | sum over blocks, ms | 1,362.7 | 1,375.9 |
| s4096 | deepest block, ms | 103.6 | 103.6 |
| s4096 | peak MiB | 8,401 | 8,433 |
| w2048_s2048_r4 | sum over blocks, ms | 640.8 | 642.0 |
| w2048_s2048_r4 | deepest block, ms | 71.0 | 71.0 |
| w2048_s2048_r4 | peak MiB | 5,585 | 5,617 |

The times agree within 1%. The peaks are 32 MiB higher at both stages, which is one `[rows, seq, width]` bf16 tensor.
The cause is checked in `check_output_held.py` (log: `check_output_held.log`, run at 696ec5fb). This timer's step keeps
the block output alive through the backward, because it can return it for parity. #1321's step does not bind it, so
autograd frees it during the backward. Run both ways on one block, the peaks are 8,433 and 8,401 MiB at s4096, and 5,617
and 5,585 MiB at w2048_s2048_r4, which are #1526's numbers. In the model, a block's output is the next block's input, so
it stays alive anyway. All three arms carry the same 32 MiB.

## What this does not show

- It times the layer attention alone, not a training step, and its memory is for the layer attention's inputs, saved
  tensors and temporaries only.
- The deltas and their gradients still span the full sequence: chunking bounds the stacked tensor inside one mix call,
  not the inputs. At s8192, the 23 deltas alone are 1.44 GiB in bf16.
- The out-of-memory result is about this GPU. A GPU with more memory could run the unchunked s8192 arm.
- It does not choose a chunk size or a recompute setting for the trainer. Both would be run-time values, given with the
  stage (TSAI, 6 Dec).
