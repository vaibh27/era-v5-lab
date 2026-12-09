# R1 GPU timing at the provisional shape

TSAI, 3 Dec: run with the config as an input at the provisional values (width 4096, sequence 4096, a batch that fits), post the numbers per shape, and rerun only the production shape after the 5 Dec briefing.

| Item | Value |
|---|---|
| Code | lab main 7f466213, plus the one-line fix below |
| Hardware type | one CUDA GPU, 16 GiB. The timers print it as `cuda gpu, 16 GiB` and `CUDA GPU (17 GB VRAM)`: the same card, in GiB and in decimal GB. |
| torch | 2.14.1+cu130 |
| Production sources | review repo 402885f: `kegram.py` 259c8be8, `lattn.py` 7d32fb36. Both match the pins in `kegram_gate/v5_pin`. |
| Byte table | p1536 `raw_table_P32.npz`: file sha256 e19a6cae, content sha256 21072027 |
| Scope | Component forward plus backward. These are not full model or optimizer steps. |

The numbers are provisional, for this one card.

## Results

### #1303 timer: `src/bench_arch_step.py`

Config `w4096_s4096_b1.json`: width 4096, seq 4096, batch 1, 24 layers, float32.

| component | median ms, warmup 3, repeats 10 (the defaults then) | median ms, warmup 40, repeats 20 | range at 40 / 20 |
|---|---:|---:|---:|
| kegram_g2 | 107.1 | 75.1 | 73.9 to 76.3 |
| kegram_g3 | 116.9 | 85.9 | 85.0 to 87.2 |
| production_layer_attention (23 prior deltas) | 83.9 | 83.2 | 83.0 to 83.4 |

Files: `w4096_s4096_b1_gpu.json` and `w4096_s4096_b1_gpu_warmup40.json`, in this folder.

### #1304 timer: `kegram_gate/bench_kegram_step.py`

Settings: bf16, d_model 4096, n_layer 24, kegram_n 3, hash_slots 0. Files are in `kegram_gate/results/`.

| batch × seq | tokens | warmup / steps | median ms | range | peak MiB | file |
|---|---:|---|---:|---:|---:|---|
| 2 × 4096 | 8,192 | 3 / 10 (as given) | 137.3 | 122.2 to 152.4 | 3,186 | `bench_kegram_step_gpu_d4096_b2_s4096.json` |
| 1 × 4096 | 4,096 | 40 / 20 | 66.3 | 65.4 to 67.2 | 2,330 | `bench_kegram_step_gpu_d4096_b1_s4096_warmup40.json` |
| 2 × 4096 | 8,192 | 40 / 20 | 100.0 | 99.5 to 100.5 | 3,186 | `bench_kegram_step_gpu_d4096_b2_s4096_warmup40.json` |
| 4 × 4096 | 16,384 | 40 / 20 | 169.6 | 168.8 to 170.5 | 4,896 | `bench_kegram_step_gpu_d4096_b4_s4096_warmup40.json` |
| 8 × 4096 | 32,768 | 40 / 20 | 316.8 | 313.0 to 319.0 | 8,317 | `bench_kegram_step_gpu_d4096_b8_s4096_warmup40.json` |

### #1321 timer: `kegram_gate/bench_lattn_step.py --all-blocks`

Settings: bf16, d_model 4096, n_layer 24, batch 1, seq 4096. The timer runs through `src/run_capped.py`. Times are per block, and the sum over blocks 1 to 23 is what one model step pays.

| warmup / steps | sum, ms | block 1 | block 6 | block 12 | block 18 | block 23 | peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 / 10 (as given) | 1,408.2 | 14.2 | 36.8 | 59.5 | 84.3 | 106.0 | 8,401 |
| 40 / 20 | 1,390.2 | 13.7 | 35.0 | 59.5 | 84.1 | 106.1 | 8,401 |

Files: `bench_lattn_step_gpu_d4096_b1_s4096_all.json` and `bench_lattn_step_gpu_d4096_b1_s4096_all_warmup40.json`.

## Two things that change these numbers

1. **Warm-up.** The KE-gram samples fall step by step for the first few dozen steps while this GPU's clock ramps up. With the default 3 warm-up steps, the reported median is 36 to 43% above the steady state:
   - kegram_g2: 107.1 vs 75.1 ms;
   - kegram_g3: 116.9 vs 85.9 ms;
   - 2 × 4096: 137.3 vs 100.0 ms.

   Layer attention is flat from the first step. Use `--warmup 40` for KE-gram.
2. **A memory cap for `--all-blocks` on a 16 GiB card.** `bench_lattn_step.py --all-blocks` steps through 23 shapes. Without a cap, PyTorch's caching allocator kept freed blocks reserved until the card was full (the driver reported 15,903 of 16,376 MiB in use). The deepest block then ran from shared system memory, which CUDA allows on Windows: block 23 took 6,337.7 ms instead of 106 ms, and the sum came to 35,356.6 ms. Nothing in the output flags this.

   `src/run_capped.py` sets `torch.cuda.set_per_process_memory_fraction(0.9)`. With the cap, the run reports `peak_allocated_gib 8.2, peak_reserved_gib 14.24` (its stderr line), and block 23 takes 106 ms. The uncapped run is not kept as a result. A larger card does not need the wrapper.

## The fix in this PR

`src/bench_arch_step.py` moved `rows` and `lengths` to the GPU before calling `KEGramTables(rows, lengths, ...)`. At 402885f, `KEGramTables` builds its position index with `torch.arange` on the CPU. On CUDA the documented command therefore stopped with `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`. The tables are now built on the CPU and then moved to the GPU, a one-line change.

## Commands (from the lab root)

```
export T4_REVIEW_REPO=<review checkout at 402885f>
python -B teams/04-ke2/src/bench_arch_step.py --review-root "$T4_REVIEW_REPO" \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --config-json teams/04-ke2/results/timing/provisional/w4096_s4096_b1.json \
  --components kegram layer_attention --warmup <W> --repeats <S> > <out>.json

python -B teams/04-ke2/kegram_gate/bench_kegram_step.py --device cuda --d-model 4096 --n-layer 24 \
  --kegram-n 3 --hash-slots 0 --table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --batch <B> --seq 4096 --dtype bf16 --warmup <W> --steps <S> --json <out>.json

python -B teams/04-ke2/src/run_capped.py teams/04-ke2/kegram_gate/bench_lattn_step.py --device cuda \
  --d-model 4096 --n-layer 24 --n-heads 1 --batch 1 --seq 4096 --dtype bf16 --all-blocks --warmup <W> --steps <S> --json <out>.json
```

`<W>` and `<S>` are 3 and 10, or 40 and 20, as each row above says. These runs left out the flags that held their
defaults then. The timers now require every one (TSAI's rule, 6 Dec), so the commands spell out the values the runs used.

## After the 5 Dec briefing

Rerun only the production shape: set the width, sequence length, batch and layer count from the briefing in the config JSON and the flags, and use the same three commands.
