# KAS head + 3 MTP heads on one cloud GPU (24 GB) (`--mtp` rows, class main `d8b31175`)

Board row `W5-SHASHANK-S1`: the `--mtp` rows of `jobs/bench_kas_head.py` on a GPU that has none yet. The rows in
`results/kas_head/v10.md` are on an earlier cloud GPU (80 GB); these are the same arms on one cloud GPU (24 GB).

**Command** (clean checkout of class main `d8b311754c8ab0f60bda666403065836f6f5762d`, `git_dirty: false` in the JSON):

```
cd teams/06-performance
PYTHONPATH=. python jobs/bench_kas_head.py --widths 768,4096 --runs 2 --arms dense_cached,fold_cached,kas_v10 --mtp \
    --out <file>.json
```

The outputs were renamed afterwards to the neutral `mtp_gpu24gb_d8b31175.*` names in this folder; their contents are as
the run wrote them (sha256 in the table at the end).

**Settings:** N 8,192 tokens per head, V 131,072, forward + backward, median of 20 iterations after 5 warmup, 2 runs
(they agree within 1.9%), softcap 15 on the kas rows. Tables below are run 1.

**Environment:** one cloud GPU (24 GB), torch 2.15.0+cu132, triton 3.9.0, CUDA 13.2, Python 3.12.16.
`correctness/test_bench_kas_mtp.py`: 3 passed in the same container before the run.

**Per-component profile:** a second run at the same commit adds `--runs 1 --profile` (section below).

**Ratios** are against `dense_mtp3` (MTP rows) or `dense_cached` (single head) in the same run on the same GPU.

## Main head + 3 MTP heads

| GPU | arm | d 768 ms (x dense_mtp3) | d 4096 ms (x dense_mtp3) | peak GiB d 768 / 4096 | per-head CE diff, d 4096 (main / 1 / 2 / 3) | table / fold builds | grad rel d 4096 | grad cov | det |
|---|---|---|---|---|---|---|---|---|---|
| one cloud GPU (24 GB) | **kas_v10_mtp3_shared** | **374.9 (0.202)** | **489.1 (0.110)** | 1.58 / 2.27 | 4.5e-5 / 5.4e-5 / 2.6e-5 / 2.1e-5 | 1 | 4.8e-3 | Y | Y |
| one cloud GPU (24 GB) | kas_v10_mtp3_perhead | 377.9 (0.203) | 511.9 (0.115) | 1.29 / 2.13 | same | 4 | 5.1e-3 | Y | Y |
| one cloud GPU (24 GB) | dense_mtp3 | 1857.1 (0.999) | 4459.2 (1.000) | 3.66 / 15.92 | 5.7e-6 / 8.4e-5 / 1.9e-5 / 5.1e-5 | n/a | n/a | Y | Y |
| one cloud GPU (24 GB) | fold_mtp3_shared | 1901.3 (1.023) | 4660.2 (1.045) | 3.70 / 16.07 | as dense_mtp3 | 1 | 4.4e-3 | Y | Y |
| one cloud GPU (24 GB) | fold_mtp3_perhead | 2031.4 (1.093) | 5234.3 (1.174) | 3.83 / 16.51 | as dense_mtp3 | 4 | 4.4e-3 | Y | Y |

- **Per-head gate** (TSAI, 1 Dec: each head within 1e-4 of its own fp32 loss): every head of every arm passes. Largest
  per-head diff 5.4e-5 for the kas arms and 8.4e-5 for the dense and fold arms (MTP head 1, d 4096).
- The sum of the 4 losses is information only: CE diff 1.5e-5 (kas) and 7.6e-6 (dense, fold) at d 4096.
- Building the table once for the 4 heads (`_shared`) against once per head (`_perhead`), d 4096: 489.1 vs 511.9 ms
  for the fused kernel, 4660.2 vs 5234.3 ms for the fold.

## Single head (same run)

| GPU | arm | d 768 ms (x dense) | d 4096 ms (x dense) | peak GiB d 768 / 4096 | CE diff d 768 / 4096 | grad rel d 4096 | grad cov | det |
|---|---|---|---|---|---|---|---|---|
| one cloud GPU (24 GB) | **kas_v10** | **92.6 (0.201)** | **127.7 (0.116)** | 0.72 / 0.95 | 1.9e-6 / 4.5e-5 | 5.7e-3 | Y | Y |
| one cloud GPU (24 GB) | dense_cached | 458.5 (0.995) | 1093.2 (0.997) | 2.40 / 9.21 | 4.1e-5 / 5.7e-6 | n/a | Y | Y |
| one cloud GPU (24 GB) | fold_cached | 506.5 (1.099) | 1297.5 (1.183) | 2.41 / 9.29 | 4.1e-5 / 5.7e-6 | 4.3e-3 | Y | Y |

The bench divides by the median of the dense floor over both runs (with 2 runs, the slower one), so the floor's own
run-1 row prints 0.995 / 0.997 here and `dense_mtp3` prints 0.999 at d 768.

Gates (TSAI, bf16): loss 1e-4, gradients 3e-2. Every row passes; the largest grad rel in the run is 6.4e-3.

## Beside the 80 GB GPU rows

The 80 GB GPU rows are from `results/kas_head/v10.md` (commit `779e9c5f`). Only same-GPU ratios are compared;
no ms is compared across GPUs.

| arm | x dense, d 768 (24 GB / 80 GB) | x dense, d 4096 (24 GB / 80 GB) |
|---|---|---|
| kas_v10 | 0.201 / 0.415 | 0.116 / 0.199 |
| kas_v10_mtp3_shared | 0.202 / 0.403 | 0.110 / 0.188 |
| kas_v10_mtp3_perhead | 0.203 / 0.412 | 0.115 / 0.197 |
| fold_mtp3_shared | 1.023 / 1.084 | 1.045 / 1.097 |

## Per-component profile

Command: the one above with `--runs 1 --profile`, same commit, clean tree, same GPU type. `--profile` runs
`torch.profiler` over one forward + backward per arm after its timing and writes the top 15 CUDA entries to
`mtp_profile_gpu24gb_d8b31175.log`. Its timing rows are within 1.9% of run 1 above and pass the same gates (per-head CE
diff at most 8.4e-5, grad rel at most 6.4e-3).

The table groups the device kernels in each arm's top 15 by component, as a share of that arm's profiled CUDA time;
"not in the top 15" is the rest. Kernel names are from `kernels/kas_head/v10.py`.

| component (kernel) | kas_v10_mtp3_shared d 4096 | kas_v10_mtp3_shared d 768 | kas_v10 d 4096 | dense_mtp3 d 4096 |
|---|---|---|---|---|
| profiled CUDA time | 493.8 ms | 375.0 ms | 127.4 ms | 4541.0 ms |
| forward: byte sums, logits, softcap, lse (`_fwd_kernel_cap`) | 58.8 ms (11.9%) | 49.1 ms (13.1%) | 13.8 ms (10.8%) | n/a |
| backward: recompute, g, per-vocab grads (`_grad_kernel`) | 133.0 ms (26.9%) | 133.2 ms (35.5%) | 33.1 ms (26.0%) | n/a |
| backward: dS^T cell sums, fixed order (`_cell_items`, `_cell_reduce`) | 124.0 ms (25.1%) | 128.2 ms (34.2%) | 31.1 ms (24.4%) | n/a |
| matmuls: cell table S^T = Q h^T, dhc, autograd GEMMs (cuBLAS / CUTLASS) | 144.4 ms (29.2%) | 56.8 ms (15.2%) | 33.9 ms (26.6%) | 1651.7 ms (36.4%) |
| elementwise: exp, add, sub, copy, cast | 9.0 ms (1.8%) | 2.0 ms (0.5%) | 6.6 ms (5.2%) | 2255.6 ms (49.7%) |
| memcpy, torch.cat (stacking the heads' tokens), other | 4.7 ms (0.9%) | 0.0 ms (0.0%) | 3.0 ms (2.3%) | 0.0 ms (0.0%) |
| not in the top 15 | 20.0 ms (4.0%) | 5.6 ms (1.5%) | 5.9 ms (4.6%) | 633.7 ms (14.0%) |

- In the fused arms, the three KAS kernels take 64% (d 4096) and 83% (d 768) of the CUDA time; the rest is the GEMMs.
- In `dense_mtp3`, half the CUDA time is elementwise kernels (exp, add, sub, copy, cast) and 36% is matmuls.
- Every arm, both widths, with the full profiler tables: `mtp_profile_gpu24gb_d8b31175.log`.

## Files

| file | sha256 |
|---|---|
All in `results/kas_head/`. The JSON and logs are as the runs wrote them; they keep the device string the bench
recorded.

| file | what | sha256 |
|---|---|---|
| `mtp_gpu24gb_d8b31175.json` | timing run: every row | `bb44a77cbb1e31650cb96ac1393b817e8e0cce5c6f1b078aef680548a8df0f7d` |
| `mtp_gpu24gb_d8b31175.log` | timing run: bench log | `a07019266261c62668caa306c3f3cb2c550b050c7bede38def3b0e0f6e797a80` |
| `mtp_gpu24gb_d8b31175_table.md` | timing run: the bench's own table | `9775a6af4b73010fadb64e9d811ec2908df9dda21a88273d36acd33b4f06e8a6` |
| `mtp_gpu24gb_d8b31175_stdout.log` | timing run: full stdout | `09d9e8ba0c98042bb8e10bbc03ac60b5fa55fc9de375379dcd45f68b9bc04523` |
| `mtp_gpu24gb_d8b31175_tests.log` | timing run: `test_bench_kas_mtp.py` | `63c351bc8d4fa56e865db4d3ebc2e8e0590011d32926db878c0b1f58e9d7321a` |
| `mtp_profile_gpu24gb_d8b31175.json` | profile run: every row | `8b0a48974fc88fbe59042c0fca07b595b6612c3f75d3ba4c7d7d9c8eb7a72cda` |
| `mtp_profile_gpu24gb_d8b31175.log` | profile run: bench log with the profiler tables | `6d726d01bd735c24ba5fdc4384906d96b9017d42f21712e8632201f86b12fd84` |
| `mtp_profile_gpu24gb_d8b31175_table.md` | profile run: the bench's own table | `a8cc014da51d7bfd350f35136b6a9f1e3decb99b127ef15a995f6a9607ed0840` |
| `mtp_profile_gpu24gb_d8b31175_stdout.log` | profile run: full stdout | `660e5ab5741e91dd98d34d3b9e9a406358b029d2d23214eeb1ec539d89c83354` |
| `mtp_profile_gpu24gb_d8b31175_tests.log` | profile run: `test_bench_kas_mtp.py` | `16c14ff546dfadf8c353780c0a9c70f255b8553a2e8dbecb775b34410f8ba918` |
