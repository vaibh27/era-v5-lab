# K1: KAS v2 head-alone benchmark, first rows (RTX 5070 Ti + A100-80GB)

`jobs/bench_kas_head.py` at `626d078e`, unchanged, from a clean checkout, on two GPUs. This is G6's K1 row set for TSAI's KAS head-speed task.

```
cd teams/06-performance
PYTHONPATH=. python jobs/bench_kas_head.py --widths 768,4096 --runs 2 --profile --out results/kas_head/<gpu>.json
```

| File | GPU | How it ran |
|---|---|---|
| `a100.{json,md,log}`, `a100_modal_summary.json` | A100-SXM4-80GB, driver 620.70.06, 400 W | Modal, `jobs/modal_bench_kas_head.py` (container clones the fork, checks out `626d078e`, records `git rev-parse HEAD` and a clean `git status`); 245 s |
| `rtx5070ti.{json,md,log}` | RTX 5070 Ti 16 GB, power limit 300 W | local, clean checkout of `626d078e` |

Both: torch 2.14.1+cu130, triton 3.8.0. N 8192 tokens, V 131,072, median of 20 iterations, 2 runs; run 1 and run 2 agree within 0.6% (A100) and 1.3% (5070 Ti).

## fwd + bwd ms (× dense_cached on the same GPU), run 1

| arm | A100 d 768 | A100 d 4096 | 5070 Ti d 768 | 5070 Ti d 4096 | peak GiB d 4096 (A100) | grad rel 768 / 4096 | det |
|---|---|---|---|---|---|---|---|
| gather (today's head) | 474 (5.82×) | 501 (2.42×) | 465 (2.65×) | 487 (0.98×) | 2.8 | 0 / 0 | Y |
| fold_cached | 108 (1.33×) | 284 (1.37×) | 195 (1.12×) | 577 (1.16×) | 9.7 | 5.8e-3 / 4.3e-3 | Y |
| fold_liger | 62 (0.76×) | 213 (1.03×) | 94 (0.54×) | 420 (0.84×) | 5.3 | **3.5e-2** / 2.5e-2 | Y |
| fold_cce | 99 (1.21×) | 433 (2.09×) | 158 (0.90×) | 794 (1.59×) | 4.9 | 1.4e-2 / 1.1e-2 | **N** |
| dense_cached (floor) | 81 | 207 | 175 | 498 | 9.6 | – | Y |
| dense_liger | 35 (0.43×) | 135 (0.65×) | 74 (0.42×) | 335 (0.67×) | 5.7 | – | Y |
| TSAI fused kernel (their GPU) | 0.63× | 0.22× | | | 1.43 | | |

The full tables (fwd / bwd split, extra memory, CE diff, dh rel, gather_cap, dense_cce) are in `a100.md` and `rtx5070ti.md`.

## What the rows show

- **The harness reproduces TSAI's fold row.** fold_cached on the A100 is 1.33× / 1.37× dense against TSAI's 1.14× / 1.21×. TSAI's GPU is probably faster on the dense GEMMs.
- **fold_liger is the fastest existing path but fails the gradient gate at d 768**: grad rel 3.5e-2 against 3e-2, and dh rel 6.0e-2 on the A100. dense_liger has the same dh rel, so it comes from Liger's bf16 path, not the fold. At d 4096 it passes but is 1.03× dense.
- **fold_cce has the lowest memory but is not deterministic**, so as is it fails the bit-exact-resume ask.
- **Memory:** every fold arm needs 4.9–9.7 GiB at d 4096 against TSAI's 1.43 GiB (K2).
- **Speed:** nothing existing is near 0.22× dense at d 4096; that needs the fused kernel (K4).
- **Fresh machines:** `kernels/triton_cce.py` imports `packaging`; the CCE arms fail without `pip install packaging` (the Modal image installs it).

Bring-up numbers on one data-centre and one consumer GPU, head alone, synthetic inputs; no model step or gradient-coverage claim is made here (the benchmark checks loss and gradients of the head against the gather reference).

## Rerun on Modal

```
pip install modal && modal setup
cd teams/06-performance
modal run jobs/modal_bench_kas_head.py                    # A100-80GB, the command above
modal run jobs/modal_bench_kas_head.py --gpu H100 --commit <sha>
modal run jobs/modal_bench_kas_head.py --commit <sha> --extra "--arms dense_cached,fold_cached --mtp"
```
