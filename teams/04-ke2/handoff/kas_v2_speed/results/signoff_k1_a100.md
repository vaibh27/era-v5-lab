Timing: Team 6, `results/kas_head/a100.json`, bench commit `626d078e`, NVIDIA A100-SXM4-80GB, torch 2.14.1+cu130, triton 3.8.0; N 8192, median of 20, 2 runs (JSON sha256 `3119c8ffd96e`).
Exactness: Team 4, `check_team6_arms.py`, lab `b9419514`, torch 2.14.1+cu130, triton 3.8.0; N 8192, parameters: KASHead init scales (the referee's --init-scale); reference KASHead float64 (JSON sha256 `03be5403897a`). Gate: TSAI's, loss 1e-4, gradients 3e-2 relative (the five head parameters and dL/dh).

| impl | d | dtype (maths) | ms fwd+bwd, run 1 / 2 | x dense | peak GiB | loss diff vs fp64 | grad rel vs fp64 | bit-equal twice: default / deterministic | gate | in table |
|---|---|---|---|---|---|---|---|---|---|---|
| gather | 768 | fp32 throughout | 474.2 / 474.3 | 5.82 | 2.33 | 4.9e-07 | 1.8e-06 | Y / Y | PASS | yes |
| fold_cached | 768 | bf16 matmuls (autocast), fp32 accumulation | 108.1 / 108.3 | 1.33 | 2.55 | 3.3e-06 | 1.2e-02 | Y / Y | PASS | yes |
| fold_liger | 768 | bf16 inputs cast by the arm, fp32 accumulation | 61.9 / 61.8 | 0.76 | 1.41 | 3.3e-06 | 4.0e-02 | Y / Y | **FAIL** | no |
| fold_cce | 768 | bf16 inputs cast by the arm, fp32 accumulation | 98.6 / 98.8 | 1.21 | 1.06 | 3.3e-06 | 1.7e-02 | **N** / **N** | PASS | no (not bit-repeatable) |
| dense_cached | 768 | bf16 matmuls (autocast), fp32 accumulation | 81.3 / 81.5 | 1.00 | 2.50 | 3.3e-06 | 1.2e-02 | Y / Y | PASS | yes |
| dense_liger | 768 | bf16 inputs cast by the arm, fp32 accumulation | 35.3 / 35.6 | 0.43 | 1.37 | 3.3e-06 | 6.5e-03 | Y / Y | PASS | yes |
| dense_cce | 768 | bf16 inputs cast by the arm, fp32 accumulation | 71.4 / 71.5 | 0.88 | 1.38 | 3.3e-06 | 5.0e-03 | **N** / **N** | PASS | no (not bit-repeatable) |
| gather_cap | 768 | fp32 throughout | 521.2 / 520.7 | 6.40 | 2.79 | 2.4e-07 | 2.3e-06 | Y / Y | PASS | yes |
| gather | 4096 | fp32 throughout | 500.9 / 500.0 | 2.42 | 2.83 | 2.3e-08 | 2.3e-06 | Y / Y | PASS | yes |
| fold_cached | 4096 | bf16 matmuls (autocast), fp32 accumulation | 283.6 / 284.1 | 1.37 | 9.69 | 2.7e-05 | 1.5e-02 | Y / Y | PASS | yes |
| fold_liger | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 212.5 / 213.0 | 1.03 | 5.25 | 2.7e-05 | 3.2e-02 | Y / Y | **FAIL** | no |
| fold_cce | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 432.7 / 433.7 | 2.09 | 4.94 | 2.7e-05 | 1.0e-02 | **N** / **N** | PASS | no (not bit-repeatable) |
| dense_cached | 4096 | bf16 matmuls (autocast), fp32 accumulation | 206.5 / 206.9 | 1.00 | 9.54 | 2.7e-05 | 1.5e-02 | Y / Y | PASS | yes |
| dense_liger | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 135.3 / 135.4 | 0.65 | 5.66 | 2.7e-05 | 8.6e-03 | Y / Y | PASS | yes |
| dense_cce | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 362.3 / 362.6 | 1.75 | 6.79 | 2.7e-05 | 4.6e-03 | **N** / **N** | PASS | no (not bit-repeatable) |
| gather_cap | 4096 | fp32 throughout | 546.0 / 546.4 | 2.64 | 3.29 | 1.0e-07 | 2.4e-06 | Y / Y | PASS | yes |
| TSAI fused kernel (TSAI's GPU, posted) | 768 | bf16 | 79 | 0.63 | - | within 4.2e-5 (vs the fp32 head) | within 6.4e-3 (vs the fp32 head) | fp32 atomics in the backward, so the sum order can change between runs | posted | target |
| TSAI fused kernel (TSAI's GPU, posted) | 4096 | bf16 | 100 | 0.22 | 1.43 | within 4.2e-5 (vs the fp32 head) | within 6.4e-3 (vs the fp32 head) | fp32 atomics in the backward, so the sum order can change between runs | posted | target |

x dense: each arm's run-1 ms over dense_cached's median on the same GPU. dense_cached runs bf16 matmuls under autocast, so for the fp32 rows the ratio compares different maths. A row counts only if it passes the gate and gives the same bits twice under both settings.
