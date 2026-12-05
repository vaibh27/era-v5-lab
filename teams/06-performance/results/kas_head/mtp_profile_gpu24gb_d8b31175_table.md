GPU NVIDIA L4, torch 2.15.0+cu132, triton 3.9.0, CUDA 13.2, commit d8b31175. N 8192, V 131,072, median of 20, 1 runs. Gates: CE diff <= 1e-4, grad rel <= 3e-2.

| impl | dtype | cap | d | run | fwd ms | bwd ms | fwd+bwd ms | x dense | peak GiB | extra GiB | max CE diff | per-head CE diff | grad rel | dh rel | grad cov | det | mtp_table_share | fold builds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_cached | bf16 autocast | - | 768 | 1 | 455.2 | 3.6 | 458.7 | 1.000 | 2.40 | 1.51 | 4.1e-05 | - | - | 1.8e-02 | Y | Y | - | - |
| fold_cached | bf16 autocast | - | 768 | 1 | 469.8 | 38.2 | 508.5 | 1.108 | 2.41 | 2.27 | 4.1e-05 | - | 5.8e-03 | 1.8e-02 | Y | Y | - | - |
| kas_v10 | bf16 in (fused) | 15.0 | 768 | 1 | 16.2 | 77.2 | 93.5 | 0.204 | 0.72 | 0.55 | 1.9e-06 | - | 5.6e-03 | 7.6e-03 | Y | Y | - | - |
| fold_mtp3_shared | bf16 autocast | - | 768 | 1 | 1844.7 | 65.0 | 1910.1 | 1.023 | 3.70 | 3.39 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | 6.4e-03 | 1.8e-02 | Y | Y | Y | 1 |
| fold_mtp3_perhead | bf16 autocast | - | 768 | 1 | 1894.8 | 152.8 | 2047.4 | 1.097 | 3.83 | 3.53 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | 6.4e-03 | 1.8e-02 | Y | Y | N | 4 |
| dense_mtp3 | bf16 autocast | - | 768 | 1 | 1836.2 | 30.2 | 1866.4 | 1.000 | 3.66 | 2.64 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | - | 1.8e-02 | Y | Y | - | - |
| kas_v10_mtp3_shared | bf16 in (fused) | 15.0 | 768 | 1 | 64.5 | 314.9 | 379.6 | 0.203 | 1.58 | 1.27 | 0.0e+00 | 1.9e-06 / 6.7e-06 / 2.6e-05 / 3.2e-05 | 4.2e-03 | 6.4e-03 | Y | Y | Y | 1 |
| kas_v10_mtp3_perhead | bf16 in (fused) | 15.0 | 768 | 1 | 63.6 | 322.0 | 385.2 | 0.206 | 1.29 | 0.98 | 0.0e+00 | 1.9e-06 / 6.7e-06 / 2.6e-05 / 3.2e-05 | 4.6e-03 | 7.6e-03 | Y | Y | N | 4 |
| dense_cached | bf16 autocast | - | 4096 | 1 | 1093.9 | 19.4 | 1113.3 | 1.000 | 9.21 | 4.81 | 5.7e-06 | - | - | 1.4e-02 | Y | Y | - | - |
| fold_cached | bf16 autocast | - | 4096 | 1 | 1162.1 | 156.9 | 1319.8 | 1.186 | 9.29 | 8.89 | 5.7e-06 | - | 4.3e-03 | 1.4e-02 | Y | Y | - | - |
| kas_v10 | bf16 in (fused) | 15.0 | 4096 | 1 | 31.3 | 98.6 | 130.1 | 0.117 | 0.95 | 0.53 | 4.5e-05 | - | 5.7e-03 | 9.9e-03 | Y | Y | - | - |
| fold_mtp3_shared | bf16 autocast | - | 4096 | 1 | 4436.0 | 300.8 | 4736.6 | 1.046 | 16.07 | 14.90 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | 4.4e-03 | 1.4e-02 | Y | Y | Y | 1 |
| fold_mtp3_perhead | bf16 autocast | - | 4096 | 1 | 4677.1 | 635.8 | 5310.3 | 1.172 | 16.51 | 15.33 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | 4.4e-03 | 1.4e-02 | Y | Y | N | 4 |
| dense_mtp3 | bf16 autocast | - | 4096 | 1 | 4368.9 | 161.1 | 4529.9 | 1.000 | 15.92 | 10.81 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | - | 1.4e-02 | Y | Y | - | - |
| kas_v10_mtp3_shared | bf16 in (fused) | 15.0 | 4096 | 1 | 113.0 | 384.2 | 496.6 | 0.110 | 2.27 | 1.10 | 1.5e-05 | 4.5e-05 / 5.4e-05 / 2.6e-05 / 2.1e-05 | 4.8e-03 | 8.4e-03 | Y | Y | Y | 1 |
| kas_v10_mtp3_perhead | bf16 in (fused) | 15.0 | 4096 | 1 | 112.9 | 407.1 | 520.6 | 0.115 | 2.13 | 0.96 | 1.5e-05 | 4.5e-05 / 5.4e-05 / 2.6e-05 / 2.1e-05 | 5.1e-03 | 9.9e-03 | Y | Y | N | 4 |

x dense is against dense_cached in this run on this GPU. No ratio from another GPU is shown: TSAI times its own fused kernel beside these arms on one GPU.

MTP arms: main + 3 MTP heads, loss = sum of the 4 mean CEs; their x dense is against dense_mtp3 and their CE diff / grad rel against the fp32 gather head over the same 4 (h, y) pairs. Per-head CE diff: main, MTP 1, 2, 3, each against its own fp32 head loss (TSAI: each within 1e-4, and the sum).

grad cov (Rule 6): after one fwd + bwd, every trainable parameter of the arm and every head's dL/dh has a non-zero gradient (N lists the missing ones).
