GPU NVIDIA L4, torch 2.15.0+cu132, triton 3.9.0, CUDA 13.2, commit d8b31175. N 8192, V 131,072, median of 20, 2 runs. Gates: CE diff <= 1e-4, grad rel <= 3e-2.

| impl | dtype | cap | d | run | fwd ms | bwd ms | fwd+bwd ms | x dense | peak GiB | extra GiB | max CE diff | per-head CE diff | grad rel | dh rel | grad cov | det | mtp_table_share | fold builds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_cached | bf16 autocast | - | 768 | 1 | 455.0 | 3.5 | 458.5 | 0.995 | 2.40 | 1.51 | 4.1e-05 | - | - | 1.8e-02 | Y | Y | - | - |
| fold_cached | bf16 autocast | - | 768 | 1 | 469.2 | 37.4 | 506.5 | 1.099 | 2.41 | 2.27 | 4.1e-05 | - | 5.8e-03 | 1.8e-02 | Y | Y | - | - |
| kas_v10 | bf16 in (fused) | 15.0 | 768 | 1 | 15.8 | 76.6 | 92.6 | 0.201 | 0.72 | 0.55 | 1.9e-06 | - | 5.6e-03 | 7.6e-03 | Y | Y | - | - |
| fold_mtp3_shared | bf16 autocast | - | 768 | 1 | 1837.5 | 63.8 | 1901.3 | 1.023 | 3.70 | 3.39 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | 6.4e-03 | 1.8e-02 | Y | Y | Y | 1 |
| fold_mtp3_perhead | bf16 autocast | - | 768 | 1 | 1882.4 | 148.8 | 2031.4 | 1.093 | 3.83 | 3.53 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | 6.4e-03 | 1.8e-02 | Y | Y | N | 4 |
| dense_mtp3 | bf16 autocast | - | 768 | 1 | 1826.9 | 30.2 | 1857.1 | 0.999 | 3.66 | 2.64 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | - | 1.8e-02 | Y | Y | - | - |
| kas_v10_mtp3_shared | bf16 in (fused) | 15.0 | 768 | 1 | 65.7 | 308.3 | 374.9 | 0.202 | 1.58 | 1.27 | 0.0e+00 | 1.9e-06 / 6.7e-06 / 2.6e-05 / 3.2e-05 | 4.2e-03 | 6.4e-03 | Y | Y | Y | 1 |
| kas_v10_mtp3_perhead | bf16 in (fused) | 15.0 | 768 | 1 | 62.2 | 315.6 | 377.9 | 0.203 | 1.29 | 0.98 | 0.0e+00 | 1.9e-06 / 6.7e-06 / 2.6e-05 / 3.2e-05 | 4.6e-03 | 7.6e-03 | Y | Y | N | 4 |
| dense_cached | bf16 autocast | - | 768 | 2 | 457.3 | 3.6 | 460.8 | 1.000 | 2.39 | 1.91 | 4.1e-05 | - | - | 1.8e-02 | Y | Y | - | - |
| fold_cached | bf16 autocast | - | 768 | 2 | 471.6 | 38.7 | 510.5 | 1.108 | 2.43 | 2.33 | 4.1e-05 | - | 5.8e-03 | 1.8e-02 | Y | Y | - | - |
| kas_v10 | bf16 in (fused) | 15.0 | 768 | 2 | 16.4 | 78.0 | 94.3 | 0.205 | 0.72 | 0.61 | 1.9e-06 | - | 5.6e-03 | 7.6e-03 | Y | Y | - | - |
| fold_mtp3_shared | bf16 autocast | - | 768 | 2 | 1841.9 | 64.3 | 1906.2 | 1.025 | 3.70 | 3.53 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | 6.4e-03 | 1.8e-02 | Y | Y | Y | 1 |
| fold_mtp3_perhead | bf16 autocast | - | 768 | 2 | 1886.8 | 152.2 | 2038.9 | 1.097 | 3.83 | 3.66 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | 6.4e-03 | 1.8e-02 | Y | Y | N | 4 |
| dense_mtp3 | bf16 autocast | - | 768 | 2 | 1828.9 | 30.2 | 1859.1 | 1.000 | 3.66 | 3.11 | 0.0e+00 | 4.1e-05 / 7.6e-06 / 2.3e-05 / 2.0e-05 | - | 1.8e-02 | Y | Y | - | - |
| kas_v10_mtp3_shared | bf16 in (fused) | 15.0 | 768 | 2 | 67.3 | 309.3 | 376.6 | 0.203 | 1.58 | 1.41 | 0.0e+00 | 1.9e-06 / 6.7e-06 / 2.6e-05 / 3.2e-05 | 4.2e-03 | 6.4e-03 | Y | Y | Y | 1 |
| kas_v10_mtp3_perhead | bf16 in (fused) | 15.0 | 768 | 2 | 62.2 | 317.2 | 379.8 | 0.204 | 1.29 | 1.11 | 0.0e+00 | 1.9e-06 / 6.7e-06 / 2.6e-05 / 3.2e-05 | 4.6e-03 | 7.6e-03 | Y | Y | N | 4 |
| dense_cached | bf16 autocast | - | 4096 | 1 | 1073.8 | 19.4 | 1093.2 | 0.997 | 9.21 | 4.81 | 5.7e-06 | - | - | 1.4e-02 | Y | Y | - | - |
| fold_cached | bf16 autocast | - | 4096 | 1 | 1140.2 | 156.9 | 1297.5 | 1.183 | 9.29 | 8.89 | 5.7e-06 | - | 4.3e-03 | 1.4e-02 | Y | Y | - | - |
| kas_v10 | bf16 in (fused) | 15.0 | 4096 | 1 | 30.4 | 97.6 | 127.7 | 0.116 | 0.95 | 0.53 | 4.5e-05 | - | 5.7e-03 | 9.9e-03 | Y | Y | - | - |
| fold_mtp3_shared | bf16 autocast | - | 4096 | 1 | 4362.4 | 298.0 | 4660.2 | 1.045 | 16.07 | 14.90 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | 4.4e-03 | 1.4e-02 | Y | Y | Y | 1 |
| fold_mtp3_perhead | bf16 autocast | - | 4096 | 1 | 4608.4 | 625.7 | 5234.3 | 1.174 | 16.51 | 15.33 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | 4.4e-03 | 1.4e-02 | Y | Y | N | 4 |
| dense_mtp3 | bf16 autocast | - | 4096 | 1 | 4298.2 | 161.0 | 4459.2 | 1.000 | 15.92 | 10.81 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | - | 1.4e-02 | Y | Y | - | - |
| kas_v10_mtp3_shared | bf16 in (fused) | 15.0 | 4096 | 1 | 111.2 | 378.0 | 489.1 | 0.110 | 2.27 | 1.10 | 1.5e-05 | 4.5e-05 / 5.4e-05 / 2.6e-05 / 2.1e-05 | 4.8e-03 | 8.4e-03 | Y | Y | Y | 1 |
| kas_v10_mtp3_perhead | bf16 in (fused) | 15.0 | 4096 | 1 | 110.2 | 400.4 | 511.9 | 0.115 | 2.13 | 0.96 | 1.5e-05 | 4.5e-05 / 5.4e-05 / 2.6e-05 / 2.1e-05 | 5.1e-03 | 9.9e-03 | Y | Y | N | 4 |
| dense_cached | bf16 autocast | - | 4096 | 2 | 1077.5 | 19.4 | 1097.0 | 1.000 | 9.17 | 6.94 | 5.7e-06 | - | - | 1.4e-02 | Y | Y | - | - |
| fold_cached | bf16 autocast | - | 4096 | 2 | 1141.9 | 157.2 | 1299.5 | 1.185 | 9.32 | 9.08 | 5.7e-06 | - | 4.3e-03 | 1.4e-02 | Y | Y | - | - |
| kas_v10 | bf16 in (fused) | 15.0 | 4096 | 2 | 31.1 | 98.0 | 129.4 | 0.118 | 0.95 | 0.72 | 4.5e-05 | - | 5.7e-03 | 9.9e-03 | Y | Y | - | - |
| fold_mtp3_shared | bf16 autocast | - | 4096 | 2 | 4368.7 | 298.1 | 4666.9 | 1.047 | 16.07 | 15.46 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | 4.4e-03 | 1.4e-02 | Y | Y | Y | 1 |
| fold_mtp3_perhead | bf16 autocast | - | 4096 | 2 | 4608.5 | 625.4 | 5233.9 | 1.174 | 16.51 | 15.90 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | 4.4e-03 | 1.4e-02 | Y | Y | N | 4 |
| dense_mtp3 | bf16 autocast | - | 4096 | 2 | 4294.6 | 161.0 | 4455.6 | 0.999 | 15.92 | 13.31 | 7.6e-06 | 5.7e-06 / 8.4e-05 / 1.9e-05 / 5.1e-05 | - | 1.4e-02 | Y | Y | - | - |
| kas_v10_mtp3_shared | bf16 in (fused) | 15.0 | 4096 | 2 | 111.7 | 378.0 | 489.5 | 0.110 | 2.27 | 1.66 | 1.5e-05 | 4.5e-05 / 5.4e-05 / 2.6e-05 / 2.1e-05 | 4.8e-03 | 8.4e-03 | Y | Y | Y | 1 |
| kas_v10_mtp3_perhead | bf16 in (fused) | 15.0 | 4096 | 2 | 110.2 | 402.9 | 513.0 | 0.115 | 2.13 | 1.52 | 1.5e-05 | 4.5e-05 / 5.4e-05 / 2.6e-05 / 2.1e-05 | 5.1e-03 | 9.9e-03 | Y | Y | N | 4 |

x dense is against dense_cached in this run on this GPU. No ratio from another GPU is shown: TSAI times its own fused kernel beside these arms on one GPU.

MTP arms: main + 3 MTP heads, loss = sum of the 4 mean CEs; their x dense is against dense_mtp3 and their CE diff / grad rel against the fp32 gather head over the same 4 (h, y) pairs. Per-head CE diff: main, MTP 1, 2, 3, each against its own fp32 head loss (TSAI: each within 1e-4, and the sum).

grad cov (Rule 6): after one fwd + bwd, every trainable parameter of the arm and every head's dL/dh has a non-zero gradient (N lists the missing ones).
