# kas_v10 with vocabulary dropout on, against KASHead in float64

Lab commit `02cc27c7`; V 131072, N 8192, d [768, 4096]; NTP + 0.3 x MTP (V4); mask seed 1234, 6551 of 131072 rows dropped (p 0.05); torch 2.14.1+cu130, triton 3.8.0, one CUDA GPU.

| arm | scale | d | cells | softcap | loss abs vs fp64 (per head) | grad rel (max) | dropped-row tok_u grad | bit-equal (default, det.) | TSAI gate | counts |
|---|---|---|---|---|---|---|---|---|---|---|
| `kas_v10_keep` | init | 768 | bfloat16 | 15.0 | 2.2e-05 | 9.07e-03 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_keep` | init | 768 | bfloat16 | - | 2.2e-05 / 5.2e-06 | 7.98e-03 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_fp32_keep` | init | 768 | float32 | - | 6.4e-07 / 4.7e-07 | 3.38e-06 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_drawn` | init | 768 | bfloat16 | - | 2.2e-05 / 5.2e-06 | 7.98e-03 | 0.0e+00 | yes, yes | PASS; = `v4_kas_v10_keep` bit for bit: yes | yes |
| `v4_kas_v10_nomask` | init | 768 | bfloat16 | - | 2.1e-05 / 7.2e-06 | 8.08e-03 | - (no mask) | yes, yes | PASS | yes |
| `kas_v10_keep` | init | 4096 | bfloat16 | 15.0 | 5.0e-05 | 7.01e-03 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_keep` | init | 4096 | bfloat16 | - | 5.3e-05 / 5.4e-06 | 8.96e-03 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_fp32_keep` | init | 4096 | float32 | - | 6.3e-08 / 6.6e-07 | 3.74e-06 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_drawn` | init | 4096 | bfloat16 | - | 5.3e-05 / 5.4e-06 | 8.96e-03 | 0.0e+00 | yes, yes | PASS; = `v4_kas_v10_keep` bit for bit: yes | yes |
| `v4_kas_v10_nomask` | init | 4096 | bfloat16 | - | 5.3e-05 / 4.3e-06 | 9.07e-03 | - (no mask) | yes, yes | PASS | yes |
| `kas_v10_keep` | stress | 768 | bfloat16 | 15.0 | 7.1e-05 | 6.76e-03 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_keep` | stress | 768 | bfloat16 | - | 7.2e-05 / 3.5e-05 | 8.21e-03 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_fp32_keep` | stress | 768 | float32 | - | 9.0e-08 / 1.0e-06 | 3.23e-06 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_drawn` | stress | 768 | bfloat16 | - | 7.2e-05 / 3.5e-05 | 8.21e-03 | 0.0e+00 | yes, yes | PASS; = `v4_kas_v10_keep` bit for bit: yes | yes |
| `v4_kas_v10_nomask` | stress | 768 | bfloat16 | - | 3.2e-05 / 4.4e-05 | 7.62e-03 | - (no mask) | yes, yes | PASS | yes |
| `kas_v10_keep` | stress | 4096 | bfloat16 | 15.0 | 1.4e-06 | 5.96e-03 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_keep` | stress | 4096 | bfloat16 | - | 4.4e-06 / 1.1e-04 | 9.50e-03 | 0.0e+00 | yes, yes | **FAIL** | no |
| `v4_kas_v10_fp32_keep` | stress | 4096 | float32 | - | 4.1e-07 / 1.3e-06 | 3.57e-06 | 0.0e+00 | yes, yes | PASS | yes |
| `v4_kas_v10_drawn` | stress | 4096 | bfloat16 | - | 4.4e-06 / 1.1e-04 | 9.50e-03 | 0.0e+00 | yes, yes | **FAIL**; = `v4_kas_v10_keep` bit for bit: yes | no |
| `v4_kas_v10_nomask` | stress | 4096 | bfloat16 | - | 5.0e-06 / 1.3e-04 | 8.98e-03 | - (no mask) | yes, yes | **FAIL** | no |

How far the mask moves the float64 reference (NTP head, no softcap, K vs no mask):

| scale, d | loss abs | tok_u grad rel | tok_c grad rel | dL/dh rel |
|---|---|---|---|---|
| init_d768 | 3.97e-06 | 8.93e-01 | 2.19e-01 | 4.27e-02 |
| init_d4096 | 4.95e-05 | 7.07e-01 | 2.41e-01 | 1.42e-02 |
| stress_d768 | 3.25e-02 | 7.81e-01 | 2.29e-01 | 6.98e-01 |
| stress_d4096 | 3.05e-02 | 9.47e-01 | 2.21e-01 | 4.85e-01 |

- Dropout checks: PASS (dropped rows get zero gradient, the kernel's own draw is K and both heads share it, bit-equal twice, no gate miss the no-mask control does not also make)
- TSAI's gate: 17 of 20 rows within; 17 rows count
-   miss: v4_kas_v10_keep stress d4096, loss per head 4.4e-06 / 1.1e-04 (no-mask control 5.0e-06 / 1.3e-04, also misses): not the mask
-   miss: v4_kas_v10_drawn stress d4096, loss per head 4.4e-06 / 1.1e-04 (no-mask control 5.0e-06 / 1.3e-04, also misses): not the mask
-   miss: v4_kas_v10_nomask stress d4096 (the no-mask control), loss per head 5.0e-06 / 1.3e-04: no mask in this row
