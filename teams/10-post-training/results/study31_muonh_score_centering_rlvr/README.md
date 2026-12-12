# Study 31: Muon-Only MoE RLVR Stability Stack (Step-Matched `MuonH`, SkyRL `CISPO`, and `top-k=128` Score Centering + `FP32` `lm_head`) on External Surrogate `Qwen1.5-MoE-A2.7B-Chat`

## Summary

Study 31 extends Studies 24 and 25 (`#1717`, `#1718`) on the exact same external MoE surrogate (`Qwen/Qwen1.5-MoE-A2.7B-Chat`, pinned revision `ec052fda178e241c7c443468d2fa1db6618996be`, `W8-NoGate-NoShared` rollout quantization, `100%` Muon-only with `0` AdamW states, `FreezeShared` optimizing `96` 2D matrices with all `1,440` routed expert and `72` shared-expert matrices bit-frozen and SHA-256 verified, `R3-idx` exact route replay with `0.00%` route flips, `Dr. GRPO`, `seed=8888`, `12` RL steps, `0` MBPP rows, identical `64`-problem `rl-code-v1` held-out cohort `f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123`, `256` completions per arm, `one cloud GPU`) to test three causal RLVR stability hypotheses against a matched same-run anchor (`Muon_3e4_FS_TIS`):

1. **Step-matched `MuonH` sphere projection vs Study 25's `1e-3` collapse cliff (H1; radial-norm-drift hypothesis not supported):** At `3e-4`, step-matched `MuonH_3e4_FS_TIS` preserved Frobenius radius to `max_rel_sphere_drift=1.56e-7` at matched displacement (`||Delta W||_F=0.5322` vs `0.5372`) and matched `Muon_3e4_FS_TIS` on `pass@1` (`11.33%` vs `11.72%`, `-0.39 pp`, 95% CI `[-3.12, +2.34]`, `+3/-4` problem rate flips, no measurable difference on `1` seed) with study-lowest truncation (`0.78%`). At `1e-3`, however, `MuonH_1e3_FS_TIS` still collapsed (`1.95%` pass@1, `5/256`; `4.69%` pass@4; `48.83%` extraction; `43` syntax errors; `-9.77 pp` vs `Muon_3e4_FS_TIS`, 95% CI `[-15.23, -4.69]`, `+0/-14` problems) despite exact sphere lock (`max_rel_sphere_drift=9.20e-8`). Because `10` updates at `1e-3` still produced `||Delta W||_F=1.2168` purely along the sphere (geodesic/angular rotation), total displacement magnitude rather than radial norm growth drives the `1e-3` cliff in this surrogate; bounding `muon_lr` directly (`1e-4` to `3e-4`) remains necessary.
2. **`top-k=128` Score Centering + `FP32` `lm_head` vs `TIS` under `W8 + R3-idx` (H2; lower point estimate, interval touches zero on `1` seed):** `Muon_3e4_FS_SC128_FP32Head` scored `7.81%` pass@1 (`20/256`, `18.75%` pass@4, `31` syntax errors), trailing same-run `Muon_3e4_FS_TIS` (`11.72%`, `19` syntax) by `-3.91 pp` (95% CI `[-8.20, 0.00]`, `+2/-9` problems) and `Muon_3e4_FS_CISPO` (`11.33%`) by `-3.52 pp` (95% CI `[-8.20, +0.78]`, `+5/-10`). Direct rollout-vs-trainer log-probability telemetry explains why: under `W8-NoGate-NoShared` + `R3-idx`, `BF16` `lm_head` `Muon_3e4_FS_TIS` already had `lp_corr=0.99578` (`mean_abs_lp_diff=0.01993`, `tis_clip_frac=0.00037`), so `FP32` `lm_head` yielded no measurable correlation gain (`lp_corr=0.99537`, `mean_abs_lp_diff=0.02056`). Without severe sampler-trainer mismatch, subtracting the truncated `top-k=128` baseline added gradient norm variance (`mean grad_norm=4.57` vs `3.71`) without a compensating drift-cancellation benefit. We keep `TIS` (or `CISPO`) as the default when `R3-idx` holds `lp_corr >= 0.99`, and reserve Score Centering + `FP32` `lm_head` for lower-precision rollout regimes where `lp_corr` degrades substantially.
3. **SkyRL `CISPO` vs `TIS` in active-learning quantized MoE RLVR (H3; parity confirmed):** Testing merged `rl-loop/grpo.py` (`#1739`) `CISPO` (`eps_low=0.2`, `eps_high=0.28`, `tis_cap=2.0`) head-to-head against `TIS` yielded `11.33%` pass@1 (`29/256`), tied `23.44%` pass@4 (`15/64`), study-highest `99.22%` extraction (`2` `no_code` of `256`), and study-lowest `17` syntax errors (`-0.39 pp` pass@1 vs `TIS`, 95% CI `[-6.25, +5.08]`, `+9/-9`; `0.00 pp` pass@4, 95% CI `[-9.38, +9.38]`, `+5/-5`).

## External-Surrogate Scope and Transfer Limits

- **External surrogate only:** All runs used `Qwen/Qwen1.5-MoE-A2.7B-Chat` (pinned revision `ec052fda178e241c7c443468d2fa1db6618996be`, synthetic `W8-NoGate-NoShared` rollout quantization, routed and shared experts frozen) on `rl-code-v1` (`0` MBPP rows), `1` training seed (`8888`), `12` RL steps.
- **Same-run anchor necessity:** Consistent with Study 15B's run-to-run variation finding, same-seed `Muon_3e4_FS_TIS` reached `11.72%` (`30/256`) here vs `8.20%` (`21/256`) in Study 25 (`#1718`), while `Base_s8888` reproduced bit-for-bit (`2.73%` = `7/256`). All arm conclusions therefore compare strictly against the same-run `Muon_3e4_FS_TIS` anchor.
- **Transfer limits:** Re-verify `muon_lr` bounds, `CISPO` vs `TIS`, and rollout-vs-trainer `lp_corr` on native V5 checkpoints at the production scale TSAI sets before changing production defaults.

## Verified Held-Out Results (`seed=8888`, `64` Problems x `4` = `256` Completions per Arm)

| Arm (`12` RL steps, `FreezeShared` 96 2D mats, `R3-idx`) | `pass@1` | `pass@4` | Extraction | Trunc | Syntax | No Code | Mixed / Upd | `||Delta W||_F` | `srank` | Max Sphere Drift | Rollout-Trainer `lp_corr` | `mean_abs_lp_diff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_s8888` | `2.73%` (`7/256`) | `9.38%` (`6/64`) | `26.95%` | `3.12%` | `6` | `187` | `0 / 0` | `0.0000` | `0.00` | `0.00e+00` | `-` | `-` |
| `Muon_3e4_FS_TIS` | `11.72%` (`30/256`) | `23.44%` (`15/64`) | `96.88%` | `1.56%` | `19` | `8` | `10 / 14` | `0.5372` | `183.65` | `4.24e-03` | `0.99578` | `0.01993` |
| `Muon_3e4_FS_CISPO` | `11.33%` (`29/256`) | `23.44%` (`15/64`) | `99.22%` | `1.17%` | `17` | `2` | `11 / 16` | `0.6134` | `185.00` | `3.88e-03` | `0.99162` | `0.02089` |
| `MuonH_3e4_FS_TIS` | `11.33%` (`29/256`) | `18.75%` (`12/64`) | `94.92%` | `0.78%` | `20` | `13` | `10 / 14` | `0.5322` | `183.16` | `1.56e-07` | `0.99386` | `0.02223` |
| `Muon_3e4_FS_SC128_FP32Head` | `7.81%` (`20/256`) | `18.75%` (`12/64`) | `96.09%` | `1.17%` | `31` | `10` | `9 / 16` | `0.5983` | `178.96` | `5.13e-03` | `0.99537` | `0.02056` |
| `MuonH_1e3_FS_TIS` | `1.95%` (`5/256`) | `4.69%` (`3/64`) | `48.83%` | `2.34%` | `43` | `131` | `6 / 10` | `1.2168` | `162.28` | `9.20e-08` | `0.99428` | `0.02047` |

## Key Paired Problem-Level Bootstrap Contrasts (`out/paired.json`, `10,000` Draws, `N=64` Problems)

| Contrast | `pass@1` Delta (pp) | `pass@1` 95% CI (pp) | `pass@1` (`+/-` probs) | `pass@4` Delta (pp) | `pass@4` 95% CI (pp) |
|---|---:|---|---:|---:|---|
| `Muon_3e4_FS_TIS` vs `Base_s8888` | `+8.98` | `[+4.30, +14.06]` | `+15/-1` | `+14.06` | `[+4.69, +23.44]` |
| `Muon_3e4_FS_CISPO` vs `Base_s8888` | `+8.59` | `[+3.52, +14.45]` | `+13/-2` | `+14.06` | `[+4.69, +25.00]` |
| `MuonH_3e4_FS_TIS` vs `Base_s8888` | `+8.59` | `[+3.52, +14.45]` | `+11/-1` | `+9.38` | `[+1.56, +18.75]` |
| `Muon_3e4_FS_SC128_FP32Head` vs `Base_s8888` | `+5.08` | `[+1.56, +9.38]` | `+10/-2` | `+9.38` | `[0.00, +18.75]` |
| `MuonH_1e3_FS_TIS` vs `Base_s8888` | `-0.78` | `[-2.73, +1.56]` | `+1/-4` | `-4.69` | `[-12.50, +1.56]` |
| `Muon_3e4_FS_TIS` vs `MuonH_1e3_FS_TIS` | `+9.77` | `[+4.69, +15.23]` | `+14/-0` | `+18.75` | `[+9.38, +29.69]` |
| `Muon_3e4_FS_CISPO` vs `Muon_3e4_FS_TIS` | `-0.39` | `[-6.25, +5.08]` | `+9/-9` | `0.00` | `[-9.38, +9.38]` |
| `MuonH_3e4_FS_TIS` vs `Muon_3e4_FS_TIS` | `-0.39` | `[-3.12, +2.34]` | `+3/-4` | `-4.69` | `[-12.50, +1.56]` |
| `Muon_3e4_FS_SC128_FP32Head` vs `Muon_3e4_FS_TIS` | `-3.91` | `[-8.20, 0.00]` | `+2/-9` | `-4.69` | `[-10.94, +1.56]` |

## Verification and Reproduction

- **Model pin:** `Qwen/Qwen1.5-MoE-A2.7B-Chat`, revision `ec052fda178e241c7c443468d2fa1db6618996be`.
- **Committed helpers & tests:** `score_centering_s31.py` (zero-sync on-device FP32 `TopKScoreCapture`, `tis_token_loss`, `cispo_token_loss`, `score_centered_tis_loss`, `fp32_lm_head_context`, `mismatch_telemetry`), `muonh_learner_s31.py` (`StepMatchedMuonH`, `MuonLearner31`), `test_s31.py`, and `verify_study31.py`.
- **Independent verification commands (CPU):**
  ```bash
  (cd teams/10-post-training/results/study31_muonh_score_centering_rlvr/out && shasum -a 256 -c SHA256SUMS.txt)
  python3 -m pytest -q teams/10-post-training/results/study31_muonh_score_centering_rlvr/test_s31.py
  python3 teams/10-post-training/results/study31_muonh_score_centering_rlvr/verify_study31.py
  ```
