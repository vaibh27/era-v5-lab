# Study 27: Muon-Only MoE RLVR Scale Transfer on External Surrogate `Qwen/Qwen3-30B-A3B` (`128` Experts), Hyperball `MuonH`, and `CISPO` vs `TIS`

## Summary

Study 27 tests live multi-step `100%` Muon-only RLVR (`0` AdamW states) on a larger external fine-grained MoE surrogate (`Qwen/Qwen3-30B-A3B`, pinned revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, `48` layers, `128` routed experts `top_k=8`, `enable_thinking=False`, `BF16` + `R3-idx` exact route replay, `144` trainable 2D matrices = `48` router gates + `48` `q_proj` + `48` `v_proj` = `465.6M` params, `6` RL batches x `8` prompts x `4` rollouts, `max_new=512`, `SEED=7777`, `0` MBPP training rows, identical `64`-problem `rl-code-v1` held-out cohort `f49ba4f2...` x `4` = `256` completions per arm, `one cloud GPU`):

1. **Muon-only + `MuonH` + `R3-idx` infrastructure scales cleanly (`1` seed):** All `5` arms ran cleanly on `one cloud GPU` with `0` AdamW states, `0.00%` `R3-idx` route flips across `48` layers / `128` experts, exact frozen-routed integrity across all `96` fused expert tensors, `max_rel_matrix_norm_drift <= 3.98e-09` on both `MuonH` arms, and `0` Python syntax errors across all `1,280` held-out completions.
2. **Honest learning null over `6` unfiltered batches at `max_new=512` is consistent with two high-pass-rate RLVR bottlenecks:**
   - `Base_30B` achieved `51.17%` pass@1 (`131/256`), `59.38%` pass@4 (`38/64`), `91.80%` extraction, and `8.20%` truncation. None of the `4` trained arms improved over `Base_30B` within `6` batches (`48.83%-49.61%` pass@1; all `4` `pass@1` 95% CIs vs `Base_30B` span zero, while `Base_30B` vs `Muon_1e5_TIS_30B` on `pass@4` is `+6.25 pp` `[+1.56, +12.50]`). All changes occurred on `12/64` already-borderline problems (`0` newly solved `0/4` problems).
   - **Bimodal polarization trap:** On `Base_30B`, `58/64` (`90.6%`) held-out problems were polarized (`32` at `4/4`, `26` at `0/4`). Across the `6` training batches (`48` prompts), `3/6` batches (including Step `4` at `50.0%` pass rate) produced `0` mixed groups, starving each arm to only `3-5` mixed groups (`6` optimizer updates).
   - **Horizon truncation:** Training rollouts truncated `25%-53%` at `max_new=512` (`mean_tokens=285-430`), turning long partial code solutions into `no_code` failures (`10-17/32` per batch).
3. **`CISPO` vs `TIS` and `MuonH` step-scale calibration (`1` seed):**
   - On `pass@1`, `MuonH_1e4_CISPO_30B` (`49.61%`) vs `MuonH_1e4_TIS_30B` (`48.83%`) showed no measurable difference (`+0.78 pp`, 95% CI `[-1.17, +2.73]`, `1 seed, no pass@1 difference`). On truncation (`1 seed, no pass@1 difference`), all three `TIS` arms rose from `8.20%` to `10.55%-11.72%` (`no_code: 21 -> 27-29`), whereas `CISPO` (`[0.8, 1.2]`) held truncation at `8.20%` (`-3.52 pp` vs `MuonH_TIS`), reached `92.19%` extraction, `20` `no_code`, and `244.7` mean tokens.
   - At nominal `lr=1e-4`, `MuonH` moved `2.16x` farther than standard `Muon` (`||Delta W||_F=0.255` vs `0.118`), confirming `MuonH` `lr_H` must be calibrated by `||U||_F / ||W||_F` per architecture.

## External-Surrogate Scope and Transfer Limits

- External surrogate (`Qwen/Qwen3-30B-A3B`, `BF16` + `R3-idx`, `1` seed `7777`, `6` unfiltered batches, `K=4`, `max_new=512`, `0` MBPP rows).
- Direct engineering takeaway (to test) for RLVR at the production scale TSAI sets: pair Muon-only + `R3-idx` with online mixed-difficulty prompt filtering (or `K >= 8`) and `max_new >= 1,024-2,048` instead of unfiltered small-`K` (`K=4`), `max_new=512` GRPO once base accuracy is high (not yet tested in an ablation arm here).

## Verified Held-Out Results (`SEED=7777`, `64` Problems x `4` = `256` Completions per Arm)

| Arm (`BF16`, `R3-idx`, `6` RL batches) | `pass@1` | `pass@4` | Extraction | Trunc | Mean Tokens | `no_code` | Mixed / Upd | `||Delta W||_F` | `Delta_RMS` | Sphere Drift | Paired vs `Base_30B` (`p@1`, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Base_30B` | `51.17%` (`131/256`) | `59.38%` (`38/64`) | `91.80%` | `8.20%` | `251.4` | `21` | `0 / 0` | `0.000` | `0.00e+00` | `0` | - |
| `Muon_1e5_TIS_30B` (`1x`) | `48.83%` (`125/256`) | `53.12%` (`34/64`) | `89.45%` | `10.55%` | `252.7` | `27` | `4 / 6` | `0.012` | `7.29e-07` | `1.99e-07` | `-2.34 pp` `[-5.86, +0.78]` |
| `Muon_1e4_TIS_30B` (`10x`) | `49.61%` (`127/256`) | `56.25%` (`36/64`) | `88.67%` | `11.33%` | `248.4` | `29` | `5 / 6` | `0.118` | `7.18e-06` | `3.17e-06` | `-1.56 pp` `[-3.91, +0.39]` |
| `MuonH_1e4_TIS_30B` (`MuonH`) | `48.83%` (`125/256`) | `54.69%` (`35/64`) | `88.67%` | `11.72%` | `251.7` | `29` | `3 / 6` | `0.255` | `1.28e-05` | `3.95e-09` | `-2.34 pp` `[-5.47, +0.78]` |
| `MuonH_1e4_CISPO_30B` (`CISPO`) | `49.61%` (`127/256`) | `56.25%` (`36/64`) | `92.19%` | `8.20%` | `244.7` | `20` | `4 / 6` | `0.261` | `1.33e-05` | `3.98e-09` | `-1.56 pp` `[-4.30, +1.17]` |

## Files and Verification

- `muon_learner_s27.py`: Standalone `100%` Muon-only and zero-extra-state `MuonH` learner with fast frozen-expert integrity hashing and FP64 sphere-drift verification.
- `out/*.json` & `SHA256SUMS.txt`: `8` checksum-verified aggregate JSON reports (`0` MBPP rows, no `generations.jsonl`, no weights).
- `verify_study27.py`: Re-verifies `8/8` SHA-256 digests, frozen routed digests, sphere gates, Muon-only routing (`0` AdamW), and exact `10,000`-resample paired bootstrap in `paired.json`.

```bash
python teams/10-post-training/results/study27_qwen3_30b_muonh_rlvr/verify_study27.py
```
