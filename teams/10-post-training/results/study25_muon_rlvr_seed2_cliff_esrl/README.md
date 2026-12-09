# Study 25: Fresh-Seed Confirmation (`seed=8888`), Higher `muon_lr` (`1e-3`), and `Muon + ESRL` on External Surrogate `Qwen1.5-MoE-A2.7B-Chat`

## Summary

Study 25 extends Study 24 (`#1717`, `seed=7777`) on the exact same external MoE surrogate (`Qwen/Qwen1.5-MoE-A2.7B-Chat`, pinned revision `ec052fda178e241c7c443468d2fa1db6618996be`, matching `#1717` `out/run.json` and commit `c2999681`, `W8-NoGate-NoShared` rollout quantization, `100%` Muon-only with `0` AdamW states, `R3-idx` exact route replay + `TIS` + `Dr. GRPO`, `12` RL steps, `0` MBPP training rows, identical `64`-problem `rl-code-v1` held-out cohort `f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123`, `256` completions per arm, `one cloud GPU`) using an independent seed (`SEED=8888`, so stochastic `Base_s8888` held-out sampling is `2.73%` = `7/256` vs `1.95%` = `5/256` under `SEED=7777` in `#1717`, a `+2/256` seed-sampling difference on the same checkpoint) to answer three questions:

1. **Fresh-seed replication (`seed=8888`):** `Muon_3e4_FreezeShared_s8888` (`96` trainable 2D matrices, `72` shared-expert matrices bit-frozen and SHA-256 verified) reached `8.20%` pass@1 (`21/256`), `17.19%` pass@4 (`11/64`), `91.80%` extraction, and `2.34%` truncation (`+5.47 pp` vs `Base_s8888` `2.73%`, 95% CI `[+1.17, +10.16]`, `+10/-3` problem rate flips). `Muon_3e4_WithShared_s8888` (`168` trainable matrices, `18` updates) reached `4.69%` pass@1 (`12/256`, `+1.95 pp` vs `Base_s8888`, 95% CI `[-1.56, +5.86]`) after accumulating `3.37x` larger total Frobenius displacement (`||Delta W||_F=1.7786` vs `0.5272`) and `2.7x` more Python syntax failures (`54` vs `20` of `256`). Against `Muon_3e4_WithShared_s8888`, `Muon_3e4_FreezeShared_s8888` led by `+3.52 pp` (`95% CI [-1.17, +8.59]`, `+9/-3` problem rate flips), which spans zero (`no measurable difference` on this single seed).
2. **Higher `muon_lr` at `1e-3` (`lower point estimate, interval touches zero (1 seed)`):** Raising `muon_lr` from `3e-4` to `1e-3` (`Muon_1e3_FreezeShared_s8888`) gave a lower point estimate (`3.52%` pass@1, `9/256`, `+0.78 pp` vs `Base_s8888` with 95% CI `[-2.73, +4.69]`, and `7.81%` pass@4, `5/64`), trailing `Muon_3e4_FreezeShared_s8888` by `-4.69 pp` pass@1 (`95% CI [-10.16, 0.00]`, `+2/-10`, lower point estimate, interval touches zero (1 seed)) and `-9.38 pp` pass@4 (`95% CI [-18.75, -1.56]`, `+1/-7`). While extraction remained `85.94%` and truncation `2.73%`, displacement jumped to `||Delta W||_F=1.4339` (`Delta_RMS=1.26e-4`) and Python syntax errors rose `5.25x` (`20 -> 105` of `256`). Together with Study 24's `1e-5` stall (`2.34%`), this favors testing `1e-4` to `3e-4` rather than `1e-3` on this surrogate.
3. **`Muon + ESRL` synergy test (`1` seed `8888`, HOLD):** Adding anchored expert-space exploration (`study19/esrl.py`, `K_a=2, M=8`, `route_jaccard_vs_det` `0.9267-0.9297` across all `12` steps) in `Muon_3e4_FreezeShared_ESRL_s8888` produced the highest point estimates in the run: `10.55%` pass@1 (`27/256`), `20.31%` pass@4 (`13/64`), `94.53%` extraction, `0.39%` truncation (`1/256`), and `13/256` syntax errors (`+7.81 pp` vs `Base_s8888`, 95% CI `[+3.52, +12.89]`; `+5.86 pp` vs `WithShared_s8888`, 95% CI `[+0.39, +11.72]`). However, it missed the preregistered joint synergy gate: mixed-reward groups fell from `10` to `5` (`10` vs `14` optimizer updates, with `0` passes in batches `1-5`), and the `+2.34 pp` pass@1 contrast vs `Muon_3e4_FreezeShared_s8888` has 95% CI `[-2.34, +7.42]` (`no measurable difference` on `1` seed). Because `ESRL` stopped at lower displacement (`||Delta W||_F=0.3416`, `10` updates vs `0.5272`, `14` updates) and syntax errors tracked `||Delta W||_F` monotonically across trained arms (`13 -> 20 -> 54 -> 105`), the point-estimate gain may reflect the smaller cumulative displacement budget rather than exploration per se. We keep `ESRL` on hold pending multi-seed matched-budget testing.

## External-Surrogate Scope and Transfer Limits

- **External surrogate only:** All runs used `Qwen/Qwen1.5-MoE-A2.7B-Chat` (pinned revision `ec052fda178e241c7c443468d2fa1db6618996be`, `W8-NoGate-NoShared` rollout quantization, routed experts frozen) on `rl-code-v1` (`0` MBPP rows), training seed `8888`, `12` RL steps.
- **Transfer limits:** Re-verify exact `muon_lr` bounds, shared-expert freezing, and norm/displacement control on native V5 checkpoints at the production scale TSAI sets.

## Verified Held-Out Results (`seed=8888`, `64` Problems x `4` = `256` Completions per Arm)

| Arm (`12` RL steps, `R3-idx` + `TIS` + `Dr. GRPO`) | `muon_lr` | Trainable 2D Matrices | `pass@1` | `pass@4` | Extraction | Trunc | Syntax Errs | Mixed / Upd | `||Delta W||_F` | `Delta_RMS` | `srank` | Paired vs `Base_s8888` (`p@1`, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Base_s8888` | `0` | `0` | `2.73%` (`7/256`) | `9.38%` (`6/64`) | `26.95%` | `3.12%` | `6` | `0 / 0` | `0.000` | `0.00e+00` | `0.00` | - |
| `Muon_3e4_WithShared_s8888` | `3e-4` | `168` | `4.69%` (`12/256`) | `12.50%` (`8/64`) | `81.64%` | `4.30%` | `54` | `10 / 18` | `1.779` | `5.71e-05` | `400.94` | `+1.95 pp` `[-1.56, +5.86]` |
| `Muon_3e4_FreezeShared_s8888` | `3e-4` | `96` | `8.20%` (`21/256`) | `17.19%` (`11/64`) | `91.80%` | `2.34%` | `20` | `10 / 14` | `0.527` | `4.53e-05` | `176.12` | `+5.47 pp` `[+1.17, +10.16]` |
| `Muon_1e3_FreezeShared_s8888` | `1e-3` | `96` | `3.52%` (`9/256`) | `7.81%` (`5/64`) | `85.94%` | `2.73%` | `105` | `6 / 12` | `1.434` | `1.26e-04` | `151.80` | `+0.78 pp` `[-2.73, +4.69]` |
| `Muon_3e4_FreezeShared_ESRL_s8888` | `3e-4` | `96` | `10.55%` (`27/256`) | `20.31%` (`13/64`) | `94.53%` | `0.39%` | `13` | `5 / 10` | `0.342` | `3.16e-05` | `131.10` | `+7.81 pp` `[+3.52, +12.89]` |

## Key Paired Contrasts (`10,000` Problem-Cluster Bootstrap Resamples, `seed=8888`)

- `Muon_3e4_FreezeShared_s8888` vs `Base_s8888`: `+5.47 pp` pass@1 (`[+1.17, +10.16]`, `+10/-3`), `+7.81 pp` pass@4 (`[-1.56, +18.75]`, `+8/-3`).
- `Muon_3e4_FreezeShared_s8888` vs `Muon_3e4_WithShared_s8888`: `+3.52 pp` pass@1 (`[-1.17, +8.59]`, `+9/-3`), `+4.69 pp` pass@4 (`[-3.12, +12.50]`, `+5/-2`).
- `Muon_1e3_FreezeShared_s8888` vs `Muon_3e4_FreezeShared_s8888`: `-4.69 pp` pass@1 (`[-10.16, 0.00]`, `+2/-10`), `-9.38 pp` pass@4 (`[-18.75, -1.56]`, `+1/-7`).
- `Muon_3e4_FreezeShared_ESRL_s8888` vs `Base_s8888`: `+7.81 pp` pass@1 (`[+3.52, +12.89]`, `+11/-0`), `+10.94 pp` pass@4 (`[+4.69, +18.75]`, `+7/-0`).
- `Muon_3e4_FreezeShared_ESRL_s8888` vs `Muon_3e4_WithShared_s8888`: `+5.86 pp` pass@1 (`[+0.39, +11.72]`, `+10/-3`), `+7.81 pp` pass@4 (`[-1.56, +17.19]`, `+7/-2`).
- `Muon_3e4_FreezeShared_ESRL_s8888` vs `Muon_3e4_FreezeShared_s8888`: `+2.34 pp` pass@1 (`[-2.34, +7.42]`, `+6/-4`), `+3.12 pp` pass@4 (`[-4.69, +12.50]`, `+5/-3`).

## Files and Verification

- `muon_learner_s25.py`: Standalone Muon-only RLVR learner (`100%` `hybrid_optim.Muon`, zero AdamW states, SHA-256 frozen routed/shared gates, displacement diagnostics).
- `out/*.json` & `SHA256SUMS.txt`: `8` checksum-verified aggregate JSON reports (no `generations.jsonl`, no weights, `0` MBPP rows).
- `verify_study25.py`: Independently verifies all `8/8` SHA-256 digests, `run.json` revision and seed metadata, frozen-weight SHA-256 gates, Muon-only routing, ESRL step-by-step routing telemetry, and the exact `10,000`-resample paired bootstrap in `paired.json`.

```bash
python teams/10-post-training/results/study25_muon_rlvr_seed2_cliff_esrl/verify_study25.py
```
