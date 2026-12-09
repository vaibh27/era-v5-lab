# Study 28: Muon-Only RLVR on a 3:1 Gated DeltaNet + 256-Expert + Gated Shared-Expert Surrogate (`Qwen/Qwen3.6-35B-A3B`)

External surrogate study testing 100% Muon-only RLVR (0 AdamW states) with `FreezeShared`, `FP32` `lm_head`, `FP32` master weights, and `R3-idx` exact route replay on an open-weight 3:1 hybrid Gated DeltaNet + Full Attention + 256-expert + gated shared-expert MoE (`Qwen/Qwen3.6-35B-A3B`, Apache-2.0, pinned revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`, 40 layers = 30 `linear_attention` + 10 `full_attention`, 256 routed experts `top_k=8` + gated shared expert). All runs used one cloud GPU, pinned `rl-code-v1` (3,251 train / 255 held-out stdio tasks, 0 MBPP rows, 0 train/eval overlap, 0 closed-model data), `SEED=7777`, `K=4`, `TEMPERATURE=0.6`, `MAX_NEW=768`, and identical 64-problem held-out cohort (`f49ba4f2...`, 256 completions/arm).

## Summary of Measured Findings (1 Seed, External Surrogate)

1. **Clean 100% Muon-only + `FreezeShared` + `R3-idx` execution on a 3:1 Gated DeltaNet MoE:** Training 120 core 2D matrices (`954.2M` params: 40 gates + 60 DeltaNet + 20 full-attention projections) with 0 AdamW states, 120 shared-expert matrices bit-frozen and SHA-256 verified, and all 80 fused routed-expert tensors bit-frozen and verified ran cleanly on one cloud GPU (`83.91 GiB` eval / `95.83 GiB` train peak) with **0.00% `R3-idx` route flips across all 40 layers** in every training epoch.
2. **Held-out contrast (`Muon_Unfilt_FreezeShared_TIS_36B` vs `Base_36B`, 4 unfiltered steps, 6 mixed groups / 6 updates):** `Muon_Unfilt_FreezeShared_TIS_36B` reached **51.17% pass@1 (131/256)** vs `Base_36B` **50.00% (128/256)** (+1.17 pp, paired 10,000-resample 95% CI `[-2.73, +4.69]`, +9 gained / 5 lost / 50 tied problems: **higher point estimate, interval touches zero (1 seed)**). `pass@4` held at 60.94% (+2/-2), held-out extraction rose from 62.11% to 64.06%, truncation dropped from 39.45% to 36.33%, `no_code` fell from 97 to 92, and Python syntax errors fell from 2 to 1 (`||Delta W||_F = 0.2320`, `Delta_RMS = 7.88e-6`).
3. **Partial online mixed-difficulty filtering arm (`Muon_Filt_FreezeShared_TIS_36B`, stopped at step 3/4 on `time_reserve` before held-out eval):** Scanning up to 24 prompts/step (`0 < passes < K`) yielded **13 mixed groups in 3 completed training steps** (`4.33` mixed groups/step, 0/3 empty steps, 0.00% route flips, monotonic within-step loss decrease `0.0936->0.0918`, `0.0293->0.0279`, `0.0907->0.0880`) vs **6 mixed groups in 4 steps** (`1.50` mixed groups/step, 1/4 empty steps) for unfiltered Arm 2 (a **2.89x** increase in mixed-group density per step). However, synchronous HF `generate()` scanning consumed **92.5%** of steady-state filtered step time (`152.1 s` rollout vs `12.3 s` Muon backward + NS5 on step 3), tripping `time_reserve` before Arm 3 held-out evaluation and leaving planned Arms 4 (`WithShared`) and 5 (`Per-Partition MuonH + Score-Centered CISPO`) unreached (to test).

## Held-Out Results (`out/Base_36B.json`, `out/Muon_Unfilt_FreezeShared_TIS_36B.json`, `out/paired.json`)

| Arm | Status | Mixed Groups / Updates | pass@1 | pass@4 | Extraction | Truncation | Mean Tok | `no_code` / `syntax` | `||Delta W||_F` | Peak Alloc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_36B` | Complete | 0 / 0 | 50.00% (128/256) | 60.94% | 62.11% | 39.45% | 502.4 | 97 / 2 | 0.0000 | 83.91 GiB |
| `Muon_Unfilt_FreezeShared_TIS_36B` | Complete (4 steps) | 6 / 6 | 51.17% (131/256) | 60.94% | 64.06% | 36.33% | 487.7 | 92 / 1 | 0.2320 | 95.83 GiB |
| `Muon_Filt_FreezeShared_TIS_36B` | Partial (3/4 steps, stopped before eval) | 13 / 6 (in 3 steps) | not evaluated | not evaluated | train 51.4% | train 49.3% | train 564.9 | train 0 syntax | uncommitted | same runner |

## Scope, Incomplete Arms, and Transfer Limits

- **Honest scope:** Only `Base_36B` and `Muon_Unfilt_FreezeShared_TIS_36B` completed held-out evaluation (`out/run.json`: `phase="stopped"`, `reason="time_reserve"`). Held-out contrasts for online filtering (Arm 3), `WithShared` on gated-shared DeltaNet (Arm 4), and per-partition `in_proj_qkv` `MuonH` + `CISPO` + score centering (Arm 5) remain unmeasured (to test).
- **Systems implication for `rl-loop`:** Online `0 < p < K` prompt filtering nearly triples mixed-group density at ~50% base accuracy, but requires an asynchronous / continuous-batching rollout engine (or pre-screened prompt pool) and per-step checkpointing rather than synchronous multi-chunk HF `generate()`.
- **External surrogate transfer limits:** `Qwen/Qwen3.6-35B-A3B` matches ERA V5's 3:1 Gated DeltaNet + Full Attention + 256-expert + gated shared-expert topology, but differs from ERA V5's `indic3` tokenizer, Kronecker head, and 4-stream `mHC`. All settings must be re-verified on native checkpoints at the production scale TSAI sets.

## Files and Offline Verification

- `muon_learner_s28.py`: 100% Muon-only learner with `FP32` master weights, `FreezeShared` + routed-expert SHA-256 digest gates, and optional per-partition `in_proj_qkv` `MuonH`.
- `out/*.json` and `SHA256SUMS.txt`: All 5 remote-sealed aggregate reports (no raw generations, no model weights, no private inputs).
- `verify_study28.py`: Verifies all 5/5 SHA-256 checksums, optimizer routing (`0` AdamW / `120` Muon / `120` shared frozen / `80` routed frozen), `0.00%` route flips, and exact 10,000-resample paired bootstrap replay.

```bash
python teams/10-post-training/results/study28_qwen36_35b_deltanet_muon_rlvr/verify_study28.py
```
