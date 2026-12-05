# Live 8-bit rollout mismatch post-#208 and CUDA stochastic-rounding sync gate (Qwen2.5-Coder-0.5B, MBPP, 1 Dec 2026)

> **Scope:** Public-model method study (`Qwen/Qwen2.5-Coder-0.5B-Instruct` on MBPP), with no claim about the capstone model. No MBPP item enters any lab data pool, chat template, or SFT/RL training set for the capstone model. Splits: MBPP `full` @ `4bb6404f`; the 350-problem RL pool uses the official `train` split only (`0` validation items loaded, `0` test items in training), and the 256 held-out problems are from the `test` split only, consistent with TSAI's 30 November ruling (`theschoolofai/era-v5-lab#1072`, condition (a): no MBPP test-split item in training).

Closes the open post-`#208` live 8-bit rerun recorded in `quant_rollout_tis_mbpp_20261130.md` (Study 6B addendum) and provides the first real CUDA gate on `rl-loop/sr_bf16_sync.py`.

**Question.**
1. After `saitej123/era-v5-lab#208` fixed the simulated rollout copy to quantize from the learner's bf16 view rather than fp32 master weights, does `w8a16` under `objective_v1` eliminate Study 6B's step-2+ masking jump (`1.6-5.2%`) and stay clean (`< 1%` masked every step), and do `w8a16` and `w8a8_sim` match exact-copy `Vb` within `+/- 3 pp` on held-out strict pass@1?
2. Does `rl-loop/sr_bf16_sync.py` pass its CUDA correctness suite on a real GPU, and is the updated eager SR path faster or slower than before on CUDA?

**Answer.**
1. **Discordant mechanism/quality outcome (overall sealed clean criterion did not pass, `#208` bug fix confirmed).**
   - **`#208` completely eliminated Study 6B's step-2+ jump:** `Vw8a16` step `2 - 1` masking change was `+0.023 pp` (seed `1234`) and `-0.353 pp` (seed `4242`), with pooled masking holding steady at `0.84%` / `0.74%` (down from Study 6B's `1.9-3.2%`). However, `Vw8a16` barely crossed the sealed `1.00%` single-step ceiling on step 1-2 (`1.01%`, `1.04%` on seed `1234`; `1.11%` on seed `4242`), so the strict `< 1% every step` mechanism gate returned `False`.
   - **Both 8-bit arms satisfied the preregistered `+/- 3 pp` margin vs `Vb` on held-out strict pass@1 (`97.5%` paired problem CIs across these 2 seeds and 8 updates; no multi-seed population guarantee):** `Vw8a16 - Vb = -0.293 pp` (`[-1.953, +1.416]`), `Vw8a8 - Vb = -0.391 pp` (`[-2.246, +1.416]`), and both retained positive gain from base (`+3.174 pp` and `+3.076 pp` vs `Vb` `+3.467 pp`).
   - **Hidden rare-token gradient masking under `Vw8a8`:** Despite matching `Vb` over 8 steps, `Vw8a8` masked **`48.14%` to `51.13%`** of low-probability (`p < 0.1`) tokens in eligible kept groups from `objective_v1`'s gradient (and `30.16-31.62%` of `[0.1, 0.5)`), vs `10.50-10.61%` for `Vw8a16` and `1.14-1.37%` for `Vb`. Short 8-step aggregate pass@1 therefore hides heavy rare-token gradient masking.
2. **`sr_bf16_sync.py` passes CUDA correctness (`12/12`, `0` skipped) but regresses CUDA latency by `14%`.** On one 24 GB CUDA GPU (24 GB cloud GPU), eager `SR after` ran in `17.99 ms` vs `SR before` `15.77 ms` (`before/after = 0.876x`, `5.03x` slower than RTN's `3.58 ms`). This sync latency result (+14%) is a timing check on weight sync only, not on training; no gradient path changes, so the Rule #6 gradient-coverage check does not apply. Do **not** ship eager `sr_bf16_sync.py` as a CUDA speedup; fuse it into a Triton/CUDA kernel first if SR sync throughput matters.

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-Coder-0.5B-Instruct` @ `ea3f2471`, Apache-2.0, bf16 forward, fp32 master weights, `trainable: ['\.self_attn\.']` |
| Code pin | Native `rl-loop` modules from commit `cad47530a6366658e41e5a568bcc8e449ad04740` (post-`#208` bf16-before-quantize fix) |
| Data | MBPP `full` @ `4bb6404f`. RL pool: `350` official `train`-split IDs (`601-974`, `0` validation rows, `0` overlap with test). Held-out: `256` official `test`-split IDs (`11-510`), 4 draws each (`1,024` rows/arm/seed) |
| Settings | `8` AdamW updates per arm (`lr = 1e-5`, `ppo_epochs = 1`, `16` prompts x `8` draws, `max_new = 256`, `temperature = 1.0`, generation defaults neutralized), `objective_v1` in all 6 arms, seeds `1234` and `4242` |
| Arms & order | Seed `1234`: `Vb`, `Vw8a16`, `Vw8a8`. Seed `4242`: `Vb`, `Vw8a8`, `Vw8a16` (counterbalanced) |
| Preflight | Exact-copy probe: `k3 = 0.0003277`, `0.0603%` (`6/9,946`) outside `[0.8, 1.2]`; neutral generation max logit diff `0.0` across 64 steps; isolated Linux container scorer `64/64` references, `0/64` stubs |
| Hardware | One 24 GB CUDA GPU (24 GB cloud GPU), peak allocated `10.91` GiB / reserved `14.84` GiB |

## Independent SR CUDA Gate (`rl-loop/sr_bf16_sync.py`)

Command on 24 GB CUDA GPU: `python -m pytest test_sr_bf16_sync.py -q -p no:cacheprovider -rs` (`12 passed, 0 skipped`) and `python bench_sr_bf16_sync.py --device cuda --reps 5` (two independent receipts). Both runs passed RTN eager parity, seeded reproducibility, and adjacent-bf16 rounding checks.

| Receipt | RTN ms | SR before ms | SR after ms | Before / after | After / RTN | Primitive RTN / before / after ms |
|---|---:|---:|---:|---:|---:|---|
| 1 | `3.5878` | `15.7500` | `17.9831` | `0.8758` | `5.0123` | `0.0301 / 0.7613 / 0.8863` |
| 2 | `3.5679` | `15.7806` | `17.9928` | `0.8771` | `5.0430` | `0.0306 / 0.7611 / 0.8857` |

## Live 8-Bit RL Results (6 Arms, 2 Seeds)

### Per-Arm Summary

| Arm / seed | Outside `[0.8, 1.2]` steps 1-8 | Step `2 - 1` pp | Max steps 2-8 | Strict step 0 | Strict step 8 | Entropy step 0 -> 8 (nats) | Decode tok/s | Refresh ms | Peak alloc / res GiB |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `Vb_s1234` | `0.09, 0.19, 0.07, 0.06, 0.13, 0.03, 0.09, 0.06%` | `+0.097` | `0.19%` | `26.56%` | `28.71%` | `0.434 -> 0.348` (`-19.85%`) | `2392.8` | `44.04` | `10.90 / 14.76` |
| `Vw8a16_s1234` | `1.01, 1.04, 0.56, 0.90, 0.57, 0.93, 0.69, 0.87%` | `+0.023` | `1.04%` | `26.56%` | `27.34%` | `0.434 -> 0.353` (`-18.76%`) | `2399.4` | `104.20` | `10.89 / 14.46` |
| `Vw8a8_s1234` | `5.51, 5.67, 6.68, 6.57, 6.42, 5.07, 5.50, 5.80%` | `+0.160` | `6.68%` | `26.56%` | `28.81%` | `0.434 -> 0.344` (`-20.84%`) | `1514.5` | `105.44` | `10.90 / 14.84` |
| `Vb_s4242` | `0.12, 0.08, 0.09, 0.16, 0.08, 0.02, 0.03, 0.06%` | `-0.044` | `0.16%` | `23.83%` | `28.61%` | `0.448 -> 0.338` (`-24.49%`) | `2476.2` | `43.19` | `10.90 / 14.64` |
| `Vw8a8_s4242` | `6.28, 5.90, 6.16, 5.91, 6.08, 5.33, 6.05, 5.34%` | `-0.376` | `6.16%` | `23.83%` | `27.73%` | `0.448 -> 0.364` (`-18.71%`) | `1503.2` | `105.82` | `10.91 / 13.82` |
| `Vw8a16_s4242` | `1.11, 0.76, 0.42, 0.83, 0.86, 0.88, 0.68, 0.62%` | `-0.353` | `0.88%` | `23.83%` | `29.39%` | `0.448 -> 0.301` (`-32.71%`) | `2467.1` | `104.70` | `10.91 / 14.61` |

### Paired Held-Out Quality Contrasts (256 problems x 4 draws, 10,000 paired bootstrap draws)

| Contrast | Effect pp | Seed 1234 pp | Seed 4242 pp | Interval pp | Decision |
|---|---:|---:|---:|---|---|
| `Vw8a16 - Vb` (`97.5%` CI) | `-0.293` | `-1.367` | `+0.781` | `[-1.953, +1.416]` | **matched within +/- 3 pp** |
| `Vw8a8 - Vb` (`97.5%` CI) | `-0.391` | `+0.098` | `-0.879` | `[-2.246, +1.416]` | **matched within +/- 3 pp** |
| `Vw8a8 - Vw8a16` (`95%` CI, descriptive) | `-0.098` | N/A | N/A | `[-1.758, +1.562]` | overlaps 0 |
| `Vb - base` (`95%` CI) | `+3.467` | `+2.148` | `+4.785` | `[+1.416, +5.566]` | control |
| `Vw8a16 - base` (`95%` CI) | `+3.174` | `+0.781` | `+5.566` | `[+1.123, +5.273]` | gain retained |
| `Vw8a8 - base` (`95%` CI) | `+3.076` | `+2.246` | `+3.906` | `[+0.977, +5.176]` | gain retained |

### Token-Weighted Pooled Masking by Sampler Probability Bucket

| Arm / seed | Overall masked | `p < 0.1` | `[0.1, 0.5)` | `[0.5, 0.9)` | `p >= 0.9` |
|---|---|---|---|---|---|
| `Vb_s1234` | `33 / 36,329` (`0.09%`) | `23 / 1,682` (`1.37%`) | `10 / 3,460` (`0.29%`) | `0 / 6,044` (`0.00%`) | `0 / 25,143` (`0.00%`) |
| `Vb_s4242` | `33 / 42,816` (`0.08%`) | `22 / 1,926` (`1.14%`) | `10 / 3,934` (`0.25%`) | `1 / 7,136` (`0.01%`) | `0 / 29,820` (`0.00%`) |
| `Vw8a16_s1234` | `345 / 41,217` (`0.84%`) | `202 / 1,903` (`10.61%`) | `135 / 3,804` (`3.55%`) | `8 / 6,858` (`0.12%`) | `0 / 28,652` (`0.00%`) |
| `Vw8a16_s4242` | `365 / 49,256` (`0.74%`) | `222 / 2,115` (`10.50%`) | `139 / 4,326` (`3.21%`) | `4 / 7,665` (`0.05%`) | `0 / 35,150` (`0.00%`) |
| `Vw8a8_s1234` | `1,728 / 29,275` (`5.90%`) | `687 / 1,427` (**`48.14%`**) | `832 / 2,759` (`30.16%`) | `207 / 4,783` (`4.33%`) | `2 / 20,306` (`0.01%`) |
| `Vw8a8_s4242` | `2,450 / 41,714` (`5.87%`) | `972 / 1,901` (**`51.13%`**) | `1,203 / 3,804` (`31.62%`) | `274 / 6,723` (`4.08%`) | `1 / 29,286` (`0.00%`) |

### Preregistered Mechanism Criteria

| Criterion | Met |
|---|---|
| `Vw8a16` `< 1%` every step | `False` (`1.01%`, `1.04%` in s1234; `1.11%` in s4242) |
| `Vw8a8` within `2 pp` of step 1 | `True` |
| `Vw8a8` greater rare-token masking in both seeds | `True` (`48.1-51.1%` vs `10.5-10.6%`) |
| `Vw8a16` step-2 jump `>= 1 pp` in both seeds | `False` (`#208` fix confirmed) |
| `Vw8a8` pass@1 loss `>= 3 pp` | `False` (`-0.391 pp`) |

## What Follows for DR2 / Capstone Post-Training

1. **Keep `#208`'s bf16-before-quantize weight sync rule.** It eliminates the post-step-1 drift seen in Study 6B and keeps simulated `W8A16` pooled masking at `0.74-0.84%` across all 8 updates.
2. **Monitor `p < 0.1` rare-token gradient masking, not only global `masked_frac`.** `Vw8a8` looks benign in 8-step aggregate pass@1 (`-0.39 pp`) while masking half of eligible `p < 0.1` tokens from `objective_v1`'s gradient (`48-51%`), which is an early warning for longer horizons or MoE models where rare-token masking rotates the policy gradient (see `moe_rl_olmoe_study7_20261201.md`).
3. **Do not enable eager `sr_bf16_sync.py` as a CUDA speedup.** Eager int16 widening + double bf16 cast + CUDA special-value fix-up slows 24 GB CUDA GPU sync by `14%` (`17.99 ms` vs `15.77 ms`); fuse into a Triton/CUDA kernel before adopting it for throughput.

## Not Measured / Does Not Transfer

- Dense `0.5B` model, attention weights only, `8` AdamW updates, `2` seeds, simulated 8-bit rounding in bf16 (no real INT8/FP8 serving kernel speedup), fresh copy every step (no stale rollouts), MBPP `256`-problem test cohort.
- Transfer to the capstone model at the production scale TSAI sets, real vLLM/FP8/W8A16 kernels, longer training, or Hybrid Muon remains unmeasured.

## Reproduce

Study harness code and per-run archives live outside this repository. An independent verifier (`verify_study6c.py`, run in the dataset Python environment with `torch` and `yaml`, importing neither trainer nor analyzer) verified all 8 incremental archives, all 128 final-archive files, split provenance (`350` train / `256` test, `0` overlap), native module digests against `cad47530`, and every reported table (`428/428` checks passing after removing one literal temp-dir path in the local executor report).

| Record | SHA-256 |
|---|---|
| Preregistration (`PREREG_STUDY6C.md`, no scientific amendments) | `fc50368700d15dc3bcb0449d2227170b9f90d03a52154228c29bd0c222a8e373` |
| Study report (`RESULTS_STUDY6C.md`) | `1b4f6ba88298470b9bb0b53e7eda5a38e575cf18ef7a51d6018936955249a56e` |
| Independent audit (`AUDIT_VERDICT_STUDY6C.md`) | `f042a38fb80fa245129dc0c373de137599496c2d82c550aba3f8fd8fa7c247a5` |
| Final 128-file receipt archive | `18c21419478eb4a957b5449b7500a18d647fdb5516d015051364ff9f4d5fb38d` |
