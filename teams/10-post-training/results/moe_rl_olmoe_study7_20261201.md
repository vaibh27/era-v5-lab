# Real 64-expert MoE RLVR mismatch, GSPO clipping, and trust-region behavior (OLMoE-1B-7B, MBPP, 1 Dec 2026)

> **Scope:** Public-model method study (`allenai/OLMoE-1B-7B-0125-Instruct` on MBPP), with no claim about the capstone model at the production scale TSAI sets. No MBPP item enters any lab data pool, chat template, or SFT/RL training set for the capstone model. Splits: MBPP `full` @ `4bb6404f`; the 374-problem RL pool uses the official `train` split only (`0` validation items, `0` test items), and the 256 held-out problems are from the `test` split only, consistent with TSAI's 30 November ruling (`theschoolofai/era-v5-lab#1072`, condition (a): no MBPP test-split item in training).

Closes the open real-MoE arm comparison left after `h12_8b_rep_loop_and_olmoe_decode_20261129.md` stopped at its step-0 regime gate.

**Question.** On a real 64-expert, top-8 bf16 MoE (`OLMoE-1B-7B-0125-Instruct`) running single-engine RLVR with `ppo_epochs: 2` and a function-only MBPP extractor:
1. How large is same-engine decode-vs-teacher-forced log-prob mismatch and expert routing flip rate at identical weights, and what causes it?
2. Does GSPO's paper clip (`clip_eps: 4e-4`, arXiv 2507.18071) sit below the single-engine MoE noise floor and collapse second-pass gradients?
3. Does `objective_v1`'s hard `[0.8, 1.2]` sampler-ratio mask behave like dense 0.5B (`cos > 0.99`), or does it actively rotate the policy gradient compared to smooth bounded `dr_grpo + TIS`?

**Answer.** Four preregistered results from Stage 0 and all six 8-step RL arms (`V = objective_v1`, `S = gspo`, `D = dr_grpo + TIS` at `lr = 5e-6` and `lr = 5e-5`):
1. **R3 fires (`LIVE DEVICE`) and triggers R5 = `DIFFERENT FROM DENSE`.** At identical base weights (Stage 0d), masking just `1.054%` (`159 / 15,088`) of tokens rotated the policy gradient to **`cos(V_mask, V_all) = 0.8747`** (`29.0` degrees) and reduced gradient norm by `12.05%` (`0.2883 / 0.3278 = 0.8795`). Smooth `dr_grpo + TIS` (`tis_clip: 2.0`) preserved **`cos(D_tis, D_none) = 0.9789`**, norm ratio `0.9786`, and relative effective sample size `rESS = 0.9980`.
2. **R2 fires decisively on both clauses.** At identical weights (epoch 1), the single-engine sequence ratio `abs(s_engine - 1)` (old vs decode) has median **`0.00219`** (`5.5x` above `4e-4`, `90.10%` above `4e-4`). On epoch 2 at `lr = 5e-6`, `clip_eps = 4e-4` acts on `s_now` (current vs old, a different denominator from `s_engine`), binds **`75.52%`** (`95% CI [70.83%, 80.21%]`) of Arm S sequences on the sign-aware flat side (`92.97%` outside symmetric `4e-4`), and lowers second-pass gradient norm to **`0.251x`** of pass 1 (`0.2612 / 1.0396`). At `lr = 5e-5`, sign-aware binding reaches **`90.49%`** (`99.73% > 4e-4`, `g2/g1 = 0.318x`).
3. **R1 lands in `Between`, and the batch-shape control matches the decode-vs-TF magnitude.** Same-engine `f_out` is **`1.180%`** (`95% CI [1.031%, 1.343%]`, roughly `20x` dense 0.5B's `0.0603%`), with `18.13%` top-1 and `48.42%` top-8 routing flips across any layer (escalating `5.05x` from `L0` `0.41%` to `L15` `2.08%`). A teacher-forced `reversed_half_micro` control (identical forward, reversed row order, halved micro-batch, zero decode/KV-cache difference) produced **`K3 = 0.001227`** (vs decode-vs-TF `0.001155`), `mean_abs = 0.01413` (`98.2%` of `0.01438`), `16.62%` top-1 flips, and `44.72%` top-8 flips, while an unchanged repeat was exact `0`. Matching magnitudes show strong sensitivity to batch/row configuration under discrete top-8 routing, without decomposing the exact shares of bf16 reduction non-associativity, row ordering, and kernel dispatch.
4. **R4 flags no arm on held-out pass@1, while RS2 (`5e-5`) shows a sharp length bifurcation.** All six step-8 minus step-0 paired 95% CIs span `0` (one seed, 8 steps, guardrail only). At `lr = 5e-5`, `V` and `D` pushed held-out truncation from `91.41%` up to `98.44%` and `99.02%`, whereas `S` (`gspo`) dropped truncation to **`23.83%`** (`mean_tok = 119.2`, `cut_in_def` `37 -> 0`), consistent with `1/|y|` per-sequence length weighting favoring shorter winning rollouts (`adv+` mean `147.8` vs `adv-` `164.9` tokens; a dedicated length-weighting ablation was not run here).

## Setup

| Item | Value |
|---|---|
| Model | `allenai/OLMoE-1B-7B-0125-Instruct` @ `b89a7c4b` (Apache-2.0, 64 experts, top-8, 16 layers, bf16, `grouped_mm` pinned, `use_cache=True` verified) |
| Trainable parameters | `134,217,728` (`q_proj` and `v_proj` with fp32 master weights); all 16 router tensors (`mlp.gate`) frozen and checksum-verified unchanged after every arm |
| Data | MBPP `full` @ `4bb6404f` (CC-BY-4.0). RL pool: `374` official `train`-split problems. Held-out: `256` official `test`-split problems, unfiltered, 2 draws each (`512` rows) |
| Extractor & reward | Function-only extractor fixing `h12`'s model-written self-test stop. Stage 0a verified `630/630` strict MBPP references `pass3` and `0/630` stub reward. Training reward uses visible asserts 1-2; strict held-out requires all 3 asserts |
| Settings | `seed = 1234`, `8` steps per arm, `16` prompts x `8` draws (`128` rollouts/step), `max_new = 192`, `temperature = 1.0`, `top_k = 0`, `top_p = 1.0`, no `repetition_penalty`, `ppo_epochs = 2`, AdamW (`lr = 5e-6` in RS1, `5e-5` in RS2), `grad_clip = 1.0`, no KL term |
| Arms | `V` (`objective_v1`, `[0.8, 1.2]` mask on `rollout_lp`), `S` (`gspo`, `clip_eps = 4e-4`), `D` (`dr_grpo`, `tis_clip = 2.0`, PPO clip `0.2`) |
| Hardware & software | One 24 GB CUDA GPU (24 GB cloud GPU, `22.03` GiB usable, `torch 2.14.1+cu130`, `transformers 5.22.1`, CUDA `13.0`), peak reserved `18.38` GiB across all 6 arms |

## Stage 0: Gates, Routing Floors, Gradient Cosine, and Capture Overhead

All sealed gates `G0-G6` passed:
- **G1 (fidelity):** 3/3 weight shard hashes matched; forward input lengths in `generate` verified `[93, 1, 1, ...]`; experts verified `['grouped_mm']`; `scores == logits`; `630/630` references `pass3`; `0` stub reward; repeat check `64/64` rows identical.
- **G2 (engine K3):** `0.001155 <= 0.05`.
- **G3 (base held-out regime, `256 x 2 = 512` rows):** strict pass@1 **`0.2461`** (`126/512`, 95% CI `[0.1992, 0.2949]`), `no_function` `0.125` (`64/512`: `37` `cut_in_def`, `27` `no_def`), reached task assert `0.873` (`447/512`), truncated `0.9141` (`468/512`), `learning_void = False`.
- **G4 (signal):** `10/24` mixed groups (threshold `>= 8`).
- **Stage 0e (decode capture timing, `16` rows x `192` new tokens, 2 repeats on one 24 GB cloud GPU):** capture off `[13.519, 13.488]` s (mean `13.504` s); log-prob only `[13.509, 13.466]` s (`0.9988x`); full log-prob + routing capture `[13.798, 13.676]` s (**`1.017x`**).

### Stage 0c: Decode vs Teacher-Forced and Batch-Shape Floor (`192` rollouts, `36,274` real tokens)

| Comparison | K3 | Mean abs log-ratio | Outside `[0.8, 1.2]` | Top-1 flip (any layer) | Top-8 set flip (any layer) | Mass shift mean |
|---|---:|---:|---:|---:|---:|---:|
| Decode vs TF (identical weights) | `0.001155` | `0.01438` | `1.180%` (`428/36,274`) | `18.13%` (`6,577`) | `48.42%` (`17,563`) | `0.007291` |
| TF identical repeat | `0` | `0` | `0%` | `0%` (`0`) | `0%` (`0`) | `0` |
| TF `reversed_half_micro` | `0.001227` | `0.01413` | N/A | `16.62%` (`6,029`) | `44.72%` (`16,223`) | `0.006493` |

Breakdown by sampler probability bucket (Stage 0c, decode vs TF):

| Prob bucket | Tokens | K3 mean | Mean abs | Outside `[0.8, 1.2]` | Outside rate | Top-1 flip tokens |
|---|---:|---:|---:|---:|---:|---:|
| `p < 0.1` | `1,139` | `0.01388` | `0.1122` | `187` | **`16.42%`** | `207` |
| `0.1 - 0.5` | `2,936` | `0.006899` | `0.07701` | `210` | **`7.15%`** | `524` |
| `0.5 - 0.9` | `4,798` | `0.001149` | `0.02942` | `30` | `0.625%` | `953` |
| `>= 0.9` | `27,401` | `1.109e-5` | `0.0009742` | `1` | `0.004%` | `4,893` |

`92.8%` (`397/428`) of outside-band tokens lie in `p < 0.5`, while `75.5%` of all tokens have `p >= 0.9`. Per-layer top-1 flip rates escalate `5.05x` with depth (`L0` `0.41%` -> `L15` `2.08%`).

### Stage 0d: Exact One-Batch Policy Gradients at Base Weights (`10` mixed groups, `15,088` tokens)

| Gradient | Norm | `cos` vs `V_mask` | `cos` vs `V_all` | `cos` vs `D_tis` | `cos` vs `D_none` | `cos` vs `S` |
|---|---:|---:|---:|---:|---:|---:|
| `V_mask` (`159` masked: `100` `adv-`, `59` `adv+`, `1.054%`) | `0.288306` | `1.0000` | **`0.8747`** | `0.8899` | `0.8746` | `0.8680` |
| `V_all` (no mask) | `0.327815` | **`0.8747`** | `1.0000` | `0.9789` | `0.9999` | `0.9896` |
| `D_tis` (`tis_clip=2.0`, `2` at clip, `5 < 0.5`, `rESS=0.9980`) | `0.315254` | `0.8899` | `0.9789` | `1.0000` | **`0.9789`** | `0.9684` |
| `D_none` (no TIS) | `0.322162` | `0.8746` | `0.9999` | **`0.9789`** | `1.0000` | `0.9896` |
| `S` (`gspo`, unclipped ep 1) | `0.785409` | `0.8680` | `0.9896` | `0.9684` | `0.9896` | `1.0000` |

## Training Arms (RS1 `lr = 5e-6` and RS2 `lr = 5e-5`, 8 steps x 2 PPO epochs)

### Held-Out Strict Pass@1, Length / Truncation, and Routing Drift

Base held-out (`256 x 2 = 512` rows): strict pass@1 `24.61%` (`126/512`), `no_function` `12.50%`, truncated `91.41%` (`mean_tok = 187.4`, closed fences `300`). Paired bootstrap uses 10,000 resamples over 256 problems (seed `2911`).

| Set / Arm | LR | Step-8 pass@1 | Paired diff pp `[95% CI]` | Improved / worse / same | Final `no_function` | Final truncated | Weight rel L2 | End top-1 / top-8 flip vs base | Peak reserved GiB |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| RS1 / `V` | `5e-6` | `25.59%` | `+0.98 [-2.73, +4.69]` | `28 / 26 / 202` | `8.40%` | `77.34%` | `0.00205` | `36.15% / 80.26%` | `18.36` |
| RS1 / `S` | `5e-6` | `25.39%` | `+0.78 [-3.13, +4.69]` | `32 / 33 / 191` | `9.38%` | `76.56%` | `0.00173` | `32.74% / 76.22%` | `18.23` |
| RS1 / `D` | `5e-6` | `25.00%` | `+0.39 [-3.52, +4.30]` | `31 / 32 / 193` | `9.77%` | `84.57%` | `0.00205` | `35.83% / 79.05%` | `18.36` |
| RS2 / `V` | `5e-5` | `21.88%` | `-2.73 [-7.42, +1.95]` | `29 / 39 / 188` | `2.34%` | `98.44%` | `0.01638` | `93.89% / 99.98%` | `18.38` |
| RS2 / `S` | `5e-5` | `23.24%` | `-1.37 [-5.66, +2.93]` | `30 / 37 / 189` | `3.13%` | **`23.83%`** | `0.01587` | `90.06% / 99.96%` | `18.38` |
| RS2 / `D` | `5e-5` | `24.41%` | `-0.20 [-4.88, +4.30]` | `36 / 40 / 180` | `7.81%` | `99.02%` | `0.01616` | `89.65% / 99.94%` | `18.36` |

### GSPO Sequence-Ratio Quantiles and Clip Binding (Arm S, `clip_eps = 4e-4`)

| Run set | Ratio | Sequences | `abs(s-1)` p50 | `abs(s-1)` p99 | Outside `4e-4` | Outside `0.2` | Sign-aware flat-side binding | Ep2/Ep1 grad norm ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RS1 (`5e-6`) | `s_engine` (old / decode) | `384` | `0.002185` | `0.01107` | `90.10%` | `0.00%` | N/A | N/A |
| RS1 (`5e-6`) | `s_now` (curr / old, ep 2) | `384` | `0.003469` | `0.01994` | `92.97%` | `0.00%` | **`75.52%`** `[70.83%, 80.21%]` | **`0.251x`** (`0.261 / 1.040`) |
| RS2 (`5e-5`) | `s_engine` (old / decode) | `368` | `0.001984` | `0.01098` | `90.49%` | `0.00%` | N/A | N/A |
| RS2 (`5e-5`) | `s_now` (curr / old, ep 2) | `368` | `0.049047` | `0.39916` | `99.73%` | `7.34%` | **`90.49%`** | **`0.318x`** |

Shadow GSPO `4e-4` sign-aware binding on `V` and `D` matched `S`: `68.11%` (`RS1/V`), `75.00%` (`RS1/D`), `86.17%` (`RS2/V`), `92.73%` (`RS2/D`).

### Formal Verdicts on Preregistered Decision Rules (`R1-R5`)

| Rule | Verdict | Evidence |
|---|---|---|
| **R1** (same-engine routing mitigation) | **Between** | `f_out = 1.180% [1.031%, 1.343%]`; epoch-1 `top1_flip / no_flip` enrichment `1.16x-1.59x`. Measured on one single-engine bf16 configuration; served cross-engine mismatch must be measured directly rather than assumed bounded. |
| **R2** (GSPO `clip_eps = 4e-4`) | **Fires on both clauses** | Median `abs(s_now-1) = 0.00347 > 4e-4`, `75.52% >= 50%` flat-side bound, `g2/g1 = 0.251x < 0.5x`; separately, epoch-1 `abs(s_engine-1)` median `0.00219` (`90.10% > 4e-4`, different denominator) flags a calibration risk. |
| **R3** (gradient action of mask vs TIS) | **Fires (`LIVE DEVICE`) for V mask** | One-batch cosine vs each surrogate's own unmasked/unweighted reference: `cos(V_mask, V_all) = 0.8747 < 0.95` (norm `0.8795`) from `1.054%` masked; `D` TIS stays at `cos(D_tis, D_none) = 0.9789` (`rESS = 0.9980`). |
| **R4** (held-out regression guardrail) | **No arm flagged** | All 6 paired 95% CIs span `0` (guardrail only; no learning winner claimed). |
| **R5** (dense vs real MoE transfer) | **Different from dense** | Triggered by `R3` live device (`cos < 0.95`); single-engine bf16 `OLMoE` already matches dense 0.5B `W8A16` mismatch (`f_out ~1.18%`, `p<0.1` masked `16.4%`). |

## What Follows for DR2 / Capstone Post-Training

1. **Prefer smooth bounded `dr_grpo + TIS` over hard binary `[0.8, 1.2]` masking (`objective_v1`)** on real MoE RL unless hard masking is explicitly calibrated/ablated at scale: even on a single engine in bf16, `objective_v1` masks `16.4%` of `p < 0.1` tokens from its gradient and rotates the gradient `29` degrees; served samplers (vLLM/G5) should be measured directly before trusting hard masking.
2. **Never copy GSPO `clip_eps = 4e-4` into multi-epoch MoE RL (`ppo_epochs >= 2`).** Keep PR `#201`'s `GSPOClipWarning`, document GSPO clip as inert at `ppo_epochs = 1`, and calibrate `clip_eps` from logged `abs(s_now - 1)` quantiles before enabling `ppo_epochs >= 2`.
3. **Keep `RouteReplay` (`#207`) ready for served-engine MoE RL.** On this single-engine configuration, decode-vs-TF routing flipped `18.13%` top-1 and `48.42%` top-8 experts across 16 layers (and the reversed-row half-microbatch TF control alone produced `16.62%` top-1 and `44.72%` top-8 flips); explicit Rollout Routing Replay (`R3`) is evaluated directly in follow-up Study 8 (unfrozen router + longer horizon).
4. **Track held-out truncation and closed-fence rate alongside pass@1** when tuning learning rate or switching between sequence-length-normalized (`gspo`) and token/constant-normalized (`objective_v1`, `dr_grpo`) objectives.

## Not Measured / Does Not Transfer

- One seed (`1234`), `8` steps (`16` updates), `q_proj`/`v_proj` AdamW only with frozen routers, `OLMoE-1B-7B` (64 experts, top-8), MBPP 192 tokens, single-engine PyTorch `grouped_mm`.
- Does not measure unfrozen router training, active Rollout Routing Replay (`R3`), widened GSPO clipping, `CISPO`, served vLLM/G5 samplers, Hybrid Muon, or the capstone model at the production scale TSAI sets. Single-engine mismatch values are specific to this configuration and do not establish a formal lower bound for every separate rollout engine.

## Reproduce

Study harness code and per-run archives live outside this repository. Two independent reruns of `analyze.py` on the finalized Attempt 3 receipt set produced byte-identical outputs, and the 10-file preregistration seal verified `10/10 OK` at entry and exit.

| Record | SHA-256 |
|---|---|
| Preregistration (`PREREG_MOE_COLAB.md`, no amendments) | `b08ee0194fe00598b1225d778c9838f0360bea721a399374d0502089fce68b2c` |
| Study aggregate (`RESULTS_MOE_COLAB.json`) | `d04ee56c302fb214852cbe5ad5e81fa5d3590c6b8afac29693b6553b73e63c1d` |
| Study report (`RESULTS_MOE_COLAB.md`) | `c2812445cd16558868969d4a31b6901b38a980d20d0f5d46177ffd94a85e2ed0` |
| Independent recount (`attempt3_independent_audit.json`) | `e6cb698d7e6a55e28525f2dbe1cf760d45c0afd891e6c6465996e5f490d2a17d` |
