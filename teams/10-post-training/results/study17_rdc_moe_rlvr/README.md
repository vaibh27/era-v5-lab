# Study 17: Sequence-Level Router Drift Control (RDC) vs Route Replay (R3) vs Dynamic Routing vs Random Drop on Quantized 14.3B MoE RLVR

## Question and Decision

Can sequence-level Router Drift Control (`RDC_q20`, arXiv:2610.21682), which keeps native BF16 training routing while filtering out the highest-router-drift responses within length buckets, improve quantized MoE RLVR (`W8-NoGate-NoShared` rollout quantization on 14.3B `Qwen1.5-MoE-A2.7B-Chat`) relative to Dynamic routing (`Dyn_TIS`), exact route replay (`R3_TIS`), and a matched-drop-rate random control (`RandDrop_q20_TIS`) on Team 10's firewall-clean `rl-code-v1` benchmark?

**Decision (single seed `7777`, small scale): Do not adopt un-centered response-level `RDC_q20` into `rl-loop/train.py`.**
- `RDC_q20_TIS` failed the preregistered adoption gate (`0.00%` pass@1, `0.00%` pass@4, `0.78%` extraction), tying `Dyn_TIS` (`0.00 pp`, 95% CI `[0.00, 0.00]`), losing to `R3_TIS` (`-4.69 pp`, 95% CI `[-8.59, -1.56]`, `0` gained / `8` lost problems), and trailing even the matched-drop-rate random control `RandDrop_q20_TIS` (`-1.17 pp`, 95% CI `[-3.13, 0.00]`, `0.78%` vs `63.67%` extraction).
- Per-step telemetry in this single-seed (`7777`), 12-batch, `K=4` run is consistent with **two compounding failure mechanisms** in sparse-mixed-group RLVR:
  1. **Sparse-group bucket rounding and un-centered advantage imbalance:** Each active batch contained only `1` mixed-reward group (`4` responses). Splitting into 2 length buckets (`[2, 2]`) with `ceil(0.20 * n_b)` dropped `2/4` (`50%`) responses per epoch (`12/24` total) without re-centering group advantages (`sum A_i = 0`), producing large net-signed updates (`|loss| = 0.23` to `0.37`, `grad_norm = 11.4` to `13.7`).
  2. **Reward-correlated router drift against passing responses (especially in Epoch 2):** On Step 6 (`3` passes, `1` fail), `RDC_q20_TIS` dropped 2 passing responses (`loss = +0.3733`, net-negative gradient), while `RandDrop_q20_TIS` on the identical rollout kept 2 passes (`loss = -0.2483`). On Step 7 (`1` pass, `3` fails), Epoch 1 reinforced the passing trajectory (`loss = -0.1980`), suggesting that post-update router drift moved that trajectory into the dropped tail in Epoch 2 (`0.0412` vs `0.0369`, flipping `loss` to `+0.2492`, pure negative gradient on 2 failing responses). On Step 8 (`1` pass, `3` fails), `RDC_q20_TIS` dropped the sole passing rollout in both epochs (`loss = +0.2533`, `+0.2331`). Immediately at Step 9, mean completion length collapsed from `244.1` to `5.1` tokens and extraction dropped from `62.5%` to `0.0%` (`32/32` parse failures through step 12; `254/256` at held-out eval).
- **Routing comparison and cross-seed context:** On seed `7777`, `R3_TIS` beats `Dyn_TIS` and `RDC_q20_TIS` (both 95% CIs exclude zero: `+4.69 pp`, `[+1.56, +8.59]`), but does not beat `Base` statistically (`R3_TIS` `4.69%` vs `Base` `1.95%`; `Base minus R3_TIS = -2.73 pp`, 95% CI `[-6.25, +0.39]`, crossing zero; `2` problems higher for `Base` / `7` higher for `R3_TIS` on pass@1; `1` vs `6` on pass@4). By contrast, in the merged Studies 15 and 15B package ([`../study15_shared_expert_rlvr/README.md`](../study15_shared_expert_rlvr/README.md), PRs `#1334` and `#1359`), Dynamic exceeded R3 on seeds `1234` (`8.20%` / repeat `5.86%` vs `5.08%`) and `4242` (`6.64%` / repeat `3.13%` vs `5.86%` / repeat `0.39%`).

## Setup and Controls

- **Model and data:** Pinned `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`47775f4072b47c8e58d2d93208f06399238b34e0`), Team 10 `rl-code-v1` (`3,251` train, first `64` of `255` ordered held-out problems × `K=4` samples = `256` completions), isolated stdio verifier. Zero MBPP items used; no raw completions exported.
- **Training protocol:** One cloud GPU invocation (`1,487.80 s`), seed `7777`, `W8-NoGate-NoShared` fake rollout quantization (protecting router gates and shared experts), `12` matched prompt batches, `2` optimizer epochs per active batch, `TIS` (`clip=2.0`), DR-GRPO advantages.
- **Baseline anchor (`out/Base.json`):** `1.9531%` pass@1 (`5/256` solves), `4.6875%` pass@4 (`3/64` problems), `28.52%` extraction, `0.78%` truncation, pinned held-out cohort SHA-256 shared across all five arms.

## Held-Out Results and Training Diagnostics (Seed 7777)

| Arm | Pass@1 | Pass@4 | Solves / 256 | Probs / 64 | Extraction | Truncation | Updates | Mean K3 (Ep1 / Ep2) | Top-k Flip % | `D_route` Mean | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | 1.9531% | 4.6875% | 5 | 3 | 28.52% | 0.78% | 0 | n/a | n/a | n/a | 56.65 |
| `Dyn_TIS` | 0.0000% | 0.0000% | 0 | 0 | 82.42% | 1.95% | 10 | `0.0092 / 0.4093` | 95.68% | 0.0385 | 77.42 |
| `R3_TIS` | 4.6875% | 12.5000% | 12 | 8 | 64.45% | 22.27% | 4 | `0.0017 / 1.4292` | 0.00% | 0.0000 | 77.42 |
| `RDC_q20_TIS` | 0.0000% | 0.0000% | 0 | 0 | 0.78% | 0.00% | 6 | `0.0086 / 0.3719` | 95.23% | 0.0414 | 77.42 |
| `RandDrop_q20_TIS` | 1.1719% | 3.1250% | 3 | 2 | 63.67% | 7.81% | 6 | `0.0057 / 0.2584` | 95.43% | 0.0400 | 77.42 |

### Verifier Outcome Breakdown (256 Held-Out Completions per Arm)

| Arm | Pass | Parse Failure | Wrong Answer | Runtime Error | Timeout | Mixed Groups by Batch (1..12) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Base` | 5 | 183 | 32 | 35 | 1 | n/a |
| `Dyn_TIS` | 0 | 45 | 77 | 131 | 3 | `0, 0, 0, 0, 0, 1, 1, 1, 3, 1, 0, 0` |
| `R3_TIS` | 12 | 91 | 95 | 56 | 2 | `0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0` |
| `RDC_q20_TIS` | 0 | 254 | 2 | 0 | 0 | `0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0` |
| `RandDrop_q20_TIS` | 3 | 93 | 69 | 85 | 6 | `0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0` |

### Key Problem-Paired Contrasts (10,000-Draw Prompt-Paired Bootstrap, Seed 7777)

| First Minus Second | Pass@1 pp [95% CI] | Pass@1 Gained / Lost | Pass@4 pp [95% CI] | Pass@4 Gained / Lost |
| --- | --- | ---: | --- | ---: |
| `Base` vs `Dyn_TIS` | `+1.95 [+0.00, +4.69]` | `3 / 0` | `+4.69 [+0.00, +10.94]` | `3 / 0` |
| `Base` vs `R3_TIS` | `-2.73 [-6.25, +0.39]` | `2 / 7` | `-7.81 [-15.62, +0.00]` | `1 / 6` |
| `Dyn_TIS` vs `R3_TIS` | `-4.69 [-8.59, -1.56]` | `0 / 8` | `-12.50 [-21.88, -4.69]` | `0 / 8` |
| `R3_TIS` vs `RDC_q20_TIS` | `+4.69 [+1.56, +8.59]` | `8 / 0` | `+12.50 [+4.69, +21.88]` | `8 / 0` |
| `R3_TIS` vs `RandDrop_q20_TIS` | `+3.52 [+0.00, +7.81]` | `8 / 2` | `+9.38 [+0.00, +18.75]` | `8 / 2` |
| `RDC_q20_TIS` vs `RandDrop_q20_TIS` | `-1.17 [-3.12, +0.00]` | `0 / 2` | `-3.12 [-7.81, +0.00]` | `0 / 2` |
| `Dyn_TIS` vs `RDC_q20_TIS` | `+0.00 [+0.00, +0.00]` | `0 / 0` | `+0.00 [+0.00, +0.00]` | `0 / 0` |

## Scope and Transfer Limits

- Single training seed (`7777`), 12 sparse prompt batches, `K=4` responses per prompt, 14.3B `Qwen1.5-MoE-A2.7B-Chat` surrogate with fake W8 rollout quantization.
- These results do not support **response-level un-centered `RDC_q20` with per-epoch drift re-filtering** on sparse small-batch RLVR in this single-seed, small-scale run. Group-level or advantage-re-centered trajectory filtering at large active batch sizes (`>= 64` mixed responses per step) with Epoch-1-only drift scoring remains an untested production-scale hypothesis.

## Reproducibility and Verification

From this directory:
```sh
shasum -a 256 -c SHA256SUMS.txt
python3 verify_study17.py
```

`verify_study17.py` checks all 8 JSON SHA-256 digests, replays all 10 paired contrasts (20 bootstrap 95% CIs and gained/lost problem counts), verifies the Step 7 sign-flip and Step 9 collapse forensic assertions, and runs a CPU unit check of `rdc.py`.
