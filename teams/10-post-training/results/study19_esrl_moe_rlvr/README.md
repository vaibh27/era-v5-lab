# Study 19: Expert-Space Exploration (`ESRL`) + R3 Replay vs High-Temp and No-Anchor Controls on Quantized MoE RLVR

**Date:** 8 Dec 2026
**Scope (external surrogate only):** Nothing in this study applies to our capstone model, because the model is an external surrogate (`Qwen/Qwen1.5-MoE-A2.7B-Chat`, `revision ec052fda178e241c7c443468d2fa1db6618996be`, `24` MoE layers, `top-4` of `60` routed experts + `1` untouched shared expert, as in Study 17). Executed with `W8-NoGate-NoShared` fake-quant rollout, `DR-GRPO` (`clip_eps=0.2`, `tis_clip=2.0`), `rl-code-v1` (`12` batches x `8` prompts x `4` rollouts, `0` MBPP training rows), `64` paired held-out problems x `4` samples (`256` completions at `T=0.7` with ESRL disabled across all arms), seed `7777`, on `one cloud GPU` at base commit `7f60971d`. This study is a **surrogate-model research note (`HOLD`)** and does not change the production RL recipe.

---

## Decision Summary (Single-Seed Small-Scale Run)

1. **Hold `ESRL` out of the default RLVR recipe on this single-seed, small-scale run.** Anchored `ESRL_TIS` (`K_a=2` deterministic anchor experts + `K_exp=2` noisy exploration slots drawn from the next `M_explore=8` router candidates with entropy-scaled Gaussian noise `sigma_max=0.4, sigma_min=0.0`, original-logit weights + `R3-idx` replay, implemented in [`esrl.py`](esrl.py)) increased mixed-reward groups from `2` to `5` (`2.5x`) and optimizer updates from `4` to `8` (`2.0x`), raised held-out extraction (`64.45% -> 82.42%`), cut truncation (`22.27% -> 2.73%`), and reached the highest `pass@1` (`5.86%`, `15/256` solves). However, its `pass@1` gain over deterministic `R3_TIS` (`4.69%`, `12/256`) was `+1.17 pp` (paired 95% CI `[-4.30, +6.64]`, `+6/-6` problems), below the preregistered `+2.0 pp` adoption gate, with `pass@4` tied at `12.50%` and `ESRL_TIS - Base` (`+3.91 pp`, CI `[-0.39, +8.98]`) crossing zero. Because the paired 95% CI `[-4.30, +6.64]` includes zero on this single seed, the extraction and truncation shifts do not establish a statistically significant `pass@1` improvement.
2. **Naive token-temperature exploration (`R3_TIS_HighTemp`, `T=1.0`) collapsed.** Raising rollout temperature from `0.7` to `1.0` dropped rollout extraction (`52.60% -> 18.75%`) and collapsed held-out `pass@1` to `0.39%` (`1/256` solves, `13.28%` extraction, `222/256` `no_code`). Anchored `ESRL_TIS` outperformed `R3_TIS_HighTemp` by `+5.47 pp` `pass@1` (95% CI `[+1.56, +10.16]`, `+8/-1` problems) and `+10.94 pp` `pass@4` (95% CI `[+3.12, +20.31]`, `+8/-1` problems); deterministic `R3_TIS` (`T=0.7`) also beat `R3_TIS_HighTemp` (`+4.30 pp`, CI `[+1.17, +8.20]`).
3. **Anchoring (`K_a=2` vs `K_a=0`) preserved rollout quality and mixed-group yield.** Removing anchors while keeping the same top-10 candidate pool (`ESRL_NoAnchor_TIS`, `K_a=0, M_explore=10`, identical Jaccard `0.9286` vs `0.9289`) erased the mixed-group gain (`2` mixed groups / `4` updates vs `5` / `8`), lowered rollout pass rate (`1.82%` vs `3.39%`), lowered held-out `pass@1` (`3.91%` vs `5.86%`, `-1.95 pp`, `+4/-6` problems) and extraction (`67.58%` vs `82.42%`), and increased truncation (`11.33%` vs `2.73%`).
4. **High base router entropy compressed adaptive noise (`sigma_mean = 0.0372`).** Because `Qwen1.5-MoE-A2.7B-Chat` operates at high normalized router entropy (`H ~ 0.907`), `sigma = 0.4 * (1 - H)` averaged only `0.0372` (`Jaccard = 0.9289`), with zero replay flips (`0.0`) and zero TIS clipping across all optimizer epochs. Calibrating `sigma_max` against measured base router `1 - H` and confirming across multiple seeds are natural next steps before any recipe change.

---

## Experimental Setup & Pinned Inputs

- **Model pin:** `Qwen/Qwen1.5-MoE-A2.7B-Chat`, Hugging Face revision `ec052fda178e241c7c443468d2fa1db6618996be` (`W8-NoGate-NoShared` fake-quant rollout, shared expert untouched).
- **Dataset & verifier pins (`0` MBPP training rows):**
  - `rl-code-v1-train.pool.jsonl` (`3,251` training prompts): SHA-256 `cd1aa76ef1216f6fc6fdcf63fc0b69c98fa6a5d58a510f28be9050fecbedcce1`
  - `rl-code-v1-heldout.pool.jsonl` (`255` source prompts; `64` ordered held-out problems, `ordered_cohort_sha256` `f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123`): SHA-256 `935857bb0246172aa0439445dd54ef9bbbe282ad2b5ea87ddd100429c9e31ae5`
  - `cc.jsonl` (`3,723` verifier tasks): SHA-256 `91ee99512f0411aea2de4ca5eaf10b87b2d8f785ca73747bf8deb45dd6ea9be0`
  - Training batch order digest (`12` batches x `8` prompts, seed `7777`): `batch_order_sha256` `1f8f2afc60c8bbf216902208581e96bb62371d323921dea57dab4318e4353f27`
- **Base commit & runner provenance (Done-Gate 1 note):**
  - Repo base commit at execution: `7f60971d` (`origin/main`).
  - **External trainer notice:** The five-arm surrogate training harness (`train_s19.py`, SHA-256 `a4f8d7959d023d19d78371db2bee27e560bbb5e0594f0571c109941677de018d`, and isolated code-execution worker `verify_s19.py`, SHA-256 `2978d822ec27d965a0c1e41d02e9ab002d6bf265664713c3719c12fbb37ca98a`, built on the external Study 15/17 surrogate stack) is **not committed in this repository**, so the five surrogate training arms cannot be rerun directly from this repo.
  - **Committed in-repo files pinned here:** `esrl.py` (SHA-256 `968f4213d49dbeb0517f2976eaadc2ca6258b80aac7125ab87660e2bcf2ed54a`), `verify_study19.py` (SHA-256 `df465097a92cef5166afe8d17f11bc41257f719e8508b3db1f88c38086094a24`), `bench_s19.py` (SHA-256 `012226a228417270c742638ca256d3d9955b1c0a31ea21293ccd976a1be53a3c`), and [`run_study19.py`](run_study19.py) (five-arm hyperparameter manifest and CPU stand-in gradient-parity check).
- **Algorithm, benchmark & gradient coverage in this folder:**
  - Vectorized ESRL selector and rollout routing telemetry: [`esrl.py`](esrl.py) (`ANCHORED = Exploration(2, 8, 0.4, 0.0)`, `NO_ANCHOR = Exploration(0, 10, 0.4, 0.0)`).
  - **Gradient coverage (`esrl.py`):** `esrl.py` is a rollout-time router-logit perturbation hook executed strictly under `torch.no_grad()` during sampling. It touches **zero trainable parameters** (zero gradient path through `esrl.py`). During both optimization epochs, the learner runs with the ESRL hook uninstalled and replays recorded rollout expert IDs (`R3-idx`), yielding bit-identical learner loss and parameter gradients whether the hook ran during rollout or not (`teacher_route_flip_rate = 0.0` across all `8` updates in `ESRL_TIS` and `4` in `ESRL_NoAnchor_TIS`). On CPU, `run_study19.py --verify-gradient-parity` verifies this invariance on a 16-wide stand-in router (`_TinyRouter`, not the surrogate model).
  - Matched batched-vs-row-loop CPU benchmark and parity check: [`bench_s19.py`](bench_s19.py).
  - Independent checksum, step-invariant, and 10,000-resample paired bootstrap verifier: [`verify_study19.py`](verify_study19.py).
- **Reference reproduction:** `Base` and `R3_TIS` matched Study 17 (`#1624`, [study17_rdc_moe_rlvr](../study17_rdc_moe_rlvr/README.md)) on all `64` problem solve counts, `ordered_cohort_sha256`, extraction (`28.52%` and `64.45%`), truncation (`0.78%` and `22.27%`), and mean tokens.

---

## Held-Out Results (`64` Paired Problems x `4` Samples, `T=0.7`, ESRL OFF)

| Arm | Rollout Config | Pass@1 | Pass@4 | Extracted | Truncated | Mean Tok | Mixed Groups | Updates |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Base` | Untrained | 1.9531% (5) | 4.6875% (3) | 28.52% | 0.78% | 113.53 | 0 | 0 |
| `R3_TIS` | `T=0.7`, det top-4 + `R3-idx` | 4.6875% (12) | 12.5000% (8) | 64.45% | 22.27% | 279.49 | 2 | 4 |
| `R3_TIS_HighTemp` | `T=1.0`, det top-4 + `R3-idx` | 0.3906% (1) | 1.5625% (1) | 13.28% | 1.95% | 104.48 | 2 | 4 |
| `ESRL_TIS` | `T=0.7`, `K_a=2, M=8` + `R3-idx` | 5.8594% (15) | 12.5000% (8) | 82.42% | 2.73% | 159.26 | 5 | 8 |
| `ESRL_NoAnchor_TIS` | `T=0.7`, `K_a=0, M=10` + `R3-idx` | 3.9062% (10) | 10.9375% (7) | 67.58% | 11.33% | 120.43 | 2 | 4 |

### Failure Breakdown (`256` Held-Out Completions per Arm)

| Arm | Pass | No Code | Syntax | Runtime | Wrong | Timeout |
|---|---:|---:|---:|---:|---:|---:|
| `Base` | 5 | 183 | 3 | 32 | 32 | 1 |
| `R3_TIS` | 12 | 91 | 18 | 38 | 95 | 2 |
| `R3_TIS_HighTemp` | 1 | 222 | 0 | 17 | 16 | 0 |
| `ESRL_TIS` | 15 | 45 | 34 | 68 | 91 | 3 |
| `ESRL_NoAnchor_TIS` | 10 | 83 | 17 | 26 | 118 | 2 |

### Anchored `ESRL_TIS` Paired Contrasts (`10,000` Problem Bootstrap Resamples)

Deltas are `ESRL_TIS` minus comparator in percentage points (all `10` pairs in `out/paired.json`):

| Comparator | Pass@1 Delta [95% CI] | Problems (+ / -) | Pass@4 Delta [95% CI] | Problems (+ / -) |
|---|---:|---:|---:|---:|
| `Base` | +3.91 [-0.39, +8.98] | +7 / -3 | +7.81 [0.00, +17.19] | +7 / -2 |
| `R3_TIS` | +1.17 [-4.30, +6.64] | +6 / -6 | 0.00 [-10.94, +10.94] | +6 / -6 |
| `R3_TIS_HighTemp` | +5.47 [+1.56, +10.16] | +8 / -1 | +10.94 [+3.12, +20.31] | +8 / -1 |
| `ESRL_NoAnchor_TIS` | +1.95 [-1.95, +6.25] | +6 / -4 | +1.56 [-6.25, +9.38] | +4 / -3 |

---

## Rollout Telemetry (12-Batch Means)

| Arm | Route Jaccard | Router Entropy | Mean Sigma | Expert-Load CV | Rollout Pass | Rollout Extraction | Replay Flips | TIS Clip Frac | Train + Rollout (s) | Eval (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R3_TIS` | 1.00000 | 0.90814 | 0.00000 | 0.37674 | 2.34% | 52.60% | 0.0 | 0.0 | 293.17 | 59.44 |
| `R3_TIS_HighTemp` | 1.00000 | 0.91012 | 0.00000 | 0.41416 | 0.78% | 18.75% | 0.0 | 0.0 | 284.15 | 48.65 |
| `ESRL_TIS` | 0.92888 | 0.90709 | 0.03716 | 0.37651 | 3.39% | 58.33% | 0.0 | 0.0 | 335.72 | 59.82 |
| `ESRL_NoAnchor_TIS` | 0.92863 | 0.90840 | 0.03664 | 0.40564 | 1.82% | 49.22% | 0.0 | 0.0 | 341.05 | 59.47 |

---

## Transfer Limits

- **Nothing in this study applies to our capstone model, because the model is an external surrogate** (`Qwen/Qwen1.5-MoE-A2.7B-Chat`, `60` routed experts, `top-4`, as in Study 17), not the capstone architecture at the production scale TSAI sets.
- Single seed (`7777`), `12` batches, `64` held-out problems; does not measure multi-seed stability, longer horizons, or higher `sigma_max` calibrated for high-entropy routers.

---

## Independent Verification, Gradient-Parity Check & Selector Benchmark (CPU)

```bash
(cd teams/10-post-training/results/study19_esrl_moe_rlvr && shasum -a 256 -c SHA256SUMS.txt)
python3 teams/10-post-training/results/study19_esrl_moe_rlvr/verify_study19.py
python3 teams/10-post-training/results/study19_esrl_moe_rlvr/run_study19.py --verify-gradient-parity
python3 teams/10-post-training/results/study19_esrl_moe_rlvr/bench_s19.py --device cpu
```

Artifacts in `out/` contain aggregate JSON metrics and SHA-256 digests only (no `generations.jsonl`, no weights, no raw dataset rows).
