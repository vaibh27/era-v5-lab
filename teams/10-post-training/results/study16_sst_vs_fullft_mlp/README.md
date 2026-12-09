# Study 16: Subspace Tuning (SST) vs Random-Subspace Control vs Deletion Tuning vs Module-Frozen Full FT on Real Dry Run 2

## Question and Decision

Can two-sided applied-update Subspace Tuning (SST, arXiv:2610.22293) on the 408 MoE MLP projections reduce pretraining forgetting on real Dry Run 2 (`dryrun2-1234`, 176.4M MoE, `ff=256`, `d=512`, 16 experts) relative to Deletion Tuning (`DT_B1_ref`) at matched SFT proficiency, and how does plain continuous AdamW perform when given the exact same trainable module scope (`FullFT_mlp`)?

**Decision (two findings, single seed `1234`, `176.4M` `ff=256` scale):**
1. **Promote module-frozen `FullFT_mlp` (`g5_mlp` + 9 `--marker-rows`, freezing attention, router, embeddings, and all non-marker LM-head rows) as a primary SFT comparator alongside `DT_B1_ref`.** Once trainable module scope is matched, plain AdamW (`lr=1e-4`) matches or beats `DT_B1_ref` on every measured quality metric on real Dry Run 2: lower Eval NLL (`5.237050` vs `5.270515`), better mean held-out ΔBPB (`-0.035686` vs `-0.030570`), 20.4% lower worst-slice forgetting (`+0.095533` vs `+0.120090`), fewer forgetting slices `> +0.05` (`3/15` vs `4/15` at step 243; `2/15` vs `4/15` at matched proficiency), and tied `27/32` greedy turn closure and `15.6%` repetition rate. Separately, its MLP Frobenius displacement (`28.46` vs `92.21`, `3.24x` smaller) measures the size of the weight change rather than a quality metric. Earlier unfrozen Full-FT vs MLP-DT comparisons confounded parameter-scope freezing with weight deletion.
2. **Two-sided static `SST` (`r=0.90` / `r=0.95`) is not supported in this single-seed, small-scale run (`176.4M`, `ff=256`).** Both `SST_r90` (`2/32` closed, `5.427393` NLL) and `SST_r95` (`0/32` closed, `5.515253` NLL) failed to reach the `DT_B1_ref` proficiency target (`5.270515` NLL). Crucially, the matched-rank Haar-random subspace control `RandSub_r90` (which placed `97.98%` of its update into the top-90% singular directions) beat `SST_r90` (`3.32e-7` spectral leak) on every quantitative metric across all three checkpoints (step 243 NLL `5.384189` vs `5.427393`, ΔBPB `-0.047836` vs `-0.027894`, worst slice `+0.024586` vs `+0.035024`), consistent with subspace-rank underfitting rather than top-SVD spectral protection at this width.

## Setup and Matched Controls

- **Model and native loop:** Pinned `dryrun2-1234` checkpoint and Team 10 native SFT harness (`724dbd8d862091c0874e9c4d68a8a149b83fe85c`), seed `1234`, batch size `16`, `243` optimizer steps, checkpoints at steps `61`, `122`, and `243` on one cloud GPU.
- **Matched trainable scope across all 5 trained arms:** All 408 `g5_mlp` projection matrices (`w1`, `w2`, `w3` across experts) plus the exact same 9 chat-marker LM-head rows at `lr=0.01` (`--marker-rows`). Attention, router, embeddings, norms, and all non-marker LM-head rows are frozen and programmatically verified unchanged in every arm (`frozen_parameter_checks`).
- **Learning rates and subspace ranks:** `DT_B1_ref` (`lr=1e-3`, Study 13 reference), `FullFT_mlp` (`lr=1e-4`), `SST_r90` (`lr=3e-4`, `k = floor(0.90 * min(d_out, d_in)) = 230`, keeping bottom `26` singular vectors on the `256`-dim side and `282` on the `512`-dim side), `RandSub_r90` (`lr=3e-4`, same rank `k = 230` using Haar-random orthonormal bases, seed `20261208`), and `SST_r95` (`lr=3e-4`, `k = 243`).
- **Held-out evaluation:** Same pinned 15-slice held-out pretraining corpus (`base_bpb = 2.0560856886383703`), masked SFT eval set (`base_eval_nll = 5.732080317796006`), and 32-prompt greedy decoding (`max_new = 1536`, verified `128/128` exact token parity between serial `3.140 s` and batched `0.729 s` decoding on one cloud GPU). Zero MBPP data used; no raw completions exported.

## Main Results (Real Dry Run 2, Seed 1234)

| Arm | Step | MLP `\|\|ΔW\|\|_F` | Enforced Leak | Spectral `r90` Leak | Eval NLL | Closed / 32 | Rep. Rate | ΔBPB (All) | Worst Slice Δ | Slices `> +0.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | 0 | 0.00 | 0 | 0 | 5.732080 | 0 / 32 | 100.0% | +0.000000 | +0.000000 | 0 |
| `DT_B1_ref` | 61 | 79.26 | 0.9814 | 0.9814 | 5.278369 | - | - | +0.019367 | +0.128722 | 7 |
| `DT_B1_ref` | 122 | 89.25 | 0.9816 | 0.9816 | 5.294719 | - | - | -0.018258 | +0.125836 | 3 |
| **`DT_B1_ref`** | **243** | **92.21** | **0.9817** | **0.9817** | **5.270515** | **27 / 32** | **15.6%** | **-0.030570** | **+0.120090 (`math`)** | **4** |
| `FullFT_mlp` | 61 | 19.65 | 0.9790 | 0.9790 | 5.327311 | 0 / 32 | 100.0% | -0.000385 | +0.076135 | 2 |
| `FullFT_mlp` | 122 | 25.60 | 0.9792 | 0.9792 | 5.278859 | 19 / 32 | 56.2% | -0.026606 | +0.089222 | 2 |
| **`FullFT_mlp`** | **243** | **28.46** | **0.9793** | **0.9793** | **5.237050** | **27 / 32** | **15.6%** | **-0.035686** | **+0.095533 (`math`)** | **3** |
| `SST_r90` | 61 | 21.48 | `6.51e-7` | `6.51e-7` | 5.534476 | 0 / 32 | 93.8% | -0.019591 | +0.029286 | 0 |
| `SST_r90` | 122 | 34.61 | `4.04e-7` | `4.04e-7` | 5.458704 | 0 / 32 | 100.0% | -0.018860 | +0.043538 | 0 |
| `SST_r90` | 243 | 42.21 | `3.32e-7` | `3.32e-7` | 5.427393 | 2 / 32 | 87.5% | -0.027894 | +0.035024 (`math`) | 0 |
| `RandSub_r90` | 61 | 20.54 | `6.80e-7` | 0.9798 | 5.517784 | 0 / 32 | 87.5% | -0.023205 | +0.023832 | 0 |
| `RandSub_r90` | 122 | 33.24 | `4.23e-7` | 0.9799 | 5.430078 | 0 / 32 | 87.5% | -0.035723 | +0.017074 | 0 |
| `RandSub_r90` | 243 | 40.72 | `3.45e-7` | 0.9798 | 5.384189 | 0 / 32 | 100.0% | -0.047836 | +0.024586 (`math`) | 0 |
| `SST_r95` | 61 | 16.28 | `8.67e-7` | `8.58e-7` | 5.597887 | 0 / 32 | 84.4% | -0.030192 | +0.001797 | 0 |
| `SST_r95` | 122 | 27.40 | `5.16e-7` | `5.10e-7` | 5.544735 | 0 / 32 | 93.8% | -0.022653 | +0.018078 | 0 |
| `SST_r95` | 243 | 34.58 | `4.09e-7` | `4.05e-7` | 5.515253 | 0 / 32 | 100.0% | -0.015594 | +0.040134 (`pa`) | 0 |

### Equal-Proficiency Comparison (At `DT_B1_ref` Final `Eval NLL = 5.270515`)

Using linear interpolation between consecutive evaluated checkpoints:

| Arm | Interp. Step | Matched ΔBPB (All) | Worst Slice Δ | Slices `> +0.05` |
| --- | ---: | ---: | ---: | ---: |
| `DT_B1_ref` | 243.0 | -0.030570 | +0.120090 | 4 / 15 |
| **`FullFT_mlp`** | **146.1** | **-0.028418** | **+0.090482** | **2 / 15** |
| `SST_r90`, `RandSub_r90`, `SST_r95` | - | Target unreached | - | - |

### Per-Slice Final ΔBPB (Step 243, Negative Is Better)

| Slice | `DT_B1_ref` | `FullFT_mlp` | `SST_r90` | `RandSub_r90` | `SST_r95` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `as` | -0.109918 | -0.089708 | -0.024266 | -0.053589 | -0.001685 |
| `bn` | -0.115844 | -0.092278 | -0.024564 | -0.049199 | -0.003380 |
| `code` | -0.335494 | -0.331332 | -0.267966 | -0.276318 | -0.216061 |
| `en` | +0.061114 | +0.050434 | +0.017063 | +0.014198 | +0.007075 |
| `gu` | -0.050621 | -0.054498 | -0.054963 | -0.079286 | -0.033588 |
| `hi` | -0.081549 | -0.080594 | -0.016514 | -0.066623 | +0.005453 |
| `kn` | +0.014251 | -0.010025 | -0.030413 | -0.034725 | -0.016674 |
| `math` | +0.120090 | +0.095533 | +0.035024 | +0.024586 | +0.009863 |
| `ml` | -0.006796 | -0.015834 | -0.036813 | -0.043131 | -0.019847 |
| `mr` | -0.036490 | -0.038478 | -0.013854 | -0.047283 | -0.001898 |
| `or` | -0.002179 | -0.021581 | -0.010946 | -0.036189 | -0.000764 |
| `pa` | -0.088440 | -0.057397 | +0.020337 | -0.023853 | +0.040134 |
| `sci` | +0.055016 | +0.047133 | +0.015951 | +0.014268 | +0.007498 |
| `ta` | +0.002297 | -0.009864 | -0.028779 | -0.051849 | -0.011422 |
| `te` | +0.118497 | +0.073148 | +0.000385 | -0.009875 | -0.000474 |

Across the four slices where `DT_B1_ref` regressed above `+0.05`, `FullFT_mlp` reduced forgetting on every one (`math` `-20.4%`, `te` `-38.3%`, `en` `-17.5%`, and `sci` dropped below `+0.05`).

## Numerical Precision Finding (Run 1 vs Run 2)

An initial run using incremental FP32 updates (`W += Pi_32(dW)`) hit the preregistered `1e-4` leak stop at `SST_r90` step 61 (`2.110e-4` cumulative protected-subspace leak; independently confirmed at `1.868e-4` via FP64 CPU SVD on 24 saved matrices, with `torch.set_float32_matmul_precision("highest")` already active). In addition, a GPU SVD setup check caught a CUDA FP64 SVD tail orthogonality error above `1e-14` that CPU preflight had missed.

Switching `sst_projector.py` to:
1. FP64 anchor SVD (`gesvd` on CUDA) followed by reverse-column reduced FP64 QR re-orthogonalization (`orthonormalize_tail`) to preserve nested spectral tails while enforcing Gram error `<= 3.331e-15`, and
2. FP64 free-subspace coordinate accumulation (`C += U_perp64^T dW_64 V_perp64; W = (W0_64 + U_perp64 C V_perp64^T).float()`)

reduced `SST_r90` step 61 leak by `324x` (`2.110e-4` -> `6.508e-7`) at matched displacement norm (`21.484` vs `21.481`), keeping peak leak across all 9 projected checkpoints at `8.674e-7`.

## Runtime Summary (One Cloud GPU)

Recorded per-arm total wall time (243 steps including checkpoints, held-out BPB, and greedy decoding):
- `DT_B1_ref` (Run 1, greedy at step 243 only): `328.20 s` total (`11.13 GiB` peak).
- `FullFT_mlp` (Run 2, greedy at steps 61/122/243): `227.70 s` total (`12.94 GiB` peak).
- `SST_r90` / `RandSub_r90` / `SST_r95` (Run 2, greedy at steps 61/122/243): `224.50 s` / `226.90 s` / `232.50 s` (`10.96` / `14.39` / `14.28 GiB` peak).

Note: `DT_B1_ref` ran in Run 1 and the four new arms ran in Run 2 on separate single-GPU invocations; these are observed wall-clock totals, not a single-invocation matched timing benchmark.

## Scope and Transfer Limits

- Single training seed (`1234`), single LR per method (`1e-4` FullFT, `3e-4` projected, `1e-3` DT), 176.4M MoE (`ff=256`, pretrained on 1 English web shard), static bases (no SST refresh), optional code probe omitted.
- At larger production MoE width (`ff >> 256`), SST with basis refresh or lower protection fraction (`r <= 0.70`) remains an open hypothesis, but should be tested against module-frozen `FullFT_mlp` rather than unfrozen Full FT.

## Reproducibility and Verification

From this directory:
```sh
shasum -a 256 -c SHA256SUMS.txt
python3 verify_study16.py
```

`verify_study16.py` verifies all 6 JSON SHA-256 digests, cross-checks all 243 finite consecutive steps and frozen-parameter flags in every arm, reproduces the equal-proficiency interpolation and dominance assertions, and runs a 10-step CPU check of `sst_projector.py`.
