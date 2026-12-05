# Study 7 reproduction

> **#1072 public-model scope.** This study uses `allenai/OLMoE-1B-7B-0125-Instruct@b89a7c4b` and MBPP `full@4bb6404f`. The RL pool uses only the 374 official `train` problems. Held-out scoring uses the original ordered 256-problem slice of the official `test` split. No MBPP item enters capstone data pools, templates, or SFT/RL sets. These results apply to the public checkpoint and run setting.

## Run from the repository root

Use Python 3.11+, PyTorch `>=2.10` and `transformers==5.22.1`. Install `PyYAML` for the shared trainer and `pyarrow` to read the two pinned Parquet shards. The CUDA runs need Linux, a CUDA build of PyTorch, and one visible 24+ GB GPU with native BF16 and grouped matrix multiplication (SM80+). Use a disposable runtime without credentials or sensitive mounts. The verifier executes extracted Python in resource-limited children with stdout and stderr discarded. Keep the Hugging Face cache outside the repository. Allow about 16 GB of cache space for model downloads.

| Workload | Command |
|---|---|
| CPU smoke, all four code paths | `python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --dry --claims 1,2,3,4` |
| GPU diagnostics, about five minutes with a warm cache at the reference shape | `python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --claims 1,2` |
| Full four-claim reproduction | `python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --claims 1,2,3,4` |

Seed `1234` is the default. The CLI picks Tier L (trainable `q_proj` and `v_proj`, teacher-forced micro-batch 4, decode chunk 16 rows) below nominal 40 GB and Tier A (full `self_attn`, micro-batch 8, decode chunk 64 rows) at nominal 40 GB or more. Pass `--tier L` on a larger GPU to match the reference batch shapes and trainable subset. Tier A changes the experiment shape. The reference was Tier L on a 24 GB SM80+ CUDA GPU, Torch `2.14.1+cu130`, CUDA 13.0 and Transformers `5.22.1`. Kernel and batch shapes can change sampled tokens and routing. The full run executes four eight-update arms sequentially. The original arms each took about 24 to 26 minutes including final evaluation. Download and hash time vary with cache and storage.

The launcher verifies the three weight-shard SHA-256 digests and the digests of the requested MBPP shards. It writes only aggregate metrics to `claims_summary.json` and `claims_summary.md` in the current directory, including the reproducible command, commit, source status, seed, hardware and runtime versions. `--dry` uses a two-layer, four-expert CPU model and synthetic token rewards with no downloads. It checks execution and repeatability, while the reference comparisons below require OLMoE and MBPP.

## Reference measurements (Tier L, seed 1234)

| Claim | Study 7 result |
|---|---|
| **1. Stage 0d** | 10 mixed groups, 15,088 completion tokens. Hard `[0.8, 1.2]` masking drops 159 (1.0538%). `cos(V_mask, V_all) = 0.874724`. Bounded `dr_grpo` TIS (`tis_clip=2.0`) gives `cos(D_tis, D_none) = 0.978866` and `rESS = 0.997968`. The cross-objective `cos(V_all, D_tis)` was 0.978913. |
| **2. Stage 0c** | 192 rollouts, 36,274 completion tokens. Mean absolute decode/teacher-forced log-prob gap 0.01438223, K3 0.00115470. Reversing rows and halving the teacher-forced micro-batch yields 0.01412722 (98.2269% of the mean absolute gap). The identical repeat had max and mean absolute gap 0.0 and no flips. Layer 0 to 15 top-1 flip shares go from 0.4108% to 2.0759% and top-8 set flip shares from 3.1951% to 9.8997%; see the full reference series below. |
| **3. Arm S (GSPO)** | `lr=5e-6`, two PPO epochs, `clip_eps=4e-4`. On 384 kept sequences, epoch-1 `abs(s_engine-1) > 4e-4` on 90.1042% and epoch-2 sign-aware `s_now` binds on 75.5208%. Ratio of mean pre-clip gradient norms `g2/g1 = 0.251246` (0.261186 / 1.039565). |
| **4. RS2** | `lr=5e-5`, two PPO epochs, 8 updates per arm, held-out 256 × 2 draws at a 192-token cap. Truncation and mean completion tokens are below. GSPO uses `1/length` on the summed sequence log-ratio with no length penalty. The comparison measures the complete objectives and does not isolate the length normalization from their other differences. |

| Layer | Top-1 flip share (%) | Top-8 set flip share (%) |
|---:|---:|---:|
| 0 | 0.4108 | 3.1951 |
| 1 | 0.5624 | 5.0174 |
| 2 | 0.7140 | 4.8327 |
| 3 | 0.8546 | 5.5053 |
| 4 | 1.0283 | 5.3702 |
| 5 | 1.0366 | 5.2159 |
| 6 | 1.3729 | 5.1442 |
| 7 | 1.3977 | 4.8437 |
| 8 | 1.5466 | 5.0946 |
| 9 | 1.7451 | 5.4392 |
| 10 | 1.4418 | 5.9822 |
| 11 | 1.3977 | 5.7534 |
| 12 | 1.6651 | 6.6301 |
| 13 | 1.6458 | 7.7163 |
| 14 | 1.7533 | 8.7997 |
| 15 | 2.0759 | 9.8997 |

| RS2 measurement | Truncated | Mean tokens | Strict pass@1 |
|---|---:|---:|---:|
| Base | 468/512 (91.4063%) | 187.4 | 24.6094% |
| V, objective_v1 | 504/512 (98.4375%) | 190.8 | 21.8750% |
| D, dr_grpo + TIS | 507/512 (99.0234%) | 191.6 | 24.4141% |
| S, GSPO | 122/512 (23.8281%) | 119.2 | 23.2422% |

`s_engine` uses pre-update teacher-forced vs decode log-probs. `s_now` uses current vs pre-update teacher-forced log-probs. Both exponentiate the mean token log-prob difference. Sign-aware binding uses ratio above `1 + eps` for positive advantages or below `1 - eps` for negative advantages. In Claim 4, truncation means reaching the token cap without EOS.

The measurement paths follow Study 7's `vm_s7.py` stages 0c and 0d, the decode capture and controls in `s7_capture.py`, the sampler and ratio instrumentation in `s7_overlay.py` and `overlay.py`, and the aggregate definitions in `analyze.py`. The task uses the original prefill, function-only parser and reward rules from `mbpp_task.py` and `fn_extract.py`. The dependency on the existing `rl-loop` is read-only. The numeric holdout roster preserves the original evaluation order so sampling batches stay fixed.

## Submit the reproduction

After the 7:00 PM IST list is met, post each claim's command, commit, seed, measured numbers, and second-member outcome to the Team 10 channel. Mark each claim reproduced, partly reproduced or not reproduced based on the second member's run. Keep the synthetic CPU report separate from the GPU evidence.

## Firewall Clearance & SM90 Tier Note (3 Dec 2026)

- Upstream `theschoolofai/era-v5-lab#1230` (`teams/09-evaluation/firewall/access_list.md` row 88) merged on 3 Dec 2026 naming `f20201351h-maker` and `RaviNaik` (confirmed by Team 9 lead `@rahulni` and merged by `@theschoolofai`).
- **Always use `--tier L` (`micro_rows = 4 -> 2`) for the primary 4-claim verification across SM80/SM89/SM90 GPUs:** an unconfounded control on synthetic prompts (zero MBPP data, fixed `torch 2.10.0+cu128`, `transformers 5.22.1`, `bf16`) confirmed Claim 2 follows SM-architecture cuBLAS GEMM tile thresholds rather than `grouped_mm` vs `eager` alone. On SM90-class 80 GB GPUs, `micro 8 -> 4` (`--tier A`) is `0.00%` bit-invariant while `micro 4 -> 2` (`--tier L`) jumps to `1.56%-1.95%` top-1 flips under both `grouped_mm` and `eager`. Running Claims 1-2 with `--tier A` alongside `--tier L` is an optional ~3-minute diagnostic.
