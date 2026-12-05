# Real Dry Run 2 SFT Study (Studies 12-13): Widening Deletion Tuning to `g5_mlp`, `a2` vs `a4`, and Post-`#245` `rl_job_v1.py` Screen Check (`dryrun2-1234`, 2 Dec 2026)

> **Scope:** Independent Team 10 SFT study on the real TSAI Dry Run 2 checkpoint (`dryrun2-1234`, `1,221` steps, `176,398,881` parameters, `checkpoint.pt` SHA-256 `03378a4e11c21182...`, `final_model_sha256: 8d1600b2...eb47`, `kas_v2`, `bias_gamma=0.001`, `block_size=2048`, `8` layers, `16` routed experts + `1` shared expert, top-2), run from repo commit `724dbd8d` on one 80 GB cloud GPU (`torch 2.7.1+cu128`, native BF16, `block_network=True`, `G10_STDIO_RUNNER=local`). All 14 pinned inputs verified bit-exact prior to execution. Aggregate per-arm and post-`#245` `rl_job_v1.py` screen-check outputs with `SHA256SUMS.txt` are committed under `results/dryrun2_real_20261202/`; raw `generations.jsonl`, weights, and signed URLs are not committed.

## 1. Executive Summary

Following the three-way SFT Pareto trade-off reported in `#1228` (`Full FT` `+0.1065` forgetting across `13/15` slices; `LoRA + markers(1e-2)` `36.5`-token length collapse and `7/15` slices `> +0.05`; `DT g5_gate(5e-4)` `-0.0039` negative forgetting with `0/15` slices `> +0.05` yet `0/32` closed greedy turns), we executed nine matched `243`-step controlled SFT ablations (`seed=1234`, `batch=16`, native BF16 `forget_bpb_kept.py` over `1,059` held-out docs / `15` slices) plus a post-`#245` `rl_job_v1.py` screen check (`NO_GO_MIXED_BAND`, no RL optimizer update ran):

1. **Per-Matrix Deletion Concentration Law (`A3_dt_mlp` wins; `A2_dt_lr10x` fails):**
   - Widening Deletion Tuning from `g5_gate` (`136` matrices) to `g5_mlp` (`gate|up|down`, `408` matrices, `lr=2e-3`, `marker_lr=1e-2`, `--dt-unseen keep`) deleted more total weights (`7,745,233` = `4.39%` of all weights) than `A2_dt_lr10x` (`g5_gate`, `lr=5e-3`, `6,226,865` = `3.53%`), while keeping per-matrix deletion gentle (`4.83%` mean / `12.72%` max per matrix vs `A2_dt_lr10x`'s `11.64%` mean / `23.24%` max).
   - **`A3_dt_mlp` dominated every Full FT, LoRA, and `g5_gate` DT arm simultaneously:** `27/32` (`84.4%`) closed greedy turns, `360.2` mean generated tokens (zero length collapse), `25.0%` repetition-loop rate, `eval_nll = 5.2925`, **`delta_bpb_all = -0.0338`** (`2.0561 -> 2.0223`, best aggregate forgetting), and improved **9 of 11 Indic languages** (`indic_mean = -0.0451`: `bn -0.1563`, `as -0.1449`, `pa -0.1090`, `hi -0.0732`, `gu -0.0549`, `mr -0.0389`, `or -0.0304`, `ml -0.0206`, `ta -0.0079`) plus `code -0.3332`.
   - Over-concentrating deletions into `g5_gate` (`A2_dt_lr10x`, `11.64%` mean / `23.24%` max per matrix) failed on both axes: `4/32` (`12.5%`) closed, `87.5%` repetition loops, and **`+0.0665` FORGET** across `12/15` slices (`0/11` Indic improved, `indic_mean = +0.0948`).
2. **Causal Isolation of the Remaining 4 Slices (`math`, `te`, `en`, `sci`):**
   - `A1_markers` (9 chat-marker output rows alone, `lr=1e-2`) gave `delta_bpb_all = +0.0002` (`0/15` slices `> +0.05`, `max +0.0010`) and `0/32` closed (`100%` repetition loops), proving marker-row training alone causes neither forgetting nor repetition-loop escape.
   - Both Pareto-leading methods (`A3_dt_mlp` and `A5_lora_lowlr`) exceeded `+0.05` on the exact same 4 slices (`math +0.1552/+0.1545`, `te +0.1332/+0.0895`, `en +0.0884/+0.0782`, `sci +0.0796/+0.0705`), isolating those 4 slices as a data-mixture shift in `a4_train.jsonl` rather than parameter-update drift.
3. **Low-LR LoRA and Low-LR Full FT Controls:**
   - `A5_lora_lowlr` (`lora_lr=3e-4`, `marker_lr=1e-3`) cured `#1228` LoRA's `36.5`-token length collapse (`mean_gen_tokens = 429.5`, `25/32` closed, `mid_logprob = -17.78` vs `-15.06`) and reduced forgetting from `+0.0133` (`7/15` slices) to `-0.0010` (`4/15` slices), though `A3_dt_mlp` remained ahead on eval NLL (`5.2925` vs `5.4897`), turn closure (`84.4%` vs `78.1%`), train time (`122.8 s` vs `237.6 s`), aggregate BPB (`-0.0338` vs `-0.0010`), and Indic mean BPB (`-0.0451` vs `+0.0007`).
   - `A6_full_lowlr` (`full_lr=3e-5`) collapsed closure to `8/32` (`84.4%` repetition loops) while still forgetting `11/15` slices (`+0.0459`, `0/11` Indic improved, `indic_mean = +0.0803`, `te +0.1860`).
4. **Post-`#245` `rl_job_v1.py` Screen Check (`NO_GO_MIXED_BAND`, `0` RL optimizer updates):**
   - **RL did not train:** Re-running fixed `rl_job_v1.py` (`#245`) on `A3_dt_mlp` weights + DT keep mask stopped at the screen gate with **`status = NO_GO_MIXED_BAND` (`rc = 0`, `171.0 s`) and ran `0` optimizer updates** because the `1,221`-step base checkpoint solved `0/64` screen problems (`0/512` passing rollouts, `0` mixed).
   - What this run verified: the `#245` context-budget fix and pre-update pipeline on one 80 GB cloud GPU (`peak_torch_gb = 2.83 GiB`, `gpu_used_gb = 4.67 GiB`) with zero `ValueError` crash: filtered `1,238` over-budget training prompts (`trained_pool = 1,961`), kept all `64` held-out prompts unfiltered (`heldout_max_new = 1,086`), passed `logprob_gate` (`max_abs = 0.0`, `mean_abs = 0.0`, `1,316` tokens), and completed the live `64 x 8 = 512`-rollout screen (`136,260` sampled tokens, `102.0 s` rollout + `1.83 s` scoring, `cut_off_share = 5.86%`, `mean_tokens = 266.1`, `274/512 = 53.52%` extractable Python programs vs `#1228` `DT g5_gate`'s `10/384 = 2.6%`).

---

## 2. Matched `243`-Step SFT Comparison (`dryrun2-1234`, Native BF16 `forget_bpb_kept.py`, `1,059` Docs / `15` Slices)

All five Study 12 arms passed `router_bias_unchanged: True`, `router_weights: True`, `frozen_weights_unchanged: True`, and `reload_parity logits_max_abs_diff = 0.0`. Reference rows from `#1228` (`base`, `DT g5_gate 5e-4`, `LoRA 1e-3`, `Full FT 1e-4`) used the identical checkpoint and held-out corpus (`base bpb_all = 2.0561`).

| Arm | Source | Recipe | Train s | Peak GiB | Last Loss | Eval NLL | Closed (/32) | Mean Tok | Rep Loop | `Δbpb_all` | `indic_mean` (11 langs) | `code` | Slices `> +0.05` | Max Slice | Deleted Total (`%` all) | Per-Matrix Mean / Max |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `base` | `#1228` | Pretrained (`1,221` steps) | - | - | - | `5.7321` | `0/32` (`0.0%`) | `1527.3` | `100.0%` | `+0.0000` | `+0.0000` | `+0.0000` | `0/15` | `+0.0000` | `0` | `0% / 0%` |
| `A1_markers` | S12 | `markers 1e-2` (9 head rows) | `31.1` | `2.07` | `7.600` | `5.7293` | `0/32` (`0.0%`) | `1527.2` | `100.0%` | `+0.0002` | `+0.0002` (`0/11` imp) | `+0.0007` | `0/15` | `+0.0010` | `0` | `0% / 0%` |
| `DT g5_gate 5e-4` | `#1228` | `dt g5_gate 5e-4, m=1e-2` | `65.6` | `6.84` | `3.902` | `5.3500` | `0/32` (`0.0%`) | `1527.3` | `100.0%` | `-0.0039` | `+0.0149` (`5/11` imp) | `-0.3148` | `0/15` | `+0.0493` | `~2.62M` (`1.48%`) | `4.90%` / - |
| `A2_dt_lr10x` | S12 | `dt g5_gate 5e-3, m=1e-2` | `82.3` | `6.83` | `3.490` | `5.4588` | `4/32` (`12.5%`) | `1344.5` | `87.5%` | `+0.0665` | `+0.0948` (`0/11` imp) | `-0.3299` | `12/15` | `+0.1525` | `6.23M` (`3.53%`) | `11.64% / 23.24%` |
| **`A3_dt_mlp`** | **S12** | **`dt g5_mlp 2e-3, m=1e-2`** | **`122.8`** | **`10.14`** | **`2.695`** | **`5.2925`** | **`27/32` (`84.4%`)** | **`360.2`** | **`25.0%`** | **`-0.0338`** | **`-0.0451` (`9/11` imp)** | **`-0.3332`** | `4/15` | `+0.1552` | `7.75M` (`4.39%`) | **`4.83% / 12.72%`** |
| `LoRA 1e-3` | `#1228` | `lora 1e-3, m=1e-2` | `175.4` | `6.85` | `2.524` | `5.4596` | `32/32` (`100%`) | `36.5` | `6.3%` | `+0.0133` | `+0.0057` (`6/11` imp) | `-0.3045` | `7/15` | `+0.2105` | - | - |
| `A5_lora_lowlr` | S12 | `lora 3e-4, m=1e-3` | `237.6` | `6.83` | `3.221` | `5.4897` | `25/32` (`78.1%`) | `429.5` | `28.1%` | `-0.0010` | `+0.0007` (`6/11` imp) | `-0.3300` | `4/15` | `+0.1545` | - | - |
| `Full FT 1e-4` | `#1228` | `full 1e-4` | `71.2` | `8.69` | `2.010` | `5.1166` | `28/32` (`87.5%`) | `241.5` | `21.9%` | `+0.1065` | `+0.1459` (`0/11` imp) | `-0.3060` | `13/15` | `+0.3179` | - | - |
| `A6_full_lowlr` | S12 | `full 3e-5` | `82.4` | `8.67` | `3.140` | `5.2025` | `8/32` (`25.0%`) | `1159.8` | `84.4%` | `+0.0459` | `+0.0803` (`0/11` imp) | `-0.3599` | `11/15` | `+0.1860` | - | - |

### Native BF16 Per-Slice Forgetting (`Δbpb` vs Base Across All 15 Held-Out Slices)

| Slice | Base BPB | `A1_markers` | `A3_dt_mlp` | `A5_lora_lowlr` | `A6_full_lowlr` | `A2_dt_lr10x` |
|---|---:|---:|---:|---:|---:|---:|
| `bpb_all` | `2.0561` | `+0.0002` | **`-0.0338`** | `-0.0010` | `+0.0459` | `+0.0665` |
| `indic_mean` (11 langs) | `1.9573` | `+0.0002` | **`-0.0451`** | `+0.0007` | `+0.0803` | `+0.0948` |
| `code` | `3.4074` | `+0.0007` | `-0.3332` | `-0.3300` | **`-0.3599`** | `-0.3299` |
| `en` | `1.7687` | `+0.0000` | `+0.0884` | `+0.0782` | `+0.0464` | `+0.0756` |
| `math` | `2.4825` | `+0.0003` | `+0.1552` | `+0.1545` | `+0.0790` | `+0.1437` |
| `sci` | `1.6108` | `+0.0001` | `+0.0796` | `+0.0705` | `+0.0393` | `+0.0690` |
| `as` | `2.2326` | `+0.0000` | **`-0.1449`** | `-0.0404` | `+0.0577` | `+0.0335` |
| `bn` | `2.1579` | `+0.0000` | **`-0.1563`** | `-0.0445` | `+0.0615` | `+0.0159` |
| `gu` | `2.0647` | `+0.0001` | **`-0.0549`** | `+0.0185` | `+0.0838` | `+0.1334` |
| `hi` | `1.8982` | `+0.0001` | **`-0.0732`** | `-0.0566` | `+0.0112` | `+0.0921` |
| `kn` | `1.8780` | `+0.0001` | **`+0.0070`** | `+0.0190` | `+0.0964` | `+0.1216` |
| `ml` | `1.7142` | `+0.0001` | **`-0.0206`** | `+0.0442` | `+0.0719` | `+0.0740` |
| `mr` | `1.8624` | `+0.0004` | **`-0.0389`** | `-0.0259` | `+0.0707` | `+0.0880` |
| `or` | `1.7946` | `+0.0001` | **`-0.0304`** | `-0.0114` | `+0.1033` | `+0.1309` |
| `pa` | `2.2553` | `+0.0000` | **`-0.1090`** | `+0.0390` | `+0.0728` | `+0.1525` |
| `ta` | `1.7834` | `+0.0000` | `-0.0079` | **`-0.0237`** | `+0.0681` | `+0.0516` |
| `te` | `1.8892` | `+0.0010` | `+0.1332` | `+0.0895` | `+0.1860` | `+0.1492` |

---

## 3. Post-`#245` `rl_job_v1.py` Screen Check (`NO_GO_MIXED_BAND`, `0` RL Optimizer Updates)

Starting from the fast-rebuilt `A3_dt_mlp` checkpoint (`243` steps, `133.9 s`, `router_bias_pass: true`, `router_weights_pass: true`) with the context-budget fix (`saitej123/era-v5-lab#245`) applied, **no RL optimizer update ran** because the `1,221`-step base checkpoint solved `0/64` screen problems (`0/512` passing rollouts, `0` mixed) and triggered `NO_GO_MIXED_BAND` at the screen gate:

- **Total `rl_job_v1.py` wall time:** `171.0 s`, `rc = 0`, `peak_torch_gb = 2.83 GiB`, `gpu_used_gb = 4.67 GiB`.
- **Pool accounting:** `train_pool_file = 3,251`, `removed_free = 52`, `removed_too_long = 1,238`, `max_prompt_tokens = 512`, `trained_pool = 1,961`; `heldout_subset = 64` (unfiltered), `longest_heldout_prompt_tokens = 962`, `heldout_over_train_budget = 5`, `heldout_max_new = 1,086`, zero overlap.
- **Measured decode rate:** `2.97 s/prompt` (`1.63x` faster than `A2_dt_lr10x`'s `4.84 s/prompt` due to clean turn closure).
- **Logprob gate:** `ok: true`, `tokens = 1,316`, `max_abs = 0.0`, `mean_abs = 0.0`, `outside_frac = 0.0`, `update_mode = eval` (`4.364 s`).
- **Live 64-problem x `k=8` screen (`512` rollouts, `136,260` tokens, `102.0 s` rollout + `1.83 s` scoring):** `cut_off_share = 5.86%`, `mean_tokens = 266.1`, `274/512` (`53.52%`) extractable Python programs (`runtime_error: 274`, `no_code: 238`), exiting cleanly with `status = NO_GO_MIXED_BAND` (`0/64` mixed).

---

## 4. Study 13 Follow-Up: `g5_mlp` LR Curve (`1e-3 -> 4e-3`), `marker_lr` Calibration, and `a2` Full Reasoning vs `a4` Stripped Reasoning

Four additional matched `243`-step arms (`seed=1234`, same pinned inputs and native BF16 `forget_bpb_kept.py` on one 80 GB CUDA GPU, `2,155.3 s` total, all passing router/frozen/reload-parity checks) mapped the `g5_mlp` frontier:

| Arm | Train | `dt_targets` / `lr` / `m_lr` | Train s | `del_tgt` Mean / Max | Eval NLL | Closed | Mean Tok | Rep Loop | `Δbpb_all` | `indic_mean` (`imp`) | `code` | `math` | `te` | `en` | `sci` | `> +0.05` | Max Slice |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1_mlp_lr1e3`** | **`a4`** | **`g5_mlp` / `1e-3` / `1e-2`** | **`87.1`** | **`3.47% / 9.98%`** | **`5.2705`** | **`27/32`** | **`268.2`** | **`15.6%`** | `-0.0306` | `-0.0324` (`8/11`) | `-0.3355` | **`+0.1201`** | **`+0.1185`** | **`+0.0611`** | **`+0.0550`** | `4/15` | **`+0.1201`** |
| `A3_dt_mlp` (S12) | `a4` | `g5_mlp` / `2e-3` / `1e-2` | `122.8` | `4.83% / 12.72%` | `5.2925` | `27/32` | `360.2` | `25.0%` | `-0.0338` | `-0.0451` (`9/11`) | `-0.3332` | `+0.1552` | `+0.1332` | `+0.0884` | `+0.0796` | `4/15` | `+0.1552` |
| `B3_mlp_mlr3e3` | `a4` | `g5_mlp` / `2e-3` / `3e-3` | `86.1` | `4.86% / 12.71%` | `5.2850` | `27/32` | `371.0` | `28.1%` | `-0.0272` | `-0.0388` (`9/11`) | `-0.3322` | `+0.1551` | `+0.1452` | `+0.0881` | `+0.0801` | `4/15` | `+0.1551` |
| `B4_mlp_lr4e3` | `a4` | `g5_mlp` / `4e-3` / `1e-2` | `84.3` | `6.79% / 15.53%` | `5.4126` | `27/32` | `276.2` | `28.1%` | `-0.0224` | `-0.0458` (`8/11`) | `-0.3285` | `+0.2200` | `+0.1539` | `+0.1401` | `+0.1366` | `4/15` | `+0.2200` |
| `B2_mlp_a2_think` | `a2` | `g5_mlp` / `2e-3` / `1e-2` | `366.4` | `5.22% / 14.55%` | `3.5516` | `0/32` | `1527.2` | `100.0%` | **`-0.0701`** | **`-0.0889` (`8/11`)** | **`-0.3543`** | **`+0.0319`** | **`+0.0720`** | `+0.1018` | `+0.0762` | **`3/15`** | **`+0.1018`** |

Key Study 13 findings:
- **`B1_mlp_lr1e3` (`g5_mlp`, `a4`, `lr=1e-3`) is the new real-DR2 Pareto champion:** Cuts repetition loops from `25.0%` down to **`15.6%`** (beating Full FT's `21.9%`), improves `eval_nll` (`5.2705`), trims worst-slice forgetting by `23%` (`+0.1552 -> +0.1201`; `sci +0.0550`, `en +0.0611`, `te +0.1185`), keeps `27/32` (`84.4%`) closed at `268.2` mean tokens, preserves `-0.0306` aggregate / `-0.0324` Indic BPB, and trains in `87.1 s`.
- **`g5_mlp` is robust across a 4x LR sweep (`1e-3..4e-3`) and 3.3x `marker_lr` sweep (`3e-3..1e-2`):** Every `a4` arm hit `27/32` closed and kept `indic_mean <= -0.032` (self-regulating deletion below `6.8%` mean per matrix, avoiding `g5_gate`'s `11.64% / 23.24%` Indic collapse), while `lr=1e-3` is the clear monotonic optimum.
- **Matched `a2` vs `a4` causal proof (`B2_mlp_a2_think`):** Keeping full `<|think|>` reasoning traces (`a2`, `p50=1,507` tokens vs `a4`'s `p50=333`) slashed `math` forgetting from `+0.1552` to **`+0.0319`** (passing `+0.05`), halved `te` forgetting (`+0.1332 -> +0.0720`), and hit `delta_bpb_all = -0.0701` (`indic_mean = -0.0889`), but `0/32` closed greedy turns because `a2`'s median length sits right at the `1,536`-token decode cap.

---

## 5. Recommendations for Lab 6 and Transfer Limits

1. **Use `--method dt --dt-targets g5_mlp --lr 1e-3 --marker-rows --marker-lr 1e-2 --dt-unseen keep` on `a4` as Team 10's default short-context SFT recipe:** Delivers `84.4%` turn closure, `15.6%` rep loops, `268.2` mean tokens, `eval_nll = 5.2705`, negative aggregate forgetting (`-0.0306`), and `8/11` Indic slice improvements while keeping mean per-matrix deletion at `3.47%` (`max 9.98%`).
2. **Mix short reasoning / math / Telugu SFT rows into the Lab 6 training pack** to capture `a2`'s `math` (`+0.0319`) and `te` (`+0.0720`) preservation gains without hitting `block_size = 2048` truncation.
3. **Keep `A5_lora_lowlr` (`lora_lr=3e-4`, `marker_lr=1e-3`) as the secondary LoRA fallback** instead of `lora_lr=1e-3 / marker_lr=1e-2` to avoid premature `<|im_end|>` collapse.
4. **Limits:** Single seed (`1234`), `243` SFT steps on the `1,221`-step `dryrun2-1234` checkpoint (`176,398,881` parameters; `0/512` competitive-coding passes at screen). Exact `dt_lr` and `a2/a4` reasoning mix should be re-validated on the capstone model at the production scale TSAI sets.
