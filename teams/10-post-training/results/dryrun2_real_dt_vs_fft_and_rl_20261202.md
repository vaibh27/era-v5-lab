# Real Dry Run 2 Checkpoint: Full FT vs LoRA vs Deletion Tuning and DT-then-RL Canary (`dryrun2-1234`, 2 Dec 2026)

> **Scope:** Real TSAI Dry Run 2 checkpoint (`dryrun2-1234`, `1,221` steps, `status: COMPLETED`, `final_model_sha256: 8d1600b2...eb47`, `checkpoint.pt` SHA-256 `03378a4e11c21182...`, `kas_v2`, `bias_gamma=0.001`, `block_size=2048`, `8` layers, `16` routed experts + `1` shared expert, top-2). All 14 pinned inputs (checkpoint bundle + Team 10 pinned packs/held-out/RL pools/tokenizer/KE2 table) verified bit-exact prior to execution; Team 5 model sources resolved to commit `a685a43959b0` (`#804`). No raw dataset text, prompts, completions (`generations.jsonl`), weights, or signed URLs are committed. **The aggregate job output files (`job1/` and `job2_before_fix/`, plus post-`#245` rerun `job2_after_245_dt_mlp/` and `SHA256SUMS.txt`) are committed under `results/dryrun2_real_20261202/`** (§5).

## 1. Executive Summary

We executed Team 10's two official Dry Run 2 jobs verbatim from repo commit `5204ec9e` on the real `dryrun2-1234` checkpoint:
1. **Job 1 (`dryrun2_job_chain.sh`, single 80 GB CUDA GPU, `torch 2.7.1+cu128`, `5,637.7 s`, `rc=0`, `Steps matched: True` across `243` steps for all 3 arms):**
   - **Real three-way SFT Pareto trade-off on `dryrun2-1234` (native BF16 `forget_bpb_kept.py` over `1,059` held-out docs / `549,042` tokens / `1,125` windows):**
     - **Full FT (`lr=1e-4`, `71.2 s` train, `8.69 GiB` peak):** Best dev NLL (`5.1166`, down from `5.7321`), breaks base repetition loops (`28/32 = 87.5%` closed turns, `384/384` code fences, `377/384` extractable programs in RL screen), **but fails the `+0.05` forgetting gate (`bpb_all = +0.1065` -> `FORGET`, `13/15` slices exceeding `+0.05`, `bn +0.0511` of them at the limit, `indic_mean +0.1459`)**.
     - **LoRA + marker rows (`lr=1e-3`, `marker_lr=1e-2`, `175.4 s` train, `6.85 GiB` peak):** Closes `32/32 = 100.0%` turns and passes the aggregate forgetting limit (`bpb_all = +0.0133`, `ok`), **but collapses greedy generation length to `36.5` tokens (`138/384` RL samples with `no code block`) and hides per-slice forgetting `> +0.05` on `7/15` slices (`math +0.2105`, `te +0.2063`, `sci +0.1206`, `en +0.1165`, `kn +0.0823`, `ta +0.0799`, `or +0.0651`)**.
     - **Deletion Tuning (`g5_gate`, `dt_lr=5e-4`, `marker_lr=1e-2`, `--dt-unseen keep`, `65.6 s` train, `6.84 GiB` peak):** Beats LoRA on dev NLL (`5.3500` vs `5.4596`), **achieves negative aggregate forgetting (`bpb_all = -0.0039`, `0/15` slices over `+0.05`, `3/15` at the limit (`math +0.0493`, `pa +0.0490`, `or +0.0421`; the rule marks `±0.01` around `+0.05` as at the limit), best `code -0.3148`, best `three_group_bpb 2.2855`)**, trains teacher-forced `im_end` target log-prob from `-16.25 -> -0.00267` (`end_minus_mid = +16.42` nats), and deletes `4.90%` across `135` calibrated layers (`1` unseen layer: `lm.blocks.3.moe.experts.11.gate`), **yet records `0/32` closed greedy turns (`100%` rep loops, `mean_gen_tokens = 1527.25`, `last_loss = 3.9023`, `374/384` `no code block`)**, showing `4.90%` pure deletion kept every pretraining slice under the `+0.05` limit (3 at the limit) without breaking the base checkpoint's greedy repetition-loop attractor.
   - All three arms passed `router_bias_unchanged: True`, `router_weights unchanged: True`, `reload_parity logits_max_abs_diff = 0.0`, and `frozen_weights_unchanged: True`.
2. **Job 2 (`rl_job_v1.py`, `DT-then-RL` Code Canary, single 80 GB CUDA GPU):**
   - Preflight steps 1-8 passed cleanly (`env`, `guard`, `g5_source`, `pins`, `pool`, `tricks`, `rate`, `plan`), `update_mode=auto` correctly detected `KASHead.tok_dropout=0.05` and selected `eval`, and `logprob_gate` passed with **`max_abs = 0.0`, `mean_abs = 0.0`, `outside_frac = 0.0`** across `2,048` tokens (`5.21 s`).
   - **Production bug caught in `rl_job_v1.py` / `rl-loop/team5_adapter.py:609`:** The live screen step failed with `ValueError: prompt 569 + max_new 1536 exceeds block_size 2048` because `rl_job_v1.py` passed `--max-new 1536` without filtering screen/pool prompts to `len(prompt) + max_new <= block_size`.
3. **Cross-GPU 24 GB Replication & Official Deadline Diagnostic (single 24 GB CUDA GPU, `--deadline-minutes 115`):**
   - **A second, separate run** (not the run in §2, whose LoRA arm has `bpb_all +0.0133` and `7/15` slices over `+0.05`). On this run: Full FT `bpb_all = +0.1003 FORGET` (`indic_mean +0.1369`, `87.5%` closed); LoRA `bpb_all = +0.0066 ok`, `5/15` slices over `+0.05`, `100%` closed, `35.8` mean tokens. Its DT arm did not finish (below).
   - The two runs differ in aggregate and in the slice count, so LoRA's per-slice forgetting is not stable across runs. Either way, some slices exceed `+0.05` while the aggregate passes. This run's per-slice table and output files are not in this note, and its slice count is as the run reported it. §2 and §4 use the 80 GB run only.
   - **Operational finding:** On a 24 GB GPU, the shared base `before` evaluation alone took `51.5 min` (`1,207.1 s` greedy generation + `1,885.0 s` RL screen decoding unclosed `1,536`-token base loops under `dispatch: "loop"` / `attn_impl: "eager"`), leaving only `1,803 s` for `sft_dt`, which hit the official `115`-minute deadline before finishing. Increasing the job budget to `--deadline-minutes 180` on an 80 GB GPU completed all 3 arms cleanly (`5,637.7 s`).

## 2. Job 1: Three-Arm SFT Comparison (`Steps matched: True`, `243` Steps)

Command (from repo root `5204ec9e`, single 80 GB CUDA GPU, `block_network=True`, `G10_STDIO_RUNNER=local`):
```sh
bash teams/10-post-training/capstone/dryrun2_job_chain.sh \
  --g5-root <resolved_g5_a685a439> --run-folder <dryrun2_run_dir> \
  --tokenizer <tokenizer_p1536.json> --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --heldout <heldout_v1.jsonl> --heldout-sources <heldout_v1_sources.jsonl> \
  --packs <shard-00000..00003/pack.firewalled.jsonl> \
  --rl-tasks <cc.jsonl> --rl-ids teams/10-post-training/capstone/probe_rl_easy_ids.txt \
  --slice-arm a4 --steps 243 --batch 16 --full-lr 1e-4 --lora-lr 1e-3 --dt-lr 5e-4 --marker-lr 1e-2 \
  --dt-targets g5_gate --dt-alpha-start 100 --dt-alpha-end 1000 --dt-eta 0.00048828125 \
  --dt-lambda 1e-5 --dt-prior-strength 3.0 --dt-unseen keep --deadline-minutes 180 --device cuda --out <out>
```

| Arm | Steps | Train s | Peak GiB | Last Loss | Eval NLL | Native BF16 `bpb_all` (`Δbpb`) | Verdict | Slices `> +0.05` | Format Valid | Mean Gen Tok | Rep Loop | `im_end` Target / `end-mid` (nats) | RL Screen `pass` / `no code block` / `fence` |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|---|
| `base` | `0` | - | - | - | `5.7321` | `2.0561` (`+0.0000`) | `base` | `0/15` | `0/32` (`0.0%`) | `1527.3` | `100.0%` | `-16.25` / `+3.76` | `0/384` / `384` / `0` |
| `full` | `243` | `71.2` | `8.69` | `2.0098` | **`5.1166`** | `2.1626` (`+0.1065`) | **`FORGET`** | `13/15` | `28/32` (`87.5%`) | `241.5` | `21.9%` | `-0.0034` / `+18.87` | `0/384` / `7` / `384` |
| `lora` | `243` | `175.4` | `6.85` | `2.5239` | `5.4596` | `2.0694` (`+0.0133`) | `ok` | `7/15` | **`32/32`** (`100.0%`) | `36.5` | `6.3%` | `-0.0066` / `+15.06` | `0/384` / `138` / `375` |
| `dt` | `243` | `65.6` | `6.84` | `3.9023` | `5.3500` | **`2.0522`** (`-0.0039`) | **`ok`** | **`0/15`** | `0/32` (`0.0%`) | `1527.3` | `100.0%` | **`-0.0027`** / `+16.42` | `0/384` / `374` / `103` |

Note: Inline `compare.md` reported `Δbpb = +0.1068` (`full`), `+0.0132` (`lora`), `-0.0039` (`dt`); the table above uses native BF16 `forget_bpb_kept.py` on kept checkpoints (`1,059` docs, `549,042` tokens, `1,125` windows) consistently across all four arms.

### Native BF16 Per-Slice Forgetting (`Δbpb` vs Base Across All 15 Held-Out Slices)

| Slice | Base BPB | Full FT `Δbpb` | LoRA `Δbpb` | DT (`g5_gate`) `Δbpb` |
|---|---:|---:|---:|---:|
| `bpb_all` (corpus) | `2.0561` | `+0.1065` | `+0.0133` | **`-0.0039`** |
| `three_group_bpb` | `2.3778` | `-0.0253` | `-0.0608` | **`-0.0923`** |
| `indic_mean_bpb` (11 langs) | `1.9573` | `+0.1459` | `+0.0057` | `+0.0149` |
| `code` | `3.4074` | `-0.3060` | `-0.3045` | **`-0.3148`** |
| `en` | `1.7687` | `+0.0842` | `+0.1165` | **`+0.0231`** |
| `math` | `2.4825` | `+0.1460` | `+0.2105` | **`+0.0493`** |
| `sci` | `1.6108` | `+0.0774` | `+0.1206` | **`+0.0202`** |
| `as` | `2.2326` | `+0.0654` | `-0.1136` | `-0.0002` |
| `bn` | `2.1579` | `+0.0511` | `-0.1129` | `+0.0032` |
| `gu` | `2.0647` | `+0.1831` | `+0.0103` | **`-0.0028`** |
| `hi` | `1.8982` | `+0.0245` | `-0.0731` | `-0.0110` |
| `kn` | `1.8780` | `+0.2060` | `+0.0823` | **`+0.0324`** |
| `ml` | `1.7142` | `+0.1168` | `+0.0371` | **`+0.0171`** |
| `mr` | `1.8624` | `+0.1073` | `-0.0661` | `-0.0020` |
| `or` | `1.7946` | `+0.2212` | `+0.0651` | **`+0.0421`** |
| `pa` | `2.2553` | `+0.1223` | `-0.0530` | `+0.0490` |
| `ta` | `1.7834` | `+0.1888` | `+0.0799` | **`-0.0019`** |
| `te` | `1.8892` | `+0.3179` | `+0.2063` | **`+0.0382`** |

## 3. Job 2: `rl_job_v1.py` (`DT-then-RL` Code Canary) & Actionable Bug Report

- **Passed preflight steps (`1-8`):**
  - `env` (`ok`, `1.7 s`, `runner: local`), `guard` (`ok`, `0.7 s`), `g5_source` (`ok`, `0.0 s`, 8/8 Team 5 files matched `a685a43959b0`), `pins` (`ok`, `1.3 s`, `pinned_match: true`, `dt_canary` keep-mask SHA-256 `dda24b6e...` and start-weights SHA-256 `321bb237...` verified).
  - `pool` (`ok`, `0.1 s`: `3,199` trained pool after `52` free removed, `64` held-out subset, `0` overlap), `tricks` (`ok`, `14.3 s`), `rate` (`ok`, `34.6 s`: `3.46 s/prompt` decode), `plan` (`ok`, `0.0 s`: `needed_s = 617.6 <= remaining_s = 1445.0`).
  - `update_mode`: `auto -> eval` (`train_mode_randomness: ["head: KASHead.tok_dropout=0.05"]`).
  - `logprob_gate`: **`ok: true` (`max_abs: 0.0`, `mean_abs: 0.0`, `outside_frac: 0.0`, `2,048` tokens, `5.207 s`)**.
- **Failure in `rl` step (`78.6 s`):**
  ```text
  File "teams/10-post-training/rl-loop/team5_adapter.py", line 609, in sample_many
    raise ValueError(f"prompt {longest} + max_new {max_new} exceeds block_size {self.spec['block_size']}")
  ValueError: prompt 569 + max_new 1536 exceeds block_size 2048
  ```
- **Resolution & Post-`#245` `rl_job_v1.py` Screen Check (`G10-3`, `NO_GO_MIXED_BAND`, no RL optimizer update ran):** The context-budget fix landed in fork `#245` (`rl_job_v1.py` and `rl-loop/train.py`). Re-running `rl_job_v1.py` with `#245` on real `dryrun2-1234` DT (`g5_mlp`) weights and keep mask stopped cleanly at the screen gate with **`status = NO_GO_MIXED_BAND` (`rc = 0`, `171.0 s`) and ran `0` RL optimizer updates**, because the `1,221`-step base checkpoint solved `0/64` screen problems (`0/512` passing rollouts, `0` mixed). This verifies the `#245` context-budget fix and pre-update pipeline (`removed_too_long = 1,238`, `trained_pool = 1,961`, `heldout_max_new = 1,086`, `logprob_gate max_abs = 0.0`, `5.86%` screen truncation, `274/512` extractable Python programs), not a trained DT-then-RL result. Outputs are committed under `results/dryrun2_real_20261202/job2_after_245_dt_mlp/` and recorded in `results/dryrun2_real_dt_mlp_pareto_study12_20261202.md`.

## 4. What Follows for Team 10 Post-Training Design

1. **Enforce per-slice forgetting gates, not aggregate `bpb_all` alone:** Aggregate `bpb_all` (`+0.0133`) masked `7/15` LoRA slices exceeding `+0.05` (including `math +0.2105` and `te +0.2063`). Deletion Tuning kept all `15/15` slices below `+0.05`, with `3/15` at the limit (`math +0.0493`, `pa +0.0490`, `or +0.0421`).
2. **Investigate hybrid DT + light LoRA / higher-capacity DT for chat closure:** On this `1,221`-step base checkpoint (`100%` greedy rep loops), pure `g5_gate` deletion (`4.90%` deleted, `last_loss = 3.90`) learned teacher-forced `im_end` (`-0.00267`) without breaking free-running greedy repetition loops (`0/32` closed). Testing higher `dt_lr` / broader `dt_targets` (`g5_mlp`) or a low-rank LoRA + DT hybrid is a direct next experiment for Lab 6.
3. **Fix `rl_job_v1.py` prompt-length filtering against `block_size = 2048`:** Resolves the exact `prompt 569 + max_new 1536 > 2048` crash hit during the real code canary.
4. **Budget `--deadline-minutes` for unclosed base loops on 24 GB GPUs:** Under `dispatch: "loop"` and `attn_impl: "eager"`, the `32`-prompt greedy + `48 x 8` RL base `before` eval alone consumes `~51.5 min` on a 24 GB GPU (`~36.5 min` on an 80 GB GPU).

## 5. Limits & Provenance

- Single seed (`1`), `243` SFT steps (`slice-arm a4`, `batch=16`), real `dryrun2-1234` checkpoint (`1,221` steps, `176,398,881` parameters: `built.params` in `results/tsai_rehearsal_20261130_evidence/c4_real/parity_lr1e-3/c4_summary.json`; `0/384` code-screen passes across all arms because the base checkpoint is at `1,221` steps).
- Separate `--dt-unseen official` and `--method markers` follow-up controls did not complete inside the outer 2-hour container limit; the primary three-arm comparison (`job1.tgz`) and code canary diagnostic (`job2.tgz`) were saved and contain zero raw `generations.jsonl` files.
- **Committed evidence files (`G10-4` / `G10-3`):** All aggregate output files for Job 1 (`compare.md`, `compare.json`, `summary.json`, `inputs.json`, `pins.json`, `sft_*.json`, `sft_*/sft_report.json`, `sft_dt/dt_keep_masks.bin.json`, `forget/forget_*.json`), Job 2 pre-fix (`job2_before_fix/`), and the post-`#245` DT-then-RL rerun (`job2_after_245_dt_mlp/`) are committed under `results/dryrun2_real_20261202/` with `SHA256SUMS.txt`. Raw `generations.jsonl` and checkpoint weights remain uncommitted.
- **Lead review fixes (2 Dec):** Full FT over the limit is `13/15` (was `14/15`). Slices within `±0.01` of `+0.05` are marked at the limit. The model size is the parameter count of the built model (was `~0.6B`).
- Kept checkpoint state digests (`step 243`, reload parity `0.0` for all 3): `full` `867f3307...`, `lora` `5beaba62...`, `dt` `d1f83024...` (`dt_keep_masks.bin` `dda24b6e...`).
