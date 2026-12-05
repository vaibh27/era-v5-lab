# Team 10 Post-Training Plan: Base Model to Chat Model (Lab 5, v1)

Plan from pre-trained base model to instruction-following chat model released on Hugging Face and Ollama (Team 11 & Team 12). Covers TSAI Lab 5 Task 4 and Design Tasks 0–6 (28 Nov 2026). Public text names teams only.

PR numbers `#179` to `#209` are on the team fork `saitej123/era-v5-lab` (written `saitej123/era-v5-lab#N`); numbers from `#399` up are on
`theschoolofai/era-v5-lab`. Cross-team statuses in §6 and §7 were checked with `gh pr view` on 30 Nov 2026.

---

## 1. End-to-End Pipeline Overview

1. **Base checkpoint & frozen tokenizer:** Pre-trained capstone MoE checkpoint (untied KE2/KAS head `a10_kas_tokdrop`, loss-free `router_bias` `gamma=0.001`) + Team 3 frozen `p1536` tokenizer (`tokenizer.json` sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, confirmed on PR `#873` Option (a): 15 active markers + 2 reserved `130827`/`130828` keeping frozen slot strings).
2. **Stage 1 — Instruction SFT:** Converts approved, decontaminated SFT datasets (`sft/convert.py`) into ChatML `v0` (`chat-format/chat_template.jinja`, embedded in Team 3 `release/tokenizer_config.json`, re-embedded 30 Nov; template sha256 `b50f38045320…`, same in Team 12 `tokenizer/chat_template.jinja`), computes loss on **assistant tokens only**, trains with shape-based **Hybrid Muon** (`capstone/hybrid_optim.py`), and enforces frozen router weights and unchanged `router_bias`.
3. **Stage 2 — Verifiable-Reward GRPO / Session 18 RL:** Runs on top of the selected SFT checkpoint using `rl-loop/train.py` (`algo: objective_v1` / `grpo`) or production `verl` (target commit `d577845e`, not yet run by Team 10; versions in §3) with exact-check verifiers (`rl/reward.py`), fast quantized rollouts (Team 12 quantized policy + mismatch correction), and frozen router / `router_bias` invariants.
4. **Stage 3 — Forgetting, Evaluation & Release Handoff:** Team 10 measures held-out bits per byte (`capstone/forget_bpb_kept.py --dtype auto`); Team 9 scores firewalled benchmarks (`ARC-Challenge`, `HellaSwag`, code/math/Indic mini-benchmark) in `bfloat16`; `sft/tests/forgetting.py` enforces the `0.05` bpb gate; Team 12 quantizes (`Q8_0` / `Q6_K`) for Hugging Face & Ollama; Team 11 publishes model card + licence attributions.

---

## 2. Stage 1 — Instruction Tuning (SFT)

| Setting | Specification | Source / Evidence |
|---|---|---|
| **Chat template & special tokens** | ChatML `v0`: `<\|im_start\|>` (`129994`), `<\|im_end\|>` (`130816`), `<\|endoftext\|>` (`130822`), `<\|think\|>`/`<\|/think\|>` (`130823`/`130824`), `<\|tool_call\|>`/`<\|/tool_call\|>` (`130773`/`130825`), `<\|tool_result\|>`/`<\|/tool_result\|>` (`130774`/`130826`). Roles (`system`, `user`, `assistant`, `tool`) and effort (`1k/4k/16k/64k`) stay plain text. No NFKC; keep `ZWJ`/`ZWNJ`. | `chat-format/chat_template.jinja`, `special-tokens/special_tokens_v1.md`, Team 3 `#873` |
| **Data & domain shares** | Code `35%` (`OpenCodeReasoning-2` via `#565`, `Nemotron-SFT-OpenCode-v1`, `OpenCodeInstruct`, `codeforces-cots`, `commitpackft`), Agentic `25%` (`SWE-Zero`, `Nemotron-Cascade-SFT-SWE`, `Nemotron-Terminal-Corpus`, `SWE-rebench-openhands`), Tool Use `15%` (`Nemotron-Agentic-v1`, `Nemotron-SFT-Agentic-v2`; `xlam-60k` gated), Indic `15%` (`CohereLabs/aya_dataset`, `aya_collection` `#399`, `ai4bharat/indic-align` `OpenAssistant_T`, `indic-instruct` Hindi pending rulings; other 9 languages pending Team 2), General/Math `7–10%` (`OpenThoughts3`, `Nemotron-Science-v1`, `dolly-15k`, `Nemotron-SFT-Math-v4`), Safety `3%` (or `0%`). Every dataset logged in `licences/licence_table.md` and decontaminated against Team 9 `fingerprints/v2`. | `sft/sft_mix_proposal.md`, `docs/data_request_teams1_2_v1.md`, `licences/licence_table.md`, Team 1 `#914`, Team 2 `#938` |
| **Loss mask** | Assistant tokens only (`loss_mask = 1` on assistant think/tool_call/content + `<\|im_end\|>`, `0` on system/user/tool turns). | `sft/convert.py`, `chat-format/render.py` |
| **Packing** | Sequence-packed with document-boundary attention masks (never cross-attending across packed dialogues); initial context `2,048` (`4,096` first extension; admission cap `32,768`). Packing remains opt-in until held-out parity is verified against unpacked (`#831`). | `sft/max_sequence_tokens_proposal.md`, Team 5 `#825`/`#831` |
| **Optimizer** | Shape-based **Hybrid Muon** (`capstone/hybrid_optim.py`): 2D trainable weight matrices -> Muon (`wd=0.0`, `momentum=0.95`, Nesterov, NS5, `skip_zero_grad=True` for idle MoE experts); 1D params -> AdamW. Saves/restores Muon `buf` state; logs `optim_step_share`. | TSAI 28 Nov Muon rule, `results/lab5_dt_muon_recompute.md` |
| **LR & Epochs** | Full FT: `muon_lr = 1e-3..6e-3` (scaled from pre-training peak), AdamW `1e-4`, WSD warmup `5%` + cosine/linear decay, `1–2` epochs. LoRA (`r=16, alpha=32`): `1e-3`, marker rows `1e-2`. DT (`g5_gate`): AdamW `5e-4`, `alpha 100 -> 1000`, `eta=1/2048`, `lambda 1e-5 -> 0`, `--dt-unseen keep` when idle experts occur, marker rows `1e-2`. | `jobs/2026-11-26-g10-dryrun2-dt-vs-fft.md`, `results/lab5_dt_muon_recompute.md` |
| **Evaluation** | Instruction following (format validity, closed `<\|im_end\|>`, effort adherence), Code (`HumanEval+`/`MBPP+`/code verifier screen), Math (`GSM8K`/verifiable math), Indic (`MILU`/Belebele + Indic verifier), plus Forgetting (`forgetting.py`). | `sft/eval_v1.md`, Team 9 `eval_schedule.md` |

### Small SFT Run Evidence (Measured Numbers)
- **`SmolLM2-135M` OCR-2 SFT (`results/small_sft.md`, `results/dt_vs_fft.md`):** equal 400 steps; loss falls cleanly across Full FT, LoRA, and DT; `forgetting.py` verdict pipeline verified (`0.05` bpb limit, `0.01` at-limit mark).
- **7.65B MoE public study (`results/dt_phi_moe.md`, non-capstone):** on `Phi-mini-MoE-instruct` (all 1,319 GSM8K chat): base `55.95%` -> DT `67.10%` (`0.6108%` deleted), LoRA `74.98%`, Full FT `54.36%` (`1e-5`) / `21.83%` (`3e-5`).
- **Hybrid Muon + DT + Activation Recompute stand-in (`results/lab5_dt_muon_recompute.md`):** 2-seed routed MoE stand-in (`full_hybrid_muon` loss `-1.0722`/`-0.9420`, optim share `32–50%`; `dt_adamw` `-0.3458`/`-0.3292`, optim share `8.4–8.9%`; `dt_muon_recompute` gradient parity `<= 1e-6`).

---

## 3. Stage 2 — GRPO / Verifiable-Reward RL

| Setting | Specification | Source / Evidence |
|---|---|---|
| **RL framework & version** | Lab harness: `teams/10-post-training/rl-loop/train.py` (`objective_v1` & `grpo`/`dr_grpo`/`rloo`/`gspo`, native `g5_batch` + `vLLM` sampler hooks). **Measured (pinned):** the small GPU RL run ran on `torch 2.13.0+cu130`, `transformers 5.19.0`, `vllm 0.32.0` (one 80 GB data-centre GPU, Modal job image); the same three versions are recorded for the other Nov 15 GPU RL runs (`dt_rl_e4_20261115.md`, `moe_trust_region_note_20261115.md`). The CPU `objective_v1` trainer evidence (`results/objective_v1_evidence.json`, no vLLM) used `torch 2.14.1` and `transformers 5.22.1`. **Target, not measured:** at production scale if a measured bottleneck justifies switching off `rl-loop/train.py`, **`verl` @ `d577845e`** (26 Nov 2026, last `verl` commit matching our `torch 2.13.0` + `vllm 0.32.0` pair; source check confirmed `verl v0.4.1` is incompatible with `vllm 0.32.0` via `vllm<=0.8.5` / removed `worker_base`, and `verl main` moved to `vllm 0.34.0` via `start_reload`; `d577845e` pins `transformers 5.16.1` vs our measured `5.19.0`, which must be resolved in a dedicated canary). Until Team 10 runs a `verl` canary, `rl-loop/train.py` on the measured pin above is the only version set with results. | `rl-loop/train.py`, `rl/objective_v1.md`, `results/code_rl_e1_20261115.md` + `results/fable_20261115_evidence/summary_e1a.json` (`versions`), `results/objective_v1_evidence.json` |
| **Reward functions & verifiers** | Single entrypoint `rl/reward.py:reward(env_id, output) -> (score, info)`. Pools: Code (`#564`, `3,251` train / `255` held-out; `3,199` actually trained after removing `52` free-reward ids, per the 23 Nov amendment in `jobs/2026-11-19-g10-rl-dryrun1.md`, which Team 1's open `#1074` also adopts), Math (`rl-math-omr-aops-v1` `#914`: `108,638` AoPS / `40,801` exact-number after leaving out `608` `#909` v3 hits, sha256 `43a7fc0e...`; drop `8,504` `Nemotron-SFT-Math-v4` overlaps if trained in SFT), Indic (`6/6` `train` `#781` + Hindi `F2` `#932` + `HAWP` candidate). Verifiers: Python/stdio (`rl/verifier.py`, `rl-data/stdio_check.py`), JS/TS/Go, Math (`rl/math/`), Indic (`rl/indic/`), Tool (`rl/tool_call_verifier.py`, `rl/toolresult/`), SWE (`rl/agentic/`, `swe-envs/`). | `rl/reward.py`, `results/rl_data_v1_close.md`, Team 1 `#914`, Team 2 `#938` |
| **Rollout engine** | Small/dry-run-2 scale: `g5_batch` KV-cached batched decoder (**12.8x** speedup on T4: `44.3 s -> 3.45 s`/prompt, `results/b5_sampler_2026-11-23.md`). Production scale: colocated quantized rollout engine (Team 12 `Q8_0`/`FP8` policy copy) + mismatch correction (`rl/fast_rollouts_v1.md`). | `rl-loop/g5_decode.py`, `rl/fast_rollouts_v1.md` |
| **Batch, group size & KL** | `prompts_per_step = 16`, group size `k = 8` (`128` rollouts/step), `max_new = 1,536` (scaling with context), `micro_rows = 1`, `objective_v1`: group-centered advantage without std division, drop equal-reward groups, closed trust-region mask `tr_epsilon = 0.2`, `kl_coef = 0` (reference KL logged for monitoring via `kl_to_start`; `tis_clip = 2.0` enabled when rollout engine differs from trainer precision). | `rl/objective_v1.md`, `rl-loop/config/task11_code_canary.yaml` |
| **Small working RL runs** | (1) `Qwen2.5-Coder-7B-Instruct` (`results/small_rl.md`): 60 steps, train reward `0.299 -> 0.944`, held-out pass@1 **`0.151 -> 0.251`**. (2) DT-then-RL 3-seed CPU rehearsal (`results/dt_then_rl.md`): held-out toy reward **`0.4268 -> 0.6383`**, 348,469 deleted weights held at zero. (3) KAS V2 staged wrapper log (`jobs/2026-11-26-dt-then-rl-staged.log`): 3 scripted updates, 283 deleted entries at zero. | `results/small_rl.md`, `results/dt_then_rl.md` |
| **Team 8 RL metrics feed** | Canonical `rl_feed.jsonl` emitted by `rl-loop/metrics_feed.py` (verified against Team 8 ClickHouse loader in `test_lab5_team8_and_muon_resume.py`): Team 8 `metric_list_v1.yaml` names (`train_reward`, `reward_per_env`, `entropy`, `mismatch_k3`, `mismatch_abs_logratio`, `gradient_norm`) + Team 10 fields (`step`, `heldout_reward`, `heldout_reward_quant`, `mixed_group_frac`, `rollout_tok_s`, `idle_s`, `optim_step_s`, `optim_step_share`, `step_s`, `kl`, `peak_vram_gb`, `quant_scheme`, `quant_refresh_s`, `router_checksum_ok`). | `rl-loop/train.py`, `rl-loop/metrics_feed.py` -> **Team 8** |

---

## 4. Forgetting vs Learning Separation (Design Task 5)

To separate genuine task learning from catastrophic forgetting, Team 10 enforces a **two-signal gate** (`sft/tests/forgetting.py`):
1. **Pre-training retention (Team 10):** Held-out bits per byte (`heldout_v1`, 15 slices including English, Code, and 10 Indic languages) measured in Team 9's exact `bfloat16` autocast rule (`capstone/forget_bpb_kept.py --dtype auto`). Failure threshold: `delta_bpb > +0.05` (`±0.01` flagged at limit).
2. **Firewalled general capability (Team 9):** Team 9's watcher scores base vs post-trained checkpoints on `ARC-Challenge` (500) and `HellaSwag` (400) in `bfloat16`, handed through `capstone/watcher_rows_to_report.py` (`primary: true` `acc_norm`, scaled to `[0, 1]`, checkpoint SHA-256 verified). Failure threshold: drop exceeding `max(2 * combined_stderr, 0.01)`.
3. **Task learning signal:** Measured separately on held-out SFT eval NLL, chat-format validity, closed-turn rate, and held-out verifiable RL pass rate (strictly firewalled from training pools).

---

## 5. Waste Elimination & Compute Discipline (Design Task 6 + Lab 5 Rules)

- **Share base weights across arms:** `capstone/dryrun2_dt_compare.py` measures base-model eval/forgetting **once** (`--no-before` on LoRA and DT) and reads one immutable base checkpoint across all three arms.
- **Cache rollouts & never rerun unchanged arms:** `rl-loop/train.py` saves step-level `rl_state/` checkpoints (and preserves `rl_state/` if final weight export fails so a rerun resumes without repeating training or rollouts); SFT/RL arms write independent `out/sft_<arm>/` folders keyed by input SHA-256 manifests and skip lists.
- **Rate, memory, idle & optimizer reporting:** Every run logs `tokens/s`, peak GPU memory, `optim_step_share`, and phase-synced wall times (`rollout`, `reward`, `old_logprobs`, `train`, `idle`).

---

## 6. Cross-Team Connections & What Is Missing

| Interface | Partner | Format / Check | Current Status & Gaps |
|---|---|---|---|
| Data requests -> Candidate SFT/RL data | Teams 1 & 2 | `docs/data_request_teams1_2_v1.md` -> `parquet`, `pack_table`, F2 | Team 1 `#914` merged (30 Nov) and integrated (`sft_non_indic_freeze_v1.md` in `#1022`); Team 2 `#938` (`hi`), `#1038`, `#1039` (`te..pa,+as`), and G10 `#1040`/`#1063` merged (`sft/convert.py` drops `templated_indic_sentiment`/`paraphrase`, `41,261` human `aya_dataset` across 10 langs, native long docs on the corpus-v1 shards (`#1094`, `3d506002`): `2,042` documents of 8k–32k tokens across the 10 langs / `3,054` incl. `sa` (`42.4M` tokens), plus `317` over 32k; they replace the `sample-v0` `249` / `485`). Hindi F2 `#932` merged (30 Nov, Team 2 reader OK in the PR). **Missing:** `OCR-2` `#565` question rebuild, `xlam-60k` gated staging, `te` F1/F6 & RL templates for `kn..as` |
| Special-token confirmation | Team 3 | `release/SPECIAL_TOKENS.md`, `e6b93a93...` | **Merged on `upstream/main` (`#873` Option (a))** and synced in `special-tokens/special_tokens_v1.md` |
| Quantized rollout policy | Team 12 | `vLLM W8A16` / `Q8_0` copy + agreement & KL report (`#894`, `#908`, `#965`, `#889`, `#964`, `#987`) | **Merged (`#894`, `#908`, `#965`, `#889`, `#964`, `#987`); `Soma_Dataset/` (`w8a16/` `3.219 GB`) verified `12/12` & loaded on a 16 GB consumer CUDA GPU:** **`vLLM W8A16` (`k3=0.0012`, `0.80%` outside, `0%` steps `> 0.05`) locked for batched GPU and `llama.cpp Q8_0` (`0.0071`/`0.0018`, `0%` steps `> 0.05`) for single-stream GGUF**; `vLLM W4A16` (`0.1186`) dropped. Team 12's `handoff/{manifest.sha256,MANIFEST_NOTE.md}` landed on `main` in `#987` (30 Nov). **Missing:** none on the Team 12 side for the rollout copy |
| Mini-benchmark & held-out sets | Team 9 | `train.rollout_check` (`rl-loop/rollout_check.py`), `eval_mini_v1` | **`#929` merged** (`test_rollout_check.py` `23/23` pass unskipped); `HAWP` passed v2 & v3 decontam (`#909`, `0/2,336`). `#1016` (Team 9's eval-mini job request for the DR2 checkpoints) merged 30 Nov. **Missing:** `#1008` (`rollout_scorer.py`, open), the Tier B watcher rows themselves (they come with the DR2 run), `#1043` Step 2, and CF top-up (`402956d1...`) Step 3 check |
| RL metrics dashboard feed | Team 8 | `rl_feed.jsonl` (`rl-loop/metrics_feed.py`) | Schema locked (`metric_list_v1.yaml` + Team 10 additions, verified by `test_lab5_team8_and_muon_resume.py`). **Missing:** live GPU RL metrics stream |
| Plan & licences for model card | Team 11 | `post_training_plan_v1.md`, `licences/licence_table.md` | Delivered (`#878`, `saitej123/era-v5-lab#179`, `saitej123/era-v5-lab#183`, `saitej123/era-v5-lab#189`, `#1022`, `#1063`); TSAI 28 Nov Rule #1 confirmed NC/ND/unstated licences allowed. **Missing:** TSAI rulings on the `needs TSAI decision` rows from `#1039` (merged 30 Nov) & final short-rehearsal / dry run 2 numbers |
| Dry run 2 GPU execution & short rehearsal | TSAI | `jobs/2026-11-28-g10-dryrun2-staging-recipe.md` | TSAI 30 Nov update: run short end-to-end SFT + DT-then-RL rehearsal on small public `Qwen2.5-0.5B`/`1.5B` or V4 checkpoint by Tue 1 Dec midnight IST (Team 10 executing); full `dryrun2-1234` awaits TSAI staging + Docker fix |

---

## 7. Open Cross-Team Dependencies & Action Requests (30 Nov)

| Partner | Open Dependency | Action Requested |
|---|---|---|
| **Team 1 (Data A)** | `OpenCodeReasoning-2` `#565` question rebuild; `Salesforce/xlam-function-calling-60k` Hub gated-access staging; `#1074` (open: RL code pool `3,199` trained, at least `301` short of `3,500`). `#914` and `#1068` (full `xlam-60k` F2 profile) merged 30 Nov | **TSAI ruled `xLAM-function-calling-60k` allowed (29 Nov)**; non-Indic SFT freeze (`docs/sft_non_indic_freeze_v1.md`) merged in `#1022`; drop the `8,504` overlap `doc_id`s from RL if `Nemotron-SFT-Math-v4` is staged in SFT. |
| **Team 2 (Data B)** | Hindi `F4`/`F5` RL templates; `te` F1/F6 & RL templates for `kn, mr, gu, ml, or, pa` (Marathi mechanics draft in `#1065`, open). `#1039` (fetch/count scripts + licence column) and `#932` (`hi_f2_words_to_digits`) merged 30 Nov | Deliver `te` F1/F6 + missing RL templates/readers (native Marathi writer/reviewer for `#1065`). |
| **Team 8 (Monitoring)** | Live GPU RL feed confirmation (`rl-loop/metrics_feed.py`) | Confirm ingestion of G10's added fields in `rl_feed.jsonl` (`metric_list_v1.yaml` core fields already verified against `clickhouse/load_jsonl.py`). |
| **Team 9 (Evaluation)** | `#1008` (`rollout_scorer.py`, open), Tier B rows on DR2 (job request `#1016` merged 30 Nov; rows come with the run), `#1043` Step 2 (`templated_indic_sentiment`/`paraphrase` + news subsets), and CF top-up (`402956d1...`) Step 3 check | Merge `#1008`, run `#1043` Step 2, and check TSAI-stored `402956d1...` CF pool (`0 flagged`) before training. |
| **Team 12 (Quantization)** | None open for the rollout copy: `teams/12-quantization/rollout/handoff/{manifest.sha256,MANIFEST_NOTE.md}` merged in `#987` (30 Nov); `Soma_Dataset/` verified `12/12` & `3.219 GB` CUDA OK | None. |
| **TSAI** | CF top-up (`402956d1...`) Step 2 storage; `#875` `optim.py:78` fix; `#1039` licence rulings (`indic-align WikiHow`, `Indic_ShareLlama/Wiki_*`, `Updesh_beta`, `OdiaGenAI`, `axomai`, `MultiNativQA`, `AssameseQA`, Indic translationese); `dryrun2-1234` staging | Store `402956d1...` (`jobs/2026-11-29-rl-code-topup-cf-v1.md`, replacing 29 Nov `ee7140b0...`) and rule on open `#1039` / `needs TSAI decision` rows. |
