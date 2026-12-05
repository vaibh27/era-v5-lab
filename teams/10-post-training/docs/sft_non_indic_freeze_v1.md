# Team 10 Non-Indic SFT Subset & Weight Freeze (v1, Lab 5)

Freeze specification for **Team 1 (Data A)** (`#914` follow-up) covering the **non-Indic 85% share** of Stage 1 Instruction SFT (`15%` Indic remains coordinated with Team 2 Data B per `docs/data_request_teams1_2_v1.md`). All paths under `teams/10-post-training/`.

---

## 1. Frozen Area Weights & Target Budgets

| # | Area | Share | Target Kept Rows | Target Kept Tokens (`p1536`) | Target Subsets (Pinned Revisions from `#914` & `licences/licence_table.md`) |
|---|---|---:|---:|---:|---|
| 1 | **Code** | **35%** | ~450k–600k | ~2.5B | `nvidia/OpenCodeReasoning-2` @ `eadf5359` (python+cpp `pass_rate=1.0` via `#565` rebuild, **holding the `69,690` `open-r1/codeforces` rows** per 14 Nov ruling), `nvidia/Nemotron-SFT-OpenCode-v1` @ `556d5237`, `open-r1/codeforces-cots` (`solutions_decontaminated` @ `39ac85c1`), `bigcode/commitpackft` @ `fc56fe33`, plus capped short-turn slice from `nvidia/OpenCodeInstruct` @ `8f3ba5ba` |
| 2 | **Agentic (SWE & Terminal)** | **25%** | ~120k–250k | ~1.5B | `nvidia/SWE-Zero-openhands-trajectories` @ `7b3cd106`, `nvidia/Nemotron-Cascade-SFT-SWE` @ `b4ef73ff`, `nvidia/Nemotron-Terminal-Corpus` @ `67a3e039`, and `nebius/SWE-rebench-openhands-trajectories` @ `35455389` (subject to `<= 32,768` admission cap; deduped by instance ID) |
| 3 | **Tool Calling** | **15%** | ~150k–300k | ~0.8B | `Salesforce/xlam-function-calling-60k` (**TSAI 29 Nov ruling:** allowed & kept in required v1 list; `"mixed generators: Mixtral and DeepSeek-V2-Chat, no per-row column"`), `nvidia/Nemotron-Agentic-v1` @ `650d5909` (`tool_calling` + `interactive_agent`), `nvidia/Nemotron-SFT-Agentic-v2` @ `7c804833` (`tool_calling` split only) |
| 4 | **Math & General** | **10%** *(or `7%` if TSAI allocates `3%` Safety)* | ~200k–400k | ~0.6B | `open-thoughts/OpenThoughts3-1.2M` @ `61bcf9d4` (subset capped `<= 32,768`), `nvidia/Nemotron-Science-v1` @ `82e1af46` (RQA + MCQ), `nvidia/Nemotron-SFT-Math-v4` @ `84d42ad0` (triggers Stage 2 RL drop of `8,504` overlapping `doc_id`s `2ae9b359...`), `databricks/databricks-dolly-15k` @ `bdd27f4d` (`1k` effort anchor), `OpenAssistant/oasst2` @ `179dd21f` (`13,159` train convos minus the `11` v2/v3 flagged convos in `#914` §3.1) |
| 5 | **Long Context (`8k–32k`)** | Included across 1–4 | >= 50k | — | Satisfied organically across `OpenThoughts3`, `OpenCodeReasoning-2`, `Nemotron-SFT-OpenCode-v1`, `Nemotron-Terminal-Corpus`, `SWE-Zero`, `Nemotron-Cascade-SFT-SWE` (`#914` §4) |

---

## 2. Mandatory Exclusion, Cleaning & Acceptance Rules

1. **Explicitly excluded from v1 SFT:**
   - `nvidia/Nemotron-SFT-Competitive-Programming-v2` (`excluded`: unknown generator).
   - `open-r1/codeforces` `69,690` train rows inside `OpenCodeReasoning-2` (held per TSAI 14 Nov ruling; `train` went through 25 states in Feb–May 2025).
   - `8,504` (`1,877` exact-number) `rl-math-omr-aops-v1` problems matching `Nemotron-SFT-Math-v4` (`rl_math_pool_v1_sft_math_v4_overlap.json`, sha256 `2ae9b359...`) are flagged for **Stage 2 RL drop** whenever `Nemotron-SFT-Math-v4` is included in Stage 1 SFT. The rule is in `rl-data/sft_overlap_drop.py` (tests in `rl-data/test_sft_overlap_drop.py`): it reads Team 1's list in place, pinned by sha256, drops the listed `doc_id`s only when `sft-math-nemotron-sft-math-v4` is among the SFT sets it is given, and stops on a missing or changed list. It is not yet called by an RL staging job: the staging step for the math pool must call it before any RL run on that pool.
   - `sft-oasst2`: drop the `11` conversations flagged by Team 9 v2/v3 (`#914` §3.1, `evidence/oasst2_v3_check.json`; rechecked on the merged v3 in `#1204`).
   - `sft-salesforce-xlam-60k`: drop the `184` rows flagged on v3 (`#1068`, `evidence/xlam_v3_check.json`; rechecked in `#1204`).
   - Both lists are applied in `sft/convert.py` (`TEAM1_V3_DROP`): each listed row is counted and skipped with the reason "row on Team 1's v3 drop list (#1204)", and a missing or changed list file stops the conversion. Every staged pool is then checked again with Team 9's `decontam_check.py` on v3.2 (`6d579bdf…`) and goes to training only with 0 flags.
   - Tool-calling overlap: apply `eval/api_bank_overlap.py` / API-Bank mask (`sft/decontam_report.md`).
2. **Sequence-length & packing rule (`sft/max_sequence_tokens_proposal.md`):**
   - Whole-sample admission cap **`<= 32,768` frozen `p1536` tokens** (`tokenizer.json` sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`). Drop whole samples over `32,768` (never truncate mid-answer).
   - Assistant-only loss mask (`1` on `assistant` turns + `<|im_end|>`, `0` on `system`/`user`/`tool`).
3. **Held-out split (`sft/ocr2_policy.json`):**
   - `2%` family-key held-out split (`heldout_eval_v1`, `sha256(salt + family_sha256)`), never mixed into training shards.
4. **Cleaning & decontamination contract (`28 Nov` TSAI rules):**
   - Unicode **NFC only**; never NFKC; preserve `ZWJ` (`U+200D`) and `ZWNJ` (`U+200C`); strip `U+200B`, `U+FEFF`, and upstream ghost markers (`[INST]`, `[/INST]`, `<think>`, `### Assistant:`).
   - Run formal `decontam_check.py` (pinned v2 `2826a3b8...`, plus v3 delta once Team 9 `#909` merges) and `canary_scan.py` on every staged `.parquet`, requiring **0 flagged / 0 canary** and a `pack_table` row recording source revision, licence, generator model + generator licence, row/token counts, and SHA-256.
