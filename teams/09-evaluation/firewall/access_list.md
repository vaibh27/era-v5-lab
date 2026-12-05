# Eval access list

Who may read the eval folder, as defined in [eval_firewall.md](eval_firewall.md), section 2. Last updated Mon 30 Nov 2026.

This list is a record, not a lock. It sets no permission. On the lab compute, TSAI places eval files only for an
approved Team 9 job (`eval_firewall.md`, section 3, rule 4). Everyone listed follows the handling rules in section 4 of
that file.

GitHub handles only: the repo is public, and a person is named only after they sign the consent form. A row with no
handle yet gives the team and `handle to confirm`. `to confirm` means the entry could not be confirmed from the repo or
the G9 group yet. Never add emails or keys here.

## 1. Standing access

| Handle | Role | From | Until | Also works on |
|---|---|---|---|---|
| `theschoolofai` | TSAI, runs approved jobs | 24 Oct | open | not applicable |
| `rahulni` | Team 9 lead | 24 Oct | open | Team 3 (week 2), Team 5 (week 3) |
| `Anusha-raju` | Core member | 24 Oct | open | to confirm |
| `maheshsv` | Core member | 24 Oct | open | Team 1 (week 2) |
| `Nisarg189` | Core member (role A) | 24 Oct | open | to confirm |
| `raghavTayal` | Core member (role C) | 24 Oct | open | to confirm |
| `Sagar063` | Core member | 24 Oct | open | to confirm |
| Team 9, handle to confirm | Core member | 24 Oct | open | to confirm |
| `shishir13` | Core member (role D) | 24 Oct | open | Team 12 (#259) |

## 2. Week-2 rotators: one benchmark, time-limited

Task: run one benchmark on one open model and add a row to `results/rotation_checks.md`.

Rotators count as Team 9 for that one benchmark, from 1 Nov until the row merges, and at the latest Sat 14 Nov
(`eval_firewall.md`, section 7, point 4). No `--log-samples`. After the row merges, delete the items and caches and add
the date here.

| Handle | From team | Benchmark (model) | Status on 4 Nov | Ended |
|---|---|---|---|---|
| `sandeepkunkunuru` | Team 8 lead | BBH (Qwen2.5-1.5B) | Row merged, #199; deletion confirmed in G9 on 19 Nov | 11 Nov |
| `sureshmantha` | Team 7 lead | MuSR (Qwen2.5-0.5B) | Row merged, #251; deletion to confirm | 3 Nov |
| `udisinghania` | Team 5 | ARC-Challenge (Qwen2.5-1.5B) | Row merged, #303; deletion confirmed in G9 on 10 Nov | 10 Nov |
| `shank343` | Team 6 | BBH (llama-3.2-3b) | Row merged, #290; deletion confirmed in G9 on 5 Nov | 4 Nov |
| `millermuttu` | Team 7 | BBH (gemma-2-2b) | Row merged, #279; deletion confirmed in G9 on 14 Nov; results.json not kept | 11 Nov |
| `saitej123` | Team 10 lead | MMLU-Pro (Qwen2.5-1.5B) | Row merged, #271; deletion confirmed in G9 on 18 Nov | 4 Nov |
| `arunnayan` | to confirm | to confirm | to confirm | |
| `tejaswivinnakota` (to confirm) | to confirm | to confirm | to confirm | |
| `vedang-patel-10` | Team 5 | MuSR (llama-3.2-3b) | Row merged, #389; deletion confirmed in G9 on 12 Nov | 12 Nov |

## 2b. Lab 5 rotators (28 Nov to 2 Dec)

Tasks from the Team 9 lead's owner list of 28 Nov that read eval files. As in section 2: scoring only, no
`--log-samples`; after the task's PR merges, delete the items and caches and add the date here.

| Handle | From team | Task | Benchmarks (models) | Status | Ended |
|---|---|---|---|---|---|
| `sourav-dhar` | Team 1 (Data A); also Team 12 (section 4) | Lead addition 7, peer table (`peer_table/`) | eval_lab_v1 Tier A and B (MMLU, MILU, ARC-C, HellaSwag, MMLU-Pro, Belebele), plus full MMLU, ARC-Easy, ARC-Challenge, HellaSwag and PIQA where a published setting can be matched (Qwen3-30B-A3B-Base, Sarvam-30B, SmolLM3-3B-Base, sarvam-1, the dry run 2 checkpoint) | Accepted by the Team 9 lead on 28 Nov under TSAI's conditions on #895 (no Data A fingerprint or F2 work for the rest of the week). Kaggle only, never on the machine that holds corpus data; per-item rows hold only task, doc_id, filter and metric; no item text in any Data A work (`eval_firewall.md`, section 4, rule 5); row merged, #1131; deletion confirmed in G9 on 1 Dec | 1 Dec |
| `SomaKorada07` | Team 12 | TSAI's 30 Nov end-to-end task, one checkpoint from download to packaged files: GGUF scoring (#1081) | Full MMLU (14,042 items) and ARC-Challenge (1,172 items) on Qwen2.5-Coder-1.5B at bf16, Q8_0, Q6_K, Q5_K_M and Q4_K_M, real run on 30 Nov (06:31 to 10:13 UTC); the smoke run before it also read 20 items per task of MMLU (per subject), ARC-Challenge and Belebele (kan, hin, tel, tam, ben). Through `teams/12-quantization/eval_wide/` (lm-evaluation-harness 0.4.13), scoring only | Requested in TSAI's review of #1081 on 30 Nov. Kaggle only, never on the machine that holds corpus data; the committed per-item files hold document ids and correct/incorrect only, no item text. The items and caches existed only inside the Kaggle sessions. Those sessions were stopped on 30 Nov, and the downloaded zips were deleted on 30 Nov. The unzipped result files kept for the PRs hold document ids and correct/incorrect only, and the kept logs contain no item text (checked by searching them for question and choice markers) | Ended 30 Nov 2026 (sessions stopped, downloaded zips deleted). A later read needs a new row |

## 3. Week-3 rotators: no access needed

Task, from 15 Nov: run the decontamination check on 2 shards. That needs the fingerprints and the shards, not eval
files, so these rotators do not download any benchmark for this task.

| Handle |
|---|
| `avnishbm` |
| `dhruv369` |
| `rajiviyer` |
| `ranjani-cse` |
| `sourav-dhar` |
| `truesrini` |
| `tanmays369` |
| `TEJASKUMAR-REDDY-J` |
| `vedapragna-cs` (not in the G9 group; no shards assigned) |
| `patilvijay23` |

## 4. Accepted reads outside Team 9

TSAI accepted the first three on 4 Nov and the Codeforces read on 21 Nov. They are recorded here so that the list matches what happens.

| Who | What they read | Where it shows | Decision |
|---|---|---|---|
| Team 12: `s9k96`, `SreekanthZipsy`, `therahulbhati` | Eval-mini items, for quantized formats | `teams/12-quantization/eval_mini/README.md`, #219 | Named exception under section 4 of `eval_firewall.md` (section 7, point 2) |
| Rotators and others on Team 12 runs: `TharunSivamani`, `ranjani-cse`, `shishir13` | Eval-mini items | #236, #259 and `TharunSivamani`'s rotation PRs | Same |
| Team 12 rotator: `sourav-dhar`, also Team 1 (Data A) | Wide-pass items (MMLU, ARC-C, Belebele, MILU), for the Q6_K and Q5_K_M runs the Team 12 lead assigned on 26 Nov | `teams/12-quantization/eval_wide/`, #830; runs in #840, #843, #844 | Same as the row above. Accepted by the Team 9 lead on 26 Nov. Kaggle only, never on the machine that holds corpus data; no item text in any Data A work (section 4, rule 5). Ended 30 Nov 2026: TSAI confirmed in G9 that no further scoring is needed; the seven Kaggle scoring notebooks and the downloaded logs and outputs are deleted (no items were stored outside the Kaggle sessions) |
| Whoever runs Team 3's scripts | FLORES-200, HumanEval, MBPP; also GSM8K's train split, which the fingerprints do not cover | `teams/03-tokenizer/harness/run_harness.py`, `teams/03-tokenizer/train/fetch_heldout.py` | Allowed as measuring reads (`eval_firewall.md`, section 7, point 3) |
| Team 10's OCR-2 pack job, run by TSAI | `open-r1/codeforces` @ `fbe3f6e9`, test split only, to build the protected-family index; matching training problems are removed. No scoring | `teams/10-post-training/jobs/2026-11-17-ocr2-pack-v1-p1536.md` (#565); the older C3 record `2026-11-16-ocr2-pack-v1-c3.md` (#524) | Decontamination read, accepted by TSAI on 21 Nov (G9) |
| Team 1 (Data A), H3 owner: `aneeshads` | FLORES-200 (FLORES+, `openlanguagedata/flores_plus` @ `e707e62e`; CC-BY-SA-4.0, gated: terms accepted on its Hugging Face page with the H3 owner's account on 23 Nov, before the download at 06:12 IST). Only the devtest split, in eng_Latn, hin_Deva, san_Deva and ory_Orya (4 files, sha256 as in `fingerprints/v1/flores200/MANIFEST.json`), downloaded on 23 Nov, as known translations for the H3 harm check's planted cases (p1, p3) and E5d's FLORES+ test sheets. The dev split was never downloaded or used. On own machine, from 23 Nov | `teams/01-data-a/dedup/README_h3.md` ("E5d reader sheets", "Harm check with planted cases", "FLORES+"), `run_h3_harm.sh` and `h3_e5d_flores.py` (#816, #1044); `h3_flores_check.py` (#1044) and its allow-list `h3_flores_allow.csv`; #1027 | Added on 30 Nov, after the use (section 6, rule 1); for the Team 9 lead to review. FLORES+, its HF cache and every output that holds its text are in their own folder, away from the Data A corpus samples (section 4, rule 4); no Data A script reads FLORES+ from the repo or a folder next to it. `h3_flores_check.py` fails if any FLORES+ text (dev or devtest, by G9's fingerprints) is found in an H3 input. Committed outputs hold IDs and counts only. No person read the test sheets. On 24 Nov, two of them (sa-en reader 1, sa-hi reader 1) were shown to an AI coding assistant while testing the reader viewer; TSAI allowed this for a public benchmark on 30 Nov (never for a private held-out set). TSAI's ruling on the check's three hits (30 Nov, #1044): `5e57e2defd59212e` (en-dclm), `eeaa4172ab3909a5` (en-fineweb-edu) and `f03533d93252235a` (en-nemotroncc), source wiki pages of FLORES English sentences that G9 rated "translation-source", are to be removed from the training inputs through the corpus-v2 skip list (proposed in #1058) and are allowed only in the H3 check (`teams/01-data-a/dedup/h3_flores_allow.csv`). Ended on 30 Nov, when #1027 merged: the files, their HF cache and every output that holds FLORES+ text were deleted that day |
| Team 10 (Post-training): `f20201351h-maker` | MBPP (`google-research-datasets/mbpp`), for public-model RL method studies on `Qwen2.5-Coder-0.5B` (L4 GPU runs, 29–30 Nov 2026). RL training pool: train and validation splits in both studies (30 Nov: 439 problems from `full`). Held-out scoring: 256 test-split problems in each study (30 Nov: confirmed by the study's author from the run's split file). No MBPP item enters any lab data pool, chat template, or SFT/RL training set for the capstone model, and no MBPP text, tests, or completions are committed | `teams/10-post-training/results/rl_objective_mbpp_20261129.md` and `teams/10-post-training/results/quant_rollout_tis_mbpp_20261130.md` (#1072) | Added on 30 Nov, after the use (section 6, rule 1); for the Team 9 lead to review. On 30 Nov (#1072 review) TSAI allowed public-model method studies on MBPP under four conditions: (a) train only on MBPP's train split and score only on its test split; (b) listed here with both notes named; (c) no MBPP item enters any lab data pool, template, or SFT/RL set for our model; (d) each note says at the top that it is a public-model method study with no claim about our model. Both studies ran before that ruling with training pools that go outside the train split, so they do not meet (a) as written; how to treat them is for TSAI. No new MBPP studies run until this row merges |
| Team 10 (Post-training): `f20201351h-maker` (and `RaviNaik` as the Team 10 second-member reproducer for TSAI's 2 Dec OLMoE verification) | MBPP (`google-research-datasets/mbpp` `full` @ `4bb6404f`), for a separate 1 Dec 2026 post-`#1072` set of public-model RL method studies on `allenai/OLMoE-1B-7B-0125-Instruct` @ `b89a7c4b` and `Qwen/Qwen2.5-Coder-0.5B-Instruct` @ `057f5980` (24 GB cloud GPU runs, distinct from the 29-30 Nov train+validation runs in the row above, which merged in `#1072`), plus the second-member reproduction requested by TSAI on 2 Dec. RL training pool for this 1 Dec set: official `train` split only (374 problems in Study 7, 350 after filtering in Study 6C; 0 validation items, 0 test items). Held-out scoring: 256 `test`-split problems only. No MBPP item enters any lab data pool, chat template, or SFT/RL training set for the capstone model, and no MBPP text, tests, or completions are committed | `teams/10-post-training/results/moe_rl_olmoe_study7_20261201.md`, `teams/10-post-training/results/quant_rollout_w8a16_study6c_20261201.md`, and `teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py` (held out of `#1228` pending this row) | Added on 2 Dec 2026 after the 1 Dec runs (section 6, rule 1), separate from the 29-30 Nov pre-ruling train+validation row above (`#1072` merged 30 Nov); confirmed by the Team 9 lead on #1230 (3 Dec). Meets `#1072` conditions (a)-(d) for this 1 Dec set: (a) official train split only (0 validation, 0 test) for RL training and test split only for held-out scoring; (b) both notes and the reproduction script named here; (c) zero MBPP admission into any capstone dataset, template, or model; (d) both notes open with the public-model scope banner making no claim about the capstone model at the production scale TSAI sets. The two notes and reproduction script wait for this row to merge before being submitted upstream after `#1228` |
| Team 10 (Post-training): `f20201351h-maker` | [Team 10 reports in #1368](https://github.com/theschoolofai/era-v5-lab/pull/1368). MBPP full, revision `4bb6404f`, on public models. Study 8 compared five RL stabilization recipes on `allenai/OLMoE-1B-7B-0125-Instruct` @ `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`. Study 10 tested quantized rollout weights and expert-route replay on OLMoE. Both multi-step runs used a pool of 374 official train problems (0 validation items, 0 test items) and scored 256 test problems, four draws each. Study 10's fixed-weight diagnostic used 24 train prompts. Study 11 tested transfer to `Qwen/Qwen1.5-MoE-A2.7B-Chat` @ `ec052fda178e241c7c443468d2fa1db6618996be` and `Qwen/Qwen3-30B-A3B` @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` at fixed weights using 24 train prompts per model, eight draws per prompt, zero test items. No MBPP items entered a capstone data pool, template or training set. | [#1368](https://github.com/theschoolofai/era-v5-lab/pull/1368) reports under `teams/10-post-training/results/`: `moe_rl_olmoe_study8_r3_cispo_20261202.md`, `quant_moe_r3_study10_20261202.md`, `moe_quant_transfer_study11_20261202.md` | Recorded 4 Dec after the 2 Dec runs. Team 9 confirmed the scope on #1358. Future benchmark use will be recorded before execution. |

## 5. Everyone else

No access. Apart from section 4, any other student, and any job other than an approved Team 9 job, does not read the
eval folder. Everyone may read the fingerprints, scores and benchmark names, which are public.

## 6. How to change this list

1. Add your row by PR **before** you download an eval file. One change per PR.
2. The Team 9 lead reviews it. TSAI approves the lead's own changes.
3. When access ends, add the date by PR. Do not delete the row, because the list is the record of who held the files.
