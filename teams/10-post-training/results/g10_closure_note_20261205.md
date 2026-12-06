# Team 10 (Post-training): closure note, Sat 5 Dec 2026

Where every Team 10 item for the production tracker stands on the morning of the 5 Dec briefing: TSAI's closure list of
4 Dec, the production-readiness tasks R1 to R3, and the G10 work behind them. Each row cites the PR or file that is its
evidence. Public text names teams only.

## 1. TSAI closure list (4 Dec, 19:20 IST)

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Post-training data plan: SFT, RL prompt pools and mini benchmarks as separate shard sets, same shard format, separate manifests (due Sat 12:00) | **Done** | #1394 (the plan), #1407 (the three storage prefixes and who may read them), #1425 (restricted and NVIDIA-derived data stay out of the shared SFT prefix); Team 9's plan names the lanes (#1428) |
| 2 | The one-command run on the final model files, with a test of the prompt lengths (due Sat 18:00) | **Ready; run after the briefing** | `eval/r1_production_run.py` (#1376): checks the config's context against the run's `block_size` and the tokenizer and KE2 table against its hashes, then resolver, probe, adapter, Stage B, Stage C, report. `capstone/rl_job_v1.py` measures RL prompt lengths in the serving template environment (#1376). The run on the final files needs those files and their config |
| 3 | Malayalam: one native reader, or none (due Fri 22:00) | **Answered (late)**; TSAI decides | Data B's one Malayalam reader also wrote the templates, and there is no second reader. The 6 templates come into main with this PR (`rl/indic/templates/drafts/ml_templates_draft.yaml`), `eligibility: eval` with no `team2_reviewer`, so they fill no benchmark slot |

## 2. Production-readiness tasks (3 Dec)

| Task | Status | Evidence |
|---|---|---|
| R1: post-training benchmark beyond the effort suite (tool, Indic, general, Stage C) | **Done on the stand-in and on `dryrun2-1234`**; the production run follows the briefing | #1290, #1305, #1363, #1376; `results/r1_benchmark_20261203.md` |
| R2: Deletion Tuning tests and logs | **Done** | #1287 |
| R3: chat-template round trip with Team 3 | **Done** | Team 3's #1345 (closed transcripts) and Team 10's #1365 (the RL path: generation prefix, sampled reply, decoded completion, token boundary; and the fix that lets `team5_adapter` render tool-call history) |

## 3. G10 work behind them (merged)

| Work | Result | Evidence |
|---|---|---|
| v3.2 decontamination of the 18 SFT sets (TSAI-6 coverage gate) | 14,482,505 rows in; 19,024 removed (0.13%); 415,593 below the gate kept and logged; 0 canary hits | #1421 (pipeline), #1437 (`sft/decontam_report_v32.md`) |
| Held-out token loss per pack on the sample-1pct validation shards, `dryrun2-1234` | 105,638 tokens; 8.19 nats/token token-weighted; Indic 11.88, at or above a uniform guess (11.78) | #1336, `results/g10_14_heldout_loss_20261204/` (#1363) |
| R1 generation speed on the G5 checkpoint | profile of one cell, cache off and on | #1331 |
| OLMoE MoE RL claims, second-member run | 2 reproduced, 1 and 3 partly, 4 not | #1281, #1324 |
| Public-model MoE studies 8, 10, 11 and their MBPP access rows | notes on main, Team 9 scope confirmed | #1368, #1381, #1358 |
| sample-1pct pack licences | checked against `licences/licence_table.md` | #1350 |
| R1 tool and general slots | the gap of the frozen v1 manifest is superseded by the v2 and v3 manifests | #1351 |
| Indic reader sign-offs | Kannada: all 5 signed (#1306, #1326). Tamil: 3 signed (#1202). Marathi: native reader recorded (#1363, #1380) | as listed |
| Public repository | Team 10 row confirmed; 25 files changed to the hardware type only | #1285, #1305 |

## 4. Still open, with the owning team

| Item | Owner | Waits on |
|---|---|---|
| R1 production run: one v3 rebuild (adds the Kannada and Tamil reviewers, and Hindi if signed), then `r1_production_run.py` at the final config | Team 10 | the final model files and config (5 Dec briefing) |
| Read 100 below-gate documents (TSAI-6 guard; more than 3 real copies goes to TSAI) | Team 10 | the sample from #1437's below-gate logs |
| Marathi: 27 templates to `train`, the 10 benchmark slots stay `eval`, with the manifest rebuild | Team 10 | done together with the R1 rebuild |
| Hindi benchmark slot `hi_f4_compare_choice` reviewer | Team 2 | the Hindi reader's read |
| Telugu v2 templates read | Team 2 | the Telugu reader's read (due Sat 12:00) |
| Malayalam reader | TSAI | the decision on item 3 |
| Independent re-score of the R1 records | Team 10 | not started |
| Is Indic at or above a uniform guess expected on `dryrun2-1234`? | Team 5, Team 4 | their answer |
