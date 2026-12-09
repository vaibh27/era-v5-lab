# Scrub list of the public repository

**Date:** 8 Dec 2026
**Owner of this file:** Release

`public_repo.py --scrub` wrote this list from main `448d0348`. Run it again for the current list.

## What to clean, and how

| Kind | How the list finds it | How to clean it |
|---|---|---|
| A hardware name | The checker. The file stays out until it is clean | Write the hardware type only, such as "a 16 GB GPU" |
| A person's name | Release, by hand, for the files that stay out. A pattern for the files that go in | Write the name of the team, or leave the name out |
| A machine name | A pattern of host and machine names | Write "a machine", or `<host>` |
| An account id or ARN | A pattern of ARNs and account ids, in every file | Write `<account>`. A fake account, such as 000000000000, can stay |
| An IST time stamp | A pattern of times with IST, as in decision notes | Keep the date, and leave out the time and the name |
| A home folder name | The checker | Write a path from the repository root, or `<home>` |

The pattern of a person's name is made of the GitHub logins and full names in the repository itself. They come from the
submissions folders, `CODEOWNERS` and the authors of commits. The patterns of machine names, the names to skip and the
paths to skip are in `scrub_patterns.json`, next to this list. It stays in the lab repository.


Only a hardware name and a held-back file keep a file out today. The other kinds are listed for the owner team to
clean. The checker fails on an access key, a private key, a signed link or an e-mail address, so these stay at 0.

## Run results

A run result is a file in a `logs`, `results`, `evidence` or `benchmarks` folder, a `.log` file, or a `metrics` `.jsonl`
file. The rule:

- A run result goes in as its team left it, as evidence. The checker scans it like every other file.
- Public text quotes a number from it only after TSAI approves the number (style rule 5).
- TSAI can leave out a folder of run results instead. The count below shows the size of each choice.

## By team folder

| Team folder | Hardware names | Names of people | Machine names | Account ids or ARNs | IST time stamps | Home folder names | Run results | Held back, TSAI decides |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01-data-a` | 1 | 78 | 4 | 0 | 5 | 0 | 191 | 0 |
| `02-data-b` | 6 | 60 | 0 | 0 | 10 | 0 | 0 | 0 |
| `03-tokenizer` | 4 | 11 | 2 | 0 | 0 | 0 | 39 | 0 |
| `04-ke2` | 3 | 1 | 0 | 0 | 0 | 0 | 12 | 31 |
| `05-architecture` | 4 | 18 | 0 | 0 | 2 | 0 | 1 | 19 |
| `06-performance` | 5 | 5 | 1 | 0 | 1 | 0 | 0 | 21 |
| `07-infrastructure` | 0 | 12 | 9 | 1 | 0 | 0 | 1 | 0 |
| `08-monitoring` | 6 | 15 | 3 | 0 | 3 | 0 | 3 | 0 |
| `09-evaluation` | 0 | 0 | 0 | 0 | 0 | 0 | 55 | 1 |
| `10-post-training` | 11 | 69 | 1 | 0 | 5 | 0 | 80 | 11 |
| `11-release` | 0 | 8 | 1 | 0 | 2 | 0 | 0 | 0 |
| `12-quantization` | 3 | 0 | 0 | 0 | 0 | 1 | 2 | 5 |
| **All** | 43 | 277 | 21 | 1 | 28 | 1 | 384 | 88 |

Each count is a number of files. The line in the lists below is the first one found, so check the whole file.
Held-back files wait for TSAI's decision, not for a clean-up, so they are only counted here.

## `01-data-a`

| File | What to clean | Line |
|---|---|---:|
| `dedup/README_hash_overlap.md` | a hardware name | 50 |
| `dedup/benchmarks/2026-11-13-speed/before-speed-console.txt` | a machine name | 74 |
| `dedup/benchmarks/2026-11-13-speed/before-speed-report.json` | a machine name | 39 |
| `dedup/benchmarks/2026-11-13-speed/incremental-console.txt` | a machine name | 74 |
| `dedup/benchmarks/2026-11-13-speed/incremental-report.json` | a machine name | 39 |
| `dedup/benchmarks/2026-11-14-dedup-speed/README.md` | a person's name | 3 |
| `dedup/dedup_v1_1_plan.md` | an IST time stamp | 53 |
| `dedup/h3_bge_m3_check_results_v1.md` | a person's name | 6 |
| `dedup/h3_checks/build_known_pairs.py` | a person's name | 10 |
| `dedup/h3_labse_check_results_v1.md` | a person's name | 5 |
| `dedup/licence_status_before_scale_v1.md` | a person's name | 3 |
| `dedup/matrix_confirmation.md` | a person's name | 3 |
| `dedup/results_v1.md` | a person's name | 151 |
| `dedup/tests/test_view_e5d_sheets.py` | a person's name | 51 |
| `harmtest/medicine_conflicts.py` | a person's name | 84 |
| `mix/check/README.md` | a person's name | 3 |
| `mix/check/d6_bootstrap_check.py` | a person's name | 3 |
| `mix/check/d6_check_plan_runs.py` | a person's name | 22 |
| `mix/check/mixes_d6_v1.json` | a person's name | 2 |
| `mix/d6_mix_v1.md` | an IST time stamp | 9 |
| `mix/first_1t_supply_gap.md` | a person's name | 55 |
| `mix/results/d6_v1/analysis/check/prelaunch.md` | an IST time stamp | 3 |
| `pipeline/README.md` | a person's name | 51 |
| `pipeline/assets/review-map.svg` | a person's name | 3 |
| `pipeline/attribution_v1_task.md` | a person's name | 3 |
| `pipeline/reconcile_shards.py` | a person's name | 33 |
| `pipeline/tests/test_apply_dedup.py` | a person's name | 437 |
| `pipeline/tests/test_arrowtools.py` | a person's name | 50 |
| `pipeline/tests/test_ledger.py` | a person's name | 533 |
| `pipeline/tests/test_part_invariants.py` | a person's name | 598 |
| `pipeline/tests/test_reconcile_shards.py` | a person's name | 303 |
| `quality/d7_anneal_v1.md` | a person's name | 6 |
| `rules/registry.html` | a person's name | 55 |
| `rules/registry.json` | a person's name | 6 |
| `shards/tests/test_store_invariants.py` | a person's name | 284 |
| `shards/tests/test_streaming_provenance.py` | a person's name | 552 |
| `spec_v1/README_clean.md` | a person's name | 47 |
| `spec_v1/README_indic.md` | a person's name | 3 |
| `spec_v1/clean.py` | a person's name | 2499 |
| `spec_v1/sheets/decisions_math.md` | a person's name | 10 |
| `spec_v1/sheets/medicine_code.md` | a person's name | 63 |
| `spec_v1/sheets/medicine_english.md` | a person's name | 57 |
| `spec_v1/sheets/medicine_indic.md` | a person's name | 1 |
| `spec_v1/sheets/medicine_indic_retired.md` | a person's name | 9 |
| `spec_v1/sheets/medicine_math.md` | a person's name | 6 |
| `spec_v1/sheets/medicine_sci.md` | a person's name | 5 |
| `spec_v1/sheets/medicine_sci_clash_resolution_and_harm_report.md` | a person's name | 3 |
| `spec_v1/sheets/specv1.md` | a person's name | 45 |
| `spec_v1_1/README.md` | a person's name | 31 |
| `spec_v1_1/build/f1_rule.py` | a person's name | 20 |
| `spec_v1_1/clean.py` | a person's name | 2576 |
| `spec_v1_1/results/cleaner/harm_tests.md` | a person's name | 63 |
| `spec_v1_1/results/reading/findings_all.csv` | a person's name | 2 |
| `spec_v1_1/results/reading/summary.md` | a person's name | 7 |
| `spec_v1_1/results/sheets/summary.md` | a person's name | 3 |
| `spec_v1_1/results/sheets/summary.md` | an IST time stamp | 3 |
| `spec_v1_1/scripts/README.md` | a person's name | 7 |
| `spec_v1_1/scripts/collect_reading_prs.py` | a person's name | 5 |
| `spec_v1_1/sheets/NEW_DISEASES.md` | a person's name | 16 |
| `spec_v1_1/sheets/decisions_english.md` | a person's name | 10 |
| `spec_v1_1/sheets/decisions_math.md` | a person's name | 6 |
| `spec_v1_1/sheets/decisions_math.md` | an IST time stamp | 7 |
| `spec_v1_1/sheets/decisions_sci.md` | a person's name | 7 |
| `spec_v1_1/sheets/medicine_english.md` | a person's name | by hand |
| `spec_v1_1/sheets/medicine_indic.md` | a person's name | 5 |
| `spec_v1_1/sheets/medicine_math.md` | a person's name | 34 |
| `spec_v1_1/sheets/medicine_sci.md` | a person's name | 3 |
| `spec_v1_1/sheets/specv1_1.md` | a person's name | by hand |
| `spec_v1_1/sheets/specv1_1_additions.md` | a person's name | by hand |
| `spec_v1_1/tests/test_clean_regressions.py` | a person's name | 102 |
| `spec_v1_1/tests/test_code_lang_label.py` | a person's name | 4 |
| `spec_v1_1/tests/test_collect_reading_prs.py` | a person's name | 162 |
| `spec_v1_1/tests/test_medicine_english.py` | a person's name | 73 |
| `spec_v1_1/tests/test_medicine_sci.py` | a person's name | 140 |
| `spec_v1_1/tests/test_reading_check.py` | a person's name | 28 |
| `spec_v1_3/README.md` | a person's name | 22 |
| `spec_v1_3/build/f1_rule.py` | a person's name | 20 |
| `spec_v1_3/clean.py` | a person's name | 2579 |
| `spec_v1_3/sheets/specv1_3.md` | a person's name | 801 |
| `spec_v1_3/tests/test_clean_regressions.py` | a person's name | 108 |
| `spec_v1_3/tests/test_medicine_english.py` | a person's name | 77 |
| `spec_v1_3/tests/test_medicine_sci.py` | a person's name | 144 |
| `spec_v1_4/clean.py` | a person's name | 2681 |
| `spec_v1_5/clean.py` | a person's name | 2682 |
| `supply/README.md` | a person's name | 46 |
| `tests/harmtest/test_medicine_conflicts.py` | a person's name | 143 |
| `tests/harmtest/test_medicine_extract.py` | a person's name | 115 |
| `tests/spec_v1/test_clean.py` | a person's name | 517 |

## `02-data-b`

| File | What to clean | Line |
|---|---|---:|
| `audit/bn_marker_words.md` | a person's name | 3 |
| `audit/day_D4_bn.md` | a person's name | 3 |
| `audit/day_D4_kn_r2.md` | a person's name | 3 |
| `audit/day_D4_mr.md` | a person's name | 7 |
| `audit/day_D4_sa.md` | a person's name | 3 |
| `audit/day_D4_sa_r2.md` | a person's name | 3 |
| `audit/day_D4_te.md` | a person's name | 3 |
| `audit/day_D5_bn.md` | a person's name | 3 |
| `audit/day_D5_kn_r2.md` | a person's name | 3 |
| `audit/day_D5_te.md` | a person's name | 3 |
| `audit/day_D6_bn.md` | a person's name | 3 |
| `audit/day_D6_kn_r2.md` | a person's name | 3 |
| `audit/day_D6_te.md` | a person's name | 3 |
| `audit/lang_label_check.md` | a person's name | 11 |
| `audit/lang_label_check.md` | an IST time stamp | 505 |
| `audit/lang_label_config.json` | a person's name | 97 |
| `audit/lang_label_labelled.csv` | a person's name | 2 |
| `audit/rotation_ANkumar-ai.md` | a person's name | by hand |
| `audit/rotation_ANkumar-ai.py` | a person's name | by hand |
| `audit/rotation_AjaySnl.md` | a person's name | by hand |
| `audit/rotation_abinesh1.md` | a person's name | by hand |
| `audit/rotation_rjvim.md` | a person's name | by hand |
| `audit/rotation_uz9ai.md` | a person's name | by hand |
| `audit/rotation_uz9ai.py` | a person's name | by hand |
| `audit/rotation_varshith2000.md` | a person's name | by hand |
| `audit/task0_confusion.csv` | a person's name | 2 |
| `audit/task0_pack_report.csv` | a person's name | 2 |
| `audit/task0_reader_agreement.csv` | a person's name | by hand |
| `audit/task0_reader_labels.csv` | a person's name | by hand |
| `audit/task0_reader_summary.csv` | a person's name | by hand |
| `audit/test_rotation_uz9ai.py` | a person's name | by hand |
| `filters/README.md` | a person's name | 17 |
| `filters/medicine.md` | a person's name | 13 |
| `filters/questions_for_tsai.md` | a person's name | 65 |
| `filters/test_filters.py` | a person's name | 276 |
| `indic_rules/README.md` | a person's name | 18 |
| `indic_rules/README.md` | an IST time stamp | 17 |
| `indic_rules/medicine_indic.md` | a person's name | 17 |
| `indic_rules/rewrites/ind-bn-sangraha-v__pratik-2025__112.md` | a person's name | 1 |
| `indic_rules/rewrites/ind-hi-hplt__gmrammohan15__70.md` | a person's name | 1 |
| `indic_rules/rewrites/ind-hi-hplt__pankajkr23__83.md` | a person's name | 1 |
| `indic_rules/rewrites/ind-mr-sangraha-v__avnishbm__46.md` | a person's name | 1 |
| `indic_rules/rewrites/ind-te-fw2__bedathurihari__58.md` | a person's name | 1 |
| `indic_rules/rules_status.md` | a person's name | 65 |
| `indic_rules/rules_status.md` | an IST time stamp | 5 |
| `mix/ke2_misspell_bn.py` | a person's name | 5 |
| `mix/ke2_misspell_bn_marks_v1.csv` | a person's name | 213 |
| `mix/ke2_misspell_bn_v1.csv` | a person's name | 5 |
| `mix/ke2_misspell_bn_v1.md` | a person's name | 4 |
| `mix/ke2_misspell_bn_v1.md` | an IST time stamp | 17 |
| `mix/ke2_misspell_hi_sa_mr_v1.csv` | a person's name | 2 |
| `mix/ke2_names_bn_checks.py` | a person's name | 4 |
| `mix/ke2_names_bn_v1.csv` | a person's name | 29 |
| `mix/ke2_names_bn_v1.md` | a person's name | 11 |
| `mix/ke2_names_hi_sa_mr_v1.csv` | a person's name | 2 |
| `mix/ke2_names_hi_sa_mr_v1_dropped.tsv` | a person's name | 713 |
| `mix/ke2_names_misspell_hi_sa_mr_v1.md` | a person's name | 7 |
| `mix/ke2_names_ta_v1.csv` | a person's name | 184 |
| `mix/ke2_names_ta_v1.md` | a person's name | 3 |
| `mix/ke2_validate.py` | a person's name | 21 |
| `mix/telugu-tokenizer-experiments/README.md` | a hardware name | 5 |
| `mix/telugu-tokenizer-experiments/exp1/04_train_frozen_hybrid_100m_two_gpus.ipynb` | a hardware name | 8 |
| `mix/telugu-tokenizer-experiments/exp1/OBJECTIVE.txt` | a hardware name | 7 |
| `mix/telugu-tokenizer-experiments/exp1/frozen-vs-hybrid128.json` | a hardware name | 16 |
| `mix/telugu-tokenizer-experiments/exp2/06_train_matched_vemana.ipynb` | a hardware name | 21 |
| `mix/telugu-tokenizer-experiments/exp2/hybrid128-vs-vemana.json` | a hardware name | 15 |
| `mix/test_ke2_misspell_bn.py` | a person's name | 31 |
| `mix/test_ke2_misspell_bn.py` | an IST time stamp | 29 |
| `mix/test_ke2_names_bn.py` | a person's name | 122 |
| `quality/indic_quality_v1.md` | a person's name | 3 |
| `supply/caps_1t_v1.md` | an IST time stamp | 3 |
| `supply/caps_1t_v1.py` | an IST time stamp | 1 |
| `supply/lane_shares_1t_v1.csv` | an IST time stamp | 2 |
| `supply/non_parquet_v1.md` | an IST time stamp | 3 |
| `supply/non_parquet_v1.py` | an IST time stamp | 1 |
| `waste/indic_path_v1.md` | a person's name | 101 |

## `03-tokenizer`

| File | What to clean | Line |
|---|---|---:|
| `jobs/2026-11-02-c3-s0-rebuild.md` | a person's name | 5 |
| `release/tokenizer.json` | a person's name | 1 |
| `results/chat_format_check.md` | a hardware name | 10 |
| `results/design_units.json` | a machine name | 36971 |
| `results/design_units.md` | a machine name | 3 |
| `results/design_units_findings.md` | a person's name | 167 |
| `results/rotation_Nisarg189.json` | a person's name | by hand |
| `results/rotation_Nisarg189.md` | a person's name | by hand |
| `results/rotation_millermuttu.md` | a person's name | by hand |
| `results/speed_crosscheck.json` | a hardware name | 4 |
| `results/speed_v1.json` | a hardware name | 16 |
| `results/speed_v1.md` | a hardware name | 23 |
| `train/c0_v0ids_manifest.json` | a person's name | 224 |
| `train/c1_s0_manifest.json` | a person's name | 14240 |
| `train/c2_s0_manifest.json` | a person's name | 14240 |
| `train/c3_s0_manifest.json` | a person's name | 14240 |
| `train/v1_c1_manifest.json` | a person's name | 263 |

## `04-ke2`

| File | What to clean | Line |
|---|---|---:|
| `src/arch/screen_arch.py` | a hardware name | 19 |
| `src/arch49m/kaggle_screen.sh` | a person's name | 4 |
| `src/build_bf16_codes.py` | a hardware name | 25 |
| `src/margins/build_min_margin.py` | a hardware name | 22 |

## `05-architecture`

| File | What to clean | Line |
|---|---|---:|
| `configs/arms/dryrun2.yaml` | a person's name | 8 |
| `configs/arms/exp1/lr_1e-3.yaml` | a person's name | 5 |
| `configs/arms/exp1/lr_3e-3.yaml` | a person's name | 5 |
| `configs/arms/ke2_units/u49m_p1536_dense.yaml` | a person's name | 1 |
| `configs/arms/ke2_units/u49m_screen.yaml` | a hardware name | 2 |
| `configs/arms/muon_screen/muon_1e-1.yaml` | a person's name | 6 |
| `configs/arms/muon_screen/muon_1e-2.yaml` | a person's name | 6 |
| `configs/arms/muon_screen/muon_1e-3.yaml` | a person's name | 6 |
| `configs/arms/recipe/control.yaml` | a hardware name | 5 |
| `configs/arms/router/router_muon.yaml` | a person's name | 7 |
| `configs/arms/router_balance/guard_row_mask.yaml` | a person's name | 1 |
| `configs/arms/router_balance/zero_guard.yaml` | a person's name | 1 |
| `configs/arms/seq_length/speed_2048.yaml` | a person's name | 8 |
| `configs/config_v0.yaml` | a person's name | 23 |
| `configs/config_v1.yaml` | a person's name | 34 |
| `harness/run_report.py` | a person's name | 16 |
| `harness/week2/MUON_IDLE_GUARD.md` | a hardware name | 29 |
| `harness/week2/optim.py` | a person's name | 15 |
| `harness/week2/test_muon_zero_grad.py` | a person's name | 21 |
| `jobs/evidence/2026-11-15-dryrun1/smoke.md` | a hardware name | 62 |
| `tests/data/switches_off_main.json` | a person's name | 8 |
| `tests/r6_reference_stack.py` | an IST time stamp | 3 |
| `tests/test_r6_lattn_reversible.py` | an IST time stamp | 1 |
| `tests/test_router_balance_arms.py` | a person's name | 5 |

## `06-performance`

| File | What to clean | Line |
|---|---|---:|
| `correctness/rotation_SomaKorada07.py` | a person's name | by hand |
| `correctness/rotation_f20201351h-maker.py` | a person's name | by hand |
| `correctness/rotation_revantg.py` | a person's name | by hand |
| `correctness/rotation_sandeepkunkunuru.py` | a person's name | by hand |
| `correctness/test_bench.py` | a hardware name | 91 |
| `correctness/test_events.py` | a machine name | 30 |
| `correctness/test_metrics.py` | a hardware name | 105 |
| `correctness/test_mfu_method.py` | a hardware name | 189 |
| `correctness/test_mixture_shard_numbering.py` | an IST time stamp | 3 |
| `correctness/test_review_perfkit.py` | a hardware name | 86 |
| `correctness/test_roofline.py` | a hardware name | 86 |
| `jobs/run_dryrun2_muon_ns.py` | a person's name | 4 |

## `07-infrastructure`

| File | What to clean | Line |
|---|---|---:|
| `adr/0001-checkpoint-format-and-commit.md` | a person's name | 229 |
| `adr/0002-job-queue-slurm.md` | a person's name | 155 |
| `adr/0003-node-health-checks.md` | a person's name | 70 |
| `adr/0004-cost-model-and-alerting.md` | a machine name | 16 |
| `adr/README.md` | a person's name | 8 |
| `backup/test_s3_backup_policy.py` | an account id or ARN, a fake account, stays out | 248 |
| `ckpt/ckpt.py` | a person's name | 104 |
| `health/README.md` | a machine name | 173 |
| `health/allreduce_test.py` | a person's name | 14 |
| `health/health_check.py` | a person's name | 148 |
| `health/lab5_procedure.md` | a person's name | 3 |
| `health/results/health_sample_v5.json` | a machine name | 5 |
| `health/thresholds.yaml` | a machine name | 3 |
| `health/thresholds.yaml` | a person's name | 21 |
| `launch/cluster.env.example` | a machine name | 4 |
| `metrics/README.md` | a machine name | 83 |
| `metrics/prices.yaml` | a machine name | 8 |
| `queue/README.md` | a machine name | 95 |
| `slurm/nodes.cloud.conf` | a machine name | 12 |
| `slurm/setup_accounts.sh` | a person's name | 8 |
| `slurm/slurm.conf` | a person's name | 39 |
| `slurm/team_job.sbatch` | a person's name | 8 |

## `08-monitoring`

| File | What to clean | Line |
|---|---|---:|
| `alarms/README.md` | a person's name | 43 |
| `alarms/core_nikshrimali.md` | a person's name | 1 |
| `alarms/notify.py` | an IST time stamp | 369 |
| `alarms/r1_alarms.md` | an IST time stamp | 5 |
| `alarms/r1_rules.py` | an IST time stamp | 1 |
| `alarms/rotation_murthyap63-a11y.md` | a person's name | by hand |
| `alarms/rotation_pratik-2025.md` | a person's name | by hand |
| `alarms/rotation_pyru.md` | a person's name | by hand |
| `alarms/rotation_raghavTayal.md` | a person's name | by hand |
| `alarms/rotation_s9k96.md` | a hardware name | 30 |
| `alarms/rotation_sohamniyogi.md` | a person's name | by hand |
| `alarms/rotation_swatibansal.md` | a person's name | by hand |
| `alarms/test_alert_injection_murthyap63_a11y.py` | a person's name | 199 |
| `alarms/test_alert_injection_nikshrimali.py` | a person's name | 425 |
| `alarms/test_alert_injection_pratik.py` | a person's name | 229 |
| `alarms/test_alert_injection_raghav.py` | a person's name | 177 |
| `alarms/test_alert_injection_s9k96.py` | a person's name | 201 |
| `alarms/test_alert_injection_sohamniyogi.py` | a person's name | 255 |
| `alarms/test_alert_injection_swatibansal.py` | a person's name | 221 |
| `alarms/tests/test_r1_alarms.py` | a machine name | 338 |
| `clickhouse/check_rows.py` | a hardware name | 179 |
| `clickhouse/load_node_logs.py` | a hardware name | 455 |
| `clickhouse/tests/test_clickhouse.py` | a hardware name | 54 |
| `clickhouse/tests/test_load_node_logs.py` | a machine name | 37 |
| `clickhouse/tests/test_run_events.py` | a machine name | 30 |
| `clickhouse/tests/test_shard_composition.py` | a hardware name | 66 |
| `grafana/test_public_dashboard.py` | a hardware name | 226 |

## `10-post-training`

| File | What to clean | Line |
|---|---|---:|
| `capstone/b5_tables.py` | a hardware name | 51 |
| `capstone/kaggle_e2e/push.py` | a hardware name | 1 |
| `capstone/kaggle_e2e/stage.py` | a hardware name | 50 |
| `capstone/rehearsal_20261130/collect.py` | a hardware name | 476 |
| `capstone/test_native_profile.py` | a machine name | 18 |
| `capstone/test_rl_job_v1.py` | a hardware name | 464 |
| `capstone/test_run_folder_from_store.py` | a person's name | 87 |
| `capstone/test_watcher_rows_to_report.py` | a hardware name | 105 |
| `chat-format/chat_format_v0.md` | a person's name | 298 |
| `chat-format/team12_chat_template_handoff.md` | a person's name | 4 |
| `docs/post_training_plan_v1.md` | a hardware name | 44 |
| `dt/READINESS_R2_DT_TEST_LOG.md` | a person's name | 3 |
| `dt/run_ladder.py` | a hardware name | 126 |
| `dt/test_lab5_dt_compat.py` | a person's name | 205 |
| `eval/README.md` | a person's name | 53 |
| `eval/effort_manifest_v3_proposed.json` | a person's name | 2307 |
| `eval/effort_suite.py` | a person's name | 654 |
| `licences/licence_table.md` | a person's name | 259 |
| `rl-loop/config/dr2_matched_compare_template.yaml` | a hardware name | 11 |
| `rl-loop/test_completion_logprobs.py` | a hardware name | 189 |
| `rl/effort_v1.md` | a person's name | 3 |
| `rl/fast_rollouts_v1.md` | a hardware name | 13 |
| `rl/go/README.md` | a person's name | 37 |
| `rl/go/tasks/cidr_contains/task.json` | a person's name | 13 |
| `rl/go/tasks/compare_semver/task.json` | a person's name | 13 |
| `rl/go/tasks/expand_rle/task.json` | a person's name | 13 |
| `rl/go/tasks/lru_trace/task.json` | a person's name | 12 |
| `rl/go/tasks/merge_intervals/task.json` | a person's name | 12 |
| `rl/go/tasks/parse_kv_line/task.json` | a person's name | 13 |
| `rl/go/tasks/parse_roman/task.json` | a person's name | 12 |
| `rl/go/tasks/parse_size/task.json` | a person's name | 13 |
| `rl/go/tasks/split_balanced/task.json` | a person's name | 11 |
| `rl/go/tasks/top_words/task.json` | a person's name | 13 |
| `rl/indic/README.md` | a person's name | 69 |
| `rl/indic/review/mr_review_v1.md` | a person's name | 14 |
| `rl/indic/tasks/bn_largest_choice/task.json` | a person's name | 9 |
| `rl/indic/tasks/hi_mango_count/task.json` | a person's name | 8 |
| `rl/indic/tasks/hi_number_words/task.json` | a person's name | 8 |
| `rl/indic/tasks/hi_weekday_after/task.json` | a person's name | 8 |
| `rl/indic/tasks/ta_class_present/task.json` | a person's name | 8 |
| `rl/indic/tasks/te_passage_who/task.json` | a person's name | 9 |
| `rl/indic/templates/drafts/kn_templates_draft.yaml` | a person's name | 1 |
| `rl/indic/templates/drafts/ml_templates_draft.yaml` | a person's name | 1 |
| `rl/indic/templates/drafts/ta_templates_draft.yaml` | a person's name | 4 |
| `rl/indic/templates/drafts/te_templates_draft.yaml` | a person's name | 2 |
| `rl/indic/templates/drafts/te_templates_v2_draft.yaml` | a person's name | 1 |
| `rl/indic/templates/indic_templates.yaml` | a person's name | 38 |
| `rl/indic/test_generate.py` | a person's name | 30 |
| `rl/indic/test_indic_verifier.py` | a person's name | 298 |
| `rl/indic_prompts_v0.md` | a person's name | 3 |
| `rl/js/README.md` | a person's name | 54 |
| `rl/js/tasks/camel_to_snake/task.json` | a person's name | 7 |
| `rl/jsts/README.md` | a person's name | 53 |
| `rl/reward.py` | a person's name | 66 |
| `rl/tasks/indic_cluster_count/task.json` | a person's name | 7 |
| `rl/tasks/next_business_day/task.json` | a person's name | 7 |
| `rl/tasks/normalize_phone_in/task.json` | a person's name | 7 |
| `rl/tasks/parse_duration/task.json` | a person's name | 7 |
| `rl/tasks/ring_sums/task.json` | a person's name | 7 |
| `rl/tasks/session_split/task.json` | a person's name | 7 |
| `rl/tasks/tool_call/ROBUSTNESS_HANDOFF.md` | a person's name | 5 |
| `rl/tasks/tool_call/order_status/task.json` | a person's name | 7 |
| `rl/tasks/topo_order/task.json` | a person's name | 7 |
| `rl/tasks/transliterate_digits/task.json` | a person's name | 7 |
| `rl/tasks/weighted_median/task.json` | a person's name | 7 |
| `rl/tasks/wrap_text/task.json` | a person's name | 7 |
| `sft/decontam_run.py` | an IST time stamp | 98 |
| `sft/max_sequence_tokens_proposal.md` | a person's name | 3 |
| `sft/ocr2_policy.json` | an IST time stamp | 9 |
| `sft/ocr2_policy_cf_v3.json` | an IST time stamp | 15 |
| `sft/results/ocr2_coverage.md` | a person's name | 428 |
| `sft/results/ocr2_pack_v1_c3_manifest.json` | a person's name | 1783 |
| `sft/results/ocr2_pack_v1_c3_manifest.json` | an IST time stamp | 5 |
| `sft/results/sft_v1_token_records.md` | an IST time stamp | 220 |
| `sft/sft_mix_proposal.md` | a person's name | 213 |
| `sft/tests/gen_indic_v1.py` | a person's name | 22 |
| `sft/tests/gen_safety_v1.py` | a person's name | 22 |
| `sft/tests/gen_toolcall_v1.py` | a person's name | 22 |
| `sft/tests/indic_v1.jsonl` | a person's name | 1 |
| `sft/tests/safety_v1.jsonl` | a person's name | 1 |
| `sft/tests/toolcall_v1.jsonl` | a person's name | 1 |
| `special-tokens/special_tokens_v0.md` | a person's name | 119 |
| `special-tokens/special_tokens_v1.md` | a person's name | 80 |
| `tests/README.md` | a person's name | 59 |
| `tests/test_code_python_chat_format.py` | a person's name | 70 |
| `tests/test_specs.py` | a person's name | 24 |

## `11-release`

| File | What to clean | Line |
|---|---|---:|
| `model_card/model_card_outline.md` | a person's name | 35 |
| `model_card/rotation_Anusha-raju.md` | a person's name | by hand |
| `model_card/rotation_Hemaaaa04.md` | a person's name | by hand |
| `model_card/rotation_SreekanthZipsy.md` | a person's name | by hand |
| `model_card/rotation_adinathauti.md` | a person's name | by hand |
| `model_card/rotation_aneeshads.md` | a person's name | by hand |
| `model_card/rotation_mukund-23.md` | a person's name | by hand |
| `model_card/rotation_pyru_tokenizer.md` | a person's name | by hand |
| `release/public_repo/test_public_repo.py` | a machine name | 193 |
| `release/public_repo/test_public_repo.py` | an IST time stamp | 194 |
| `release/release_checklist.md` | an IST time stamp | 24 |

## `12-quantization`

| File | What to clean | Line |
|---|---|---:|
| `ollama/README.md` | a hardware name | 242 |
| `quantize/parts/README.md` | a hardware name | 75 |
| `quantize/parts/results/kl_olmoe.json` | a hardware name | 2 |
| `scripts/test_chain_gpu.py` | a home folder name | 25 |
