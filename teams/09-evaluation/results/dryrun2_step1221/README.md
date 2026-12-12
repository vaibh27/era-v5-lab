# Dry run 2, step 1,221: Gate A recheck and Tier A/B

Team 9, Lab 5. TSAI (G9, 3 Dec): Team 9 may use the dry run 2 checkpoint "to recheck Gate A (#1171) and fill the open
rows that need a trained model". This folder covers the Gate A recheck and the Tier A/B scores of the trained model
(evidence row L7, our checkpoint's row in the peer table). Step 0 of the same run is in [`../step0_dryrun2`](../step0_dryrun2) (#1249).
A second run on the same files adds rows D6, T2, D2 and L7 ([below](#rows-d6-t2-d2-and-l7-second-run-3-dec)).

**Results:** Gate A recheck **PASS**: Team 9's scorer gives pooled 2.056005 on `heldout_v1`, the trainer logged 2.056087
(−0.000081, limit ±0.001); every group inside its limit, all 15 slices within 0.000205, token and byte counts equal. So `early_quality`
stays **go** on the real weights ([`../go_no_go_holds.md`](../go_no_go_holds.md), "What turns a go into a hold").
Tier A pooled 25.26 on 970 items, at chance, as expected after 8,365,665 real training tokens.
Second run: the rollout scorer gives pooled 2.056088 (+0.000001, **PASS**, row D6). Corpus-v1 validation scores all 33
shards (row T2). Quantization costs at most +0.0014 bpb against the bf16 GGUF; the export itself costs +0.7256 (row D2).

## The checkpoint

TSAI's shared files for run `dryrun2-1234` (1,221 steps, status COMPLETED), checked before any scoring:

| Check | Result |
|---|---|
| `sha256.txt` | `checkpoint.pt` `03378a4e11c21182…`, `manifest.json` `b9a9baa4b648add6…`, `summary.json` `be354857da34af35…`: all OK |
| Weights | Team 5's `model_hash` of the loaded `state["model"]` equals `summary.json` `final_model_sha256` `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`; both scorers refuse to score otherwise |
| `manifest.json` vs [`../../../05-architecture/results/dryrun2-1234/manifest.json`](../../../05-architecture/results/dryrun2-1234/manifest.json) | equal except `gpu` and `team7_checkpoint.store` (redacted in the repo copy) |
| Code | Team 5 code at `85b4f529`, the commit whose files match dry run 2's source hashes (#1249); `run_lab_ckpt.py` checks this again ("run manifest check ok") |

The checkpoint is not committed (1.46 GB; TSAI's links end on 9 Dec).

## Gate A recheck (#1171)

`val_bpb.py` (#1051) on `heldout_v1`, reference mode against the run's own `metrics.jsonl` at step 1,221. Limits as in
#1171: pooled ±0.001, three-group mean and each group ±0.002, scored tokens and bytes equal. Files:
[`gateA/val_bpb.md`](gateA/val_bpb.md), [`gateA/val_bpb.json`](gateA/val_bpb.json), log [`logs/gateA.log`](logs/gateA.log).

| Row | Team 9 scorer (CPU, fp32) | Trainer (GPU, bf16) | Difference | Limit |
|---|---:|---:|---:|---:|
| pooled | 2.056005 | 2.056087 | −0.000081 | ±0.001 |
| three-group mean | 2.377746 | 2.377783 | −0.000037 | ±0.002 |
| English | 1.768646 | 1.768698 | −0.000052 | ±0.002 |
| code | 3.407382 | 3.407342 | +0.000041 | ±0.002 |
| Indic mean | 1.957210 | 1.957311 | −0.000101 | ±0.002 |

All 15 slices within 0.000205 of the trainer; 549,042 scored tokens and 3,775,551 bytes, equal on every row; 0 of 1,059
documents not NFC. **Verdict: PASS.**

## Tier A (freeze set)

`run_lab_ckpt.py --team5-run` with `lm_eval_lab:team5` (#827), model `lab:dryrun2-1234`, step 1,221. 7 of 7 output checks
ok; `GUARD pooled freeze-set accuracy 25.26 on 970 items, complete True, below the 22.2 floor False`. File
[`tierA.json`](tierA.json), log [`logs/tierA.log`](logs/tierA.log).

| Task | Step 1,221 | ± | Items | Step 0 (#1249) |
|---|---:|---:|---:|---:|
| `mmlu` | 26.14 | 1.85 | 570 | 25.79 |
| `milu_Hindi` | 23.0 | 4.23 | 100 | 21.0 |
| `milu_Telugu` | 21.0 | 4.09 | 100 | 26.0 |
| `milu_Tamil` | 25.0 | 4.35 | 100 | 23.0 |
| `milu_Bengali` | 27.0 | 4.46 | 100 | 24.0 |
| Pooled | 25.26 | | 970 | 24.85 |

Every score is inside its chance band of [`../../eval_schedule.md`](../../eval_schedule.md) 5.2, as at step 0. For
context: dry run 2 trained 1,221 steps on 8,365,665 real tokens (Team 5's gate output,
[`../go_no_go_holds.md`](../go_no_go_holds.md)); its logged held-out bpb is 2.1607 at step 0 and 2.0561 at step 1,221
(`metrics.jsonl`; the logged values move between evals, e.g. 2.311 at step 1,150). The scorer itself is checked by the
Gate A recheck above and by #1249, not by these scores.

## Tier B (diagnostic, not cleared for contamination)

7 of 7 output checks ok, 11 records. File [`tierB.json`](tierB.json), log [`logs/tierB.log`](logs/tierB.log).

| Task | Metric | Step 1,221 | ± | Items | Step 0 (#1249) | Chance |
|---|---|---:|---:|---:|---:|---:|
| `arc_challenge` | acc_norm | 21.8 | 1.85 | 500 | 25.2 | 25 |
| `hellaswag` | acc_norm | 28.25 | 2.25 | 400 | 27.25 | 25 |
| `leaderboard_mmlu_pro` | acc | 10.33 | 1.76 | 300 | 9.0 | 10 |
| `belebele_hin_Deva` | acc | 17.0 | 3.78 | 100 | 17.0 | 25 |
| `belebele_tel_Telu` | acc | 22.0 | 4.16 | 100 | 16.0 | 25 |
| `belebele_tam_Taml` | acc | 20.0 | 4.02 | 100 | 20.0 | 25 |

All near chance; reported with the label, they do not pick or block (`benchmarks_v1.md` decision 7). HellaSwag is
internal only (decision 8, #909), as in #1249.

## Commands

From a worktree at `85b4f529` (dry run 2's Team 5 code) with `teams/09-evaluation/harness_lab` and
`teams/09-evaluation/val_bpb` from `main` (`ba7a8704`); `$M` is dry run 2's `metrics.jsonl` from `main`
(`teams/05-architecture/results/dryrun2-1234/metrics.jsonl`, not in `85b4f529`). `$R` holds TSAI's four files, in a folder named `dryrun2-1234`
(the folder name becomes the record's `lab:<run>`); `$S/inputs` holds the p1536 tokenizer and `heldout_v1` (sources as in
[`../step0_dryrun2/README.md`](../step0_dryrun2/README.md)).

```bash
cd $R && shasum -a 256 -c sha256.txt

# Gate A recheck (CPU, 13 min)
python teams/09-evaluation/val_bpb/val_bpb.py --jsonl $S/inputs/heldout_v1.jsonl \
  --sources $S/inputs/heldout_v1_sources.jsonl \
  --reference-metrics $M --reference-step 1221 \
  --repo . --model-config $R/manifest.json --tokenizer $S/inputs/tokenizer_p1536.json \
  --checkpoint $R/checkpoint.pt --weights-sha256 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47 \
  --device cpu --out gateA

# Tier A, then Tier B (CPU: 10 min and 12 min)
PYTHONPATH=teams/07-infrastructure python teams/09-evaluation/harness_lab/run_lab_ckpt.py --team5-run $R \
  --scorer lm_eval_lab:team5 --device cpu --out tierA.json --model-config $R/manifest.json \
  --tokenizer $S/inputs/tokenizer_p1536.json \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --tier A --hf-home $S/hf
#  same with --tier B --out tierB.json
```

Environment: macOS arm64, CPU, Python 3.14.5, torch 2.15.0, lm-eval 0.4.13.

## Files

- `gateA/val_bpb.json`, `gateA/val_bpb.md`: the scorer's own output (file names only, no local paths).
- `tierA.json`, `tierB.json`: eval_mini_v1 records, model `lab:dryrun2-1234`, step 1,221, `model_revision` =
  `final_model_sha256`. The local folder is replaced by `<run folder>`, so the files' hashes differ from the ones the
  logs print; nothing else changed.
- `logs/`: scorer logs, progress bars and the wrapper's `exit 0` line removed, local paths replaced by `<work>` and
  `<run folder>`.
- `d6_rollout/`, `d2_run_loop/`: rows D6 and D2 of the second run (see below); T2's files are in
  `../../val_bpb/results/2026-12-03_corpus_v1_validation_dryrun2_gpu/`.

## Limits

- Scored in fp32 on a CPU; the trainer's numbers are bf16 on a GPU. The Gate A differences above include that gap.
- The Tier A/B numbers are of the final checkpoint only: dry run 2 made nine commits (#869), and TSAI shared the last one.
  Step 0 is the rebuild in #1249.

## Rows D6, T2, D2 and L7 (second run, 3 Dec)

A second run on the same four files, for the evidence rows that need trained weights. The files were fetched again from
TSAI's links and checked the same way (same sha256 values, summary COMPLETED, weights hash equal to
`final_model_sha256`). Scoring checkout: a worktree at `a685a439` (dry run 2's run commit) with `main`'s
`teams/09-evaluation`, `teams/10-post-training/rl-loop`, `teams/12-quantization` and `teams/08-monitoring/clickhouse`
on top (`main` at `2dce9936`); all 16 Team 5 source hashes in `manifest.json` match. Python 3.12.10, torch 2.14.1
(CUDA 12.6). D6 and T2 ran on a laptop GPU (8 GB, bf16 autocast as in `train_week2.py`); D2 ran on a laptop CPU.

| Row | Result | Files |
|---|---|---|
| D6 | **PASS**: rollout scorer pooled 2.056088 vs the trainer's 2.056087 (+0.000001); a third Gate A scorer | [`d6_rollout/`](d6_rollout/) |
| T2 | 33 of 33 corpus-v1 validation shards scored; pooled 2.7075, same docs, bytes and tokens as the random-weight run | [`../../val_bpb/results/2026-12-03_corpus_v1_validation_dryrun2_gpu/`](../../val_bpb/results/2026-12-03_corpus_v1_validation_dryrun2_gpu/) |
| D2 | 4 formats through the loop. Quantization costs at most +0.0014 bpb (Q4_K_M) against the bf16 GGUF. The export itself costs +0.7256: the dropped head bias, as #1254 found. Rows parse in Team 8's loader | [`d2_run_loop/`](d2_run_loop/) |
| L7 | our row in the peer table, from `tierA.json`/`tierB.json` above (HellaSwag left out, #909) | [`../../peer_table/results/peer_table_v1.md`](../../peer_table/results/peer_table_v1.md) |

### D6: `rollout_scorer.py --profile full` (#1008)

Team 10's `export()` turns `checkpoint.pt` into `rollout.safetensors` (sha256 `10e2f017defc7a41…`, not committed);
`rollout_scorer.py` scores it on `heldout_v1` and the `minibench_v1` full profile in bf16, as the trainer does.
[`d6_rollout/compare.md`](d6_rollout/compare.md) puts it next to the Gate A recheck above:

| Row | Trainer | `val_bpb.py` (CPU, fp32) | `rollout_scorer.py` (GPU, bf16) | Limit |
|---|---:|---:|---:|---:|
| pooled | 2.056087 | 2.056005 (−0.000081) | 2.056088 (+0.000001) | ±0.001 |
| three-group mean | 2.377783 | 2.377746 | 2.377798 | ±0.002 |
| English | 1.768698 | 1.768646 | 1.768696 | ±0.002 |
| code | 3.407342 | 3.407382 | 3.407389 | ±0.002 |
| Indic mean | 1.957311 | 1.957210 | 1.957310 | ±0.002 |
| scored tokens / bytes | 549,042 / 3,775,551 | equal | equal | exact |

Largest of the 15 slice differences: 0.000047 (rollout) and 0.000205 (`val_bpb.py`). Both scorers **PASS**. The bf16
scorer is the closer one, as expected: it runs the same precision as the trainer.

`minibench_v1` full profile, the same run (every task near chance; gold bpb is the per-byte loss of the right answer):

| Task | Items | Accuracy | ± | Gold bpb |
|---|---:|---:|---:|---:|
| `mmlu_cloze` | 171 | 22.8 | 3.2 | 1.7009 |
| `milu_Hindi_cloze` | 50 | 22.0 | 5.9 | 2.0848 |
| `milu_Bengali_cloze` | 50 | 32.0 | 6.7 | 2.6466 |
| `milu_Tamil_cloze` | 50 | 18.0 | 5.5 | 2.3258 |
| `milu_Telugu_cloze` | 50 | 18.0 | 5.5 | 2.2799 |
| `arith_v1_add2` | 50 | 26.0 | 6.3 | 2.8976 |
| `arith_v1_add2_deva` | 50 | 18.0 | 5.5 | 3.5269 |
| `arith_v1_add3` | 50 | 20.0 | 5.7 | 3.3380 |
| `arith_v1_sub2` | 50 | 26.0 | 6.3 | 2.5617 |
| `arith_v1_mul2x1` | 50 | 32.0 | 6.7 | 3.3697 |
| `arc_challenge_cloze` (diagnostic) | 100 | 18.0 | 3.9 | 1.8111 |
| `arc_easy_cloze` (diagnostic) | 100 | 29.0 | 4.6 | 1.7195 |
| `humaneval_gold` (diagnostic) | 50 | n/a | n/a | 3.0254 |
| `mbpp_gold` (diagnostic) | 50 | n/a | n/a | 4.5106 |

The committed `rollout.score.json` differs from the scorer's file in two ways. Its `hardware` is replaced (TSAI, G9
3 Dec: no hardware names in PRs). The internal-only `hellaswag_cloze` is left out (#909). Its `redactions` field lists both. The original file's sha256 is `181da7c412389979796a7a82fa7b880b6cf23ef283021a68aeb5e792acd0d134`.

### T2: corpus-v1 validation with trained weights

`val_bpb.py --shards` on the 33 corpus-v1 validation shards (TSAI's G1 links; `get_corpus_v1.py`: "ALL 33 VALIDATION
SHARDS MATCH THEIR MANIFESTS"), the step 1,221 weights, 74 min. On every shard, docs, bytes and scored tokens equal the
random-weight run of 30 Nov. In all: 40,958 docs, 177,345,810 bytes, 37,397,114 scored tokens. The lane was checked on
every shard.

| Lane | Packs | Step 1,221 bpb | Random weights (30 Nov) |
|---|---:|---:|---:|
| code | 6 | 3.4001 | 4.3346 |
| code-adjacent | 3 | 3.0081 | 4.2027 |
| English | 1 | 1.6629 | 3.2005 |
| Indic | 21 | 1.9719 | 1.6271 |
| math | 1 | 2.2075 | 3.7487 |
| science | 1 | 2.0319 | 3.5615 |
| ALL (pooled) | 33 | 2.7075 | 3.2787 |

Every lane improves except Indic, which is worse than random weights. The trainer's own held-out log shows the same
thing: Indic mean 1.6243 at step 0 and 1.9573 at step 1,221 (`metrics.jsonl`), while English and code improve. So this
is the model at 1,221 steps, not the scorer or the shards.

### D2: `run_loop.py` with the Team 9 mini-benchmark (#930, #1062)

Team 12's loop on the D6 weights (`rollout.safetensors`, sha256 `10e2f017defc7a41…`). It makes the ERNIE 4.5 MoE
export: router bias kept, head bias dropped with `--drop-head-bias`. Then it makes the bf16 GGUF and Q8_0, Q6_K and
Q4_K_M with llama.cpp b11669. The `minibench_v1` quick profile scores every GGUF and the native weights. Native and GGUF scores ran on the same laptop CPU
(`--score-device cpu --mini-ngl 0`), so the native-to-bf16 gap is measured (#1062). 13.5 min in all. A1 (export vs
the model without its head bias) and A3 (GGUF vs export) pass for every format. Files: [`d2_run_loop/gap.md`](d2_run_loop/gap.md),
[`d2_run_loop/gap.json`](d2_run_loop/gap.json), the stage files and each format's scores.

| Format | Size | Bits per weight | Pooled bpb (quick) | Change from bf16 GGUF |
|---|---:|---:|---:|---:|
| native weights (fp32) | | | 2.0149 | −0.7256 |
| bf16 GGUF | 0.61 GB | 16.0 | 2.7406 | 0 |
| Q8_0 | 0.32 GB | 8.58 | 2.7403 | −0.0002 |
| Q6_K | 0.27 GB | 7.09 | 2.7411 | +0.0005 |
| Q4_K_M | 0.22 GB | 5.69 | 2.7420 | +0.0014 |

- **Quantization costs little:** at most +0.0014 bpb (Q4_K_M) against the bf16 GGUF of the same export.
- **The export costs a lot:** the bf16 GGUF is +0.7256 bpb worse than the native weights, on every task. English goes
  from 1.9147 to 2.6492, code from 3.3446 to 4.0344, Indic mean from 1.9906 to 2.6977. The scored tokens are equal on
  both sides (7,703), so it is not the tokenizer. It is the KAS head's unigram output bias (max |10.69|), which no GGUF
  runtime carries. Team 12 measured the same cost on text in
  [#1254](../../../12-quantization/jobs/evidence/2026-12-02-dryrun2-ollama-kv/README.md): 0.49 to 0.96 bpb in every
  language. A "fold" variant recovers most of it, but it is not packaged. The export route is
  still TSAI's decision ([`../../../12-quantization/lab5_evidence.md`](../../../12-quantization/lab5_evidence.md)).
- Team 12's own 20 items score 0.0 in every format, as expected for this model.

**Team 8 feed.** Each format's `mini/<format>/metrics.jsonl` loads into `metrics_raw` with Team 8's `parse_source()`
(`load_jsonl.py`; parse only, no ClickHouse here). Each format gives 94 rows, 0 nulls, step 1,221. The pooled bpb equals
the table above. The run ids follow the watcher's rule, with the format as label and the GGUF's sha256 as revision: `dryrun2-1234:rollout.safetensors:<format>:<gguf sha256[:12]>` (bf16 `d45b83e88248`, Q8_0 `c1a6ce7b050d`,
Q6_K `12a7e14cf552`, Q4_K_M `dca445ad4cf3`).

The copies here differ from the loop's own files in two ways. Local paths and hardware names are replaced by
placeholders. The internal-only HellaSwag scores are left out (#909). [`d2_run_loop/redactions.json`](d2_run_loop/redactions.json)
lists each original file's sha256.

### L7: peer table row

Our checkpoint's row in [`peer_table_v1.md`](../../peer_table/results/peer_table_v1.md), built by `build_table.py` from
two record files made from `tierA.json` and `tierB.json` above
(`peer_table/results/runs/dryrun2-1234.fp32.tier-a.lab.json` and `….tier-b.lab.json`; HellaSwag left out, #909). The
table was rebuilt from `main`'s inputs first and came out identical, so the only change is our row.

### Commands (second run)

From the scoring checkout above; `$W` is the work folder, `$R` = `$W/run/dryrun2-1234` (TSAI's four files and `metrics.jsonl`
from #869), `$T` the p1536 tokenizer, `$B` = `teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz`, `$H` an offline Hugging Face cache.

```bash
# D6 (GPU, 1 min): export, score, compare
python shortrun_export.py . $R $W/out/checks        # local helper: Team 10's export() -> step_001221/rollout.safetensors
python teams/09-evaluation/harness_lab/rollout_scorer.py --check-dir $W/out/checks --profile full --device cuda \
  --tokenizer $T --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
  --byte-table $B --cache $H/hub --cache teams/09-evaluation/harness_lab/out/minibench-cache
python compare_shortrun.py $R/metrics.jsonl gateA/val_bpb.json $W/out/checks/step_001221/rollout.score.json --step 1221  # local helper

# T2 (GPU, 74 min)
python teams/09-evaluation/val_bpb/get_corpus_v1.py --tsv <TSAI's G1 link table> --out $W/corpus_v1_validation
python teams/09-evaluation/val_bpb/val_bpb.py --shards $W/corpus_v1_validation --allow-flat-shards --rule lab --repo . --model-config $R/manifest.json \
  --tokenizer $T --checkpoint $R/checkpoint.pt \
  --weights-sha256 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47 --device cuda --max-batch-tokens 4096 --out $W/out/t2

# D2 (CPU, 13.5 min); llama.cpp b11669 Windows CPU binaries in $L, a Python 3.12 venv with llama-cpp-python 0.3.36 as $PY
python teams/12-quantization/scripts/run_loop.py --weights $W/out/checks/step_001221/rollout.safetensors --step 1221 \
  --manifest $R/manifest.json --tokenizer $T \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
  --formats bf16,Q8_0,Q6_K,Q4_K_M --drop-head-bias --minibench-profile quick --score-device cpu --mini-ngl 0 \
  --mini-python $PY --minibench-cache $H/hub --minibench-cache teams/09-evaluation/harness_lab/out/minibench-cache \
  --minibench-byte-table $B --model-note "dry run 2 step 1,221 (8.4M real tokens): scores near chance are expected" \
  --out $W/out/loop --work $W/work --qe-args --target ernie4_5_moe --llama-bin $L --no-record
```

`shortrun_export.py` and `compare_shortrun.py` are small local helpers from the short-run proof (#1051, #1008),
not in the repo; `compare.md` is their output. T2 keeps `--allow-flat-shards` after #1795, not `--legacy-eval-profile`: the
corpus-v1 validation shards (30 Nov) carry no `.bin` header stamp, and `shard_contract.check_binding` refuses an unstamped
shard under every profile but a fixture (a rerun records `profile_source: fixture`). The exact command lines, exit codes and wall times are in the logs: [`d6_rollout/logs/d6_rollout.log`](d6_rollout/logs/d6_rollout.log),
[`../../val_bpb/logs/corpus_v1_validation_dryrun2_gpu_2026-12-03.log`](../../val_bpb/logs/corpus_v1_validation_dryrun2_gpu_2026-12-03.log)
and [`d2_run_loop/logs/d2_run_loop.log`](d2_run_loop/logs/d2_run_loop.log). Local paths are replaced by placeholders, and
progress lines are removed.
