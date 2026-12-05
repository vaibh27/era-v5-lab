# #1405 known-duplicate control with shard blocks

This single-worker, CPU-only rehearsal reran the [#1405 baseline and duplicate control](https://github.com/theschoolofai/era-v5-lab/pull/1405) after [#1422](https://github.com/theschoolofai/era-v5-lab/pull/1422) merged. The validation checkout `627fbc6bbdf01a65635d4013281f33ce9f95f6df` includes upstream main `1e0e03edd35b8bef88b703195f528621c3ff4703` and the #1422 merge commit `3890f4fd1b052fd9cda0febce30831726970817f`. Production worker code and templates matched upstream main. [Pre-merge evidence](pre-merge.md)

## Results

| Run | Time on 5 Dec 2026 (IST) | Parts | Input documents | H1 drops | Logically retained | Reconcile check and stamp | Strict verification |
|---|---|---:|---:|---:|---:|---|---|
| Baseline | 09:05:03 to 09:07:19 | 2 | 188 | 0 | 188 | Passed | 0 problems |
| Known-duplicate control | 09:07:20 to 09:08:55 | 3 | 288 | 100 | 188 | Passed | 0 problems |

| Control part | Queue range | Shard ID | Stamped drops |
|---|---|---|---:|
| English original | 000000–000063 | `en-fineweb-edu-train-000000` | 0 |
| English duplicate | 000064–000127 | `en-fineweb-edu-train-000064` | 100 |
| Indic original | 000000–000063 | `ind-hi-fw2-train-000000` | 0 |

Each H1 drop names the same row and document ID in the English original. All shard IDs were unique within each run. Each stamped part names its run's actual drop-list SHA-256. Both drop lists are byte-identical to #1405. The strict verifier used the cleaned rows and enforced header SHA-256 across all five folders. The run used cleaner v1.3, MinHash, the pinned p1536 tokenizer and no-F2 streaming provenance. Global dedup recorded that H3 was omitted. [Record checks](post-merge/record-checks.txt) · [Baseline verification](post-merge/baseline/strict-verification.txt) · [Control verification](post-merge/control/strict-verification.txt) · [Hashes](post-merge/hashes.txt)

The control checker uses each queue entry's `first_shard` and `max_shards`. The three actual entries have width 64. An isolated check using the merged allocator's widths of 32 for English and 1 for Indic accepted the last English ID in its block and rejected the first out-of-block ID for both packs. The checker also rejected a duplicate ID, a five-digit ID and an incorrect stamp hash. [Queue allocations](post-merge/control/queue-blocks.json) · [Control checker](post-merge/control/c08_check_control.log) · [Checker cases](post-merge/checker-cases.txt)

## Dump lifecycle

Production `*.dump.md` files stay on the worker through strict verification with the cleaned input. The worker excludes dumps from upload and deletes them with the part work folder after upload and read-back succeed. If a later check needs a dump, regenerate it from the shard. The production template already skips dumps. The edit to Team 2's `stream_v1.md` is limited to the dump lifecycle. [TSAI ruling](https://github.com/theschoolofai/era-v5-lab/pull/1434#issuecomment-7427550174) · [TSAI scope instruction](https://github.com/theschoolofai/era-v5-lab/pull/1434#issuecomment-7428156836)

The baseline and control stage files retained dumps in their local stores for strict verification after reconciliation. A separate one-part local run with the production upload and skip lists passed strict verification on the worker, confirmed all 16 uploaded files by size and SHA-256, recorded the dump in `left_out`, and removed the local part work folder. A later strict verification of that upload exited 1 and reported only the missing dump. [Dump lifecycle check](post-merge/dump-lifecycle.txt) · [Missing-dump check](post-merge/dump-mismatch.txt)

## Reproduce

Set `PACKS` to the original Week 1 pack directory and `LOG_ROOT` to a fresh evidence directory. Use a clean checkout with fresh rehearsal paths under `out/`. The rerun recovered the first 200 rows of each pack by concatenating the archived original train and heldout parts. All 76 regenerated raw parts matched the archived originals byte for byte. The two generated inventory files also matched the committed run-of-record copies. The offline LaBSE model was absent, so `prepare_run.py` exited 1 and the runner used and verified the committed pack metadata, as in #1405. [Run timestamps and input comparison](post-merge/run-times.txt) · [Preparation log](post-merge/baseline/03_prepare_run.log) · [Bundle checks](post-merge/baseline/04_bundle.txt)

```bash
L=teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts
bash "$L/scripts/run_all.sh" "$PACKS" "$LOG_ROOT/baseline"
bash "$L/scripts/run_control.sh" "$LOG_ROOT/control"
python -m pytest -q -rs \
  teams/01-data-a/dedup/tests/test_global_dedup.py \
  teams/01-data-a/shards/tests/test_streaming_provenance.py \
  teams/01-data-a/shards/tests/test_verify_shards.py \
  teams/01-data-a/shards/tests/test_run_shards.py \
  teams/01-data-a/shards/tests/test_shard_blocks.py \
  teams/02-data-b/pipeline/test_stream_v1.py
```

## Regression tests

All 407 pipeline regression tests passed, including the #1427 shard-block tests. The 15 PR hygiene unit tests also passed. The strict verifier and run-shards suites ran in batches, each with a fresh pytest directory. [Test results](post-merge/regressions.txt)
