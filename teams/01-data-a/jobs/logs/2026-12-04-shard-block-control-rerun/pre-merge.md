# #1405 known-duplicate control with shard blocks

This CPU-only rehearsal uses one shared-class worker and a local store. It reproduces the baseline and duplicate control from [#1405](https://github.com/theschoolofai/era-v5-lab/pull/1405) with the reviewed implementation from [#1422](https://github.com/theschoolofai/era-v5-lab/pull/1422).

**Provisional.** At the 2026-12-05 04:52 IST recheck, GitHub reported #1422 open at `0a34039048e61dd4327b41080ba548eccce0e636`. The fetched upstream main was `176a6a22cc003dae181334fabb24f93fde74f73b`, including #1405 at `f5d5a9f2f1d959bd7814963abc151ffadafd46fc`. The validation tree combined those main and #1422 heads in local merge commit `7a0e132e09e422ac49d83da6728058400bbd7ae7`, then committed the six rehearsal edits at `dd5b92cb1423550bbac187cd562e84f0a51f099c`. Rerun the shard-ID evidence if the #1422 head moves. Complete the final run against upstream main after #1422 merges. [#1427](https://github.com/theschoolofai/era-v5-lab/pull/1427) was open and its separate regression tests were excluded.

## Reproduce

From the selected clean checkout and with the existing local Python environment active, set `PACKS` to the original Week‑1 `packs` directory and `LOG_ROOT` to a fresh evidence directory. The runners require fresh output paths under `out/`. The tokenizer is the pinned release file in the repository. The supplied `tokernizer_sample` folder holds a different set of split Parquets and was not used as the Week‑1 input.

```bash
L=teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts
bash "$L/scripts/run_all.sh" "$PACKS" "$LOG_ROOT/baseline"
bash "$L/scripts/run_control.sh" "$LOG_ROOT/control"
python -m pytest -q -rs \
  teams/01-data-a/dedup/tests/test_global_dedup.py \
  teams/01-data-a/shards/tests/test_streaming_provenance.py \
  teams/01-data-a/shards/tests/test_verify_shards.py \
  teams/01-data-a/shards/tests/test_run_shards.py \
  teams/02-data-b/pipeline/test_stream_v1.py
```

The two run-of-record inventory files matched the committed copies byte for byte for all 76 parts. The run retained cleaner v1.3, MinHash, the pinned p1536 tokenizer, and no-F2 streaming provenance. `prepare_run.py` exited 1 because its expected offline LaBSE path was unavailable in the isolated checkout. The baseline runner used the committed pack table and verified its bytes, as in #1405. Global dedup explicitly records that H3 was omitted. [Hashes](hashes.txt)

The stream worker requires a clean commit for its completion markers. An initial attempt with the six tracked changes uncommitted was refused before streaming. The recorded attempt started with fresh outputs from the local trial commit above. The environment was WSL2 Linux 6.6.87.2, Python 3.12.12, NumPy 2.4.3, PyArrow 23.0.1, tokenizers 0.23.3 and pytest 9.2.0.

## Results

| Run | Parts | Documents in | H1 drops | Logically retained | Reconcile check and stamp | Strict verification |
|---|---:|---:|---:|---:|---|---|
| Baseline | 2 | 188 | 0 | 188 | Both passed | 0 problems in both folders |
| Known-duplicate control | 3 | 288 | 100 | 188 | Both passed | 0 problems in all three folders |

| Control part | Allocated range | Shard ID | Stamped drops |
|---|---|---|---:|
| English original | 000000–000063 | `en-fineweb-edu-train-000000` | 0 |
| English duplicate | 000064–000127 | `en-fineweb-edu-train-000064` | 100 |
| Indic original | 000000–000063 | `ind-hi-fw2-train-000000` | 0 |

Both runs used strict `verify_shards.py --final` with header SHA-256 enforcement. [Baseline verification](baseline/strict-verification.txt) · [Control verification](control/strict-verification.txt)

The worker assigned the blocks using `stream_v1.assign_first_shards()` and wrote the IDs directly. The allocator groups by the first component of each queue part ID, so the rehearsal now uses pack-first queue IDs while the raw claim still names the original split-first path. The control checker exited 0. It verified each kept row and document ID against the original English copy, unique in-block shard IDs, and identical stamped SHA-256 values matching the actual drop list. Both drop lists are byte-identical to #1405. Reconciliation records logical drops through the drop list. [Control checker](control/c08_check_control.log) · [Record checks](record-checks.txt)

The checker also exited 1 for each isolated mutation of the control evidence: a repeated ID, an out-of-block ID, a five-digit ID, and a wrong stamp hash. [Negative checks](checker-negative.txt)

## Dump retention and scope

TSAI ruled that production `*.dump.md` files stay in the worker's local work folder. `run_shards.py` calls `verify_shards.py` on the worker with the dumps and cleaned input still present. Keep the dumps through that check. The production upload skips them, and the worker deletes them with the rest of the part work folder after upload and read-back checks pass. If a later check needs a dump, regenerate it from the shard. The production template already skips dumps and needs no change. [TSAI ruling](https://github.com/theschoolofai/era-v5-lab/pull/1434#issuecomment-7427550174)

For this rehearsal, the stage files copied dumps to the local rehearsal store and kept the clean output for a second strict check after reconciliation. A separate check of the English baseline folder copied without its dump reported one missing dump and exited 1. The evidence includes manifests and logs, with a local path shortened in the preparation and dump-check logs. This run covers a local store and one worker. It leaves production S3 and multi-worker behavior unverified. [Dump check](dump-mismatch.txt)

A separate one-part check used the production upload and skip lists with the rehearsal's clean and shard stages on the same trial commit. The English shard's worker summary recorded successful strict verification. All 16 uploaded files matched their read-back sizes and SHA-256 hashes, the dump was recorded in `left_out`, and the part work folder was removed. The check used a local store.

## Test execution

The `test_run_shards.py` and `test_stream_v1.py` suites also ran independently with `-q -rs` and a fresh `--basetemp` for each. The initial test environment blocked the stream suite's local HTTP listener, producing 23 failures. The loopback-enabled retry used `-x` and passed all 185 stream tests. The run-shards suite passed all 62 tests. Paths in the pytest warnings are abbreviated. [Run-shards tests](run-shards-tests.txt) · [Stream tests](stream-tests.txt)

The combined invocation reported passes for the first three suites (42 global-dedup, 59 streaming-provenance and 42 strict-verifier tests). The combined run was stopped after it entered the already-completed run-shards suite. Across the recorded runs, all 390 requested cases passed with zero skips. `git diff --check`, the repository PR hygiene script and local PR guard path, file type and file size checks passed. [Combined test progress](combined-test-progress.txt)
