# Two-part stream rehearsal: global dedup, reconcile, verify_shards (TSAI closure list item 3, 4 Dec 2026)

TSAI's item 3 for 01 Data A: run `global_dedup` and the reconcile on the rehearsal store of two parts and post the log;
run `verify_shards.py` strict on every rehearsal shard. Due Sat 5 Dec 12:00 IST.

## TSAI's answers and decisions (4 Dec)

| Question | TSAI's answer | Where it shows here |
|---|---|---|
| Whose is the rehearsal store? | Not TSAI's: stream two parts of sample v0 into a local store with `stream_v1.py` and Team 1's stages (cleaner v1.3, MinHash on, the p1536 tokenizer), then run `global_dedup.py`, `reconcile_drop_list.py --stamp` and `verify_shards.py` with main's code unchanged | `scripts/run_all.sh`, `stages.json`; one local store, two parts |
| F2 in the shards stage? | The production run has no F2 step: use the no-F2 mode of #1392 | `run_shards.py --no-f2`; F2 "not run by decision" in every part manifest and done marker |
| What does "strict" mean? | `verify_shards.py` without `--allow-no-header-sha` | step 11 and the control's verify run without that flag: 0 problems in every shard folder |
| H3 in the streamed run? | Not applied: the per-document drop list covers H1 and H2 only, so corpus-v1's hi-en removal is not applied. No H3 route in the global job; `h3.py` unchanged; the summary and the README say so in plain words | `not_applied.H3` in `logs/global_dedup_summary.json` (#1415); "H3 is not applied" below |
| Two parts of one pack collide on shard numbers (the control) | Decided: each queue part gets a block of 16 shard numbers (review on this PR; #1411: from `part_index * 16` in `make-queue`, and `--first-shard` in the writer) | "Known-duplicate control" below: the reconcile refuses until these are on main |

**Result:** both parts streamed and uploaded; `global_dedup.py` complete with every invariant true; the reconcile `ok` and
both part manifests stamped; `verify_shards.py`: 0 problems in both shard folders. Main's code and configs unchanged; the
logs are from commit `8fc3ade0` (main `dc96abc5` and this folder's files).

## What was run

`scripts/run_all.sh`, end to end from a cold start, one laptop (CPU, Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1,
tokenizers 0.23.1). Wall time **36 s**.

| Step | What | Result | Wall | Peak RSS |
|---|---|---|---|---|
| 01 | `make_raw.py`: 100 rows a split of each of the 38 approved packs, from the week-1 pack files | 76 raw parts | 1.3 s | 257 MB |
| 02 | `build_inventory.py` | input manifest `7298ba02…`, byte-identical to the committed `inputs/input_manifest.json` | 0.3 s | 61 MB |
| 03 | `prepare_run.py` | refused: the local H3 model is not the LaBSE pin (an H3 check; H3 is not run here) | 0.5 s | 135 MB |
| 04 | the bundle | `pack_metadata.json` from the committed `inputs/` (what `prepare_run.py` wrote for the run of record) | | |
| 05 | `run_pipeline.py --config jobs/2026-12-04-corpus-v1-stream-v13/inputs/run_clean.json` | the run of record: 7,600 rows in, 7,313 out; `cfg/clean.json` `fe9534f1…`, byte-identical to the committed copy | 18.7 s | 568 MB |
| 06 | `scripts/make_queue.py --worker-class shared` | 2 parts, each with its `part-claim-v1` file and worker class; queue sha256 `6f083826…` | 0.2 s | 53 MB |
| 07 | `stream_v1.py run --worker-class shared`, stages `stages.json`, into the shared store `out/corpus/shared/corpus-v1-stream-v13` | done 2, failed 0 | 11.9 s | 389 MB |
| 07 | sync | the store copied to `out/corpus-v1-stream-v13-store`, the folder the committed global dedup config reads; `diff -r`: identical | | |
| 08 | `global_dedup.py`, the committed `jobs/2026-12-04-corpus-v1-stream-v13-global-dedup/global_dedup.json` | complete: 188 documents in, 0 dropped | 1.0 s | 124 MB |
| 09 | `reconcile_drop_list.py` (check) | `ok`; 2 parts, both "to name" | 0.1 s | 22 MB |
| 10 | `reconcile_drop_list.py --stamp` | `ok`; 2 parts, both "named now" | 0.1 s | 22 MB |
| 11 | `verify_shards.py --final <clean output>`, without `--allow-no-header-sha`, on each shard folder: files, format, header sha256, pack, tokenizer, and each shard's first and last document against the kept clean output | 0 problems, 0 problems | 0.9 s each | 206 MB |

**The parts.** `stream_v1.py` (T02 R9, #1399) runs one worker class per store, and a store's path names its class
(`/corpus/shared/` or `/corpus/private/`). One local store therefore holds parts of one class. The two parts are both
shared: `train/en-fineweb-edu/part-00000` and `train/ind-hi-fw2/part-00000` (every code pack and three English packs are
tsai-only in `supply/source_list_v1.csv`).

**The stages** (`stages.json`): clean (`clean_job.py --claim`), shards (`run_shards.py --no-f2` on the clean output), then
`scripts/keep_clean.py`, which passes the shards output on byte for byte (stream_v1.py uploads only the last stage's
output) and keeps the clean output, which `verify_shards.py --final` needs and the stream deletes after the upload. The
`upload` list is `stages_team1_template.json`'s, with `*.dump.md` moved from `skip` to `upload`, as the template allows:
`verify_shards.py` requires each shard's dump (`<shard>.dump.md is missing`), so a store made with the template's `skip`
fails a strict verify.

| Part | Raw sha256 | Clean | Docs | Tokens | F2 | Signature files | Drop list |
|---|---|---|---|---|---|---|---|
| `train/en-fineweb-edu/part-00000` | `a47f663c…` | 100 → 100 (1 fixed) | 100 | 97,524 | not run by decision; `decontam_set_sha256` "" | 8 (`part_signature/3`) | `11360cc5…`, applied, 0 dropped |
| `train/ind-hi-fw2/part-00000` | `7340acbd…` | 100 → 88 (12 dropped, 11 fixed) | 88 | 54,560 | not run by decision; `decontam_set_sha256` "" | 8 | `11360cc5…`, applied, 0 dropped |

Each done marker (#1410) pins `script_commit` `8fc3ade0…`, the cleaner `5136c82d…`, its config `fe9534f1…`, the
tokenizer `e6b93a93…`, the cleaning record and F2 "not run by decision", with the part's counts.

**Global dedup** (`logs/global_dedup_summary.json`): 188 in, 0 dropped, all six invariants true; rule 2 from the signature
files' has-url bytes; `same_as_single_machine_path: true`; the queue's sha256 and both part manifests checked. LSH found
no candidate pair (no word bucket with 2 or more documents) and there is no H1 group, so `dedup.py`'s rules decided
nothing in this run; the control below shows a drop.

**H3 is not applied.** TSAI's decision of 4 Dec: the per-document drop list covers H1 (exact) and H2 (near) duplicates
only, so corpus-v1's hi-en removal (#860) is not applied in the streamed run. H3 compares text with the LaBSE encoder,
and `global_dedup.py` reads only the signature files, never text. The summary says so in `not_applied.H3` (#1415).
These two parts are that language pair; in the batch path, H3's removal applies only to a train
document matched to a held-out one, and both parts here are train parts.

## Known-duplicate control

The run above drops nothing, so a control checks a real drop. `scripts/run_control.sh` streams the same two raw parts
plus `train/en-fineweb-edu/part-00001.parquet`, a byte copy of `train/en-fineweb-edu/part-00000.parquet` (raw sha256
`a47f663c…` both), into a shared store of its own, syncs it down, then runs the same steps.
`control/global_dedup_control.json` is the committed config with only `store`, `queue` and `out` changed
(`control/logs/c01_config_diff.txt`); `control/stages_control.json` is `stages.json` with only the kept clean outputs'
folder changed. `scripts/check_control.py` checks the expected result (`control/logs/c08_check_control.log`). Wall time
22 s.

| Step | Expected | Result |
|---|---|---|
| stream, 3 parts | done 3 | done 3, failed 0; 17.2 s |
| `global_dedup.py` | 288 in; the 100 rows of one en-fineweb-edu copy dropped, each kept copy the same row and doc_id in the other | **as expected**: 288 in, 100 dropped, all in `part-00001`, each kept copy `part-00000` at the same row and doc_id; reason H1, priority rule 4, within pack; every invariant true; `not_applied.H3` present |
| reconcile, check and `--stamp` | `ok`; 100 dropped stamped in `part-00001`, 0 in the others | **refused**, nothing stamped: "1 shard_id(s) found more than once across the parts' folders, e.g. ['en-fineweb-edu-train-000000']: each worker numbers its pack's shards from 000000, so the loader would refuse them" |
| `verify_shards.py`, each of the 3 shard folders | 0 problems | 0 problems in each |

The refusal is the gap that `shards/tests/test_streaming_provenance.py::test_two_parts_of_one_pack_from_two_workers`
describes: two parts of one pack reconcile only with unique shard numbers, "not yet given by the stream". `run_shards.py`
takes no first shard number, so each part's shards start at `<pack>-<split>-000000`. TSAI's shard-numbering decision of
4 Dec (#1411): `make-queue` gives each queue part a block of 16 shard numbers, from `part_index * 16`, and the writer
takes `--first-shard`. Until those are on main, a stream with two or more parts of one pack is refused this way, all or
nothing. The main run above passed because its two parts are in different packs.

## Speed

- Hardware: one laptop, CPU only.
- End to end: 36 s wall from a cold start (the control: 22 s more); per step as above.
- No Python loops in pipeline code: yes. Every stage is main's code, unchanged; the rehearsal's own scripts are
  `make_queue.py` (a loop over the parts), `keep_clean.py` (two folder copies) and `check_control.py` (reads the outputs).
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Tests

`tests.txt`: `test_global_dedup.py`, `test_streaming_provenance.py`, `test_verify_shards.py` and `test_stream_v1.py` at
commit `8fc3ade0`: 321 passed.

## Files

| File | What |
|---|---|
| `scripts/run_all.sh` | the run, from the repository root: `bash <this folder>/scripts/run_all.sh <week-1 packs dir> <log dir>` |
| `scripts/make_queue.py`, `stages.json`, `scripts/keep_clean.py` | the queue and the per-part stages |
| `scripts/run_control.sh`, `scripts/check_control.py`, `control/` | the known-duplicate control: its config, stages and logs (`control/logs/`, with the same files as `logs/`) |
| `logs/00_env.txt` … `logs/12_wall.txt` | each step's output, with `/usr/bin/time -l` |
| `logs/global_dedup_summary.json`, `logs/drop_list.csv`, `logs/reconcile_check.json`, `logs/reconcile.json` | the outputs of steps 08 to 10 |
| `logs/store/<part>/` | each part's shard manifest, `shards_summary.json` and part manifest (after `--stamp`), from the store |
| `logs/queue_repo_relative.jsonl` | the queue with repository-relative urls (the run's own file, with local paths, has sha256 `6f083826…`) |
| `tests.txt` | the test command and its last lines |

No Parquet, token or signature file is committed.
