# T01 Capstone 6: shard writer and verifier with a top-1M dictionary; part invariants and S3 read-back for the streamed run (5 Dec 2026)

G1's Capstone Lab 6 item for Team 1: confirm that the shard writer and the verifier work with the production top-1M
dictionary and Rust encoder, and that part invariants and S3 read-back are ready, before TSAI starts the data run.

## Results

| Check | Result |
|---|---|
| Shard format at a top-1M dictionary | **Compatible after two fixes in this PR.** Ids are little-endian uint32, so the format holds any id below 2^32. |
| Blocker 1, fixed: G6's `write_shard` | It refuses every id ≥ 131,072 (`Expected nonempty Brahmic token IDs in [0, 131072)`), so no shard could be written with a larger dictionary. `shard_writer.write_payload()` now writes the same bytes, bounded by `--vocab-size`. |
| Blocker 2, fixed: the reserved block | `--special-start` reserved every id from there to the end of the vocabulary. A dictionary that keeps p1536's block (130,725 to 131,071) with ordinary ids above it lost every document as "special". The new optional `--special-end` (TSAI's argument) ends the block. |
| KE2's real dictionary and Rust encoder | **Not tested: not public.** The `ke2/tokenize-stage-top1m` branch is not on the upstream repository, and #1422 says KE2's integration is blocked. The tests use our own dictionary of the same size. |
| Part invariants, streamed run | **Ready (new `part_invariants.py --store`).** The R3 check read a full-chain run (`<run>/clean`, `ledger`, `shards`). The production run is streamed and has no ledger, so this mode reads each part's upload instead. |
| S3 read-back, streamed run | **Ready (new `s3_readback.py --store`).** Every object on each part's done-marker upload list (shards, summary, processing record, quality reports, part manifests, MinHash files) is read back from the store prefix, and so is the done marker itself. Tested against an in-memory S3 stand-in, and through boto3 against moto in the Colab suite. |
| Raw-deletion gate (R3) | **Not needed in the streamed run.** The raw files come from the Hub, and `stream_v1.py` deletes the worker's copy after it reads back the upload. The R3 gate stays for the full-chain path. |
| Real parts, store check | **PASS on main** (#1422 and #1434 merged; pack-first ids). Before #1422, two parts of one pack both wrote shard `en-fineweb-edu-train-000000`, and the store check failed on it. |

## What changed

| File | Change |
|---|---|
| `shards/verify_shards.py` | `ShardSpec.special_end` and the `--special-end` option (optional, needs `--special-start`, at most the vocabulary size). `special_ids()` reserves `[special_start, special_end)`. `spec_argv()` passes the option on to the writer. |
| `shards/shard_writer.py` | `write_payload()` writes G6's `.bin` layout byte for byte, checked by a test against G6's own `write_shard`, but bounded by `--vocab-size`. It no longer imports `dataio.prepare_fineweb`. The input is already uint32, so there is no int64 copy of a shard as before. |
| `shards/run_shards.py` | Records `special_end` in the settings. A summary written before this has none, which means the block ran to the end of the vocabulary, so a rerun into it with another boundary is refused. `make_spec` reads a `special_end` equal to the vocabulary size as none, so both spellings agree. |
| `pipeline/run_pipeline.py` | Passes a stage's `special_end` to `make_spec`. |
| `shards/provenance.py` | The part manifest's `clean.summary` records `rule_drops`, the cleaner's drops by rule, read from the part's cleaning report. Without it a streamed part can only name the drop total. |
| `pipeline/part_invariants.py` | `--store <synced store> --queue <queue.jsonl>` (`check_store`), described below. The shard-stage balance moved into `shard_stage()`, so both modes share it. The full-chain mode is unchanged (its 50 tests pass). |
| `pipeline/s3_readback.py` | `--store --queue --s3 <store prefix>` (`verify_store`, `store_plan`). Per part it reads back every object on the done marker's upload list (`outputs`, `stream_v1.py`'s own record) and the done marker. Before reading, it checks two things. First, every local file of the upload is on that list with the same sha256. Second, the list holds every file the shard and part manifests hash, with their sha256. A part manifest that the reconcile stamped after the upload is expected with its stamped bytes. The receipt's `raw_deletion_allowed` is always false. |
| `shards/tests/test_large_vocab.py` | 16 tests with a 1,131,072-id dictionary (described below). |
| `shards/tests/test_store_invariants.py` | 30 tests for the store mode of both tools (described below). |

## Part invariants for a streamed run (`part_invariants.py --store`)

For every queued part, from what it uploaded (`out/<id>/`, `done/<id>.json`):

- **Rows:** the cleaner's input_rows = output_rows + its drops by rule. Then output_rows = final rows + F2's drops (none in
  no-F2 mode), and final rows = written + left out by reason. So rows in = written + dropped + excluded, with every reason
  named.
- **Tokens:** the per-shard checks of the full-chain mode run on the upload (G6's header check, the index, docs.parquet and
  the manifest).
- **Files:** every file a shard manifest hashes, and every signature file the part manifest names, has that sha256. This
  catches a payload bit flip that the balances cannot see. `--no-hash-files` skips it.
- **Links:**
  - the part manifest's raw sha256 is one of the queue entry's files;
  - the done marker's counts are the upload's;
  - no shard id is in two uploads.
- **Pins:** each done marker's pins (tokenizer, processing record, cleaner, cleaner config, F2 mode, F2 set, script commit)
  must be:
  - present and well formed;
  - what the part's uploaded part and shard manifests record;
  - one value across the run, so a run cannot mix modes;
  - with `--expect-pins <json>` and/or `--run-of-record <run>`, the approved run's.

  A run that is wrong in the same way everywhere is only caught by the approved pins.
- **Coverage:** every queued part is done and uploaded, and nothing is uploaded that is not queued.
- **Drop list (`--drop-list`):**
  - **The second balance:** every listed copy must be a written document of its part. A row listed for a part with no
    written document fails too, because the loader cannot match it.
  - **Before the reconcile stamp (default):** a part manifest may name no list yet, but never another one.
  - **After it (`--stamped`):** every part manifest must name this list's sha256 with status `applied`.

## Evidence

Windows laptop, CPU, Python 3.12.7.

**Tests:**
- `test_large_vocab.py` and `test_store_invariants.py` together: 46 passed, plus 1 skipped here (moto is not installed).
- `test_streaming_provenance.py`, `test_shard_provenance.py` and the store tests together: 111 passed, 1 skipped.
- `pipeline/tests/test_part_invariants.py`: 50 passed after the `shard_stage()` move.
- The full suites run on Colab (Linux); the results are in the PR text.

**What the large-dictionary tests show:**
- every id, from 5 up to 1,131,071 (above 65,535 and above the block), is written and read back exactly;
- the header holds the dictionary's sha256, and `verify_shards.verify()` and its command line find 0 problems;
- without `--special-end`, all 3 documents are left out as special, and the verifier refuses the shards;
- a reserved id inside a document is still left out;
- `write_payload` gives the same bytes as G6's `write_shard` below 131,072;
- `run_shards.py` passes `--special-end` to the writer and records it;
- a rerun with another boundary into a summary written before `special_end` existed is refused.

**What the store tests cover:**
- a store in each F2 mode passes;
- these each fail: a mixed store, a part not done, an upload not queued, a payload bit flip, a changed signature file,
  wrong done-marker counts, a wrong raw sha256, rows that do not add up, drops not named by rule, a shard id in two
  uploads, a drop-list copy that is not written;
- these also fail:
  - a pin that is missing, malformed, or not what the manifests record (even when every marker agrees);
  - a run that is consistently not the approved one;
  - drop-list rows of a part with no written document;
  - a manifest that names another drop list, or, after the stamp, does not name this one;
- S3 read-back covers the part manifests, the signature files and the done markers. It fails on:
  - a changed object;
  - a missing part;
  - a local file that is not on the upload list;
  - a done marker with no upload list;
  - an upload list that disagrees with a manifest;
  - a stamped manifest that is not synced up.

  It passes through boto3 against moto.

**Real parts, end to end** ([`scripts/run_store_check.py`](scripts/run_store_check.py), [`logs/`](logs/)):
- **Inputs:** three raw parts of sample v0, worker class shared.
- **Clean stage:** `clean_job.py --claim`, with the run of record corpus-v1-stream-v13 (cleaner v1.3 `5136c82d…`, config
  `fe9534f1…`).
- **Shards stage:** `run_shards.py --no-f2` with p1536 (`e6b93a93…`), `--special-start 130725`, `--special-end 131072`,
  and #1422's `--first-shard` and `--max-shards` from the queue. p1536's block runs to the end of its vocabulary, so
  `--special-end 131072` reads as none.
- **Then:**
  - `part_invariants.py --store`, with the approved pins (p1536, F2 not run by decision, empty F2 set) and
    `--run-of-record`;
  - `s3_readback.py --store --dry-run`;
  - `verify_shards.py` in strict mode on every part.
- **Queue:** #1434's pack-first part ids (`<pack>--<split>--<file>`).
- **Why `--direct`:** `stream_v1.py` cannot run on Windows, because its local store's claims need `fcntl`. So each part's
  stages run as `stream_v1.py` runs them, and its `done_record()` writes the markers.

| Raw part | sha256 | Rows in | Written docs | Tokens | Dropped (cleaner, by rule) |
|---|---|---:|---:|---:|---|
| `train/en-fineweb-edu/part-00000.parquet` | `5f9f862f…` | 179 | 168 | 183,736 | DA-C3-003 7, DA-C5-002 1, DA-D4-001 3 |
| `train/en-fineweb-edu/part-00001.parquet` | `61072dad…` | 162 | 154 | 138,604 | DA-C3-003 8 |
| `train/ind-hi-fw2/part-00000.parquet` | `42798c01…` | 150 | 145 | 96,308 | DB-C5-016 1, DB-F3-004 2, DB-G3-003 2 |

| Code | Invariants | Read-back plan | Strict verify |
|---|---|---|---|
| this branch with main merged (#1422 and #1434), commit `95f65a15` ([`logs/main/`](logs/main/)) | **PASS**: 3 parts, 491 rows in = 467 written + 24 dropped; shards `en-fineweb-edu` `000000` and `000064`, `ind-hi-fw2` `000000`; every pin is the approved run's | 54 objects (shards, part manifests, MinHash files, done markers), sound | 0 problems on each of the 3 parts |
| before #1422 ([`logs/before-1422/`](logs/before-1422/)) | **FAIL**: `en-fineweb-edu-train-000000` is in two uploads | 21 objects (shard files only, before the review) | 0 problems on each of the 3 parts |

`verify_shards.py` passes on each folder alone; only the store check sees the collision.

**Size and speed of a 1M dictionary** ([`scripts/measure_dictionary.py`](scripts/measure_dictionary.py),
[`logs/dictionary_windows.json`](logs/dictionary_windows.json)):
- `tokenizer.json` is 27 MB.
- Loading it takes 1.1 to 1.7 s and about 290 MB of resident memory in a new process. `run_shards.py` starts one writer per
  part, so each worker needs about 0.3 GB for it.
- Encoding runs at about 2.7 M tokens/s.
- `write_payload` writes 64 M tokens (one shard) in 1.7 s.
- A dictionary with BPE merges would be larger.

## Reproduce

```
python -m pytest teams/01-data-a/shards/tests/test_large_vocab.py teams/01-data-a/shards/tests/test_store_invariants.py -q
python -I teams/01-data-a/jobs/logs/2026-12-05-c6-production-checks/scripts/run_store_check.py --direct --raw <sample v0 root> \
    --log <log dir> train/en-fineweb-edu/part-00000.parquet train/en-fineweb-edu/part-00001.parquet train/ind-hi-fw2/part-00000.parquet
python -I teams/01-data-a/jobs/logs/2026-12-05-c6-production-checks/scripts/measure_dictionary.py <scratch dir>
```

On Linux, drop `--direct` and `stream_v1.py run` streams the parts. For a production store, sync it down, then:

```
python -I teams/01-data-a/pipeline/part_invariants.py --store <synced store> --queue <store>/queue.jsonl --out <dir>     --run-of-record <run of record> --expect-pins <approved pins.json> [--drop-list <drop_list.csv> [--stamped]]
python -I teams/01-data-a/pipeline/s3_readback.py --store <synced store> --queue <store>/queue.jsonl --s3 s3://<bucket>/<store prefix> --out <receipt.json>
```

## Dependencies and blockers

1. **#1422 (TSAI, shard-number blocks) and #1434 have merged**, and main is merged into this branch. Without #1422, two parts
   of one pack write the same shard ids (see `logs/before-1422/`).
2. **Pending: integrating KE2's production dictionary and encoder.** They are not public. #1440 lists the dictionary
   `457fea39…` and encoder v2 `f88045b1…` as expected hash prefixes. G4 is to give the dictionary, its digests, vocabulary,
   EOS, reserved block and the stage contract; G1 then connects the writer and the strict verifier to it. This PR adds no
   encoder contract of its own: it makes the shard format, the writer bound, the reserved block (`--special-end`) and the
   checks ready for any vocabulary size.
3. **Pending: the G6 loader and trainer at the production vocabulary.** `dataio/loader.py` and `prepare_fineweb.py` are tied
   to the 131,072-id Brahmic tokenizer. `open_shard`, which the checks use, reads only the header and size. Coordinated with
   G6, per #1440.
4. **The S3 read-back against the real bucket** is TSAI's: it needs the bucket's credentials. moto stands in for it here.
