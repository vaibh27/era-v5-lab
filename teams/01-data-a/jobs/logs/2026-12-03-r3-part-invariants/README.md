# T01 R3: per-part invariants and S3 read-back before raw deletion (3–4 Dec 2026)

TSAI, 3 Dec, item 3: "Invariant checker per part: rows in = kept + dropped per reason; tokens in shards = sum of
per-document tokens; read back every shard from S3 and compare sha256 before raw data is deleted."

The review repository (`era-v5-review-team-01`) holds no file for this stage, so both pieces are standalone modules in
the team folder with a function interface, as the delivery rules ask:

| File | Interface |
|---|---|
| [`pipeline/part_invariants.py`](../../../pipeline/part_invariants.py) | `check(clean_dir, ledger_dir, shards_dir, inventory, run_manifest) -> report`; CLI `--run <run> --inventory <inv> --out <dir>` |
| [`pipeline/s3_readback.py`](../../../pipeline/s3_readback.py) | `plan`, `verify(shards_dir, s3, client=, dry_run=)`, `gate(receipt, shards_dir, invariants, inventory)`; CLI `--shards --s3 --out [--dry-run]`, `--gate --invariants --inventory` |
| [`pipeline/tests/test_part_invariants.py`](../../../pipeline/tests/test_part_invariants.py) | 50 CPU tests on a made-up run, with a fake S3 client |

Both files read only what the stages already write:
- `clean_job.py`'s reports and `job_summary.json`;
- `ledger.py`'s ledger and `ledger_summary.json`;
- `run_shards.py`'s `shards_summary.json` and the shard files;
- the run's expected inventory.

They reuse three existing pieces:
- `inventory_check.py`, for the inventory checks;
- `validation_slice.py`, for the held-out slice;
- G6's `dataio.loader.open_shard`, for the `.bin` header.

Neither file changes any stage or G6's writer. Their outputs hold counts, IDs and hashes, never text.

## Review of `5a6ea2fa` (`patilvijay23`, 4 Dec) and what changed

| Finding | Change |
|---|---|
| Deletion needs both invariant PASS and S3 PASS, bound to the same run and inventory; failed, skipped or missing parts block it | `--gate` now needs `--invariants` and `--inventory`, and refuses unless all of these hold:<br>- the report is a PASS of every part;<br>- it was made from this shard folder (`shards_summary.json` sha256) and this inventory (sha256);<br>- it names every inventory part.<br>A part that is FAIL, or whose shard status is `failed` or `skipped`, blocks deletion, and so does one missing from the report. A report made without `--inventory` is refused. |
| Cleaning-report and expected-input inventories in the part coverage | Parts come from five sources: the ledger, the reports on disk, `job_summary.json`, `shards_summary.json` and the inventory. A part missing from any of them fails.<br>- `job_summary.json` must show no errors and every expected part completed.<br>- With `--inventory`, `inventory_check.py`'s checks run: parts, packs, raw sha256 and rows, input manifest, listed shard status.<br>- Each report's `input_sha256` must equal the inventory's `raw_sha256`.<br>- With `--run`, the inventory's sha256 must be the one `pipeline_manifest.json` records. A run that records one and is checked without it fails. |
| Held-out accounting | No gap is ever turned into `not_in_slice`.<br>- `not_in_slice` is accepted only for heldout parts with `validation_fraction` below 1, from the summary's own `left_out.not_in_slice`.<br>- That count must equal the slice recomputed from the ledger's doc ids with `validation_slice.in_slice`.<br>- With fraction 1.0 any `not_in_slice` fails, and any gap fails.<br>- `not_sharded` is accepted only for a folder that the summary's `--split` leaves out. |
| Reuse the existing shard header validation | `.bin` goes through `dataio.loader.open_shard`: magic, version 2, count > 0, size = 1,024 + 4 × count. `payload_bytes` must equal the file size. |
| The gate validates read hashes, sizes and complete coverage | For every object of a fresh local plan, the receipt must record:<br>- `status` ok;<br>- `sha256` = expected and `read_sha256` = expected;<br>- `read_bytes` = expected size.<br>An object missing from the receipt, or listed twice, blocks deletion. |
| Re-review of `3ca72ce6`: bind both to the same manifest list | `s3_readback.shard_identity` gives three values: the summary sha256, the manifest-list sha256 and the shard ids. `part_invariants.py` writes all three into its `run` block. The gate requires the report and the receipt to each match the local folder on all three. |
| Re-review: only the combined gate reports `raw_deletion_allowed=true` | `verify()` and the read-back CLI always write `"raw_deletion_allowed": false` and record the result as `verified`. The gate checks `verified`. |
| TSAI, 4 Dec: write the receipt through a temp file and rename | `write_receipt` writes `<out>.tmp`, flushes and fsyncs it, then `os.replace`s it over `<out>`, and removes the temp file on any failure. A killed read-back leaves the old receipt or none, never a half-written one. |
| TSAI, 4 Dec: make `--check-local` the default | `--check-local` is now on by default (`--no-check-local` turns it off). It is the only check that catches a payload bit flip with the size and header unchanged; `part_invariants.py` reads only the header and the index. The receipt records `check_local`, and `--gate` refuses a receipt made without it. |
| Intentional held-out exclusions vs actual drops | Each part and the totals report `dropped` and `excluded` separately:<br>- `dropped`: `clean:<rule>`, `dedup:removed`, `f2:*`, and the writer's secret/empty/special/roundtrip/oversize;<br>- `excluded`: `shard:not_sharded` and `shard:not_in_slice`.<br>Rows in = written + dropped + excluded. |

## What is checked

**Rows, per raw part:** rows in = rows written + rows dropped + rows excluded, with every reason named. Two sources
must agree at each step:
- report and ledger: rows in, and the cleaner's drops;
- the report's drops per rule must add up to its drop count. The cleaner stops at the first drop, so each dropped
  document has exactly one rule;
- ledger and shard summary: rows that reached the final part, `rows_in_part` and `rows_read`;
- summary: written + left out + not in slice = final rows.

**Tokens, per part and per shard:**
- per part: the summary's tokens = the sum of its shard entries = the sum of `n_tokens` over the part's rows in
  `docs.parquet`, with matching doc counts;
- per shard, these must all be equal:
  - the manifest's `token_count`;
  - the sum of `n_tokens`;
  - the header count from `open_shard`;
  - the index's last offset.

  `doc_count` = docs rows = index entries − 1.

**S3 read-back:** every shard that `shards_summary.json` lists as written is read back, as 5 objects: the manifest,
`.bin`, `.idx.npy`, `.docs.parquet` and the quality report. `shards_summary.json` and `cleaning_pipeline.json` are read
back too.
- Objects are streamed and hashed in memory with `--workers` threads.
- Expected hashes come from the local folder the writer made, never from S3.
- The receipt sets `verified` only for a real run in which every written shard is covered and every object matched.
- A receipt never allows deletion on its own: its `raw_deletion_allowed` is always false. Only `--gate` can report true,
  and only with the invariants PASS.

## Evidence

Hardware: one laptop, CPU only (Windows, Python 3.12.7, pyarrow 23.0.1, numpy 2.4.3, torch 2.13.0+cpu for
`dataio.loader`). No network was used.

**Tests**

```
$ python -m pytest -q teams/01-data-a/pipeline/tests/test_part_invariants.py
.....................................                                    [100%]
41 passed in 36.62s
```

25 tests were added for the two reviews and TSAI's note. They are negative fixtures for each finding:

| Area | What fails |
|---|---|
| Sliced held-out (fraction 0.5) | It passes only with the recomputed `not_in_slice`, which is reported as excluded. It fails on a gap, and on a wrong count. |
| Unsliced held-out (fraction 1.0) | It fails on a claimed `not_in_slice`, and on a gap. |
| `not_sharded` | It fails when `--split` shards that folder. |
| Shard header | Version 3 is rejected by `open_shard`, and so is an oversized `.bin`. |
| Coverage | It fails on:<br>- a missing report;<br>- an incomplete clean job;<br>- an inventory part missing from the run;<br>- a run part not in the inventory;<br>- a raw sha256 that is not the inventory's;<br>- a missing or different recorded inventory. |
| Receipt and local check | A write killed half way leaves the old receipt or none, and no temp file. A payload bit flip with size and header unchanged passes the invariants but fails the default read-back's local check. |
| Gate | It refuses:<br>- a receipt made with `--no-check-local`;<br>- a report and a receipt on different manifest lists;<br>- failed invariants;<br>- invariants made without the inventory, or against another one;<br>- an inventory part missing from the report;<br>- a missing report;<br>- a wrong `read_sha256` or `read_bytes`;<br>- a missing or duplicated object;<br>- a gate CLI call without `--invariants`/`--inventory` (exit 2). |

Full pipeline suite (3 Dec, before the review, on this machine):
- this branch: `857 passed, 40 failed`;
- main `17450ab3`: `841 passed, 40 failed`.

The same 40 tests fail on both (29 in `test_clean_job.py`, 11 in `test_run_pipeline.py`). They are Windows-only, e.g.
`resource.RUSAGE_CHILDREN` (POSIX only) and H3's path checks.

R3 adds only new files. On 4 Dec the branch was rebased onto main `d5d32e74` (R1, R2 and R4 had landed), and it merges
cleanly with main `28f73b5d`.

**A real local pipeline run**

The run is `run_pipeline.py` on a subset of sample v0, with its expected inventory: 38 packs, 86 parts, 48 shards. It
went through the cleaner, dedup, F2, ledger, reconcile and the shard stage, with the p1536 tokenizer.

```
$ python -I teams/01-data-a/pipeline/part_invariants.py --run <run> --inventory <run inputs>/expected_inventory.json --out <out>
{"ok": true, "parts": 86, "parts_failed": 0, "shards": 48, "rows_in": 21225, "written_docs": 14002,
 "written_tokens": 14546589, "dropped": {"clean:<52 rule ids>": 512, "dedup:removed": 1, "f2:dropped": 24, "shard:secret": 45},
 "excluded": {"shard:not_sharded": 6641}, "inventory_sha256": "1fea084d…"}                                  exit 0
```

The counts follow one chain:
- 21,225 rows in = 14,002 written + 582 dropped (512 + 1 + 24 + 45) + 6,641 excluded;
- the 6,641 are the 38 held-out parts, not sharded by `--split train`, as the inventory expects.

Every number agrees with the stages' own summaries, which were computed separately:
- the cleaning job: input 21,225, drop 512;
- the ledger: kept 20,688, removed by dedup 1, dropped by F2 24;
- the reconcile: 14,002 in shards;
- `shards_summary.json`: 14,002 docs and 14,546,589 tokens.

The run took about 11 seconds.

Without `--inventory` the same run fails, with exit 1: "the run records an expected inventory (…); give --inventory".

```
$ python -I teams/01-data-a/pipeline/s3_readback.py --shards <run>/shards --s3 s3://example-bucket/corpus-v2/shards \
      --out dry.json --dry-run
{"dry_run": true, "counts": {"shards": 48, "objects": 242, "ok": 0, "failed": 0, "bytes": 59115385},
 "verified": false, "raw_deletion_allowed": false}                                    exit 0

$ python -I teams/01-data-a/pipeline/s3_readback.py --gate dry.json --invariants part_invariants.json \
      --inventory expected_inventory.json --shards <run>/shards --s3 s3://example-bucket/corpus-v2/shards
{"raw_deletion_allowed": false, "problems": ["the receipt is from a dry run", "the receipt is not a verified read-back",
 "242 object(s) not read back with the expected sha256 and size, ..."]}               exit 1

$ python -I teams/01-data-a/pipeline/s3_readback.py --gate dry.json --shards <run>/shards
s3_readback.py: error: --gate needs --invariants and --inventory: deletion needs the invariants PASS too   exit 2
```

A gate that can pass was also checked end to end. A stand-in client served each object from the local shard folder
under its S3 key: 242 objects, all ok.
- The receipt said `verified` true and `raw_deletion_allowed` false, with `check_local` true by default.
- The same read-back with `--no-check-local` is refused by the gate.
- The report's `run` block named the same manifest list (`77ca676e…`) and 48 shards.
- With the PASS report and its inventory, the gate returned no problems.
- With a report made without `--inventory`, it refused: "not a PASS", "checked without the expected inventory".

This shows only the gate's logic. It is not an S3 verification.

## Follow-up after the merge: review comments on #1337 (4 Dec)

| Comment | Change |
|---|---|
| `sourav-dhar` 1: held-out `not_sharded` parts were cleared too | `--gate` lists the raw parts it clears, `raw_parts_cleared`: parts whose rows are all written to the verified shards or dropped by the pipeline. A part with excluded rows (`shard:not_sharded`, `shard:not_in_slice`) is in `raw_parts_not_cleared` with why. `--cleared-out` writes both lists; the deletion step deletes only the cleared ones. |
| `sourav-dhar` 2: the gate trusted the receipt's prefix | `--gate` requires `--s3` (and takes `--layout`) and refuses a receipt of another prefix, such as a rehearsal bucket. |
| `sourav-dhar` 3: unknown or negative `left_out` keys | Only `shard_writer.LEFT_OUT` + `not_in_slice` are accepted, with whole numbers >= 0. The list is tested equal to the writer's. |
| `sourav-dhar` 3: `dedup:removed` by rule | Split by the ledger's `dedup_match_rule`: `dedup:H1`, `dedup:H2`, `dedup:H3`. The real run gives `dedup:H2` 1. |
| `sourav-dhar` 3: a truncated `.idx.npy` / `.docs.parquet` | A per-shard problem naming the shard; the report is still written. |
| `sourav-dhar` 3: the ledger read whole | It is read in batches of 65,536 rows (`iter_batches`). |
| `sourav-dhar` 3: botocore pool below `--workers` | The client gets `max_pool_connections` = max(10, `--workers`) and standard retries (5 attempts). |
| `sourav-dhar` 3: the tokenizer in the record | The `run` block records `tokenizer_sha256` and `eos_token_id` from the shard manifests, and more than one fails. |
| `sourav-dhar` 4: stale log lines | Corrected above. |
| `kunal2016`: R2's global drop list | `--drop-list drop_list.csv` adds a second balance per part: written = served + `drop_list:H1` + `drop_list:H2` + `drop_list:licence`, the list's own reasons. Every listed copy must be a written document of its part (the loader's "unmatched"). Rows of a part with no shard are counted apart, and a row naming no part of the run fails. The `run` block records the list's sha256, the same value R7's reconcile names in each streamed part's manifest. |

Tests: 50 passed (9 new). The real local run with its inventory still passes, 86 of 86 parts; it now shows `dedup:H2` 1
and names the p1536 tokenizer (`e6b93a93…`) and EOS id 130822.

## What TSAI runs (needs AWS; not run here)

```
python -I teams/01-data-a/pipeline/part_invariants.py --run <run> --inventory <expected_inventory.json> --out <out>
python -I teams/01-data-a/pipeline/s3_readback.py --shards <run>/shards --s3 s3://<bucket>/<prefix> --out receipt.json \
       --workers 16 [--layout pack-split]
python -I teams/01-data-a/pipeline/s3_readback.py --gate receipt.json --invariants <out>/part_invariants.json \
       --inventory <expected_inventory.json> --shards <run>/shards --s3 s3://<bucket>/<prefix> [--layout pack-split] \
       --cleared-out cleared.json && <delete only the raw parts in cleared.json's raw_parts_cleared>
```

It uses boto3 with its default credential chain; no keys are read or written. **The real S3 read-back has not been
run.** Raw deletion stays blocked until a successful production verification is recorded.

## Limits

- Ledger mode B, one row per raw document, is required: `ledger.py --raw`, as `run_pipeline.py` runs it. The ledger
  must also have `pack_id` and `doc_id` for a sliced run.
- `.bin` validation imports G6's `dataio.loader`, which imports torch, as `shard_writer.py` already does.
- Recomputing the held-out slice hashes each held-out final document once. Held-out is about 1% of a run.
- The default local check also reads every local shard file once, as much again as the S3 read-back, from local disk.
- The S3 check streams whole objects. At 256 MiB per shard and 1T tokens, that is about 4 TB to read back. With
  `--workers` it is network-bound on TSAI's side; the throughput there is not measured here.
