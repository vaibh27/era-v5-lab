# T01 R7: streaming provenance for the shards stage (4 Dec 2026)

## The problem

TSAI and KE2 found this on a real part. The shards stage (`run_shards.py` → `shard_writer.py` → `provenance.load`)
requires the whole chain to be recorded in `<run>/pipeline_manifest.json`: clean, overlap, dedup, apply and F2, with
`remove_list.csv`, `dedup_groups.csv`, `overlap_summary.json`, `apply_dedup_summary.json` and
`cleaning_pipeline.json`.

The streaming pipeline (`teams/02-data-b/pipeline/stream_v1.py`) works differently:
- it runs clean, F2 and shards per part, in a worker's folder;
- the cross-part stages run once over all parts afterwards, and `dedup/global_dedup.py` writes ONE drop list, which the
  loader applies;
- shards are not rewritten.

So a streamed part could not pass provenance. The test
`test_the_full_chain_mode_still_refuses_a_part_without_overlap_dedup_and_apply` shows the old refusal.

## TSAI's decision, as built

The shards stage keeps TSAI's shape:

```
python -I teams/01-data-a/shards/run_shards.py --input <F2 output dir> --manifest <run>/pipeline_manifest.json \
    <tokenizer arguments> --dataset-version corpus-v1 --out <out dir>
```

Clean is `clean_job.py --config <run>/cfg/clean.json --input-root <raw> --out <dir>`, and F2 is
`f2_part.py --inputs <clean dir> --out <dir>`.

**No new flag.** A part that is not under `<run>/final` is a streamed part (`provenance.mode_of`). A worker's F2
output never is under it, so `provenance.load` checks such a part in streaming mode, which needs **no overlap, dedup or
apply record** in the manifest. A part under `<run>/final` takes the full chain, unchanged.

| In streaming mode, provenance requires | Where it is checked (`provenance.load_streamed`) |
|---|---|
| the cleaner pin (`cfg/clean.json`, sha) and the part's clean summary | `<run>/cfg/clean.json`, next to the manifest, gives `clean_sha256`. The clean job's `job_summary.json` is found from the F2 report's own `input` (the cleaned part F2 read). It must:<br>- name that `clean_sha256`;<br>- have `config_sha256` = that file's sha256;<br>- have no errors.<br>The part's entry gives the raw sha256, the cleaned sha256, rows, actions and drop reasons. |
| the F2 result for the part (`.f2.json`, set `6d579bdf`) | `<part>.f2.json` must have:<br>- `output_sha256` = the part;<br>- `input_sha256` = the clean job's `output_sha256` (F2 reads the clean output directly);<br>- `input` = that cleaned part;<br>- `set_sha256` = `f2_part.SET_SHA256`, `6d579bdf…`;<br>- no errors;<br>- counts that match. |
| the tokenizer or dictionary sha | `shard_writer.py` checks the tokenizer against `--tokenizer-sha256`, as before, and the part manifest records it. |
| overlap, dedup and apply deferred, the drop-list version empty | `cleaning_pipeline.json` is `streaming_record()`, the same bytes for every part of one config and F2 set: dedup `deferred to the global drop list`, `drop_list_sha256: ""`. The part manifest has `drop_list: {"sha256": "", "status": "deferred…"}`. |
| a final reconcile step, once after the global dedup | `shards/reconcile_drop_list.py`. |

From the manifest, streaming mode reads only `tool`, `run_id`, `git_commit` and any failed check (which stops the part).
The summary records the mode (`settings.provenance`), so one shard folder never mixes the two modes.

**Part manifest.** `shard_writer.py` writes `<out>/parts/<split>/<pack>/<part>.json` (`part-provenance-v1`) for every
streamed part that passes provenance, with or without a shard. It holds counts, IDs and hashes, never text:
- the raw part's sha256;
- the clean and F2 records;
- the final part's sha256 and rows;
- the tokenizer sha256 and `cleaning_pipeline_sha256`;
- the deferred stages and the drop-list slot.

The shard manifests keep the shard-v1 template exactly.

**Reconcile** (`reconcile_drop_list.py --parts <folder> --drop-list drop_list.csv --global-summary
global_dedup_summary.json --out reconcile.json [--stamp]`).
- `--stamp` names the applied list in every part manifest: its sha256, which is the loader's identity of the list in
  `dataio/mixture/droplist.py`, plus the summary's sha256 and the rows it drops in the part.
- It refuses, all or nothing, when:
  - a manifest names another list (a mismatch);
  - the summary does not name this `drop_list.csv`;
  - a part the global job read has no manifest;
  - a manifest is for a part the global job did not read;
  - a cleaned sha256 is not the one the global job signed;
  - a drop-list row names a part with no manifest.
- A second run changes nothing.

## What a streamed part's folders must hold (confirmed by TSAI on a real run)

- **The F2 stage's input folder** (`f2_part.py --inputs <clean dir>`) is the clean job's output. The cleaned part and
  the clean job's `job_summary.json` must sit together in it: `<clean dir>/<split>/<pack>/<part>.parquet` next to
  `<clean dir>/job_summary.json`. Provenance finds the summary from the F2 report's `input`.
- **The F2 output** must keep `<split>/<pack>/<part>.parquet` (with `<part>.parquet.f2.json` next to it), because the
  split, pack and part come from that path.
- **`<run>/cfg/clean.json` must sit next to the `--manifest`.** The run of record is the folder that holds both.
- **Each source file needs its own part name within a pack and split.** The part manifest, the global drop list and the
  loader all name a part by split, pack and part name. Two workers that stream two source files under the same name
  (both `part-00000.parquet`) are refused by the reconcile step, which names both raw sha256 values; they are never
  mixed. Test: `test_two_parts_of_one_pack_from_two_workers`.
- **MinHash on in the config of record.** The run of record's `cfg/clean.json` is generated from
  `pipeline/clean.json` (`run_clean.json`'s `stages.clean.settings`), which now sets `"minhash": true` (R2). Streaming
  provenance refuses a config without it, and a part whose clean job recorded no signature files.
  Tests: `test_a_streamed_part_made_with_the_config_of_record_keeps_its_signatures`,
  `test_a_config_without_minhash_is_refused_for_streaming`, `test_a_part_whose_clean_job_signed_nothing_is_refused`.
- **Dictionary mode.** The tokenizer-file checks (`shard_writer.tokenizer_file_problem`) are skipped when no
  `--tokenizer` is given (only `--dictionary`), so they never crash on `None`.
- **MinHash signatures.** The shards stage copies the part's signature files (`<clean dir>/minhash/<split>/<pack>/<part
  stem>.*`, R2's input to `global_dedup.py`) into `<out>/minhash/...`. Each copy is checked against the sha256 the clean
  job recorded. They are uploaded with the shards, because `stream_v1` uploads only the last stage's folder and then
  deletes the work folder. The part manifest names them.

## The four questions

1. **Where is the raw file's sha256 kept once the raw file is deleted?** In the part manifest, `raw_input.sha256` and
   `raw_input.part`, from the clean job's summary.
   - `stream_v1` uploads only the last stage's folder (the shards output) and deletes the work folder after a verified
     upload, so the part manifest is there and goes up with the shards.
   - Shard manifests keep `inputs_sha256`.
   - A part with no shard still has its part manifest.
2. **Does a streamed part produce a `.f2.json`, and what does provenance read from it?** Yes: `f2_part.py` writes
   `<part>.parquet.f2.json`. Provenance reads:
   - `output_sha256`, `input_sha256` and `input` (this is how it finds the clean job's summary);
   - `set_sha256`;
   - `errors`;
   - `rows`, `kept` and `dropped_by_f2`;
   - `dropped`, which goes to the shard quality report.

   The part manifest keeps these fields and the report's sha256. A missing report stops the part. (`run_f2_v3.py` also
   writes `.f2.json`, but with set v3 `db85c9a0`, which streaming provenance refuses.)
3. **Does the part need the global dedup list before the shards stage?** No. Nothing reads a drop list at part time, and
   the slot is `""`. The list is named only afterwards, by the reconcile step.
4. **Does `run_shards` handle a part with no local `final/` file?** It needs the part on local disk while it runs: it
   tokenizes it, and `verify_shards` re-reads each shard's first and last documents from it.
   - The worker guarantees this: the stages run before the upload, and raw data and local outputs are deleted only after
     a verified upload. A part without a done marker restarts from its download.
   - A folder with no part makes `run_shards` stop with exit 1 and write nothing, so a gone part is never recorded as
     done.
   - After the upload, only the reconcile step runs, on the uploaded part manifests.

## The tokenizer arguments

TSAI's shape names `--dictionary <tokenizer dir> --encoder <encoder binary> --threads <N> --special-end <E>`. These come
with KE2's tokenize stage (`ke2/tokenize-stage-top1m`), which is not public yet. R7 does not add them, because their
format is KE2's. Provenance and the part manifest read only `--input` and `--manifest`, plus the tokenizer sha256 the
writer already checks, so they compose with KE2's arguments unchanged. Here the tokenizer is still `--tokenizer
<tokenizer.json>` with the spec arguments. The tests use our own small dictionary: a byte-level BPE trained in the test,
with `<|endoftext|>` as its EOS, `--dataset-version corpus-v1`, and no `--any-tokenizer`.

## Evidence

Laptop, CPU only: Windows, Python 3.12.7, pyarrow 23.0.1, numpy 2.4.3.

**R7 tests:** `shards/tests/test_streaming_provenance.py`, 42 passed in 14 s.

**One real part, end to end, in TSAI's shape, on cleaner v1.3** (`train/code-go/part-00000` of the local sample v0
subset). The run folder holds `cfg/clean.json` made from `pipeline/clean.json` at main after #1342 (v1.3 pin `5136c82d…`,
`"minhash": true`, `unsupported_policy` refuse) and a `pipeline_manifest.json` that records no stage.

| Stage | Result |
|---|---|
| `clean_job.py --config <run>/cfg/clean.json` (cleaner v1.3 `5136c82d…`) | 300 rows in, 276 out (24 dropped), 0 errors; 6 MinHash signature files |
| `f2_part.py --inputs <clean dir>` (set `6d579bdf…`) | 276 rows, 276 kept, 0 errors; 33.6 s, 28.9 s of it loading the set |
| `run_shards.py --input <F2 dir> --manifest <run>/pipeline_manifest.json` (G6's baseline tokenizer) | 1 shard, 276 docs, 246,491 tokens; `verified: true`; mode streaming. The doc that v1.2 left out as secret is now masked by v1.3's key rule (R6). |
| part manifest | raw sha256 `c165f0ed…`, cleaned `7d813df1…`, F2 set `6d579bdf…`, 7 signature files kept in `<out>/minhash/train/code-go/`, drop list `""` |
| `global_dedup.py` reading the **kept** signatures in the shards output | complete: 276 documents, 0 dropped |
| `reconcile_drop_list.py` check, then `--stamp` | ok; the part manifest names drop list `11360cc5…` (status applied) |

An earlier run of the same part on v1.2 (`d2fc1ee5…`) gave 275 docs and 1 left out as secret, with the same chain.

**Shards and shard-stage pipeline suites:** see the PR text (this branch vs main, same machine).

## Observations for TSAI and KE2 (not changed here)

- Fixed after TSAI's review: the shards stage keeps the clean stage's `minhash/` signature files (above), and
  `stages_team1_template.json` now runs `f2_part.py`.

