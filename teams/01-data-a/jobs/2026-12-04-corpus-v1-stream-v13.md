# corpus-v1-stream-v13: the run of record for cleaner v1.3 (T01 R7, 4 Dec 2026)

## Why

R7 (#1373, merged) gave the shards stage a streaming provenance mode. It reads `<run>/cfg/clean.json` next to the
`--manifest` it is given. No run folder could serve: `first-training-v1-clean/cfg/clean.json` has the older cleaner
(`b9e78f73…`) and no `minhash`, and `first-training-v1` has no `cfg/clean.json`. The instructor asked for a run of record
made with `pipeline/prepare_run.py` from the current `pipeline/clean.json` (cleaner v1.3, `5136c82d…`, `"minhash": true`),
holding `cfg/clean.json` and `pipeline_manifest.json`, and for one streamed test part through it.

## The run of record

Folder: `out/pipeline/corpus-v1-stream-v13-clean/` (run_id `corpus-v1-stream-v13-clean`, git commit `eafb9442`).

| File | sha256 | What it holds |
|---|---|---|
| `cfg/clean.json` | `fe9534f145f5ea4584459fa3dbfce8ec08c68dec2dae966666b4607a32d0b32d` | `spec_v1_3/clean.py`, pin `5136c82d…`, `"minhash": true`, the input manifest below |
| `pipeline_manifest.json` | `1fc6f5304065dd2423eeb94f5c03a3403ceb2741cb0e7990a03021c7e766ec8c` | the clean stage, 6 checks, none failed |

The clean job cleaned 76 of 76 parts (7,600 rows in, 7,313 out) with 0 errors, and wrote MinHash signatures for all 76.
Byte copies of both files, and of the clean job's summary, are in
[`2026-12-04-corpus-v1-stream-v13/run_of_record/`](2026-12-04-corpus-v1-stream-v13/run_of_record/).

## How it was made

From the repository root, on the commit above (Python 3.12.15, pyarrow 23.0.1):

```bash
PY=<python> bash teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13/run_of_record.sh <week-1 packs dir> <p1536 tokenizer.json>
```

[`run_of_record.sh`](2026-12-04-corpus-v1-stream-v13/run_of_record.sh) runs these steps and stops before writing if one
of its folders exists:

1. [`make_raw.py`](2026-12-04-corpus-v1-stream-v13/make_raw.py): 100 rows a split from each of the 38 approved packs'
   week-1 pack files, into `out/corpus-v1-stream-v13-raw/<train|heldout>/<pack>/part-00000.parquet`.
2. `jobs/2026-11-19-first-training/build_inventory.py`: 38 packs, 76 parts, input manifest sha256 `7298ba02…`.
3. `pipeline/prepare_run.py --run-id corpus-v1-stream-v13`: `run.json`, `run_clean.json` and `run_production.json`. It
   needs its bundle under `out/`, so it writes them there.
4. The bundle and the three configs are copied into
   [`2026-12-04-corpus-v1-stream-v13/inputs/`](2026-12-04-corpus-v1-stream-v13/inputs/).
5. `pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13/inputs/run_clean.json`: the
   clean stage only (`"to": "clean"`), which makes the run of record.
6. One streamed part, as a worker runs it (step 6 below).
7. The JSON files are copied into this job folder, and `cmp` checks the copies against the run's files.

## One streamed test part

`train/code-go/part-00000.parquet`, in its own worker folder (`out/corpus-v1-stream-v13-stream/w1`), holding only that
raw part. The stage commands are those of `teams/02-data-b/pipeline/stages_team1_template.json`, with the run of record's
files:

| Stage | Command | Result |
|---|---|---|
| clean | `clean_job.py --config <run>/cfg/clean.json --input-root <worker raw> --out 00-clean --only <part>` | 100 rows in, 90 out, 0 errors |
| F2 | `f2_part.py --inputs 00-clean --out 01-f2` | set `6d579bdf…`, 90 kept, 0 dropped, 0 errors |
| shards | `run_shards.py --input 01-f2 --manifest <run>/pipeline_manifest.json`, the p1536 values from `run.json`, `--dataset-version corpus-v1` | 1 shard, 90 docs, 81,638 tokens, `verified: true`, provenance `streaming` |

The part manifest (`02-shards/parts/train/code-go/part-00000.parquet.json`) records:
- the raw part's sha256 `74110f68…`;
- the cleaner `5136c82d…` and the config `fe9534f1…`;
- the F2 set `6d579bdf…`;
- overlap, dedup and apply deferred, with the drop list `""`;
- the 7 MinHash signature files kept next to the shard.

The JSON files of all three stages are in
[`2026-12-04-corpus-v1-stream-v13/streamed_part/`](2026-12-04-corpus-v1-stream-v13/streamed_part/). No Parquet, token or
signature file is committed.

## Notes

- **Test-scale input.** The staged corpus-v1 raw parts are not on this machine, so the input is 100 rows a split of each
  of the 38 approved packs, from the week-1 pack files. The cleaner pin, its config and the streaming path are the
  production ones. A production stream (the top-1M source list) needs its own input manifest, made with the same steps.
- **`--only` in the clean stage.** `cfg/clean.json` names the run's 76-part input manifest, and `clean_job.py` stops on
  any manifest part that is not under `--input-root`. A worker holds one raw part, so its clean stage needs
  `--only <part>`. `stages_team1_template.json` has no `--only` yet.
- **Part names.** Every part here is `part-00000.parquet`, one per pack and split. A stream with several parts of one pack
  needs one part name per source file in the input manifest, or its parts and shard IDs collide.
- **Local paths.** `inputs/run.json` and `run_of_record/pipeline_manifest.json` contain this machine's absolute paths (the
  tokenizer, and the run's `cfg/clean.json`). They are left as written, so the files keep the sha256 values above.
- **The configs in `inputs/` point at `out/`** (`out/corpus-v1-stream-v13-inputs/`, `out/corpus-v1-stream-v13-raw/`).
  To run them again, run `run_of_record.sh`, which makes those folders first.
