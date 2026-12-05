# R5 follow-up 2: verify_shards checks part entries and R5 folders strictly

From the review of #1349. It runs on main `98391116`, which has R5 (#1349) and the note on zero headers (#1354). Two
files change: `teams/01-data-a/shards/verify_shards.py` and its tests, plus one sentence in `shard_format_v1.md`.

## What changed

1. **A part without its sha256 in a summary written with R5** (review point 2). A summary whose settings record
   `header_sha256_slots` was written by `run_shards.py` with R5, so each written part entry has `tokenizer_sha256`. One
   without it is now named. An entry in a summary from before R5 still passes.
2. **A part sha256 that isn't a string** (point 3). A hand-edited `null` or number raised a `TypeError`. It is now a
   named problem, against the settings and against each shard's manifest.
3. **`--allow-no-header-sha` and R5 folders** (point 4). `run_shards.py` refuses to mix the two kinds of header in one
   folder, so in a folder whose summary records `header_sha256_slots`, zeros in slots 3–10 are a fault. They are named
   with or without the flag. Folders from before R5, and a check without a summary, keep the flag as it was. G5's
   `piece_check.py` is unchanged (it accepts zeros, as recorded in `shard_format_v1.md`), and so is
   `audit/check_shard.py`.
4. **Point 6:** `run.txt` ends with a part entry's `tokenizer_sha256` next to its shard's header bytes 12–43.

**Tests** (`test_verify_shards.py`):
- **New (4):**
  - the flag does not cover an R5 folder;
  - an R5 part without its sha256 is named;
  - `null` and `7` are named and do not crash (one test, run with each value).
- **Updated (2):** two tests now build a true pre-R5 summary, with no `header_sha256_slots` and no part sha256:
  - zeros pass with the flag, with that summary and with none;
  - an old summary passes.

## Commands

Run from the repository root. `out/pipeline/sample-1pct-p1536` is the 1% p1536 run of
`jobs/2026-12-02-sample-1pct-p1536/`. Its shards were written into folders outside the repository, from empty, by
`run_shards.py`:
- `r5b`: main with R5 (#1349);
- `main2`: main before R5 (`28f73b5d`).

`break_copy.py` makes two broken copies of `r5b`, each changing only the copy:
- `zero`: one header's slots 3–10 set to zero, and its manifest rehashed;
- `nopart`: one part's `tokenizer_sha256` removed from the summary.

`nullpart` is `nopart` with that value set to `null`. Main's `verify_shards.py` came from
`git archive 98391116 teams/01-data-a/shards` and ran unchanged.

```
python3 -B -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests teams/01-data-a/tests/audit/test_check_shard.py
python3 -I teams/01-data-a/shards/verify_shards.py --out <folder> --manifest out/pipeline/sample-1pct-p1536/pipeline_manifest.json \
  --tokenizer teams/03-tokenizer/release/tokenizer.json --vocab-size 131072 --eos-id 130822 \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --special-start 130725 [--allow-no-header-sha]
python3 -I teams/01-data-a/jobs/logs/2026-12-04-r5-verify-part-entries/break_copy.py <r5b> <scratch> en-dclm-train-000000 train/en-dclm/part-00000.parquet
```

## Results

One laptop, CPU only, macOS, Python 3.12.10.

### Tests (`tests.txt`)

- **Full command:** 1,315 passed, 4 skipped, 0 failed (1,560.2 s).
- **`test_verify_shards.py` alone:** 42 passed.

### `verify_shards.py`, main against this branch (`run.txt`)

| Folder | main `98391116` | this branch |
|---|---|---|
| `r5b` (R5 output, 86 shards) | 0 problems, 2.28 s | 0 problems, 1.79 s |
| `main2` (pre-R5 output) | 86 problems | 86 problems |
| `main2`, `--allow-no-header-sha` | 0 | 0 |
| `zero` (an R5 folder with one header zeroed), `--allow-no-header-sha` | **0** | 1: "no tokenizer sha256 in header slots 3-10, in a folder whose summary was written with R5 (--allow-no-header-sha does not cover it)" |
| `nopart` (an R5 summary, one part without its sha256) | **0** | 1: "the summary was written with R5, but this written part has no tokenizer_sha256" |
| `nullpart` (one part's sha256 `null`) | **`TypeError`** | 2: the part against the settings, and its shard against the manifest |

The two verify times differ by run-to-run noise. The added checks run once per part or shard of the summary.

### Point 6 (end of `run.txt`)

```
tokenizer_sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b   (part train/en-dclm/part-00000.parquet, shards_summary.json)
header           e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b   (en-dclm-train-000000.bin, bytes 12-43)
```

## Speed rule

- **No Python loop over tokens or documents is added.** The new checks are per part entry.
- **No GPU code.**
- **The `grep` audit** of the added lines in `verify_shards.py` finds none of the listed sync calls.
