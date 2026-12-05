# R4 follow-up 2: normalizer pin, Team 9's set check, in-memory edge cases, evidence, boundaries

This follows #1313 and #1323 (both merged) and comes from the review on #1313. It runs on main `7f466213`.

Two files from #1313 change:
- `teams/01-data-a/pipeline/f2_part.py`: sha256 `3b9fc6bea233e0954900616ca049aef423fd8b29fcdec31c9f8d1c69e566fd2a` (it was
  `ed79d25d…` after #1323);
- `teams/01-data-a/pipeline/tests/test_f2_part.py`: 44 tests (34 after #1323).

The job logs of #1313 and #1323 are unchanged.

## What changed

1. **The token cache is pinned to G9's normalizer files.**
   - The cache rebuilds g9-v2's words with G9's own functions, but the loop around them is written in f2_part.
   - So it runs only while `normalize.py` and `g1_spec_v1_normalize.py` (teams/09-evaluation/decontam) have the sha256
     in `NORMALIZE_SHA256`.
   - When either differs, f2_part prints why and uses G9's own `words_with_offsets`, so the answers stay G9's.
2. **Team 9's set check and pin (#1307).**
   - The set is checked by `fpset.verify_set` with the pin, in place of f2_part's copy of the older checks.
   - `fingerprints()` refuses to load unless Team 9's `fpset.PINS["v32"]` and `fpset.PRODUCTION_VERSION` name the same
     set as `SET` and `SET_SHA256`.
3. **In-memory edge cases.**
   - A `string_view` text column (polars can give one) is cast to `large_string` for the canary pass, which needs
     string or large_string.
   - `check_part` casts `string_view` and `binary_view` columns to `large_string` and `large_binary`, since pyarrow's
     `filter` has no kernel for the view types.
   - `check_part` refuses a set that is not the whole pinned set (another set_sha256, or only some benchmarks), unless
     it is called with `pinned=False`.
   - The in-memory report has `set_version`.
4. **Evidence.**
   - `summaries/` holds the `f2_summary.json` of every run in #1313, #1323 and here, with their input paths made
     relative. `compare_summaries.py` checks the per-part `output_sha256` across runs.
   - `cap1_g9_earlier.log` is G9's earlier Cap1 run, which #1313 quotes but did not commit.
5. **Named boundaries**, on a made-up set of one item: 13 prose words flagged, 12 not; one word changed in 13 not
   flagged; 20 code tokens flagged, 19 not. Each is also checked against G9's own `check()`.

The new tests:
- the cache turns off when a normalizer sha256 differs, and the answers stay G9's;
- `verify_set` is called with the pin, and another set is refused;
- the two teams' pins must agree;
- a `string_view` column gets the same answers;
- `check_part` refuses another set and a partial one;
- the five boundaries.

## Commands

Run from the repository root. `<diagnosis packs>` is #1136's input, the 38 Week-1 diagnosis pack Parquets.
`../Cap1-packs` is all of tokenizer sample v0, uncleaned.

```
python3 -B -m pytest -p no:cacheprovider teams/01-data-a/pipeline/tests/test_f2_part.py -q
python3 -B -m pytest -p no:cacheprovider teams/01-data-a/pipeline/tests -q

/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_part.py --inputs <diagnosis packs> --out <f2_part>
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_part.py --inputs ../Cap1-packs --out <f2_part> --workers 6
/usr/bin/time -l python3 -I -B teams/01-data-a/jobs/logs/2026-12-04-r4-f2-reuse-check/harm_f2_part.py \
  --packs <diagnosis packs> --out v32_validation_f2_part.json

python3 -I -B teams/01-data-a/jobs/logs/2026-12-04-r4-f2-review-followup/compare_summaries.py \
  teams/01-data-a/jobs/logs/2026-12-04-r4-f2-review-followup/summaries/cap1_*.json
```

G9's reference runs are those of #1313's job log (`ref_run_f2_v32.py`).

## Results

One laptop, CPU only, macOS, Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1. Each run started cold.

### Tests (`tests.txt`)

44 tests pass. Data A's whole pipeline suite gives 948 passed, 2 skipped, and its 7 warnings all come from
`test_clean_job.py`.

### The 38 diagnosis packs (19,000 docs), one process

| | G9's check (#1313) | f2_part `3b9fc6be`, run 1 | run 2 |
|---|---:|---:|---:|
| Dropped / errors | 30 / 0 | 30 / 0 | 30 / 0 |
| Set load | 14.3 s | 7.0 s | 6.9 s |
| Wall time | 140.0 s | 108.3 s | 108.0 s |
| Maximum resident set size | 1,498.6 MiB | 1,054.2 MiB | 1,184.0 MiB |

All 38 parts of both runs are byte-identical to G9's reference output, and every `.f2.json` is equal apart from
`seconds` and `run_f2_py_sha256`. `compare_summaries.py` gives 38 of 38 for every diagnosis run in `summaries/`.

### All of tokenizer sample v0 (86 parts, 1,444,766 docs), 6 workers

| | G9's check (#1313) | G9's check, earlier run | f2_part `c361cd93` (#1313) | `ed79d25d` (#1323) | `3b9fc6be` (here) |
|---|---:|---:|---:|---:|---:|
| Dropped / errors | 2,632 / 0 | 2,632 / 0 | 2,632 / 0 | 2,632 / 0 | 2,632 / 0 |
| Wall time | 1,727.6 s | 1,669.0 s | 1,443.4 s | 1,253.6 s | **1,227.2 s** |
| Docs per second | 836.6 | 865.8 | 1,001.2 | 1,152.8 | **1,177.7** |
| User CPU time | 8,403.0 s | 8,220.4 s | 7,115.7 s | 6,780.1 s | 6,776.3 s |
| Maximum resident set size (largest process) | 1,324.3 MiB | 1,134.0 MiB | 852.1 MiB | 815.4 MiB | 927.3 MiB |

- **Parity:** `compare_summaries.py` on the five `summaries/cap1_*.json` gives 86 of 86 parts with the same
  `output_sha256` for every run. The run here also has every `.f2.json` equal to G9's apart from `seconds` and
  `run_f2_py_sha256`.
- **Variation:** the three f2_part runs have the same F2 check, and their wall time varies by 17.6%. G9's two runs vary
  by 3.5%.
- **Wall time against G9's check:**
  - 13.5% less (1.16x) for the pair run back to back: G9's earlier run, then `c361cd93`;
  - 13.5% to 29.0% less (1.16x to 1.41x) over all six pairings.
- **Other reductions over the six pairings:** user CPU time is 13.4% to 19.4% lower, and the peak is 18.2% to 38.4%
  lower.
- **Memory measured:** the workers start by spawn, so each loads the set. The maximum resident set size is the largest
  process, not the job's total.

### Harm test on the gold sets, f2_part `3b9fc6be` as the checker

This is #1323's `harm_f2_part.py`, with `validate_f2.py`, `harm_test.py` and `f2_rule.py` unchanged:
- it passes 31 of 31 packs, both for F2 alone and for clean then F2, on 4,137 gold documents;
- the per-pack lines and dropped gold documents are the same as G9's check on v3.2 (#1313's `gold_v32.log`);
- it took 35.7 s, with a 1,041.6 MiB peak.

## Speed rule

- **Hardware:** one laptop, CPU only. No GPU code, so no sync check.
- **No Python loops over rows, documents or tokens in the lookup:** yes, as in #1313. The new checks run once per set
  load or once per part.
- **Static audit:** the three greps find the same 7 lines as in #1313, all numpy calls on the CPU.

## Production-adoption dependencies (separate)

This PR does not change the production F2 configuration. These stay separate:
- **Linux:** a run where the workers fork and share the set. The job's total memory (PSS of main and the workers) is
  TODO on Linux.
- **Data A's shard audit:** `audit/check_shard.py` accepts only v2's `decontam_set_sha256`. That file belongs to its
  owners.
- **Team 9's shard checks:** #1307 adds `--expect-set-sha256` and `fpset.PRODUCTION_VERSION`. Passing them for
  production shards is part of the run setup.
- **Data B's `stream_v1` template:** its F2 stage calls `run_f2_v3.py`. It is Data B's to point at `f2_part.py`.
- **The order of R2 and F2 in the stream:** R2 signs documents before F2 runs. How a document dropped by both, or a
  dedup survivor dropped by F2, is counted is for R3's per-reason accounting.
- **TSAI's rulings:** adopting v3.2 and this script for production F2, and the MATH matches in code packs (#1148).

## Files

- `tests.txt`: both test commands and their output.
- `diagnosis_f2_part_1.log`, `diagnosis_f2_part_2.log`: the diagnosis runs.
- `cap1_f2_part.log`: the Cap1 run.
- `cap1_g9_earlier.log`: G9's earlier Cap1 run (the reference script's code, run from outside the repository).
- `harm_f2_part.log`, `v32_validation_f2_part.json`: the harm test and its report (ids, item ids, coverage and offsets,
  no text).
- `summaries/`: the `f2_summary.json` of every Cap1 and diagnosis run, input paths made relative.
- `compare_summaries.py`: the per-part `output_sha256` check across runs.
