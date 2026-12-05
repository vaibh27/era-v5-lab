# R4 follow-up: reuse a part only when its code and output sha256 match

This follows #1313 (merged) and comes from its review. It runs on main `360555a2`, which has #1313 and Team 9's R3
(#1307).

Two files from #1313 change:
- `teams/01-data-a/pipeline/f2_part.py`: sha256 `ed79d25ddd740056e494533efd88d14b93bf376a19201c5033d547df0b8e955f` (it was
  `c361cd93…` in #1313);
- `teams/01-data-a/pipeline/tests/test_f2_part.py`: 34 tests (24 in #1313).

The merged job log `2026-12-03-r4-f2-per-part/` is unchanged. This folder adds the runs of the new `f2_part.py`, and its
f2_part numbers supersede that folder's.

## What changed

**1. Reusing a part done before.** `run_file` reuses an earlier output, as `run_f2.py` does, but only when `reusable()`
passes:
- the report reads as JSON;
- the report names the same input sha256 and set_sha256;
- the report names the same code: `run_f2_py_sha256`, this file's sha256 or the `--script`'s;
- the output exists, and its sha256 is the report's `output_sha256`.

Otherwise the part is done again, and stderr says why. `run_f2.py` checks only the input, the set and that the output
exists. So a part written by other code, or an output changed or cut short since, would be reused there.

**2. Ten new tests.**
- Reuse by the same code, without rewriting the output.
- The part is done again for:
  - other code;
  - an output with one byte changed, cut short or removed;
  - a report that is not JSON, a list or empty;
  - another fingerprint set or another input.
- f2_part's pin is Team 9's production pin: `fpset.PRODUCTION_VERSION` and `fpset.PINS` (#1307) name v3.2 and
  `6d579bdf…`.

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
```

The resume check (`resume.log`) runs the diagnosis command again into the same `--out`. It runs it once more after
changing one byte in the middle of one part's output.

G9's reference outputs are those of the merged job log (`diagnosis_g9.log`, `cap1_g9.log`, from its `ref_run_f2_v32.py`).

## Results

One laptop, CPU only, macOS, Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1. Each run started cold.

### Tests (`tests.txt`)

34 tests pass. Data A's whole pipeline suite gives 938 passed, 2 skipped on `360555a2`, and its 7 warnings all come
from `test_clean_job.py`.

### Resuming (`resume.log`)

1. f2_part was run again into the folder of diagnosis run 2. It reused all 38 parts and changed none.
2. One byte in the middle of `en-dclm.parquet`'s output was changed, and f2_part was run again. It reused 37 parts and
   did that one again ("the output's sha256 is not the report's"). The part is byte-identical to run 1's again.

### The same output as G9's check

**The 38 diagnosis packs (19,000 docs), one process.** All 38 parts of each run are byte-identical to G9's reference
output. Every `.f2.json` is equal apart from `seconds` and `run_f2_py_sha256`, and runs 1 and 2 give the same
`output_sha256` for every part.

| | G9's check (merged log) | run 1 | run 2 | run 3, on `360555a2` |
|---|---:|---:|---:|---:|
| Dropped / errors | 30 / 0 | 30 / 0 | 30 / 0 | 30 / 0 |
| Set load | 14.3 s | 7.2 s | 6.9 s | 7.4 s |
| Wall time | 140.0 s | 106.4 s | 106.6 s | 107.7 s |
| Maximum resident set size | 1,498.6 MiB | 1,253.3 MiB | 1,096.9 MiB | 1,105.3 MiB |

**All of tokenizer sample v0 (86 parts, 1,444,766 docs), 6 workers.** All 86 parts are byte-identical to G9's reference
output, and all 86 `.f2.json` are equal apart from `seconds` and `run_f2_py_sha256`.

| | G9's check (merged log) | G9's check, earlier run | f2_part (here) | f2_part in #1313 |
|---|---:|---:|---:|---:|
| Dropped / errors | 2,632 / 0 | 2,632 / 0 | 2,632 / 0 | 2,632 / 0 |
| Wall time | 1,727.6 s | 1,669.0 s | **1,253.6 s** | 1,443.4 s |
| Docs per second | 836.6 | 865.8 | **1,152.8** | 1,001.2 |
| User CPU time | 8,403.0 s | 8,220.4 s | 6,780.1 s | 7,115.7 s |
| Maximum resident set size (largest process) | 1,324.3 MiB | 1,134.0 MiB | **815.4 MiB** | 852.1 MiB |

- **The F2 check code:** f2_part in #1313 (`c361cd93`) has the same check as `ed79d25d`; a fresh run never reuses a
  part.
- **Variation:** wall time varies between runs of the same code on this laptop, by 13% for f2_part here.
- **Wall-time reduction against G9's check:** 13.5% for the pair run back to back (G9's earlier run, then f2_part in
  #1313), and 13.5% to 27.4% over the four pairings.
- **Other reductions over the four pairings:** user CPU time 13.4% to 19.3%, and the peak 24.9% to 38.4%.
- **Memory measured:** the workers start by spawn, so each loads the set. The maximum resident set size is the largest
  process, not the job's total.
- **The base:** runs 1 and 2 and the Cap1 run were on main `6419e51b`. Between `6419e51b` and `360555a2`, the only change
  in the files F2 uses is G9's `fpset.py` (#1307: pins and a set check), which leaves `Fingerprints.check` unchanged.
  Run 3 and the harm test are on `360555a2`.

### Harm test on the gold sets, f2_part as the checker (`harm_f2_part.py`)

`validate_f2.py`, `harm_test.py` and `f2_rule.py` run unchanged, with `f2_rule.fingerprints()` replaced in memory by
`f2_part.fingerprints()`. On `360555a2`:
- it passes 31 of 31 packs, both for F2 alone and for clean then F2, on 4,137 gold documents;
- the per-pack lines and dropped gold documents are the same as G9's check on v3.2 (the merged log's `gold_v32.log`);
- it took 36.7 s, with a 977.1 MiB peak.

## Speed rule

- **Hardware:** one laptop, CPU only. No GPU code, so no sync check.
- **No Python loops over rows, documents or tokens in the lookup:** yes, unchanged from #1313. `reusable()` runs once per
  part.
- **Static audit:** the three greps find the same 7 lines as in #1313, all numpy calls on the CPU.

## Production-adoption dependencies (separate)

This PR does not change the production F2 configuration. These stay separate:
- **Linux:** a run where the workers fork and share the set. The job's total memory (PSS of main and the workers) is
  TODO on Linux.
- **Data A's shard audit:** `audit/check_shard.py` accepts only v2's `decontam_set_sha256`. That file belongs to its
  owners.
- **Team 9's shard checks:** #1307 adds `--expect-set-sha256` and `fpset.PRODUCTION_VERSION` (v3.2). Passing them for
  production shard checks is part of the run setup.
- **Data B's `stream_v1` template:** its F2 stage calls `run_f2_v3.py`. It is Data B's to point at `f2_part.py`.
- **TSAI's rulings:** adopting v3.2 and this script for production F2, and the MATH matches in code packs (#1148).

## Files

- `tests.txt`: both test commands and their output.
- `diagnosis_f2_part_1.log`, `diagnosis_f2_part_2.log`, `diagnosis_f2_part_3.log`: the diagnosis runs.
- `resume.log`: the resume check.
- `cap1_f2_part.log`: the Cap1 run.
- `harm_f2_part.py`, `harm_f2_part.log`, `v32_validation_f2_part.json`: the harm test with f2_part as the checker, and
  its report (ids, item ids, coverage and offsets, no text).
