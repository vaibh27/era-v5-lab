# R2b at 21x6, and the first-1T sizing without the duplicated part (TSAI, 5 Dec)

TSAI on G1 (5 Dec): "use 21x6 for R2b ... Open the one PR (R2b configs to 21x6, and the sizing files resized from the
run without the copy)." TSAI's review of #1487 named the constants: `IN_PAIRS`, `BAND_PAIRS`, the 3.4% and "about 14 GB"
at the first 1T.

## Why

The Linux full-sample run (#1487) found that #1339's full-sample set holds `train/ind-gu-fw2/part-00000_part1.parquet`,
a byte copy of `part-00000.parquet` (22,773 documents). Counted twice, it put 45,546 documents in exact pairs, so #1339's
3.4% of documents in a qualifying pair (47,984 of 1,432,487) was mostly the copy. Without it: 2,420 of 1,409,779
(0.17%). On the same set, 32x4 and 21x6 give the same drop list with 14x fewer candidates at 21x6, and band pairs per
document measure 0.68 at 32x4 and 0.06 at 21x6.

## What changes

| Constant (`dedup/first_1t_sizing.py`) | Before | Now |
|---|---|---|
| `IN_PAIRS`, share of documents in a qualifying pair | 0.034 (#1339, with the copy) | 0.0017 (2,420 of 1,409,779, #1487) |
| `BAND_PAIRS`, band pairs per document, upper end | 2.9 (32x4, the 5-pack code-heavy subset) | 0.31 (the same / 9.4, at 21x6; all 38 packs measure 0.06) |
| `CANDIDATES`, candidate pairs per document | 0.49 to 2.2 (32x4) | 0.035 (measured, 21x6) to 0.23 (the code-heavy subset / 9.4) |

| `DEDUP_KB`, the last step's memory per document in a pair | 1.0 (assumed) | 3.0, the pairs included (measured, below) |

9.4 is the smaller of the two measured 32x4-to-21x6 ratios (9.4 and 14), so the upper ends keep headroom; the code-heavy
subset was not run at 21x6.

## The last step's memory per document, measured

`DEDUP_KB` was an assumption (1 KB, dedup.py's Python objects); the pairs themselves were not counted (#1461's limits).
`measure_dedup_memory.py` rebuilds R2b's last step as `global_dedup_sharded.py` runs it (the qualifying pairs as tuples,
the per-document columns and `pack_of_row`, `overlap_docs.parquet` and `overlap_matches.csv` as R2b writes them, then
`dedup.run` with R2b's `urls_of`) on made-up clusters at 1.1 pairs per document, as on the full sample (2,683 pairs over
2,420 documents, #1487). Each size runs in a fresh process; the step's memory is its peak RSS minus the peak after
imports (`dedup_memory.txt`):

| Documents in pairs | Pairs | Step's peak memory |
|---:|---:|---:|
| 50,002 | 54,997 | 236 MiB |
| 100,001 | 109,998 | 387 MiB |
| 200,002 | 219,997 | 673 MiB |
| 400,001 | 439,998 | 1,258 MiB |
| 800,002 | 879,997 | 2,397 MiB |

Linear: **3,018 B per document in a pair** (pairs included) plus about 98 MiB fixed. More pairs per document (large
clusters) cost more per document. On the sample's own 2,420 documents the step is about 7 MB, invisible in a run's peak
RSS, which is why it is measured here and not read from #1487's runs.

R2b at the first 1T, all lanes (`first_1t_sizing.txt`; estimates, not measured at scale):

| | Before (#1456) | Now |
|---|---:|---:|
| Scratch disk | 45 GB | 27 GB (18.5 GB of it step 1's sha records) |
| Largest job's memory | 2.0 GB | 2.0 GB |
| dedup step's memory | 14.3 GB | 2.1 GB |
| Hours, 1 worker / 16 workers | 19 to 25 / 1.2 to 1.6 | 18 to 22 / 1.2 to 1.4 |

A larger corpus usually holds more copies than the sample, so these stay estimates; 10x the sample's share of documents
in pairs would be about 21 GB for the dedup step, the point where it splits by connected component
(`r2_scale_plan.md`, section 3, stage 6).

The scratch figure is the same formula with 21x6's band pairs, not a saving measured at scale: 18.5 GB of both totals is
step 1's sha records (421.5 M documents x 44 B); the rest is documents x (16 B + band pairs per document x 16 B), 26 GB
at 2.9 band pairs and 9 GB at 0.31. The measured basis is the 32x4-to-21x6 drop (0.68 to 0.06 band pairs per document on
the full sample, #1487; candidates 9.4x and 14x fewer in `r2_scale_plan.md`'s measured table).

The R2b job configs (`jobs/2026-12-05-r2b-global-dedup-sharded/`) set `bands` 21 and `rows_per_band` 6.
`r2_scale_plan.md` (measured table, stage 6, the scratch table, section 5) and `README_global_dedup.md` carry the same
figures; the earlier sizing log (`jobs/logs/2026-12-05-r2-first-1t-sizing/`) is kept as the record of #1456's numbers.

## Files

- `first_1t_sizing.txt`: the script's output on main's inputs (the input sha256 are its first lines; the same inputs
  and the same first table as #1456's log, so only the R2b table changes).
- `measure_dedup_memory.py`, `dedup_memory.txt`: the last step's memory per document in a pair (above). CPU only, x86,
  Linux, Python 3.12. Linux only: it reads `ru_maxrss`, which is KB on Linux and bytes on macOS, and stops elsewhere
  (TSAI on #1495). A second Linux machine got 3,028 B per document (G1, 6 Dec) against 3,018 B here.
- `tests.txt`: `test_first_1t_sizing.py` (4, one new: the constants are 21x6, without the copy, and the measured 3 KB) and
  `test_global_dedup_sharded.py` (9, unchanged: 21x6 equivalence included). CPU only, x86, Linux, Python 3.12.
