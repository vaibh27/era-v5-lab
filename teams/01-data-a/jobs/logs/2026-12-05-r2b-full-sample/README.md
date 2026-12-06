# R2b full-sample run on Linux, without the duplicated part

The Linux full-sample run for R2b (#1456, #1461): `global_dedup.py` next to `global_dedup_sharded.py` on the full
sample's signature files, at 32x4 and 21x6, plus R2b with the sample's lanes; time, peak memory, candidates and
documents in pairs per run. It runs on the cleaned sample v0 **without its duplicated part** (below), so the sizes are
the sample's own, not those of one file counted twice.

## The duplicated part

The doc-link copy of cleaned sample v0 (86 parts, 1,432,552 documents in its manifest; the set of `pipeline/README.md`
and of #1339's full-sample figures, which counted 1,432,487) holds `train/ind-gu-fw2/part-00000_part1.parquet`, a
**byte-identical copy** of `train/ind-gu-fw2/part-00000.parquet` (22,773 documents each), and no
`ind-ta-sangraha-v` train part. The raw sample v0 (86 files, 1,444,766 documents) has neither
([`logs/duplicate_check.txt`](logs/duplicate_check.txt)). The 5 Nov manifest lists both Gujarati files ("part-00000 (15)"
and "part-00000 (37)") and its summary counts 48 train files over 37 train packs, so the Gujarati file came in twice in
place of the Tamil train file when that set was put together. A second copy was confirmed to hold the same pair.

The copy run here also has `train/ind-ta-sangraha-v/part-00000.parquet` from TSAI's v0-clean (87 files, 1,439,348
documents). All 87 parts were signed once; the store of this run leaves out the Gujarati copy and the Tamil train part:

| Store | Parts | Packs | Documents | Signature files |
|---|---:|---:|---:|---:|
| `set-b`: the manifest's parts without the Gujarati copy | 85 (47 train, 38 held-out) | 38 | 1,409,779 | 8,315,203,376 B (5,898 B per document) |

Without the copy, every (split, pack, doc_id) is unique: the "22,773 doc_ids appear in two parts of the same pack and
split" of `pipeline/README.md` (#599) is that copy.

## Result

| | #1339 review (with the copy) | 32x4 | 21x6 |
|---|---:|---:|---:|
| Documents | 1,432,487 | 1,409,779 | 1,409,779 |
| Removed, one lane | 24,119 | **1,337** (H1 56, H2 1,281) | 1,337, the same drop list |
| `global_dedup.py` = R2b one lane | | byte-identical | byte-identical |
| Candidate pairs (32x4 / 21x6 in the first column) | 706,486 / 49,701 | 705,702 | 49,566 (14.2x fewer) |
| Band pairs per document before dedup | | 0.68 (`global_dedup.py`) | 0.06 (R2b, 16 lanes) |
| Qualifying pairs | | 2,684 | 2,683 (the same removals) |
| Documents in qualifying pairs | 47,984 (3.4%) | **2,420 (0.17%)** | 2,420 |
| R2b with the sample's 16 lanes | | 1,335 removed, 0 unresolved | 1,335, the same list; 8 workers: the same list |
| Unresolved text/code pairs, one lane | | 24 | 24 |

- **32x4 and 21x6 give the same drop list**, with 14x fewer candidates at 21x6. 21x6 misses one qualifying pair of
  2,684; its document is still removed through its cluster. The copy does not change this: exact copies are found by H1,
  not by LSH, so the candidate counts are nearly the same with it (#1339) and without it.
- **R2b equals `global_dedup.py` byte for byte** with one lane, at both settings
  ([`logs/set-b/05_compare.txt`](logs/set-b/05_compare.txt)). With the 16 lanes it removes 2 fewer (two H2 pairs across
  lanes, out of scope) and has no unresolved text/code pairs (code and prose are in different lanes). 1 worker and 8
  workers give the same drop list.
- **Removed per lane** (16 lanes, either setting): code-adjacent 1,108, code 81, indic-hi 59, web 44, math 18, indic-sa
  12, indic-mr 5, indic-kn 3, indic-te 2, indic-bn 1, indic-ta 1, synthetic-text 1; the others 0.

### Time and memory

CPU only, x86, Linux; Python 3.12.15, numpy 2.4.3, pyarrow 23.0.1, pygments 2.21.0, scipy 1.15.3
([`logs/00_env.txt`](logs/00_env.txt)). **Warm page cache**: the signature check
just before read every file, so the times are compute and cached reads, not a cold read of 8.3 GB.

| Run | Wall | Peak RSS | Anonymous, peak | Largest job |
|---|---:|---:|---:|---:|
| `global_dedup.py` 32x4 | 41.2 s | 3,018 MiB | 1,411 MiB | |
| R2b one lane 32x4 | 39.5 s | 1,308 MiB | | 1,308 MiB |
| `global_dedup.py` 21x6 | 23.8 s | 2,084 MiB | 1,400 MiB | |
| R2b one lane 21x6 | 24.2 s | 582 MiB | | 582 MiB |
| R2b 16 lanes 32x4 | 41.1 s | 615 MiB | | 615 MiB |
| R2b 16 lanes 21x6 | 26.1 s | 339 MiB | | 339 MiB |
| R2b 16 lanes 21x6, 8 workers | 7.9 s | 311 MiB | | 311 MiB |
| Signing, 87 parts, 1,439,348 documents, 6 workers (`part_signature.py` back-fill) | 664 s | 1,007 MiB (largest process) | | |

Wall time and peak RSS are from `/usr/bin/time -v` ([`logs/timings.txt`](logs/timings.txt), with user and system
time); anonymous memory is `global_dedup.py`'s `rss_now_mb_after_stage` (R2b does not record it), and the largest job
comes from R2b's `jobs` records (both in [`logs/set-b/05_table.md`](logs/set-b/05_table.md)). `global_dedup.py`'s RSS
above its anonymous memory is pages of the memory-mapped signature files.

## What this changes in the sizing, not done here

The sizing for the first 1T takes the share of documents in pairs from #1339's full-sample run, which held the copy:
`IN_PAIRS = 0.034` in `dedup/first_1t_sizing.py`, the 3.4% in `dedup/r2_scale_plan.md` (lines 115-116) and
`dedup/README_global_dedup.md` (lines 128, 138), and #1461's "~14 GB at the first 1T" for the last step. Without the copy
it is **0.17%**, about 20x less. Band pairs per document measure 0.68 at 32x4 and 0.06 at 21x6, against
`BAND_PAIRS = 2.9`. These are the sample's rates (a larger corpus usually has more copies), not sizes measured at
scale. The sizing files are not changed in this PR: the correction is a follow-up PR by their owner, Kunal Sinha
(@kunal2016), who wrote `first_1t_sizing.py` and the R2b sizing in `r2_scale_plan.md` and `README_global_dedup.md`
(#1456, #1461).

## What was run

From the repository root, on main `407a0894` (no tracked file changed; `dedup/`, `sources.csv` and the committed R2b
config are the same up to this PR's base):

```bash
CLEANED=<cleaned sample v0> PY=<python> STORES=set-b \
  bash teams/01-data-a/jobs/logs/2026-12-05-r2b-full-sample/scripts/run_full_sample.sh
```

1. `part_signature.py --inputs <cleaned> --out out/r2b-full/sig --workers 6`: format 3, every part.
2. [`scripts/build_store.py`](scripts/build_store.py): a streamed-run store (part manifests, `done/` markers, signature
   files hard-linked) and two queues from the signed parts, as the test helper `stream_store()` does; it checks the
   parts and rows against the cleaned folder and its manifest, minus the parts left out. Queue `queue_one_lane.jsonl`
   puts every part in lane `all`; `queue_lanes.jsonl` gives each pack its lane from
   `mix/first_1t_supply_gap/sources.csv` (#1433): code, code-adjacent, web, synthetic-text, math, science, and
   indic-`<language>` (10).
3. [`scripts/make_configs.py`](scripts/make_configs.py): 7 configs (not kept here; the script writes them again) with
   `pack_order`, `licence_usable` and `default_licence_usable` from the committed R2b config, `inputs` empty (R2b reads no
   text), and all 38 packs expected.
4. Each run under `/usr/bin/time -v`; `cmp` of the drop lists; [`scripts/summarize.py`](scripts/summarize.py) for the
   table ([`logs/set-b/05_table.md`](logs/set-b/05_table.md)).

[`scripts/compare_copies.py`](scripts/compare_copies.py) gives `logs/duplicate_check.txt`. The scripts were first run on
three small parts and a byte copy of one (38,927 documents): every step ran and the drop lists matched.

## Files

- `scripts/`: the five scripts above.
- `logs/00_env.txt`: commit, library versions, hardware type.
- `logs/duplicate_check.txt`: the byte-identical pair in the cleaned copy, none in the raw sample.
- `logs/timings.txt`: wall time, peak RSS, user and system time of the signing and of every run.
- `logs/set-b/02_build_store.txt`: the store build (parts and rows checked against the cleaned folder and its manifest;
  documents per lane).
- `logs/set-b/05_compare.txt`: the drop-list comparisons. `logs/set-b/05_table.md`: every run's figures.
- `results/drop_lists.sha256`: the sha256 of all seven drop lists (two distinct: 1,337 rows with one lane, 1,335 with the
  16 lanes).
- `results/gd_32x4_summary.json`, `results/r2b_lanes_21x6_summary.json`: the full `global_dedup_summary.json` of the
  one-lane reference and of R2b with lanes at 21x6 (per-lane counts, LSH and stage figures). IDs and counts only, no text.

Local paths in the logs are replaced by `<python>`, `<repo>`, `<cleaned>`, `<raw>` and `<scripts>`. Each run's other
outputs (drop lists, summaries, configs) are reproducible with the command above.

## Not covered

- The set with the copy (86 parts, 1,432,552 documents) is not rerun here; a run on it at `c565ee47` found the same
  one-lane equality, 24,110 removed, and 634,001 and 46,260 candidates with lanes.
- Times with a cold page cache (read-bound), and anything at first-1T scale.
- The 65 documents between #1339's 1,432,487 and the manifest's 1,432,552.
- The sizing correction above (follow-up PR by @kunal2016).
