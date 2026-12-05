# B5: the shard writer run twice on the same input (29 Nov 2026)

Narasimha Teja · GitHub: narasimhatejav · Team 1 (Data A)

Brief task B5 (Admin, 28 Nov): "Run the shard writer twice on the same input. Show byte-identical files (sha256). Report
tokens per second per core."

Machine: Apple M3 Pro, 12 cores (6 performance + 6 efficiency), 18 GB RAM, macOS. Code: main `d3fb672b`; no shard or pipeline code differed from it (see the caveats).
Input: one train part of each of the 38 sample-v0 packs, through the pipeline: 738,139 documents, **568,766,305 p1536 tokens**.

## Old config against new config

**Beyond the B5 ask, an experiment to make the shard step faster, by changing only its configuration: no code was changed.** The shard writer already has `--workers` (#823); the 19 Nov run left it at the default, 1. Only two settings changed:

| Setting | Old (as on 19 Nov) | New |
|---|---|---|
| `run_shards.py --workers` (`stages.shards.workers` in the run config) | 1 (default) | **12**, one writer per core |
| `RAYON_NUM_THREADS` (tokenizer threads per writer) | unset: 12 | **1** |

Why it helps: one writer keeps only about 2.5 of 12 cores busy, because its per-document checks are single-threaded Python. 12 writers, one pack each, keep about 10.5 cores busy. The [sweep](evidence/old_vs_new_and_sweep.txt) (1, 6, 8, 12 writers) picked 12 × 1 as the fastest.

The shard writer's default (1 writer, as on 19 Nov) against `--workers 12`, on the same input, machine and code. The runs were interleaved (old, new, old, new), and the output is byte-identical between the two configurations:

| | Old: 1 writer | New: 12 writers | Gain |
|---|---:|---:|---:|
| Wall time, A/B run 1 (a1, b1) | 602.7 s | 132.1 s | 4.56× |
| Wall time, A/B run 2 (a2, b2) | 602.8 s | 130.5 s | 4.62× |
| **Wall time, A/B mean of 2** | **602.7 s** | **131.3 s** | **4.59× faster (−78%)** |
| CPU seconds (user + sys, A/B mean) | 1,497 s | 1,406 s | about the same work |

**4.59× faster with the new config.** From separate runs, the 1-writer sweep run (w1 in [`evidence/old_vs_new_and_sweep.txt`](evidence/old_vs_new_and_sweep.txt)) against the B5 pair below gives 462.0 s against 116.7 s, 3.96×: **about 4× either way.** The CPU seconds are about the same, so the gain comes from running on more cores, not from doing less work. Tokenizer threads: old 12 (`RAYON_NUM_THREADS` unset: the library uses every core), new 1 per writer (`run_shards.py` sets 12 // 12); `rayon_effective` for each run in [`evidence/old_vs_new_and_sweep.txt`](evidence/old_vs_new_and_sweep.txt). Details are in [`evidence/old_vs_new_and_sweep.txt`](evidence/old_vs_new_and_sweep.txt).

## The B5 runs: new config, run 1 and run 2

`run_shards.py --workers 12` on the same `final/` folder, twice ([`evidence/pair_compare.txt`](evidence/pair_compare.txt)):

| | **Run 1** | **Run 2** |
|---|---:|---:|
| Documents | 738,139 | 738,139 |
| Tokens | 568,766,305 | 568,766,305 |
| Wall time | 114.4 s | 119.0 s |
| **Tokens per second** | **4,970,864** | **4,779,147** |
| **Tokens per second per core** (÷ 12) | **414,239** | **398,262** |
| Busy cores (CPU s ÷ wall) | 10.53 of 12 | 10.18 of 12 |
| CPU seconds (user + sys) | 1,205 | 1,211 |
| **Tokens per CPU-second** (tokens ÷ CPU s) | **471,962** | **469,505** |
| Text throughput | 18.9 MB/s | 18.2 MB/s |
| Peak RAM (all 15 processes) | 6.41 GiB | 5.75 GiB |
| Swap growth during the run | 0 | +12 MB |

**Mean: 406K p1536 tokens per second per core, 4.87M tokens per second.**
- "Per core" divides by the 12 cores of the machine, averaged over performance and efficiency cores. "Per CPU-second" divides by the CPU time actually used, so it doesn't depend on how many cores were busy.
- The wall time includes start-up: imports, about 4 s for each part, since each gets a fresh process.
- `run_shards.py` verifies the folder inside the timed run.

**Byte-identical (sha256).** Run 1 against run 2 ([`evidence/pair_compare.txt`](evidence/pair_compare.txt)):

| Files | Byte-identical |
|---|---:|
| `.bin` (token ids) | 38 / 38 |
| `.idx.npy` (document offsets) | 38 / 38 |
| `.docs.parquet` (per-document ids and counts) | 38 / 38 |
| `.json` (shard manifests) | 38 / 38 |
| `.quality_report.json` | 38 / 38 |
| `.dump.md` | 38 / 38 |
| `cleaning_pipeline.json` | identical |
| `shards_summary.json` | differs only in each part's `seconds` and `peak_rss_mb`, which `run_shards.py` records and says vary from run to run |

- **The sha256 of every file:** [`evidence/run1_shards.sha256`](evidence/run1_shards.sha256) and [`evidence/run2_shards.sha256`](evidence/run2_shards.sha256); [`evidence/pair_compare.txt`](evidence/pair_compare.txt) is their `diff`.
- **Run 2 wrote into a new, empty `--out`** (`<OUT>/run2/shards`, [`evidence/b5_lib.sh`](evidence/b5_lib.sh) refuses an existing folder). This matters: run into the same folder, `run_shards.py` keeps a part whose files already match, so run 2 would not have rewritten anything.
- **Every write matches:** 11 writes of this input give the same 229 files, digest `48f0f34e…` ([`evidence/old_vs_new_and_sweep.txt`](evidence/old_vs_new_and_sweep.txt)). They cover the pair, the A/B, the writer sweep, and the pipeline's own shard stage.

### The same pair with `--split all`: train and validation shards, as corpus-v1 will run

corpus-v1 shards with `split: all` and `validation_fraction` 1.0 (`approved_inputs.json` `split_policy`, written by `prepare_run.py` lines 174–177; #973), so a pair was also run with those settings: `--workers 12 --split all --validation-fraction 1.0 --validation-seed 20261101`, from a separate, clean worktree (`git status --porcelain` empty in [`evidence/splitall_pair_compare.txt`](evidence/splitall_pair_compare.txt)), each run into a new `--out` ([`evidence/splitall_pair_compare.txt`](evidence/splitall_pair_compare.txt)).

| | **Run 1** | **Run 2** |
|---|---:|---:|
| Shards | 76 (38 train + 38 validation) | 76 (38 train + 38 validation) |
| Documents | 752,184 (738,139 train + 14,045 validation) | 752,184 |
| Tokens | 580,224,499 (568,766,305 + 11,458,194) | 580,224,499 |
| Wall time | 153.4 s | 149.9 s |
| `verify_shards.py` | 0 problems | 0 problems |

| Files | Byte-identical, run 1 against run 2 |
|---|---:|
| `.bin`, `.idx.npy`, `.docs.parquet` | 228 / 228 |
| `.json` (shard manifests) | 76 / 76 |
| `.quality_report.json` | 76 / 76 |
| `.dump.md` | 76 / 76 |
| `cleaning_pipeline.json` | identical |
| `shards_summary.json` | differs only in 147 timing fields (`seconds`, `peak_rss_mb`) |

- **The train shards are the same as the train-only pair's:** every `.bin`, `.idx.npy`, `.docs.parquet`, quality report and dump matches; the 38 manifests differ only in `created_by`, the commit that ran (`d3fb672b` for the pair, `bcb1f39c` = `d3fb672b` + this README for this one) ([`evidence/old_vs_new_and_sweep.txt`](evidence/old_vs_new_and_sweep.txt)).
- **Real shards:** Team 6's loader opens all 76; EOS at every document end; 1,520 of 1,520 sampled documents decode to their source text, validation included ([`evidence/shard_checks.txt`](evidence/shard_checks.txt)).
- **The #60 audit:** 4,604 PASS, 38 FAIL ([`evidence/shard_checks.txt`](evidence/shard_checks.txt)). All 38 FAILs are the audit's own map check, which takes the split from the input folder name (`heldout`, `audit/check_shard.py` line 331) and so expects `<pack>-heldout-000000`; the shards are named `<pack>-validation-000000`, as `split_policy` says (`heldout_output_split: validation`, #952). Every per-shard check passes. The audit predates validation shards; it is not changed here.
- **Rate:** 3.78M and 3.87M tokens/s (315,285 and 322,476 per core). Swap grew during these runs (by 1,010 MB and 230 MB), so the rate of record is the train-only pair above; this pair is here for byte-identity.

### All 38 packs, run 1 and run 2 side by side

Each pack's own seconds and tokens/s come from `shards_summary.json`: one writer's rate. 12 packs run at the same time, so these seconds add up to more than the wall time.
- **`.bin` sha256:** the first 12 hex digits.
- **"All 6 files identical":** the `.bin`, `.idx.npy`, `.docs.parquet`, manifest, quality report and dump of the pack have the same sha256 in both runs.

The full hashes are in [`evidence/run1_shards.sha256`](evidence/run1_shards.sha256) and [`evidence/run2_shards.sha256`](evidence/run2_shards.sha256).

| Pack | Lane | Docs | Tokens | Run 1 s | Run 2 s | Run 1 tok/s | Run 2 tok/s | `.bin` sha256 | All 6 files identical |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| cadj-commits | code-adjacent | 73,550 | 33,271,497 | 67.9 | 70.2 | 490,007 | 473,953 | `8412538031b2` | ✅ yes |
| cadj-notebooks | code-adjacent | 15,482 | 37,130,664 | 67.0 | 70.2 | 554,189 | 528,927 | `26370436dca2` | ✅ yes |
| cadj-stackexchange | code-adjacent | 41,091 | 36,295,685 | 68.6 | 71.1 | 529,092 | 510,488 | `1f7564e1d16e` | ✅ yes |
| code-cpp | code | 14,147 | 23,638,895 | 42.0 | 44.5 | 562,831 | 531,211 | `a38d8a492cd6` | ✅ yes |
| code-go | code | 20,217 | 20,266,739 | 36.5 | 37.8 | 555,253 | 536,157 | `2529fbb5bb4a` | ✅ yes |
| code-java | code | 22,230 | 19,878,388 | 39.6 | 42.6 | 501,979 | 466,629 | `e4f7c02d567a` | ✅ yes |
| code-js-ts | code | 30,447 | 20,656,633 | 40.5 | 43.1 | 510,040 | 479,272 | `193025f8c678` | ✅ yes |
| code-python | code | 19,123 | 21,521,729 | 41.8 | 44.0 | 514,874 | 489,130 | `7863ddbe06e0` | ✅ yes |
| code-rust | code | 15,014 | 21,030,788 | 38.1 | 40.3 | 551,989 | 521,856 | `cb8f07870faf` | ✅ yes |
| en-dclm | english | 14,737 | 17,783,550 | 39.8 | 39.8 | 446,823 | 446,823 | `4b37580f0659` | ✅ yes |
| en-fineweb-edu | english | 17,738 | 17,675,975 | 40.4 | 40.8 | 437,524 | 433,235 | `e683e6773586` | ✅ yes |
| en-nemotroncc | english | 21,909 | 16,780,640 | 38.9 | 39.6 | 431,379 | 423,754 | `7718972f8ac2` | ✅ yes |
| en-nemotroncc-synth | english | 49,006 | 16,961,110 | 41.4 | 42.6 | 409,689 | 398,148 | `1329a10ddbb2` | ✅ yes |
| ind-bn-fw2 | indic | 10,704 | 7,127,920 | 20.8 | 22.0 | 342,688 | 323,996 | `ecf0822aca75` | ✅ yes |
| ind-bn-sangraha-v | indic | 10,111 | 8,014,527 | 22.6 | 23.4 | 354,625 | 342,501 | `9791c09805a3` | ✅ yes |
| ind-gu-fw2 | indic | 22,689 | 16,066,252 | 43.0 | 43.2 | 373,634 | 371,904 | `d10b573a08bc` | ✅ yes |
| ind-hi-fw2 | indic | 13,773 | 8,988,818 | 25.2 | 27.1 | 356,699 | 331,691 | `e64b18601f2f` | ✅ yes |
| ind-hi-hplt | indic | 8,386 | 8,090,716 | 22.7 | 23.7 | 356,419 | 341,380 | `e7e357d21bec` | ✅ yes |
| ind-hi-indiccorp | indic | 109,664 | 9,342,997 | 33.1 | 35.8 | 282,266 | 260,978 | `b7b8588cca25` | ✅ yes |
| ind-hi-sangraha-s | indic | 7,432 | 5,985,300 | 16.5 | 17.0 | 362,745 | 352,076 | `18214899338b` | ✅ yes |
| ind-hi-sangraha-v | indic | 14,463 | 9,238,621 | 26.2 | 26.7 | 352,619 | 346,016 | `879c11b1ab71` | ✅ yes |
| ind-kn-fw2 | indic | 7,735 | 4,737,714 | 15.7 | 16.7 | 301,765 | 283,695 | `7224b1014358` | ✅ yes |
| ind-kn-sangraha-s | indic | 5,185 | 5,217,346 | 14.0 | 15.1 | 372,668 | 345,520 | `41fe68ef433f` | ✅ yes |
| ind-kn-sangraha-v | indic | 8,351 | 4,760,323 | 14.9 | 15.8 | 319,485 | 301,286 | `707cb567a3cf` | ✅ yes |
| ind-ml-fw2 | indic | 18,822 | 13,560,007 | 42.3 | 43.2 | 320,568 | 313,889 | `5a13c2ebe8c5` | ✅ yes |
| ind-mr-fw2 | indic | 11,250 | 7,146,419 | 22.1 | 23.4 | 323,367 | 305,403 | `c6aa0cf3adb8` | ✅ yes |
| ind-mr-sangraha-v | indic | 12,159 | 7,255,524 | 23.1 | 24.1 | 314,092 | 301,059 | `17d9d4e7ff5d` | ✅ yes |
| ind-or-fw2 | indic | 33,683 | 15,326,730 | 43.3 | 44.2 | 353,966 | 346,759 | `0aaa8143f2ef` | ✅ yes |
| ind-sa-fw2 | indic | 5,655 | 13,938,416 | 28.7 | 30.8 | 485,659 | 452,546 | `46c7e92af641` | ✅ yes |
| ind-ta-fw2 | indic | 6,760 | 4,369,657 | 13.2 | 13.7 | 331,035 | 318,953 | `a977b1a184c7` | ✅ yes |
| ind-ta-sangraha-s | indic | 4,334 | 4,658,285 | 11.9 | 12.3 | 391,453 | 378,722 | `110d364adf3f` | ✅ yes |
| ind-ta-sangraha-v | indic | 6,795 | 4,497,005 | 12.3 | 13.1 | 365,610 | 343,283 | `418b46986e79` | ✅ yes |
| ind-te-fw2 | indic | 5,670 | 4,758,086 | 13.6 | 14.3 | 349,859 | 332,733 | `5a70a65df7d0` | ✅ yes |
| ind-te-sangraha-s | indic | 4,419 | 4,781,160 | 10.8 | 11.0 | 442,700 | 434,651 | `fbc93236d638` | ✅ yes |
| ind-te-sangraha-v | indic | 8,591 | 5,312,512 | 16.4 | 17.1 | 323,934 | 310,673 | `974bb3e4a7e3` | ✅ yes |
| math-finemath | math | 26,160 | 32,581,508 | 60.1 | 61.9 | 542,122 | 526,357 | `72ca89fa7ebf` | ✅ yes |
| math-megamath | math | 14,828 | 20,787,841 | 41.4 | 44.7 | 502,122 | 465,052 | `d5d15bc408c8` | ✅ yes |
| sci-finepdfs | science | 5,829 | 39,330,328 | 81.1 | 84.3 | 484,961 | 466,552 | `7ec07da726f7` | ✅ yes |

**38 of 38 packs: all 6 files identical in both runs, with equal docs and tokens.** Summed writer-seconds were 1,277.5 s (run 1) and 1,331.2 s (run 2), which is **445,218 and 427,258 tokens per writer-second**.

## Are these real shards?

Yes. Four independent checks on run 1 (run 2 is byte-identical):

| Check | Tool | Result |
|---|---|---|
| Files against manifests (sha256 values, sizes, token counts, format, tokenizer, F2 set, first and last doc against the final part) | `shards/verify_shards.py` | **0 problems** in run 1 and run 2 ([`evidence/pair_compare.txt`](evidence/pair_compare.txt)) |
| Independent shard audit, with the p1536 tokenizer, `dataset_version` `sample`, specials from `tokenizer.json`, and the shard map | `audit/check_shard.py` (#60) | **2,324 PASS, 0 FAIL, 0 NOT CHECKED** across 38 shards and the map ([`evidence/shard_checks.txt`](evidence/shard_checks.txt)) |
| Open each `.bin` with the **training loader**, and check token count, vocab range, and EOS 130822 exactly at every document end | Team 6's `dataio/loader.py` `open_shard` (`b5_shard_check.py`) | **38 of 38 open**, 568,766,305 tokens, EOS at every document end ([`evidence/shard_checks.txt`](evidence/shard_checks.txt)) |
| Decode 20 random documents of every shard with the frozen tokenizer, and compare with their source text in the pipeline's `final/` part | the same script | **760 of 760 decode to their exact source text** (after the tokenizer's normalizer) |

Every manifest records:
- `schema_version` `shard-v1`;
- `tokenizer_sha256` `e6b93a93…a64b` (p1536);
- `eos_token_id` 130822;
- `dataset_version` `sample`;
- `created_by` `d3fb672b`;
- `license` and `license_source` from the pack table.

## Against earlier results

| Earlier result | What it reported | B5 here | Matches? |
|---|---|---|---|
| **19 Nov rehearsal, two runs** (`2026-11-19-first-training-rehearsal-38packs/inventory-run/logs/compare_shards_two_runs.txt`) | 144 of 144 data files byte-identical. The 48 manifests differed in 7 fields (`license`, `license_source`, `capability_lane`, `dataset_version`, `created_by`, `cleaning_pipeline_sha256`, `quality_report_sha256`), because the two runs used different settings | Same input and arguments: 114 of 114 data files, and **all 7 of those fields now match** (38 of 38 manifests identical), as do the quality reports | ✅ yes, and the manifests now match too |
| **19 Nov rehearsal, shard rate** (README line 35; `resources.csv`) | 1,132,509,915 tokens; shard stage 1,725 s with 1 writer on 32 vCPU, about 657K tokens/s (`run_shards.py` alone about 1,655 s in `resources.csv`) | 4.87M tokens/s on 12 cores with 12 writers; 1 writer on this Mac: 1.23M | not like for like: another machine and 86 parts. The like-for-like gain is the A/B at the top |
| **#898 (B3/D2), 1% slice, Apple M4, 10 cores** | 48 shard `.bin` byte-identical between two runs. "Tokenizing 80,900–83,500 tokens per second per core": 11,987,677 tokens ÷ summed shard-writer seconds, 1 writer, `RAYON_NUM_THREADS=1`, a non-p1536 tokenizer | The same measure (tokens ÷ summed writer seconds, 1 thread per writer): **445,218 and 427,258** | same measure, very different sizes. A 1% part holds about 250K tokens, so each part's about 4 s of process start-up is most of #898's time; here a part holds about 15M. Their tokenizer isn't p1536 either |
| **#952 (B4, merged), validation shards** | `run_shards.py --split train\|validation\|all`; reruns 229 of 229 files identical; read with G9's `decode_shard.py`; production policy **`split: all`** (train and validation shards in one job) | The `--split all` pair: 76 shards, 458 of 458 files identical apart from timing; 38 validation shards, 14,045 docs, 11,458,194 tokens | ✅ yes, with the corpus-v1 settings (`validation_fraction` 1.0, seed 20261101) |
| **#516 (Nisarg), encode rate** | `encode_batch_fast` alone: 64.96 MB/s on 14 cores; 81.11 MB/s with one process per core | The whole writer: 18.2–18.9 MB/s on 12 cores | the per-document checks, not the encode, set the rate |
| **#935 (B7), F2 rates** | 0.37–0.65M p1536 tokens/s per core for F2 | – | a different stage, not compared |
| **Sample shard** (`shards/sample/code-go-train-000000.json`) | `schema_version` `shard-v1`, `format` `brahmic_u32_v2+doc_index`, `token_dtype` uint32, EOS 130822, tokenizer `15468e66…` (C3) | The same fields, format, dtype and EOS, plus `license` and `license_source` (#966). Tokenizer: p1536 `e6b93a93…` | ✅ yes, except the tokenizer: the sample predates the switch to p1536 |

## Recommended configuration on the 19 Nov infrastructure

The 19 Nov rehearsal ran on a Runpod pod: 32 vCPU, 251 GB RAM, Ubuntu 24.04, Python 3.12. Its shard stage took **1,725 s** with 1 writer for 1,132,509,915 tokens (its README, line 35; `run_shards.py` itself ran about 1,655 s, 13:44:13 to 14:11:48 in `resources.csv`, the rest is the stage's bookkeeping). On the same machine, with main as of 26 Nov or later (#823 added `--workers`):

**Keep the `shards` block that `prepare_run.py` writes and add one key, `"workers": 32`.** Don't replace the block: `split`, `validation_fraction`, `validation_seed` and `pack_table` come from `approved_inputs.json` (`split_policy`), and without them the job would go back to `split: train`. The block becomes ([`prepare_run.py` lines 174–177](../../2026-11-19-first-training/prepare_run.py)):

```json
"shards": {
  "tokenizer": "<G3's p1536 tokenizer.json>", "dataset_version": "corpus-v1",
  "split": "all", "validation_fraction": 1.0, "validation_seed": 20261101,
  "pack_table": "<pack_metadata.json>",
  "workers": 32
}
```

Start the job with `RAYON_NUM_THREADS=1`. The `--split all` pair below ran these same shard settings (`workers` 12 for 12 cores).

The `"workers": 32` comes from this 12-core Mac and the 19 Nov pod: to be measured on the job machine first (`shards/time_writers.py`).

| Setting | Value | Why |
|---|---|---|
| `workers` | **32** (one per vCPU) | Here, one writer per core was fastest (12 × 1 beat 6 × 2 and 8 × 1: [`evidence/old_vs_new_and_sweep.txt`](evidence/old_vs_new_and_sweep.txt)). One writer keeps only about 2.5 cores busy, because the per-document checks in `shard_writer.py` are single-threaded Python, so 1 writer leaves most of a 32-vCPU pod idle |
| `RAYON_NUM_THREADS` | **1**, set explicitly | `run_shards.py` sets CPUs ÷ workers itself (line 429), but it counts CPUs with `sched_getaffinity`, which in a container can return the host's CPUs. Check with `python3 -c "import os; print(len(os.sched_getaffinity(0)), os.cpu_count())"` |
| Memory | about 32 × 2 GB ≈ 64 GB at most, of 251 GB | 0.5–1.9 GB per writer here |
| Packs | 38 packs ≥ 32 writers | `run_shards.py` gives one pack per writer, biggest first, and refills as writers finish (lines 430–432). The largest pack (code-cpp, 90.5M tokens in 2 parts) runs on one writer, so it sets the shortest possible run |

**Expected: about 300–450 s instead of 1,725 s, roughly 4–5× faster.** This is a prediction from this Mac's measurements, not a measurement on the pod. Hyperthreaded vCPUs and the largest pack make it smaller than the 12-core gain here.

**To confirm on that pod** (same `final/`, [`evidence/b5_run.sh`](evidence/b5_run.sh) with [`evidence/b5_lib.sh`](evidence/b5_lib.sh)):

```bash
CORES=32 RUN_DIR=out/pipeline/<run> TOKENIZER=<p1536> WORKERS=1  OUT=b5_w1  bash b5_run.sh   # old: 1 writer, twice
CORES=32 RUN_DIR=out/pipeline/<run> TOKENIZER=<p1536> WORKERS=32 OUT=b5_w32 bash b5_run.sh   # new: 32 writers, twice
CORES=32 RUN_DIR=out/pipeline/<run> TOKENIZER=<p1536> WORKERS=16 OUT=b5_w16 bash b5_run.sh
```

If 16 writers is as fast as 32, use 16: it needs half the memory.

**Where it applies:** the corpus-v1 job config (#973) and the pass design (D2).

## The configurations, in full

**1. The pipeline, run once as setup** (`python -I teams/01-data-a/pipeline/run_pipeline.py --config b5_pipeline_38.json`). Every setting is shown; only the two part lists are shortened: one train part per pack, the smaller one where a pack has two, and every pack's one held-out part.

```json
{
  "run_id": "b5-38packs",
  "out": "out/pipeline",
  "stages": {
    "clean": {
      "mode": "run",
      "settings": "teams/01-data-a/pipeline/clean.json",
      "input": "inputs/b5_38",
      "manifest_sha256": "7fd647c8d4662d17e2310efbcc20981d70656fdad2fabb7663c266a2153a1b7e",
      "expected_parts": {"train": 48, "heldout": 38},
      "only": ["train/<pack>/part-0000N.parquet for each of the 38 packs", "heldout/<pack>/part-00000.parquet for each of the 38 packs"],
      "workers": 6
    },
    "overlap": {"mode": "run", "settings": "teams/01-data-a/dedup/overlap.json"},
    "dedup":   {"mode": "run", "settings": "teams/01-data-a/dedup/dedup.json"},
    "apply":   {"link": true},
    "f2":      {"script": "teams/01-data-a/spec_v1/run_f2.py", "pool": true, "workers": 4},
    "shards":  {"tokenizer": "inputs/b5_38/tokenizer.json", "dataset_version": "sample", "packs": ["the 38 packs"]}
  }
}
```

**2. The shard runs** (all on that run's `final/`, each into a new, empty `--out`; [`evidence/b5_lib.sh`](evidence/b5_lib.sh)). Common arguments:
`--input out/pipeline/b5-38packs/final --manifest out/pipeline/b5-38packs/pipeline_manifest.json --tokenizer inputs/b5_38/tokenizer.json --dataset-version sample`

| Run | Environment | `run_shards.py` arguments besides the common ones | Tokenizer threads per writer |
|---|---|---|---|
| **Old config** (A/B a1, a2; as on 19 Nov) | `RAYON_NUM_THREADS` unset | `--no-verify` (no `--workers`: 1 writer) | 12 (library default: every core) |
| **New config** (A/B b1, b2) | `RAYON_NUM_THREADS` unset | `--workers 12 --no-verify` | 1 (`run_shards.py` sets 12 // 12) |
| **B5 pair** (run 1, run 2) | `RAYON_NUM_THREADS=1` | `--workers 12` (verify inside the run) | 1 |
| **`--split all` pair** (run 1, run 2) | `RAYON_NUM_THREADS=1` | `--workers 12 --split all --validation-fraction 1.0 --validation-seed 20261101` | 1 |
| **Sweep** w1, w6, w8, w12 | `RAYON_NUM_THREADS` = 12, 2, 1, 1 | `--workers` 1, 6, 8, 12 | 12, 2, 1, 1 |

In the A/B, verify ran after the timed run, as the 19 Nov pipeline does; everything else in the A/B is the same as the B5 pair.

**3. Recommended on the 19 Nov machine:** the full `shards` block is in [Recommended configuration](#recommended-configuration-on-the-19-nov-infrastructure).

## How it was run

1. **Input:** 76 raw parts of tokenizer sample v0 from Cap1-packs.zip (the copy the 19 Nov rehearsal used). Each matched by sha256 against `jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json` (`7fd647c8…`), 76 of 76 (`b5_inputs.sh`, `b5_pipeline_38.json`).
   - **Train:** one part per pack, the smaller one where a pack has two.
   - **Held-out:** all 38, which aren't sharded.
2. **The pipeline once, as setup** ([`evidence/pipeline_manifest.json`](evidence/pipeline_manifest.json), 31.7 min, `failed checks: none`). The shard writer only writes a part whose chain `provenance.py` can follow back to its raw part.
   - **clean:** 755,884 rows.
   - **dedup:** 1,021 groups, 1,231 removed, 0 held-out.
   - **F2:** 1,006 dropped, 0 errors.
   - **final:** 753,647 docs (739,572 train). The writer left out 1,433 train docs: 1,430 `secret`, 1 empty, 2 with a special id.
3. **The sweep** (`b5_sweep.sh`): writers 1, 6, 8, 12, to pick the setting.
4. **The B5 pair** ([`evidence/b5_run.sh`](evidence/b5_run.sh)), `WORKERS=12`:
   ```
   RAYON_NUM_THREADS=1 /usr/bin/time -l python -I teams/01-data-a/shards/run_shards.py \
     --input out/pipeline/b5-38packs/final --manifest out/pipeline/b5-38packs/pipeline_manifest.json \
     --tokenizer inputs/b5_38/tokenizer.json --dataset-version sample --workers 12 --out <run>/shards
   ```
   then sha256 of every file, `verify_shards.py`, and the field-level comparison (`b5_tools.py`).
5. **The A/B** (`b5_compare.sh`): old and new twice each, interleaved, `--no-verify`, with verify afterwards.
6. **The `--split all` pair** (after the PR review): `SPLIT=all WORKERS=12 bash b5_run.sh` from a separate worktree, then `b5_shard_check.py` and `audit/check_shard.py` on run 1.

**What is in this folder:** this README and 9 files in [`evidence/`](evidence/), text only (no shard data, parquet or tokenizer; local paths and the host name replaced):

| File | What it holds |
|---|---|
| [`evidence/run1_shards.sha256`](evidence/run1_shards.sha256), [`evidence/run2_shards.sha256`](evidence/run2_shards.sha256) | **B5:** the sha256 of every file written by run 1 and by run 2 |
| [`evidence/pair_compare.txt`](evidence/pair_compare.txt) | the B5 pair: environment, each run's settings, time and verify result, the sha256 diff, the file-by-file and field-by-field comparison, the rate |
| [`evidence/splitall_pair_compare.txt`](evidence/splitall_pair_compare.txt) | the `--split all` pair: the same, with `git status --porcelain` and the digest of each run's 458-file sha256 list |
| [`evidence/old_vs_new_and_sweep.txt`](evidence/old_vs_new_and_sweep.txt) | the A/B (each run's settings with `rayon_effective`, time, memory, verify; the rate), the 1/6/8/12-writer sweep, and every write of this input compared |
| [`evidence/shard_checks.txt`](evidence/shard_checks.txt) | the loader and decode check and the #60 audit, run 1 of each pair |
| [`evidence/pipeline_manifest.json`](evidence/pipeline_manifest.json) | the pipeline run the shards come from (the `dedup.json` hash, the commit) |
| [`evidence/b5_run.sh`](evidence/b5_run.sh), [`evidence/b5_lib.sh`](evidence/b5_lib.sh) | the scripts that ran the pairs: each run into a new `--out`, then sha256, verify and the comparison |

## Caveats

- **scipy 1.16.3 instead of the pinned 1.15.3** (the job's other 11 pins as pinned). The 1.15.3 `scipy.sparse` won't load on this macOS. It affects the pipeline's overlap stage only, not the shard step.
- **Not the full sample:** 38 train parts, not 48. **No H3:** it needs LaBSE on a GPU. **F2 with 4 workers.**
- **One Mac.** The rate on the job machine, Linux, and full-size packs (the 256 MB code parts) aren't measured here.
- **The working copy was shared** with an unrelated branch during the pipeline run and the first pair, and `created_by` (`git rev-parse HEAD`) can't show uncommitted edits. Its edits were docs, tests and the `_comment` of `dedup.json`; no shard or pipeline code. `pipeline_manifest.json` records the `dedup.json` the pipeline read as `4ad067c0…`, main's version. The `--split all` pair was run from a separate, clean worktree, with `git status --porcelain` recorded in its `env.txt`.
