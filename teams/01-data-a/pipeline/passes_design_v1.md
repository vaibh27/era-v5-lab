# Passes over the data, and which to cut (D2, Lab 5)

TSAI's design task 2 for Team 1 (28 Nov) asks:
- **The diagram.** Draw the pipeline from raw files to shards, and mark every pass over the data.
- **The cuts:**
  - exact-hash dedup of text at the first pass;
  - benchmark overlap (F2) in the same pass as tokenizing;
  - cleaning once;
  - nothing tokenized twice.
- **The 1% sample report:**
  - rows read;
  - rows dropped by each stage;
  - seconds per stage;
  - the tokenizing step's tokens per second per core.
- **Memory:** the overlap stage's peak RAM, and what to do when it does not fit.

The first cut is built in this branch. It is B3: the clean job's `text_hash` column, `dedup/hash_overlap.py`, and
`shards/provenance.py` for a hash-only dedup. The other cuts are proposals, each with the saving it can give.

## 1. The pipeline today: every pass

The numbers are from two runs.
- **38 packs:** the rehearsal on all 86 parts of tokenizer sample v0 (Data A fork PR #62, 19 Nov). Runpod, 32
  vCPU, 251 GB RAM; exact-Jaccard overlap (`overlap.py`); F2 with 30 workers.
- **1%:** the run on a 1% slice of the same parts (`jobs/2026-11-28-d2-b3-sample-1pct/`), at commit `2d09b023`.
  ARM CPU, 10 cores, 16 GiB; MinHash overlap; one tokenizer thread; no H3.

Section 6 adds the corpus-v1 production run (30 Nov).

<p align="center"><img src="assets/passes-today.svg" width="100%" alt="The pipeline today, stage by stage, with seconds in the 38-pack run and the 1% slice: raw parts, 1,444,766 rows; clean reads raw text and writes cleaned text, 1,433 s and 10.1 s; overlap reads cleaned text, 5,036 s and 18.5 s; H3 reads the H3 packs' cleaned text, 244 s, not run at 1%; dedup reads IDs only, 14 s and 1.0 s; apply rewrites the parts that lose rows, 23 s and 0.1 s; F2 reads text and writes the final text, 722 s and 35.5 s; the ledger re-reads raw and cleaned text, 97 s and 0.9 s; shards reads the final text and tokenizes once, 1,725 s and 151.6 s; reconcile reads the shard index, 18 s and 0.5 s. Raw text is read twice, cleaned text six times, text is written three times and tokenized once"></p>

Red stages read or write document text. Teal stages read IDs, hashes and counts only. Survivor loss (2 s, IDs only) is
left out of the drawing.

| Text | Read by | Written by |
|---|---|---|
| raw | clean, ledger | |
| cleaned or later | overlap, H3, apply, F2, ledger, shards | clean, apply, F2 |

So raw text is read **twice**, the text after cleaning is read **six times** and written **three times**, and it is
tokenized **once**.

**38 packs, 9,314 s end to end:**
- overlap is 54% of the time, shards 19%, clean 15% and F2 8%;
- rows: 1,444,766 raw → 34,536 dropped by clean → 1,339 removed by dedup (H1 55, H2 1,284) → 1,533 dropped by F2 →
  1,407,358 kept;
- 1,385,709 documents in 48 shards, 1,132,509,915 tokens.

## 2. The cuts

| Cut | What changes | Pass removed | Saving | Status |
|---|---|---|---|---|
| **C1. Exact-hash dedup at the first pass** | The clean job writes `text_hash` (sha256 of the H1 key) while it cleans. Exact copies are found in one pass over the hashes, never the text (`dedup/hash_overlap.py`). The copies can then be skipped by every later stage. | The overlap stage's work on exact copies | **1%:** overlap stage 18.5 s → 0.9 s, peak RSS 233 MiB per worker → 135 MiB, the same 48 shards byte for byte. **38 packs:** exact copies are 148 documents (0.01%), so skipping them saves almost nothing later. **corpus-v1:** 12,085 extra exact copies (0.29%), so the same holds (section 6). | **Built** (B3) |
| **C2. MinHash instead of all-pairs Jaccard** | `dedup/minhash_overlap.py` (#744, #767) | The all-pairs comparison: 5,036 s and 14.0 GB on 38 packs | **corpus-v1:** 5,651.4 s at 16 workers for 4,102,241 documents, 23% of the run (section 6). TSAI's sizing files were not returned. | Built |
| **C3. Ledger without text** | The clean job records each document's action (keep or fix). The ledger then reads IDs only, instead of comparing the raw and cleaned text. | The ledger's re-read of raw and cleaned text | 97 s and one read of both texts on 38 packs. | Proposal |
| **C4. F2 in the tokenizing pass** | The shard writer checks each batch against G9's fingerprint set before it tokenizes, so no final parts are written. | F2's read and write of all text | Up to the input and output part of F2's 722 s. The matching stays. **corpus-v1:** F2 took 3,890.6 s at 16 workers, 15.9% of the run (section 6). | Proposal; for F2's owners |
| **C5. Apply writes no text** | The remove list becomes a skip list that the tokenizing pass applies while it reads. | Apply's rewrite of the parts that lose rows | 23 s on 38 packs (apply already hard-links the parts that lose nothing) | Proposal, small |
| **C6. Clean once, restart from a manifest** | The clean job resumes (`"resume": true`). `pipeline/hashing.py` hashes each file once. | | | In place |
| **C7. Write shard packs in parallel** | `run_shards.py --workers N` (#823) writes N packs at once, each part still in a process of its own, with the tokenizer's threads limited to cores / N. | None: the one tokenizing pass runs in parallel | **corpus-v1:** the shard stage took 12,798.5 s, 52% of the run, with one writer (section 6). At #1010's 4.78–4.97M tokens/s (12 writers on 12 cores), its 3,651,590,159 tokens take about 735–764 s; the run's machine is not known. | Built (#823); not used in corpus-v1 |

<p align="center"><img src="assets/passes-after-cuts.svg" width="100%" alt="The pipeline after the cuts, each stage tagged with its cut: raw parts read once, by clean (C6, in place); clean writes the text, text_hash and each document's action (C1, C3); exact-hash dedup reads text_hash only, never the text (C1, built); MinHash finds near copies and reads cleaned text (C2, built); H3 the H3 packs only (unchanged); dedup writes one skip list (C5, proposal); F2 and tokenizing share one read, skipping the list and checking F2 (C4, C5, proposals); the ledger reads IDs and the clean job's actions (C3, proposal); reconcile reads the shard index (unchanged). Raw text read once, cleaned text read three times, text written once and tokenized once"></p>

**After the cuts:**
- raw text is read once;
- cleaned text is written once, read by MinHash, H3 and the tokenizing pass, and tokenized once;
- every other stage reads IDs.

## 3. The 1% sample report

The input is a fixed-seed 1% of every part of sample v0 (`pipeline/local_trial/slice_sample.py`, seed 20261128): all
86 parts, **14,450 of 1,444,766 rows**. The whole pipeline ran twice on it, without H3: once with MinHash, once
hash-only. Each run passed 54 of 54 checks. These runs used the cleaner before #948 (`d275556e…`). Rerun on the approved
cleaner (`b9e78f73…`), each again passed 54 of 54 with the same rows at every stage, and the two runs' shards were again
byte-identical; only the two math train shards changed from the first runs (`jobs/2026-11-28-d2-b3-sample-1pct/`).

<p align="center"><img src="assets/passes-1pct.svg" width="100%" alt="Seconds per stage on the 1% slice, baseline with MinHash overlap against hash-only B3: clean 10.1 and 12.0, overlap 18.5 and 0.9, F2 35.5 and 34.6, shards 151.6 and 146.8, the other stages 2.8 and 2.7; totals 218.5 and 197.0 seconds. Rows: 14,450 read, 344 dropped by clean, 0 by dedup, 14 by F2, 14,092 final"></p>

| Stage | Rows in | Dropped or removed | Seconds (MinHash) | Seconds (hash-only) |
|---|---|---|---|---|
| clean | 14,450 | 344 | 10.1 | 12.0 |
| overlap | 14,106 | | 18.5 | 0.9 |
| dedup | 14,106 | 0 | 1.0 | 0.9 |
| apply | 14,106 | 0 | 0.1 | 0.1 |
| F2 | 14,106 | 14 | 35.5 | 34.6 |
| survivor loss | | | 0.3 | 0.3 |
| ledger | 14,450 | | 0.9 | 0.9 |
| shards | 14,092 | | 151.6 | 146.8 |
| reconcile | | | 0.5 | 0.5 |
| **total** | | | **218.5** | **197.0** |

- **Tokenizing:** 11,987,677 tokens in 148.1 s and 143.6 s of shard-writer time, summed over parts, with one thread
  (`RAYON_NUM_THREADS=1`). That is **80,900–83,500 tokens per second per core**. It includes each part's process
  start-up and Parquet input and output. The tokenizer was not G3's p1536 (sha256 `01d968a7…`). p1536's rate is B5's
  (#1010): 398,262–414,239 tokens per second per core, on 38 packs of sample v0 with 12 writers on 12 cores.
- **Run-to-run noise.** Clean, F2 and shards did the same work in both runs. Their differences (0.9 to 4.8 s) are noise.
- **The shard stage dominates at this size:** about 3 s for each of 48 parts. How much of that is the per-part process
  start-up (spawn, then imports) is not measured. If most of it is, writing several parts per process is a further cut.

## 4. The overlap stage's peak RAM, and when it does not fit

**Answer.** MinHash overlap's memory is the main process plus every worker. The main process grows with the corpus (about
2 GiB per 1× of sample v0); each worker costs a fixed ~0.13–0.16 GiB plus the part it is working on. When it does not fit,
lower `workers` first (same results, a config change), then cut large parts into row ranges (#807). The main process has
no sharded pass yet.

**Units.** Memory is in MiB and GiB, except figures quoted from other reports (C2's 14.0 GB, the machines' RAM in
section 1). The tools' `peak_rss_mb` fields are MiB: Linux's `ru_maxrss` (KiB) / 1024, macOS's (bytes) / 2^20.

**Measured on corpus-v1 (section 6):** with 16 workers the main process peaked at 11.2 GiB and the largest worker at
4.3 GiB, about twice and three times the estimates below, so pick `workers` by the worst case under "When it does not
fit".

### On the 1% slice

Same slice as section 3 (14,106 cleaned documents, 86 parts), on Linux, 2 vCPU, Python 3.13
(`jobs/logs/2026-11-28-d2-sec4-overlap-ram/sec4_overlap_ram_1pct.log`).

Per stage, 16 workers (`overlap_summary.json`, `peak_rss_mb_after_stage`):

| Stage | Main | Largest worker |
|---|---:|---:|
| signatures (per part, in the workers) | 110 MiB | 169 MiB |
| LSH table and bands | 117–128 MiB | — |
| verify, rules, outputs | 128–149 MiB | — |

Total of main and all workers, by worker count (`minhash_sizing.py --factors 1 --workers N`, fresh `work/` each):

| Workers | Main | Largest worker | **Total** | Candidates | `overlap_matches.csv` |
|---:|---:|---:|---:|---:|---|
| 16 | 0.15 GiB | 0.16 GiB | **2.25 GiB** | 43 | `484f20ed…` |
| 12 | 0.15 GiB | 0.17 GiB | **1.80 GiB** | 43 | `484f20ed…` |
| 4 | 0.15 GiB | 0.18 GiB | **0.81 GiB** | 43 | `484f20ed…` |
| 1 | 0.15 GiB | 0.20 GiB | **0.30 GiB** | 43 | `484f20ed…` |

- **Outputs do not depend on the worker count:** the same 43 candidates and a byte-identical `overlap_matches.csv`.
- **At 1%, the total is almost all fixed cost per worker:** each worker holds Python, NumPy, PyArrow and Pygments
  (~0.13–0.16 GiB) before it reads a row. 16 workers cost 2.25 GiB for 14,106 documents that one worker handles in 0.30.
- The #898 run on an ARM CPU measured 233 MiB in its largest worker and 104 MiB in the main process at 16 workers; the
  difference is the platform's allocator and package builds, not the data.

### At scale

| Input | Documents | Main | Largest worker | Total | Source |
|---|---:|---:|---:|---:|---|
| 1% slice | 14,106 | 0.15 GiB | 0.16–0.20 GiB | 0.30–2.25 GiB | this section |
| Sample v0, 47 train parts | 1,395,320 | 2.13 GiB | 1.48 GiB | — | #807 (2 workers) |
| corpus-v1, 33 staged packs (raw) | 4,208,197 (~3×) | not returned | not returned | ~70% of 64 GiB | TSAI's sizing, 24 Nov |
| corpus-v1 production run, 33 packs (cleaned) | 4,102,241 | 11.25 GiB | 4.27 GiB | not measured | `overlap_summary.json`, 30 Nov (section 6) |

- **Main process:** about 2 GiB per 1× of sample v0 (signatures, H1 maps, candidates), so ~6 GiB at corpus-v1's ~3×. The
  production run measured 11.2 GiB.
- **Workers:** set by the size of the part each one holds, not by the corpus. On sample v0's parts a worker peaks at
  0.8–0.9 GiB while signing and ~1.5 GiB while re-reading candidates. On corpus-v1 a worker peaked at 4.0 GiB while
  signing; its largest part has 461,200 documents.
- **corpus-v1:** TSAI's sizing passed at about 70% of 64 GiB (~45 GiB), above the ~32 GiB that the sample figures give
  for 16 workers. Its per-factor files (`sizing.csv`, `sizing.json`) have not been returned, so the split between main and
  workers is unknown; the likely cause is corpus-v1's larger parts (~237,000 documents each in the first 6).

### When it does not fit

On corpus-v1's figures (section 6), the worst case is the main process plus every worker at its peak at once. Against
the 64 GiB job envelope of TSAI's sizing bar (23 Nov, `minhash_sizing.py`):

| Workers | Main + workers × 4,373.1 MiB | Share of 64 GiB |
|---:|---:|---:|
| 16 | 79.6 GiB | 124% |
| 12 | 62.5 GiB | 98% |
| 8 | 45.4 GiB | 71% |
| 4 | 28.3 GiB | 44% |

The run's total at one time and its machine's RAM were not returned, so this is a bound to choose `workers` by. Within
64 GiB, 12 workers fit even the worst case, with 1.5 GiB to spare; 16 fit only if the workers do not all peak at once.
In order of cost:

| Lever | Saves | Cost | Status |
|---|---|---|---|
| **Fewer workers** (`workers` in `minhash_overlap.json`) | each worker's fixed ~0.13–0.16 GiB plus its part's working set: up to 4.27 GiB a worker on corpus-v1, so 16 → 12 saves up to 17.1 GiB | slower signatures; results unchanged | a config change |
| **Row ranges for large parts** (`chunk_rows`) | caps the documents a worker signs at once (20,000), so large parts no longer set the signing peak | none: outputs byte-identical | **Built** (#807, merged 30 Nov). corpus-v1 ran without it: signing was 93% of overlap's time and a worker's signing peak 4.0 GiB (section 6). #807's corpus-v1 note estimates step 1 at about 2,900 s instead of 5,254 s, from rows; not measured |
| **Sharded pass for the main process** | the main process's peak: 11.2 GiB on corpus-v1, most of it in the rules step | design and tests | not built; needed when the main process alone does not fit beside the fewest workers that finish in time |

Row ranges do not cap the candidate re-read (`verify_words`, `rules`), which still reads per part; that step's ~1.5 GiB
per worker on sample v0 is the next one to bound if a larger corpus needs it. On corpus-v1 the largest worker reached
4,373.1 MiB in the rules step's re-read, above its 4,068.2 MiB while signing, so the worst case above holds with row
ranges too.

### The exact-hash pass (B3)

`dedup/hash_overlap.py` runs in one process and reads only the clean job's `text_hash` and `key_words` columns, never the
text.
- On the 1% slice its peak RSS was 135 MiB (the hash-only run on the ARM CPU, `jobs/2026-11-28-d2-b3-sample-1pct/`).
- It holds about 150 bytes per document for the whole table. When that does not fit, partition the pass by the hash's
  first byte: 256 independent buckets. Exact copies share a hash, so they always fall in the same bucket.

## 5. Not measured yet

Measured since: on corpus-v1 (section 6), the exact-copy rate (0.29%), MinHash's peak RAM split into main and workers,
and the process start-up's share of the shard stage (at most 2.0%); p1536's tokens per second per core in B5 (#1010).

- What C7 (`run_shards.py --workers N`) saves on the production machine: needs its vCPU count.
- MinHash's main process and workers together at one time, and the machine's RAM.
- C3, C4 and C5 are not built.

## 6. corpus-v1: the production run (30 Nov)

TSAI returned the run's files on 30 Nov in `corpus_v1_returned_files.tar.gz` (sha256 `3ce97cf8…`, no document text).
The run (`first-training-v1`) read 33 packs, one train and one held-out part each, with cleaner `b9e78f73…`, MinHash
overlap and F2 at 16 workers, H3 with hi-en removal on, and the p1536 tokenizer (`e6b93a93…`). The clean job ran first;
the pipeline then took three attempts: overlap (H3 then stopped on a missing package), H3 (dedup then stopped on #986),
and dedup to reconcile.
`pipeline_manifest.json` records `git_commit` `aaa711b9`, but its dedup stage's `code_sha256` (`652b254d…`) is `dedup.py`
at #1005's merge (`60a53a8d`); overlap's (`03217f2a…`) is the same at both commits. The machine's vCPU count and RAM were
not returned.

| Returned file | sha256 |
|---|---|
| `pipeline_manifest.json` | `ee3629f9…` |
| `clean_job_summary.json` | `2a2d930f…` |
| `overlap_summary.json` | `f2692b19…` |
| `dedup_summary.json` | `d39336c4…` |
| `shards_summary.json` | `41659447…` |
| `logs/console_production.log` | `6873544b…` |

**Rows:** 4,208,430 raw → 106,189 dropped by clean → 28,879 removed by dedup (H1 11,221, H2 17,658, H3 0; 665 of
them across packs) → 5,177 dropped by F2 → 4,068,185 kept. The shard writer left out 6,051 more (6,005 for secrets, 30
special, 16 empty), so 4,062,134 documents are in 103 shards (70 train, 33 validation), 3,651,590,159 tokens.

| Stage | Seconds | Share |
|---|---:|---:|
| clean (4 workers) | 1,122.0 | 4.6% |
| overlap (MinHash, 16 workers) | 5,651.4 | 23.0% |
| H3 | 654.5 | 2.7% |
| dedup | 13.0 | 0.1% |
| apply | 78.6 | 0.3% |
| F2 (16 workers) | 3,890.6 | 15.9% |
| survivor loss | 0.2 | 0.0% |
| ledger | 298.4 | 1.2% |
| shards | 12,798.5 | 52.2% |
| reconcile | 18.4 | 0.1% |
| **total** | **24,525.6 (6.8 h)** | |

Clean's time is `clean_job_summary.json`'s `wall_seconds`; the others are `pipeline_manifest.json`'s. The total is the
sum of the stages, without the restarts between attempts.

**The shard stage is now the largest, at 52%** (19% on 38 packs). Overlap fell from 54% to 23%, because MinHash
replaced all-pairs Jaccard (C2).
- **One part at a time.** The job ran `run_shards.py` without `--workers`, whose default is 1. The parts' own times add
  up to 11,435.2 of the stage's 12,798.5 s; the largest, code-cpp train (442,676,801 tokens), took 1,179.7 s. The other
  1,363.3 s are outside the parts' times, and the returned files do not split them. `--workers N` (#823) already writes N
  packs at once (C7); what it saves here depends on how many cores the tokenizer's own threads used, which the files do
  not show.
- **Tokenizing (p1536):** 319,329 tokens per second of part time (285,314 over the whole stage). Per core needs the
  vCPU count and the tokenizer's thread count; B5 measured 398,262–414,239 per core with 12 writers (#1010).
- **Process start-up:** a part's time includes spawning its writer, and the fastest part took 3.9 s. So start-up is at
  most 3.9 s × 66 = 257 s, 2.0% of the stage. Writing several parts per process (section 3) saves little at this size.

**C1, exact copies:** 7,552 H1 groups hold 19,637 of the 4,102,241 cleaned documents, so 12,085 are extra exact copies,
**0.29%**. Dedup removed 11,221 by H1 (0.27%). Overlap's own H1 step took 3.4 s. Skipping exact copies before MinHash
would take about 0.3% of the documents out of signing, so C1 saves little on corpus-v1 too; the near copies (17,658
removed by H2) still need MinHash. The exact copies are mostly in one pack: cadj-commits lost 9,329 documents to H1
(83% of H1's removals, 3.1% of its 302,316), and the other 32 packs lost 1,892 of 3,799,925 (0.05%). cadj-commits also
holds 23,754 of dedup's 28,879 removals (82%), 7.9% of the pack.

**MinHash overlap's peak RAM** (`overlap_summary.json`'s `peak_rss_mb`, in MiB; 16 workers, 66 parts):

| After step | Main | Largest worker |
|---|---:|---:|
| signatures | 291.3 MiB | 4,068.2 MiB |
| table | 2,601.9 MiB | 4,068.2 MiB |
| LSH | 3,693.8 MiB | 4,068.2 MiB |
| verify_words | 4,002.1 MiB | 4,068.2 MiB |
| rules | 10,862.8 MiB | 4,373.1 MiB |
| **peak** | **11,518.5 MiB** | **4,373.1 MiB** |

- The main process reached 11.2 GiB, about twice section 4's ~6 GiB estimate; most of it came in the rules step (3.9 →
  10.6 GiB). `console_production.log` gives the same peak for the run's largest process (11,794,972 KiB = 11,518.5 MiB).
- A worker peaked at 4.0 GiB while signing (4,068.2 MiB), against 0.8–0.9 GiB on sample v0's parts, and reached
  4,373.1 MiB by the end of the rules step. corpus-v1's largest part has 461,200 documents (code-js-ts train), 1.8× an
  even share for 16 workers (256,390).
- Signing took 5,254.4 of overlap's 5,639.9 s (93%). That is the step #807's row ranges change; the run was before
  #807 merged.
- Main and all workers together at one time is not measured. If all 16 workers peaked at once it would be at most
  79.6 GiB, over the 64 GiB job envelope (section 4).
