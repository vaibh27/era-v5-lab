# MinHash overlap at full supply: experiments for the design (D2, proposal)

D2 asks what to do when MinHash overlap does not fit. `passes_design_v1.md` section 4 answers it for corpus-v1 (worker
count against the 64 GiB envelope). This file measures what changes at full supply, about 5–8 billion documents. It
tests the three ways proposed in G1 to split the work:
1. split the LSH buckets by band-key range;
2. deduplicate within packs or languages first;
3. write band keys to disk and group them there.

**It changes no pipeline code.** `minhash_overlap.py` runs as it is on main. The scripts in `dedup/scale/` only measure
it. The design at the end is a proposal for Team 1 and TSAI.

## Inputs and method

- **Data:** cleaned tokenizer sample v0 (86 parts, 1,410,230 documents, cleaner `6a57276c`), and nested subsets of 1/8
  and 1/2 (the first rows of every part; `dedup/scale/make_subsets.py`). corpus-v1's figures come from the files TSAI
  returned (`passes_design_v1.md` section 6). Full-supply figures come from #959's `dataset_list.csv` at `fd2ce863`.
- **Code:** `minhash_overlap.py` at main `e5f2997b`, config as for corpus-v1 (128 hashes, 32 bands of 4,
  `max_bucket` 2000), 8 workers (`dedup/scale/e0_f*.json`).
- **Memory, two measures:**
  - **RSS** counts clean file-backed pages, such as signature or code-token files read through memory maps.
  - **Owned memory** leaves those pages out. `dedup/scale/footprint.py` reads it as the physical footprint on macOS
    (`proc_pid_rusage`), which is what these runs used, and as `RssAnon` on Linux (`/proc/<pid>/status`). A test
    checks the difference: reading a memory-mapped file raises RSS but not owned memory.
- **Hardware:** a laptop (10 cores, 16 GiB), CPU only. The Linux rerun (below) used an x86 CPU (8 cores,
  16 threads, 14.4 GiB).

## Results

### E0: owned memory grows a little faster than documents; candidate pairs grow with the square

| Documents | Owned peak | RSS peak | Candidate pairs (32×4) | Pairs ≥0.80 | Wall time |
|---:|---:|---:|---:|---:|---:|
| 176,323 | 238 MiB | 380 MiB | 12,385 | 31 | 136 s |
| 705,139 | 679 MiB | 796 MiB | 160,989 | 534 | 459 s |
| 1,410,230 | 1,358 MiB | 1,354 MiB | 654,851 | 2,267 | 1,060 s |
| corpus-v1, 4,102,241 | not measured | 11,519 MiB | 6,168,339 | 270,222 | 5,640 s (16 workers) |

- **Owned memory** above the process's level after signing is about 0.7–0.95 KB per document, rising with size.
- **Pairs ≥0.80** is each run's `pairs_at_or_above` (verified word pairs).
- **Signing took 95% of the time.** It runs in the workers, which peaked at 0.23–0.58 GiB each on macOS (Linux: below).
- **Candidate pairs go up about 4× each time the documents double:** 1/2 → all is 4.07×. corpus-v1 is 2.9× the
  documents of the full sample and has 9.4× its pairs.
- **The rules stage is not reproduced.** corpus-v1's main process rose 6.7 GiB in it, which follows its 242K code
  candidate pairs (28K here). Whether that rise is owned memory or file pages is not measured at that scale.
- **Files:** `jobs/logs/2026-12-01-minhash-full-supply/e0_f*/`, and `e0_first_runs/` for the 1/8 and 1/2 signing
  times. Those first runs used an earlier sampler that recorded nothing.

### E5: band shape against candidate pairs and recall (same signatures, first bands × rows of the 128 hashes)

| Shape | Candidates at 176K / 705K / 1.41M | Found at ≥0.80 (each size) | ≥0.85 | ≥0.90 |
|---|---|---|---|---|
| 32×4 (main) | 12,385 / 160,989 / 654,851 | 100% / 100% / 100% | 100% | 100% |
| 25×5 | 1,675 / 24,315 / 99,397 | 100% / 100% / 100% | 100% | 100% |
| **21×6** | 720 / 10,422 / **42,459** | **100% / 100% / 100%** | 100% | 100% |
| 16×8 | 196 / 2,418 / 9,918 | 100% / 98.9% / 98.7% | 100% | 100% |
| 8×16 | 20 / 401 / 1,668 | 61% / 67% / 65% | 82% | 93% |

- **Recall is measured against the pairs 32×4 verified,** not against an exact all-pairs check. Exact copies are left
  out and both documents must be H1 representatives, as LSH sees them. At the full sample that is 2,247 pairs at ≥0.80.
- **Every shape still grows with the square of the documents.** In the 1/2 sample 95.5% of 32×4's candidates score
  below 0.50.
- **Files:** `e5_f*.json`.

### E1 and E3: options 1 and 3 on the full sample (1,410,151 eligible documents, 32×4)

| Method | Time | Candidate pairs | Disk | Owned memory above start | Memory bound |
|---|---:|---|---:|---:|---|
| `band_pairs` (main) | 15.2 s | 654,851 | | 121.2 MiB | about 64 B × eligible, per band |
| key ranges, K = 4 / 16 | 19.1 s / 49.5 s | identical to main | | 17.6 / 45.4 MiB | 16 B × eligible / K |
| spill to disk, P = 4 / 16 | 25.1 s / 26.7 s | identical to main | 722 MB | 55.0 / 42.5 MiB | 16 B × eligible / P |

- **The measured memory is noise at this size.** The whole stage is tens of MiB, and an earlier run of the same
  `band_pairs` measured +26.5 MiB. The bound is what grows. The 1/8 subset gives the same picture, with candidates
  identical in every case (`e1e3_f0.125/`).
- **At about 5–8B documents:** main's per-band arrays are about 0.3–0.5 TB. Spill with P = 64 bounds each file at about
  1.3–2 GB, with about 2.6–4 TB written over the 32 bands. Spill reads the signatures once per band; key ranges read
  them K times.
- **Files:** `e1e3_f1/`, `e1e3_f0.125/`.

### E2: option 2

- **Recall (E2a, corpus-v1's `overlap_matrix_counts.csv`):** of 1,323 documents with a cross-pack match, a split by pack
  would miss 1,323, and by language with cadj on its own 772. **By language with cadj joined to code it misses 2** (one
  pair, math-megamath and cadj-commits). Three groups (code+cadj, English, Indic) also miss 2. File: `e2a_recall.json`.
- **Group shares (E2c):** English (real, math, science) is **95.4%** of the counted documents in #959's dataset list,
  and English real alone is **89.0%**. The real shares are higher, since the Nemotron-CC v1 rows have no document
  estimate. So a language split leaves almost every document in one group. File: `e2c_shares.json`.

### E4: the document table

The table costs 429.6 B per document on the 1/2 subset. About 374 B of that is Python objects: the `doc_id`, `pack`,
`split` and `part` strings, the `ids` list and the `code_pos` dict. Integer-coded columns would cost about 60–80 B, which
is still about 0.3–0.6 TB at full supply. File: `e4_table_f0.5.json`.

### Linux rerun: the same input and configs

[`dedup/scale/README_linux.md`](../dedup/scale/README_linux.md), run at `68a207a2` with Python 3.12.15 (workers forked)
and 8 workers. Files: `jobs/logs/2026-12-01-minhash-full-supply-linux/`.

**The same results as macOS.**
- Tests: 4 passed. All 86 input parts match `input_manifest.json`.
- At all three sizes, these equal the macOS runs:
  - the candidate pairs (12,385, 160,989 and 654,851);
  - the code candidates (581, 7,379 and 28,029);
  - the qualifying pairs (H1 2, 24 and 78; H2 46, 653 and 2,635).
- E1 and E3 are identical to main at both sizes.

**The main process:**

| Documents | Owned, Linux (`RssAnon`) | Owned, macOS (footprint) | RSS, Linux | Wall, Linux | Wall, macOS |
|---:|---:|---:|---:|---:|---:|
| 176,323 | 201 MiB | 191 MiB¹ | 260 MiB | 61 s | 136 s |
| 705,139 | 722 MiB | 679 MiB² | 1,217 MiB | 243 s | 459 s |
| 1,410,230 | 1,292 MiB | 1,358 MiB | 1,832 MiB | 492 s | 1,060 s |

¹ The cold rerun of `e0_f0.125_recheck/`. The run in the E0 table, which reused saved signatures, gave 238 MiB.
² A run that reused saved signatures. The cold 1/2 run's sampler recorded nothing.

- **Compression does not change owned memory.** Linux's owned memory is within 7% of the macOS footprint at every
  size. In the full sample's rules stage it is 1,142 against 1,144 MiB. So the macOS owned figures stand. What
  compression changed is the macOS RSS: 422 MiB in that stage, against 1,313 MiB on Linux.
- **File pages in the main process are small at this size.** RSS minus `RssAnon` is about 170 MiB in the rules stage
  and up to about 540 MiB at outputs, on the full sample. Whether corpus-v1's 6.7 GiB rules rise is file pages is still
  open (Not done).
- **Forking shows up in the workers' total.**
  - For most of the signing, the workers' summed `RssAnon` is about 2.6–2.8 GiB, and it reaches 4.7 GiB as they
    finish. The macOS footprint reaches 5.0 GiB at that point.
  - In the verify and rules re-read, the sum reaches 9.9 GiB on Linux, against 1.6 GiB on macOS. The re-read workers
    are forked from a main process that holds about 1.1 GiB, and each counts the pages it still shares with main.
  - The largest worker's peak RSS (`minhash_overlap.py`'s own measure) is 1,339 MiB on Linux, against 596 MiB on
    macOS.
  - How much of the 9.9 GiB is physically shared is not measured; that needs PSS. If the job host forks its workers,
    corpus-v1's 4,373 MiB largest worker may also include pages shared with main, and "main + N × largest worker" then
    overstates the need.
- **E1 and E3:**
  - owned memory above start: 208 MiB for main's `band_pairs`, 52–70 MiB with key ranges, 51–63 MiB with spill;
  - time: 7.0 s, 11.1 and 27.8 s, and 8.5 and 10.0 s.
- **Limits:**
  - The machine had 14.4 GiB of RAM, and 3.7 of its 3.8 GiB of swap was already in use before the runs. Swap during
    the runs was not sampled.
  - Per-stage peaks are approximate on both OSes. The stage windows come from `stage_seconds`, which has no entry for
    the table step, so the signing window takes in the start of the table build.

## Projection to full supply (order of magnitude)

**Assumptions:** about 5.2B documents (#959's counted rows) to about 8B (tokens / 900). corpus-v1 is treated as a random
sample, so pairs scale as 1/s² ≈ 1.6M–3.8M.

| Measure | corpus-v1 | Full supply | As 8-byte keys |
|---|---:|---:|---:|
| Candidate pairs, 32×4 | 6.17M | about 1–2 × 10^13 | 80–190 TB |
| Candidate pairs, 21×6 | | about 0.6–1.5 × 10^12 | 5–12 TB |
| Candidate pairs, 16×8 | | about 1.5–3.5 × 10^11 | 1.2–2.8 TB |
| Pairs ≥0.80 | 270,222 | up to about 10^12 | |

- **The pairs line likely overstates.** Most of corpus-v1's pairs at that level are inside cadj-commits (272,714 in
  `overlap_by_pack.csv`, which also counts exact copies), and cadj-commits is 0.2% of the supply's tokens.
- **English is the better guide.** en-fineweb-edu has 221 pairs at ≥0.80 among 288K documents, which gives about
  6 × 10^10 pairs if English real behaves the same.
- **Datasets corpus-v1 lacks** (DCLM, Nemotron-CC) may overlap each other more than this.
- **The 8-byte column is too small at this size.** A pair needs 16 bytes at full supply (review point 1 below), which
  doubles it.

## Review points on `68a207a2` (2 Dec)

1. **Pair keys overflow at full supply.**
   - `band_pairs` keeps each candidate pair as one int64 key, `a * N + b` (`minhash_overlap.py` line 424, and the
     ordering key at line 610). E1 and E3 do the same.
   - That overflows once N² passes 2^63, at about 3.04 billion documents, so it fails at 5–8 billion.
   - A pair of global ids needs 2 × 33 bits there, so no 64-bit key can hold one. The design keeps each edge as two
     64-bit ids (16 B), or ids local to a partition (a key range or a pack) of fewer than 3.04 billion documents. Not
     implemented.
2. **Star-edge or component compression and the H2 matches:** not done yet (Not done).
3. **What 21×6 needs in the config.**
   - `minhash_overlap.py` requires `hashes` to be a multiple of `bands` (line 104), so 21×6 runs as `"hashes": 126,
     "bands": 21`.
   - `hash_params` draws `a` and then `b` from one generator (lines 207–209). With 126 hashes every `b` changes, so
     every document is signed again; signing was 93–95% of the time.
   - E5's 21×6 used the first 126 of the 128 existing hashes. A 126-hash run finds different pairs, with the same
     expected recall.
   - 16×8 needs only `"bands": 16`, and keeps the 128-hash signatures. Banding the first 126 of 128 hashes would need a
     change to `minhash_overlap.py`, which is main's.
   - Recall on code candidates and on final H2 decisions: not done yet (Not done).
4. **Bucket memory and the candidate list are separate.**
   - Options 1 and 3 bound the bucket arrays: main's `band_pairs` holds about 64 B × eligible per band; key ranges and
     spill hold 16 B × eligible / K or / P.
   - They do not change the candidate list: the same pairs at 8 B each. That is 5.0 MiB at the full sample, in every
     row of the E1/E3 table.
   - At full supply the bucket arrays are about 0.3–0.5 TB per band before splitting, and a few GB after. The candidate
     list is 80–190 TB for 32×4 and 5–12 TB for 21×6 at 8 B, and twice that at 16 B.
   - So K or P solves the bucket part only. The list needs the groups of proposal item 2: with star edges there is at
     most one edge per document per band. For 21×6 that is at most 1.1–1.7 × 10^11 edges, about 1.7–2.7 TB at 16 B.
5. **PSS and job-level peak memory on Linux:** not done yet (Not done).

## Proposal for the design (not implemented)

1. **Band shape 21×6, or 25×5.** Both found every pair at ≥0.80 here, with 15× (6.6×) fewer candidates than 32×4. This
   needs a check on corpus-v1's signatures first. Either means new signatures, as 126 or 125 hashes (review point 3).
2. **Keep groups, not every pair.** Each bucket becomes connected components, or star edges to its first member, as
   `band_pairs` already does above `max_bucket`. Edges then stay at most one per document per band, each as two 64-bit
   ids (review point 1).
3. **Spill bucket keys to disk by key range (option 3),** or split them by key range (option 1). Both give exactly
   main's candidates. Spill reads the signatures once per band.
4. **A compact, integer-coded document table,** streamed or split across machines.
5. **Option 2 only for the small groups** (code with cadj, Indic). It does not help English.

## Not done

- **On corpus-v1's documents, at its scale:**
  - whether the 6.7 GiB rules-stage rise is owned memory or file pages (it needs 242K code candidates; this input has
    28K);
  - the job host's own memory and timings;
  - band shapes on corpus-v1's own signatures (4.1M documents, in TSAI's job storage).
- **PSS and job-level peak memory** (review point 5). The sampler reads `RssAnon` only, so the workers' shared pages are
  counted once per worker. It then needs another Linux run.
- **Recall:** against exact all-pairs Jaccard (the reference here is 32×4's verified pairs), and band-shape recall on
  code candidates and final H2 decisions (review point 3).
- **Whether star-edge or component compression keeps every qualifying H2 match** after exact verification (review
  point 2).

## Reproduce

From the repository root, with the cleaned sample under `out/data/f1`:

```
python3 -I teams/01-data-a/dedup/scale/make_subsets.py out/data/f1 out/data 0.125 0.5
python3 -I teams/01-data-a/dedup/scale/run_e0.py . teams/01-data-a/dedup/scale/e0_f1.json <log dir>
python3 -I teams/01-data-a/dedup/scale/e1_e3_bands.py . teams/01-data-a/dedup/scale/e0_f1.json main <out json>
python3 -I teams/01-data-a/dedup/scale/e1_e3_bands.py . teams/01-data-a/dedup/scale/e0_f1.json spill 16 <out json>
python3 -I teams/01-data-a/dedup/scale/e5_lsh_shape.py . teams/01-data-a/dedup/scale/e0_f1.json <out json>
python3 -I teams/01-data-a/dedup/scale/e2a_recall.py <corpus-v1 returned files> <out json>
python3 -I teams/01-data-a/dedup/scale/e2c_shares.py <#959 dataset_list.csv> <corpus-v1 returned files> <out json>
python3 -I teams/01-data-a/dedup/scale/e4_table.py . teams/01-data-a/dedup/scale/e0_f0.5.json <out json>
python3 -B -m pytest teams/01-data-a/dedup/tests/test_scale_experiments.py -q
```

`<out json>` goes in a folder outside the repository: E1/E3 mode `main` saves its candidate pairs next to it, as
`e1_main.keys.npy`. On Linux, follow [`dedup/scale/README_linux.md`](../dedup/scale/README_linux.md).
