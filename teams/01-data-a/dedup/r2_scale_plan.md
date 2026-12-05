# R2 scale plan: signature files, the global job at about 1,200 parts, and how it shards

TSAI's review of #1298: "post a scale plan: signature file size per part, global LSH memory and time at about 1,200 parts,
and how the job shards if it does not fit one worker." Measured numbers are from this follow-up's evidence
(`jobs/logs/2026-12-04-r2-followup/`), today's path (`README_minhash_overlap.md`) and the full-sample figures reported in
the #1298 review; projections are labelled as such, and give ranges where one sample cannot pin a cost.

## 1. Signature file size per part (measured)

| Data | Documents | Cleaned Parquet | Signature files | Per document | Ratio |
|---|---:|---:|---:|---:|---:|
| en-fineweb-edu + math-finemath, both splits (`fwfm_signature_size.txt`) | 100,940 | 207.7 MB | 729.9 MB | 7.2 KB | 3.5x |
| All 38 packs of sample v0 (#1339 review, format 2) | 1,432,487 | | 8,407,946,979 B (8.4 GB) | 5.87 KB | 4.39x |
| A small cleaned run of all 38 packs, 86 parts, signed in format 3 (`signature_size.txt`, 5 Dec) | 14,106 | | 82,945,247 B | 5.88 KB | |

On all 38 packs the word 5-gram hashes are 54% of the bytes (8 bytes per word of cleaned text, kept so the global job never
reads text) and the code-token hashes 21%; the signatures themselves are 1 KB per document (128 x uint64). Prose-heavy
packs sit at the top of the range. **Per part: 5.9 to 7.2 KB x documents per part.**

**From 5.4 to 5.9 KB per document (TSAI, #1398).** The has-url file is not the reason. The plan first said 5.4 KB from
the full-sample total reported in the #1298 review, "7.8 GB" (7.8e9 B / 1,432,487 = 5,445 B). The #1339 review then
counted the full sample's format-2 files to the byte: 8,407,946,979 B, which is 7.83 GiB, so "7.8 GB" was GiB. Per document that
is 5,869 B, 5.87 KB. Format 3 (#1390) adds one has-url file per part, a 128-byte header and one byte per document. Measured
with `signature_size.py` on 86 parts of all 38 packs (`jobs/logs/2026-12-05-r2-signature-size/`): the has-url files are
25,114 B = 14,106 documents + 128 x 86 parts, 1.8 B per document on these small parts (0.03%) and 1.0 B at production
part sizes. All files together are 5,880 B per document there, close to the full sample's 5,869 B.

| Documents per part | Per part | 1,200 parts |
|---:|---:|---:|
| 16.9k (sample v0 mean, held-out parts included) | 99 to 122 MB | 119 to 146 GB |
| 30k (sample v0 train parts) | 176 to 216 MB | 211 to 259 GB |
| 50k | 294 to 360 MB | 352 to 432 GB |
| 100k | 587 to 720 MB | 704 to 864 GB |

## 2. The global job at about 1,200 parts (projected from measured costs)

Measured:

| Run | Documents | Candidates (word + code) | Peak memory (RSS) | Time |
|---|---:|---:|---:|---:|
| R2, all 38 packs, 32x4 (#1339 review, macOS, CPU only) | 1,432,487 | 706,486 | 2.11 GB (1.47 KB per document) | |
| R2, all 38 packs, 21x6 (same) | 1,432,487 | 49,701 (14x fewer; byte-identical drop list) | 1.80 GB (1.26 KB per document) | |
| R2, en-fineweb-edu + math-finemath, 32x4 (this container) | 100,940 | 2,915 | 410 to 592 MB; of it at most 209 MB anonymous (`jobs/logs/2026-12-04-r2-followup-2/fwfm_fu2_global_dedup_summary.json`) | 17.9 s cold (16.8 s reading 729.9 MB: about 43 MB/s); 1.6 to 2.1 s with the files in the page cache |
| R2, 5-pack subset, 32x4 (this container) | 213,398 | 453,384 + 7,465 | 1,062 MB | 9.6 s |
| R2 at 21x6, en-fineweb-edu + math-finemath (this container) | 100,940 | 309 (9.4x fewer, same 11 drops) | 477 MB | 1.6 s (page cache) |

On all 38 packs, 21x6 misses one pair that 32x4 finds (Jaccard exactly 0.80, ind-hi-sangraha-s); its document is still
dropped through its cluster, so the drop list is the same.

**RSS overstates what the job holds.** The word and code hashes are memory-mapped, and their pages count in RSS. On
en-fineweb-edu + math-finemath, the verify stage adds 305 MB of file pages and almost no anonymous memory; the run's
anonymous memory peaks at 209 MB (about 2 KB per document, most of it the interpreter's fixed cost) against an RSS of
587 MB. The job now records both (`rss_now_mb_after_stage`: anon and file, Linux). The full-sample figures above are RSS,
so they are an upper bound for what one worker must hold.

What the projection uses:
- **Memory per document: 1.26 KB at 21x6 and 1.47 KB at 32x4**, the full-sample RSS (candidates of a sample-like corpus
  included). The upper end of the table adds the code-heavy subset's extra candidates (2.2 instead of 0.49 per document)
  at up to 1 KB each.
- **Candidates per document: 0.49 to 2.2 at 32x4** (all 38 packs; the code-heavy subset). Candidates follow how many near
  copies the data holds, not the square of the documents. 21x6 divides them by 9.4 to 14 (two measurements); recall at
  Jaccard 0.80 is 0.998 (32x4: 1.0), and on all 38 packs the drop list did not change.
- **Compute: about 19 us per document** (load, H1, LSH, dedup) **and 12 us per candidate** (exact Jaccard and rules),
  both from the R2 subset run, with its files in the page cache.
- **Reading: 43 MB/s**, the cold run above. The job reads every byte of the signature files once (each file's sha256 is
  checked against its `.json`), so the read time is the signature size over the disk's rate. Not included: when the
  signature files are larger than the worker's memory, the verify stage reads each candidate's hashes at random offsets
  and may read pages again; the sharded job's stage 5 (pairs grouped by part pair) is what removes that.

| Documents per part | Documents (1,200 parts) | Bands | Candidates | Peak memory | Compute, one process | Reading the signature files at 43 MB/s |
|---:|---:|---|---:|---:|---:|---:|
| 16.9k | 20 M | 32x4 | 10 to 45 M | 30 to 64 GB | 0.15 to 0.25 h | 0.8 to 0.95 h (119 to 146 GB) |
| | | **21x6** | 0.7 to 5 M | **26 to 29 GB** | 0.1 h | |
| 30k | 36 M | 32x4 | 18 to 79 M | 53 to 114 GB | 0.25 to 0.45 h | 1.4 to 1.7 h (211 to 259 GB) |
| | | 21x6 | 1.3 to 8 M | 45 to 52 GB | 0.2 h | |
| 50k | 60 M | 32x4 | 29 to 132 M | 88 to 191 GB | 0.4 to 0.75 h | 2.3 to 2.8 h (352 to 432 GB) |
| | | 21x6 | 2 to 14 M | 76 to 87 GB | 0.35 h | |
| 100k | 120 M | 32x4 | 59 to 264 M | 176 to 382 GB | 0.8 to 1.5 h | 4.6 to 5.6 h (704 to 864 GB) |
| | | 21x6 | 4 to 28 M | 151 to 173 GB | 0.7 h | |

So **memory is the hard limit, and reading the signature files takes longer than the compute.** At the cold rate
measured here (43 MB/s, one process on this container's disk) one pass over the files takes about 1 h at 20 M documents
and up to 5.6 h at 120 M; a faster disk, or the sharded stages reading parts in parallel, divides that. With 21x6 a
64 GiB worker holds **about 48 to 55 M documents** at the full sample's per-document memory. The plan: **one worker up
to 20 M documents now** (1,200 sample-sized parts, 26 to 29 GB), **up to about 40 M once the full-sample run is repeated
on Linux with anonymous memory recorded**, and the sharded job (section 3) beyond. 21x6 is adopted after that same run
confirms the drop list on Linux.

The signing cost is inside the cleaning pass: about 1.5 ms per prose document and up to about 16 ms per code document
(Pygments) per core, divided over the clean workers. Reading and signing one 53.6k-document part peaks at 518 MB (272 MB
without signing; 1,135 MB before the #1339 spooling), at about 13% more signing CPU (`clean_pass_memory.txt`; 522 MiB and
+15% on macOS in the #1339 review).

These are estimates from one sample: a corpus with more near copies (DCLM, Nemotron-CC) has more candidates per document,
and large buckets of common boilerplate are capped by `max_bucket` (star edges). The largest single pack (en-dclm, about
3.1 B documents) is far past any one-worker size.

## 3. How the job shards when it does not fit one worker

Every stage reads the same per-part signature files and writes the same drop list; each stage processes one bucket or one
group of pairs at a time, so memory is set by the bucket size, not the corpus. Stage 5's jobs are set by the candidate
pairs (millions), not by the 720k possible part pairs at 1,200 parts. P (the number of buckets) is chosen from the
measured sizes so each bucket fits the worker's budget (for example 4 GB).

| Stage | Reads | Does | Holds in memory |
|---|---|---|---|
| 1. Signatures | the cleaned part, in the clean pass | as now (this PR) | one document |
| 2. H1 | each part's `sha` | writes (sha, part, row) to P files by sha prefix; sorts each file; groups, star edges, one representative per group | one bucket |
| 3. LSH | each part's `.sig.npy`, band by band | writes (band key, part, row) to P files by key hash; sorts each; same-key runs give candidate pairs (star edges past `max_bucket`), written to Q files by hash(a, b) | one bucket |
| 4. Pair dedup | the Q pair files | sort-unique each file; expand H1 representatives | one file |
| 5. Verify and rules | pairs sorted by (part a, part b), cut into jobs of about equal pair counts | maps the `.wsh.npy` and `.code.npy` of the parts a job's pairs touch: exact Jaccard, number digests, code tokens, v1's rules | the mapped parts' hash files (memory-mapped, read as needed) |
| 6. Clusters and drop list | qualifying pairs | compact ids for documents in pairs only; union-find; dedup.py's rules 0 to 4; `drop_list.csv` | documents in pairs |

**Stage 6's memory.** Rule 1 (licence) drops whole packs' train documents, so it is written part by part without
holding anything. The clusters hold only documents in qualifying pairs: on all 38 packs of sample v0, 47,984 of
1,432,487 documents (3.4%) are in a qualifying pair (#1339 review). At 120 M documents that is about 4 M documents in
pairs; with dedup.py's rules in Python at about 1 KB each, about 4 GB. A corpus with far more near copies is handled by splitting stage 6 by connected component:
union-find on compact integer arrays (about 50 bytes per document in a pair, 0.6 GB for 12 M), then the survivor rules
per component as independent jobs, since rules 0 to 4 decide within one cluster.

**Temporary disk.** Per stage, at N documents (the signature files themselves, 5.9 to 7.2 KB per document, are inputs and
are not counted):

| Stage | Written | Bytes | At 20 M docs | At 120 M docs |
|---|---|---|---:|---:|
| 2. H1 | (sha, part, row) per document | 40 B per document | 0.8 GB | 4.8 GB |
| 3. LSH, one band at a time | (band key, part, row) per document for that band; deleted once its pairs are out | 16 B per document | 0.3 GB | 1.9 GB |
| 3. LSH, all bands at once (not planned) | the same for every band | 16 B x bands per document (21x6: 336 B) | 6.7 GB | 40 GB |
| 3 to 4. Candidate pairs | (part, row) x 2 per pair, before and after dedup | 16 B per pair; **estimate**: 0.05 to 2.9 pairs per document at 32x4, taken from the two small runs (4,796 band pairs for 100,940 documents; 621,194 for 213,398), about 6.7x fewer at 21x6 (one run); not measured at scale | up to 0.9 GB | up to 5.6 GB |
| 5. Qualifying pairs | pair, rule, similarity | about 40 B per pair | small | about 0.05 GB |

Run band by band, the job needs **under 10 GB of scratch disk at 120 M documents**, next to the signature files (704 to
864 GB at that size). Each sort is per bucket, so it needs about twice one bucket in memory or scratch, set by P.

Pair ids become (part, row), 16 bytes, so nothing overflows (#1143 review point 1). Each stage is a list of independent
jobs (one per bucket or part pair), resumable per job like the clean job, so it runs on one machine one bucket at a time or
spread over many. Proof of equivalence: on the sample and on corpus-v1, the sharded job's drop list must be byte-identical
to the one-worker job's.

The scope decision cuts the size of each job before any of this: within-pack or per-language dedup (as FineWeb-2) runs one
job per group, and every group but English is far below one worker's limit. That decision is TSAI's (asked in G1, 3 Dec).

## What exists now and what comes next

| Piece | State |
|---|---|
| Per-part signature files in the clean pass; one-worker global job; byte-identical to today's path | merged (#1298) |
| Review fixes: number digests for every document, cleaned-manifest check (complete run, each part once), re-sign changed parts, kept_split, spooled hashes (cleaned up on every failure and on resume), rows_per_band (21x6 on 128-hash files), checked re-read inputs, versions, re-read counts | merged (#1339) |
| Review of #1339: a record must name its own part (old `.nums.json`), library versions equal across parts, a manifest needs its `parts` list and `complete_sample: true`, a back-fill sweeps its spool, anonymous and file memory per stage | this PR |
| R2's global job on the full sample's signature files (1.43 M documents) | done on macOS in the #1339 review: 24,119 removed, byte-identical to today's path; 1.26 to 1.47 KB per document (RSS); 21x6 gives the same drop list |
| The same run on Linux with anonymous memory recorded (`rss_now_mb_after_stage`) | next: raises the one-worker limit from 20 M to about 40 M documents, and adopts 21x6 |
| Sharded global job (stages 2 to 6 above) | R2b, once the scope and the first run's size are known (TSAI's decision) |
