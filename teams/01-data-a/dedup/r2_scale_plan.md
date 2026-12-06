# R2 scale plan: signature files, the global job at about 1,200 parts, and how it shards

TSAI's review of #1298: "post a scale plan: signature file size per part, global LSH memory and time at about 1,200 parts,
and how the job shards if it does not fit one worker." Measured numbers are from this follow-up's evidence
(`jobs/logs/2026-12-04-r2-followup/`), today's path (`README_minhash_overlap.md`) and the full-sample figures reported in
the #1298 review; projections are labelled as such, and give ranges where one sample cannot pin a size.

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

## 2. The global job at about 1,200 parts (projected from measured sizes)

Measured:

| Run | Documents | Candidates (word + code) | Peak memory (RSS) | Time |
|---|---:|---:|---:|---:|
| R2, all 38 packs, 32x4 (#1339 review, macOS, CPU only) | 1,432,487 | 706,486 | 2.11 GB (1.47 KB per document) | |
| R2, all 38 packs, 21x6 (same) | 1,432,487 | 49,701 (14x fewer; byte-identical drop list) | 1.80 GB (1.26 KB per document) | |
| R2, en-fineweb-edu + math-finemath, 32x4 (this container) | 100,940 | 2,915 | 410 to 592 MB; of it at most 209 MB anonymous (`jobs/logs/2026-12-04-r2-followup-2/fwfm_fu2_global_dedup_summary.json`) | 17.9 s cold (16.8 s reading 729.9 MB: about 43 MB/s); 1.6 to 2.1 s with the files in the page cache |
| R2, 5-pack subset, 32x4 (this container) | 213,398 | 453,384 + 7,465 | 1,062 MB | 9.6 s |
| R2 at 21x6, en-fineweb-edu + math-finemath (this container) | 100,940 | 309 (9.4x fewer, same 11 drops) | 477 MB | 1.6 s (page cache) |
| R2 = R2b one lane, all 38 packs without the duplicated part, 32x4 (#1487, CPU only, x86, Linux) | 1,409,779 | 705,702 | 3,018 MiB; 1,411 MiB anonymous (1.05 KB per document) | 41.2 s (page cache) |
| The same at 21x6 (#1487) | 1,409,779 | 49,566 (14.2x fewer; byte-identical drop list, 1,337 removed) | 2,084 MiB; 1,400 MiB anonymous (1.04 KB per document) | 23.8 s (page cache) |

**#1339's full-sample set holds a duplicated part.** Its 1,432,487 documents include
`train/ind-gu-fw2/part-00000_part1.parquet`, a byte copy of `part-00000.parquet` (22,773 documents), so 22,773 of its
24,119 drops are that copy, found by H1; without it 1,337 are removed (#1487, which leaves the copy out). Candidates
barely change (exact copies are found by H1, not by LSH), so the 32x4 and 21x6 rows above stand; the share of documents
in pairs does not (stage 6 below). Band pairs per document measure 0.68 at 32x4 and 0.06 at 21x6 on all 38 packs.

On all 38 packs, 21x6 misses one pair that 32x4 finds (Jaccard exactly 0.80, ind-hi-sangraha-s); its document is still
dropped through its cluster, so the drop list is the same.

**RSS overstates what the job holds.** The word and code hashes are memory-mapped, and their pages count in RSS. On
en-fineweb-edu + math-finemath, the verify stage adds 305 MB of file pages and almost no anonymous memory; the run's
anonymous memory peaks at 209 MB (about 2 KB per document, most of it the interpreter's fixed size) against an RSS of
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
on Linux with anonymous memory recorded**, and the sharded job (section 3) beyond. **21x6 is adopted for R2b** (TSAI,
5 Dec): the Linux full-sample run (#1487) gives the same drop list as 32x4 with 14x fewer candidates.

The signing time is inside the cleaning pass: about 1.5 ms per prose document and up to about 16 ms per code document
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
holding anything. The clusters hold only documents in qualifying pairs: on all 38 packs of sample v0 without its
duplicated part, 2,420 of 1,409,779 documents (0.17%) are in a qualifying pair (#1487; #1339's 47,984, 3.4%, counted the
22,773 documents of a byte-copied part twice). At 120 M documents that is about 0.2 M documents in pairs; at **3.0 KB
each, measured** with the pairs included (3,018 B at 1.1 pairs per document, from 50 k to 800 k documents in pairs:
`jobs/logs/2026-12-05-r2b-21x6-sizing/dedup_memory.txt`; it was assumed 1 KB before), about 0.6 GB. A larger corpus
usually holds more copies than the sample: 10x the sample's share is about 6 GB. A corpus with far more near copies is handled by splitting stage 6 by connected component:
union-find on compact integer arrays (about 50 bytes per document in a pair, 0.6 GB for 12 M), then the survivor rules
per component as independent jobs, since rules 0 to 4 decide within one cluster.

**Temporary disk.** Per stage, at N documents (the signature files themselves, 5.9 to 7.2 KB per document, are inputs and
are not counted):

| Stage | Written | Bytes | At 20 M docs | At 120 M docs |
|---|---|---|---:|---:|
| 2. H1 | (sha, part, row) per document | 40 B per document | 0.8 GB | 4.8 GB |
| 3. LSH, one band at a time | (band key, part, row) per document for that band; deleted once its pairs are out | 16 B per document | 0.3 GB | 1.9 GB |
| 3. LSH, all bands at once (not planned) | the same for every band | 16 B x bands per document (21x6: 336 B) | 6.7 GB | 40 GB |
| 3 to 4. Candidate pairs | (part, row) x 2 per pair, before and after dedup | 16 B per pair; at 21x6 0.06 pairs per document on all 38 packs (#1487; 0.68 at 32x4); **estimate** up to 0.31 for a code-heavy lane (the 5-pack subset's 2.9 at 32x4, 621,194 for 213,398, divided by 9.4); not measured at scale | up to 0.1 GB | up to 0.6 GB |
| 5. Qualifying pairs | pair, rule, similarity | about 40 B per pair | small | about 0.05 GB |

Run band by band, the job needs **under 10 GB of scratch disk at 120 M documents**, next to the signature files (704 to
864 GB at that size). Each sort is per bucket, so it needs about twice one bucket in memory or scratch, set by P.

Pair ids become (part, row), 16 bytes, so nothing overflows (#1143 review point 1). Each stage is a list of independent
jobs (one per bucket or part pair), resumable per job like the clean job, so it runs on one machine one bucket at a time or
spread over many. Proof of equivalence: on the sample and on corpus-v1, the sharded job's drop list must be byte-identical
to the one-worker job's.

The scope decision cuts the size of each job before any of this: within-pack or per-language dedup (as FineWeb-2) runs one
job per group, and every group but English is far below one worker's limit. TSAI decided it on 5 Dec: near duplicates
within each lane, exact copies across lanes (section 5).

## 4. The first 1T tokens (estimated from the supply tables)

Dedup sees each unique document once, however often training reads it, so its size is set by the unique supply the run
reads: each lane's one-read cap in G1's first-1T supply-gap analysis (#1433, `mix/first_1t_supply_gap/lanes.csv`).
`first_1t_sizing.py` turns those tokens into documents with tokens per document from `supply/dataset_list.csv`
(token-weighted over each lane's inventory packs) and prints the inputs' sha256
(`jobs/logs/2026-12-05-r2-first-1t-sizing/`). Raw p1536 estimates, before cleaning.

| Lane | Unique tokens (one-read cap) | Tokens per document | Documents | One worker? |
|---|---:|---:|---:|---|
| Real web text (en-fineweb-edu) | 220 B | 1,029 | 214 M | no |
| Real code | 85.2 B | 1,117 | 76 M | no |
| Indic, 10 languages, each its own group | 52.8 B | 455 to 2,731 | 65 M (largest: hi 11 M) | yes, per language |
| Math | 100 B | 1,769 | 57 M | no |
| Science | 50 B | 5,749 | 9 M | yes |
| Code-adjacent | 1.4 B | 947 | 1.5 M | yes |
| Synthetic code and text | 0 (no supply admitted) | | 0 | |
| **Total** | **509 B** | | **422 M** | |

If all 1,000 B of demand were met with unique data, about 885 M documents. Code-adjacent supply is open (TSAI's 1.4 B or the
three packs' 10.96 B, #1406 reconciliation): at 10.96 B it is 11.6 M documents, still one worker, and the total about
431 M.

One global job over 422 M documents would need 2.5 to 3.0 TB of signature files, about 530 GB of memory at 21x6 and 16 to
20 h only to read the signature files (sections 1 and 2), against a one-worker limit of 20 M documents (about 40 M after
the Linux full-sample check). Each Indic language, science and code-adjacent fit one worker. Web, code and math do not,
even as groups of their own, and en-fineweb-edu alone is about 214 M. **So the first 1T needs the sharded job of section
3 (R2b) whatever the scope**; a per-language or per-lane scope only decides how many independent jobs there are.

## 5. R2b: the sharded job (`global_dedup_sharded.py`, TSAI's decision of 5 Dec)

**Scope.** H2 (near duplicates) within each lane: web, code, math, science and each Indic language, each deduplicated as
if it were the whole corpus. H1 (exact copies) across every lane once, so a byte-identical document in two lanes is one
cluster and dedup.py's rules keep one copy. The lane of each part, and the lane's cap, come from the queue (each entry's
`lane` and `lane_cap_b`), because the shares are not final.

**How it maps onto section 3's stages.** 1: as now. 2: H1 by sha bucket over all lanes; each exact group's lowest row
represents it in each lane. 3: LSH band by band and lane by lane, by key bucket; a band's key files are deleted once its
pairs are out. 4 and 5: per lane and range of first rows: unique pairs, exact Jaccard, each representative pair expanded
to the lane members of both exact groups, v1's rules. 6: dedup.py over the documents in pairs (not split by component:
not needed at the sizes below). Every job writes its files, then a `.done` file; a stopped run resumes; another run's
work folder is refused. Pairs are (row, row) with int64 rows: no pair key to overflow.

**Equivalence (tests).** One lane holding every part: the drop list, remove list and dedup log are byte-identical to
`global_dedup.py`'s, also with star buckets (`max_bucket`) and 21x6. Several lanes: byte-identical to `global_dedup.py`
on each lane alone for H2, with its H1 over all parts, through one dedup.py run; an exact copy across lanes is dropped
once, a near copy across lanes is kept. Bucket counts, job sizes and workers do not change the drop list.

**On the two-part rehearsal store and its control** (`jobs/logs/2026-12-05-r2b-rehearsal/`): the same drop list as
`global_dedup.py` byte for byte (0 rows; 99 rows on the control, its byte copy), the reconcile `ok` and every part
manifest stamped, `verify_shards.py` strict 0 problems in every shard folder.

**Per lane, the first 1T, at 21x6** (`first_1t_sizing.py`, second table; estimates from the sizes measured in sections
1 and 2 and the rates of the Linux full-sample run without the duplicated part (#1487): 0.17% of documents in pairs,
band pairs and candidates at 21x6 with the code-heavy subset as the upper end; not measured at scale; 22 buckets;
hours = reading every signature file once at 43 MB/s a worker + 19 us a document + 12 us a candidate pair):

| Lane | Documents | Signature files | Scratch disk | Largest job's memory | dedup step's memory | Hours, 1 worker | Hours, 16 workers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Web (en-fineweb-edu) | 214 M | 1,261 to 1,539 GB | 4.5 GB | 0.8 GB | 1.1 GB | 9.3 to 11.2 | 0.6 to 0.7 |
| Code | 76 M | 450 to 549 GB | 1.6 GB | 0.5 GB | 0.4 GB | 3.3 to 4.0 | 0.2 to 0.25 |
| Math | 57 M | 333 to 407 GB | 1.2 GB | 0.4 GB | 0.3 GB | 2.5 to 3.0 | 0.15 to 0.2 |
| Science | 9 M | 51 to 63 GB | 0.2 GB | 0.3 GB | under 0.1 GB | 0.4 to 0.5 | under 0.1 |
| Code-adjacent | 1.5 M | 9 to 11 GB | under 0.1 GB | 0.3 GB | under 0.1 GB | 0.1 | under 0.1 |
| Each Indic language (largest: hi) | 1 to 11 M | up to 81 GB | up to 0.2 GB | 0.3 GB | up to 0.1 GB | up to 0.6 | under 0.1 |
| **All lanes** | **422 M** | **2.5 to 3.0 TB** | **27 GB** (18.5 GB of it step 1's sha records) | **2.0 GB** | **2.1 GB** | **18 to 22** | **1.2 to 1.4** |

The first version of this table (#1456) gave 45 GB of scratch and 14.3 GB for the dedup step, from 32x4 band pairs,
#1339's 3.4% of documents in pairs (which counted a byte-copied part twice) and an assumed 1 KB per document in a pair
(measured now: 3.0 KB, the pairs included). So one worker with 16 GB of memory and about 30 GB of scratch next to the
signature files runs the first 1T, with room for a corpus holding several times the sample's copies; more workers cut
the hours while the store's read rate keeps up. The largest memory is the last step (2.1 GB), once over all lanes
because H1 joins lanes, then a step 1 to 3 job (2.0 GB, set by `buckets`); the last step splits by connected component
if a corpus holds far more near copies (section 3, stage 6). The Linux full-sample run (#1487) measured the
per-document rates on sample v0; the sizes at the first 1T remain estimates.

## What exists now and what comes next

| Piece | State |
|---|---|
| Per-part signature files in the clean pass; one-worker global job; byte-identical to today's path | merged (#1298) |
| Review fixes: number digests for every document, cleaned-manifest check (complete run, each part once), re-sign changed parts, kept_split, spooled hashes (cleaned up on every failure and on resume), rows_per_band (21x6 on 128-hash files), checked re-read inputs, versions, re-read counts | merged (#1339) |
| Review of #1339: a record must name its own part (old `.nums.json`), library versions equal across parts, a manifest needs its `parts` list and `complete_sample: true`, a back-fill sweeps its spool, anonymous and file memory per stage | this PR |
| R2's global job on the full sample's signature files (1.43 M documents) | done on macOS in the #1339 review: 24,119 removed (22,773 of them a byte-copied part, #1487), byte-identical to today's path; 1.26 to 1.47 KB per document (RSS); 21x6 gives the same drop list |
| The same run on Linux with anonymous memory recorded (`rss_now_mb_after_stage`) | done (#1487, without the duplicated part): 1,337 removed; R2b = `global_dedup.py` byte for byte at 32x4 and 21x6; 1.04 KB per document anonymous at 21x6. 21x6 adopted for R2b (TSAI, 5 Dec); the one-worker limit is not revised here |
| Sharded global job (stages 2 to 6 above) | built: `global_dedup_sharded.py` (R2b, section 5), in TSAI's scope of 5 Dec; tested on the two-part rehearsal store |
