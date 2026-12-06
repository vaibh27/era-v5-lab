# R2: global dedup sizing for the first 1T tokens

**Corrected:** the R2b sizes below used 32x4 band pairs and #1339's 3.4% of documents in pairs, which counted a
byte-copied part twice (#1487). At 21x6 and without the copy: about 27 GB of scratch and 2.1 GB for the dedup step
(`jobs/logs/2026-12-05-r2b-21x6-sizing/`).

Ask (G1, Capstone Lab 6 priorities, 5 Dec): confirm global dedup production sizing.

## Result

Dedup sees each unique document once, so its size is the unique supply the run reads: the one-read caps of G1's
first-1T supply-gap analysis (#1433), 509.4 B tokens, which is **about 422 M documents** (885 M if all 1,000 B of
demand were unique). The table per lane and language is in `first_1t_sizing.txt`; `dedup/r2_scale_plan.md` section 4
sums it up.

- One global job over 422 M documents: 2.5 to 3.0 TB of signature files, about 530 GB of memory at 21x6, 16 to 20 h to
  read the signature files at the measured 43 MB/s. One worker holds 20 M documents (about 40 M after the Linux
  full-sample check).
- Fit one worker: each Indic language (largest hi, 11 M), science (9 M), code-adjacent (1.5 M).
- Do not fit, even as groups of their own: real web text (214 M, all en-fineweb-edu), real code (76 M), math (57 M).
- **So the first 1T needs the sharded global job (R2b, scale plan section 3) whatever the dedup scope.** The scope
  (all packs, per lane, per language) decides how many independent jobs there are, not whether R2b is needed.
- **R2b, per lane** (TSAI's go-ahead of 5 Dec, `global_dedup_sharded.py`): the second table of `first_1t_sizing.txt`
  and `r2_scale_plan.md` section 5. All lanes: 2.5 to 3.0 TB of signature files, about 45 GB of scratch, 2.0 GB for the
  largest job at 22 buckets, 14.3 GB for the dedup step, 19 to 25 hours with one worker and 1.2 to 1.6 with 16. Web
  alone: 214 M documents, 13.3 GB of scratch, 7.3 GB in the dedup step, 9.6 to 12.6 hours with one worker.

## How the numbers are made

- Unique tokens per lane: `one_read_cap_b` in `mix/first_1t_supply_gap/lanes.csv`; Indic per language (its total
  row is not counted twice).
- Tokens per document: token-weighted over the lane's inventory packs (`sources.csv` `inventory_b`) that have a
  `tokens_per_doc` in `supply/dataset_list.csv`. Lanes without one use the supply list's packs of the matching part:
  real code (its packs are restricted rows), code-adjacent (TSAI's 1.4 B has no pack breakdown) and the synthetic lanes
  (no supply admitted, 0 documents).
- Sizes per document (measured on sample v0; estimates at scale): `r2_scale_plan.md` sections 1 and 2 (5.9 to 7.2 KB of signature files, 1.26 KB of memory at
  21x6, 43 MB/s reading; for R2b also 19 us a document and 12 us a candidate pair, 0.49 to 2.2 candidate pairs and up to
  2.9 band pairs a document, 3.4% of documents in a qualifying pair at about 1 KB each in dedup.py).
- Estimates are raw p1536 counts before cleaning; cleaning and the first run's actual size lower them.
- Code-adjacent supply is open: #1433 uses TSAI's 1.4 B, the three packs' B1 counts give 10.96 B (the #1406
  reconciliation in G1 asks TSAI which). At 10.96 B code-adjacent is 11.6 M documents (one worker) and the total
  about 431 M (real code at 84.30 B without the 0.9 B OPC part: 75.5 M). The conclusion does not change.

## Commands

    python3 -B teams/01-data-a/dedup/first_1t_sizing.py
    python3 -B -m pytest teams/01-data-a/dedup/tests -q

Inputs and their sha256 are the first lines of `first_1t_sizing.txt`. Tests: `test_first_1t_sizing.py` (3 tests on
made-up tables). Run on a Linux VM, CPU, Python 3.12.16; `tests.txt` has the result.
