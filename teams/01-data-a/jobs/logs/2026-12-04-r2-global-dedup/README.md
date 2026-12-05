# T01 R2 evidence: per-part MinHash signatures and one global drop list

Code: `dedup/part_signature.py`, `dedup/global_dedup.py`, and the `minhash` setting of `pipeline/clean_job.py`
(`dedup/README_global_dedup.md`). Hardware: a 2-vCPU Linux container, CPU only, Python 3.13.

## Parity on real cleaned data

Input: a 5-pack subset of cleaned sample v0, both splits, 11 parts, 213,398 documents: `cadj-commits`,
`cadj-stackexchange`, `code-rust`, `ind-hi-sangraha-s` and `math-finemath` (prose, code, math and Indic rules; the pack
with the most near duplicates). Input sha256: `subset_inputs.sha256`.

Reference, today's path (`v1_minhash_overlap_subset.json`, `v1_dedup_subset.json`):

```bash
python3 teams/01-data-a/dedup/minhash_overlap.py --config out/v1_overlap.json
python3 teams/01-data-a/dedup/dedup.py --config out/v1_dedup.json
```

R2 path (`global_dedup_subset.json`). The parts were already cleaned, so they are signed with the back-fill command, which
writes the same files as the clean job's `minhash` setting (test `test_a_part_gets_signature_files_of_its_kept_documents_in_row_order`):

```bash
python3 -B teams/01-data-a/dedup/part_signature.py --inputs out/r2_subset --out out/r2/sig --workers 2
python3 -B teams/01-data-a/dedup/global_dedup.py --config out/r2_gd.json
```

Output (`r2_run.txt`, abridged):

```
{"parts_signed": 11, "documents": 213398, "seconds": 489.8}
 "documents_in": 213398, "documents_dropped": 1193, "documents_kept": 212205,
 "dropped_by_reason": {"H2": 1163, "H1": 30},
 "qualifying_pairs_by_rule": {"H1": 46, "H2": 2332},
 "mixed_code_text_pairs_unresolved": 0,
 "invariants": {"documents_in_equals_sum_of_part_records": true, "drop_list_rows_equal_dedup_remove_list": true,
                "kept_plus_dropped_equals_in": true, "no_heldout_dropped": true, "drop_list_unique": true},
 "stage_seconds": {"load": 1.9, "h1": 0.1, "lsh": 1.8, "verify_words": 4.8, "rules": 1.1, "dedup": 1.1},
 "wall_seconds": 10.9, "peak_rss_mb": {"main": 1399.3, "largest_worker": 449.5}
```

Result (`outputs.sha256`):

| File | Today's path | R2 path |
|---|---|---|
| `overlap_matches.csv` (qualifying pairs) | `5f537a72…` | `5f537a72…` byte-identical |
| `overlap_docs.parquet` | | equal table |
| `remove_list.csv` (1,193 rows) | `f14891fb…` | `f14891fb…` byte-identical |
| `drop_list.csv` (the one drop list, with reason and kept copy) | | `cf1a7ff0…`, the same 1,193 rows |

No held-out document is dropped. Every invariant in `global_dedup_summary.json` holds: documents in = the parts' records;
drop list rows = dedup's remove list; kept + dropped = in, per pack; no duplicate rows.

## Speed

| Stage | Today's path | R2 path |
|---|---:|---:|
| Signatures (213,398 documents, 2 workers) | 396.5 s in the overlap job | 489.8 s, back-fill. In production this runs inside the cleaning pass, which already reads every document |
| Everything after signatures | 15.8 s | 10.9 s (`r2_run.txt`) |
| Text read after cleaning | twice (signing, then candidates) | 6 documents in 1 part (text/code pairs, with `inputs`; see correction below) |

## Tests

```bash
python3 -B -m pytest teams/01-data-a/dedup/tests/test_global_dedup.py teams/01-data-a/pipeline/tests/test_clean_job_minhash.py -q
```
`22 passed` (`tests.txt`). The full suites still pass: `pipeline/tests` and `dedup/tests`, 1294 passed, 8 skipped.

**Correction (4 Dec, review of #1298).** This run had `inputs` set, so the global job re-read the text of 6 documents in
one part for text/code candidate pairs; without `inputs` it drops 1,190, not 1,193. The R2 numbers in the PR body
(12.9 s, 1,397.4 MB) were from a run before the final rerun, which was not kept; `r2_run.txt` (10.9 s, 1,399.3 MB) is the
committed one, and the block above now shows it. The follow-up evidence is in `../2026-12-04-r2-followup/`.

**Rerunning at #1339 or later.** The global job now requires the clean job's manifest. This subset has none, so add
`"allow_no_manifest": true` to `global_dedup_subset.json` (a hand-picked subset of parts), and sign the parts again with
the current `part_signature.py` (format 2).
