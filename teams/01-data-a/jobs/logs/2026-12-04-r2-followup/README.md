# T01 R2 follow-up evidence: review fixes on #1298 and the scale plan

Hardware: a 2-vCPU Linux container, CPU only, Python 3.13. Scale plan: `dedup/r2_scale_plan.md`.

## 1. Math x prose pairs (the review's main finding)

#1298 stored numbers only for math-pack documents, so a math x prose candidate was skipped. The signature files now hold a
16-byte digest of every document's numbers (format `part_signature/2`).

en-fineweb-edu + math-finemath, both splits, 5 parts, 100,940 documents (inputs `fwfm_inputs.sha256`), `inputs: ""`:

| | Today's path (minhash_overlap.py + dedup.py) | R2, #1298 (as reported in the review) | R2, this PR |
|---|---:|---:|---:|
| documents dropped | 11 | 10 | **11** |
| `overlap_matches.csv` | `ac4f4a2d…` | | `ac4f4a2d…` byte-identical |
| `remove_list.csv` | `bc9f1abb…` | | `bc9f1abb…` byte-identical |

By pack (`fwfm_drops_by_pack.txt`): 7 en-fineweb-edu pairs, 3 math-finemath pairs and 1 en-fineweb-edu x math-finemath
pair, the one #1298 skipped. Test: `test_a_math_by_prose_pair_is_decided_as_today`. Rerun with the final code of this PR
(`fwfm_global_dedup_summary.json`): the same three files and every invariant true. With `inputs` set as well
(`fwfm_inputs_global_dedup_summary.json`), rule 2 (url) runs on all 5 parts (they carry a url) and the drop list is
still byte-identical (`1fe237d3…`), now with `same_as_single_machine_path: true`; without `inputs` the summary says
rule 2 was not applied. These runs set `allow_no_manifest: true` (a hand-picked subset of parts; the manifest is now
required otherwise).

21x6 bands on the same 128-hash files (`fwfm_21x6_global_dedup_summary.json`): 309 word candidates instead of 2,915
(9.4x fewer), the same 11 drops and a byte-identical `drop_list.csv`. Its summary still says `same_as_single_machine_path:
not guaranteed`, because 21x6 on 128-hash files uses the first 126 hashes, which are not the hashes a 126-hash signing
would draw; the rules on the candidates are exact either way.

## 2. The 5-pack subset again, with and without `inputs`

Same 11 parts and 213,398 documents as #1298 (same input sha256):

| | with `inputs` | `inputs: ""` |
|---|---:|---:|
| documents dropped | 1,193 | 1,190 |
| `remove_list.csv` | `f14891fb…` (= today's path, = #1298) | `5090846f…` |
| `overlap_matches.csv` | `5f537a72…` (= today's path) | |
| `text_reread` | 6 documents in 1 part | 0 |
| `mixed_code_text_pairs_unresolved` | 0 | 6 |
| global step | 9.6 s, 1,062 MB peak | 7.9 s |

#1298's body said "no text re-read" of this run; it re-read 6 documents for the text/code pairs. The summary now counts
them, and the README says when it happens. (These two runs are from before the last review round below; the subset's
signature files were not kept, so they were not rerun.)

## 3. Clean-pass cost (`clean_pass_memory.py`, `clean_pass_memory.txt`)

One en-fineweb-edu part, 53,598 documents, read in batches of 1,000 as the clean job does. The script measures reading and
signing only, not a whole clean worker; "code" is the checkout the script was run from:

| Code | Signing | CPU | Peak RSS |
|---|---|---:|---:|
| main (#1298) | off (read only) | 0.8 s | 272 MB |
| main (#1298) | on | 75.5 s | 1,135 MB |
| this PR | on | 85.0 s | **518 MB** |

The word and code hashes are spooled to disk while signing and copied into their `.npy` with plain reads (no memory map),
so a clean worker no longer holds a part's hashes. Signing CPU is about 13% higher (85.0 s against 75.5 s) for the copy
through disk.

## 4. Signature file size

`fwfm_signature_size.txt`: 729,912,180 bytes for 100,940 documents (7.2 KB each), 3.5x the cleaned Parquet (207,692,337
bytes). The full sample, as reported in the #1298 review: 7.8 GB for 1.8 GB (4.3x).

## 5. Tests

```bash
python3 -B -m pytest teams/01-data-a/dedup/tests/test_global_dedup.py teams/01-data-a/pipeline/tests/test_clean_job_minhash.py -q
```
`38 passed` (`tests.txt`): the 22 of #1298 plus math x prose, the number digest, the manifest (missing, unfinished, stale,
not found, partial run, listed twice), no-manifest reporting, back-fill of a changed part, kept_split, 21x6 on 128-hash
files, the spooling signer, spool files removed when a published part fails and on resume, re-read inputs checked against
the signed part, `same_as_single_machine_path` (including the url rule without `inputs`), and the manifest being required
unless `allow_no_manifest`. Full suites (`fullsuite.txt`): pipeline/tests and dedup/tests, 1371 passed, 8 skipped.

## 6. Independent review before this PR

Three reviewers that had not seen the code checked the global step, the signing in the clean pass, and this evidence and
the scale plan. Fixed from it: spool files left when a part failed after it was published (and none ever swept on resume);
a manifest from a partial clean run, a missing manifest file and a part listed twice were not refused; re-read inputs were
not checked against the signed part; a summary field that says when the result may differ from the single-machine path;
an invariant that no kept copy is itself dropped; the scale plan's memory model (now measured ranges, and candidates that
follow near copies, not the square of the documents); and this evidence's figures. Checked without change: the `.npy`
header (byte-identical to `np.save` at 0, 1, 5 and 1 M rows), the number digest against v1's comparison, band slicing, the
overflow guard, empty parts, and Windows temp-file use (by reading).

## 7. Review of #1339

Requested and done: `same_as_single_machine_path` names the url rule when `inputs` is not set; the cleaned manifest is
required (`allow_no_manifest: true` only for tests and hand-picked subsets); the scale plan gives stage 6's memory and
the sharded job's scratch disk; the drop list's contract for its readers is written down (`README_global_dedup.md`) and
checked against #1322's reader. Not done here, as asked: the full-sample measurement and 21x6's recall check (before
production sizing and adopting 21x6), and R2b.

## 8. TSAI review of #1339

Three corrections to `dedup/r2_scale_plan.md`, all made: reading the signature files is now in the time estimate (the
committed cold run, `fwfm_global_dedup_summary.json`, spent 16.8 s of its 17.9 s reading 729.9 MB, about 43 MB/s,
because every file's sha256 is checked; at that rate 146 GB takes about 57 minutes and 864 GB about 5.6 hours); the
measured-runs table quotes the committed summaries (17.9 s cold, 1.6 s for 21x6 with the files cached) in place of
figures from earlier runs; and the disk table's pairs per document is marked as an estimate from the two small runs.
