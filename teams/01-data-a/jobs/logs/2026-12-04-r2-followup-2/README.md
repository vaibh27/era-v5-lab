# T01 R2 follow-up 2: the #1339 review

Hardware: a 2-vCPU Linux container, CPU only. The full-sample figures below were measured in the #1339 review on macOS,
CPU only, and are quoted as reported.

## 1. Fixes (each with a test in `dedup/tests/test_global_dedup.py`)

| Finding (#1339 review) | Fix | Test |
|---|---|---|
| A format-1 `.nums.json` left next to a re-signed part is read as a second part (each part loaded twice without a manifest) | every `.json` must be the record of the part at its own path | `test_a_leftover_json_that_is_not_a_parts_record_is_refused` |
| `versions` recorded per part, never compared (code tokens depend on pygments) | parts signed with other library versions are refused | `test_parts_signed_with_other_library_versions_are_refused` |
| A manifest without `parts` gives a KeyError; a missing `complete_sample` is accepted | refused with a clear error unless `parts` is a list and `complete_sample` is true | `test_a_manifest_needs_its_parts_list_and_a_complete_run` |
| A killed back-fill worker's spool stays | `part_signature.py` sweeps `<out>/.spool` when it starts | `test_a_back_fill_removes_spool_files_of_a_killed_worker` |
| RSS includes memory-mapped signature pages | the summary records anonymous and file memory per stage (`rss_now_mb_after_stage`, Linux) | run below |
| Wording of `same_as_single_machine_path` without inputs | "rule 2 alone never changes how many are dropped" | |
| Two more math cases | no numbers on either side (no inputs, byte-identical to today's path); math x code (with inputs, byte-identical; without, counted as unresolved) | `test_a_math_by_prose_pair_is_decided_as_today`, `test_a_math_by_code_pair_is_decided_as_today_with_inputs` |
| `clean_pass_memory.py` on macOS | `ru_maxrss` is bytes there, KiB on Linux | |
| #1298's evidence no longer reruns (manifest required) | a rerun note in its README | |

## 2. en-fineweb-edu + math-finemath again (`fwfm_fu2_*`)

The same 11 drops at 32x4 and 21x6, with `remove_list.csv` `bc9f1abb…`, `overlap_matches.csv` `ac4f4a2d…` and
`drop_list.csv` `1fe237d3…` as before (`outputs.sha256`). Memory now split: RSS peaks at 587 MB, anonymous memory at
209 MB. The verify stage adds 305 MB of file pages (the memory-mapped word hashes) and almost no anonymous memory, as
the review found.

## 3. The scale plan (`dedup/r2_scale_plan.md`)

Updated with the review's full-sample run (1,432,487 documents): 24,119 removed, byte-identical to today's path;
peak RSS 2.11 GB at 32x4 and 1.80 GB at 21x6 (1.47 and 1.26 KB per document); 21x6 gives the same drop list with 14x
fewer candidates; signature files 8,407,946,979 bytes (5.87 KB per document, 4.39x the Parquet); 3.4% of documents in a
qualifying pair (stage 6 about 4 GB at 120 M). The one-worker limit becomes 20 M documents now and about 40 M once the
run is repeated on Linux with anonymous memory recorded. The read-time column now says what it leaves out: random reads
in the verify stage once the signature files are larger than memory, which the sharded stage 5 removes.

## 4. Tests

```bash
python3 -B -m pytest teams/01-data-a/dedup/tests/test_global_dedup.py teams/01-data-a/pipeline/tests/test_clean_job_minhash.py -q
```
`43 passed` (`tests.txt`). Full suites in `fullsuite.txt`: 1,388 passed, 8 skipped; the 35 failures are all
`test_part_invariants.py` (#1337), which needs torch, not installed in this container.

## 5. Not changed here

`clean_job.py` is untouched by this PR. As with any change to it, its sha256 is part of a clean run's fingerprint, so a
clean run started before #1339 merged cannot be resumed after it.
