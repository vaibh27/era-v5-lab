## Independent review of #974 at `218737cf`

**Scope.** The whole PR: 35 commits, 114 files, merge base `7c142847`. I reviewed it in a clean worktree pinned to this commit. 

**Summary.** The evidence reproduces and nothing in production changed. I found three issues to decide before adoption (1 to 3) and several smaller ones.

### Verified
- 374 onboarding tests pass, and `consolidate_coverage.py --check` passes.
- `pipeline/clean.json`, `shards/pack_table.json` and `spec_v1_1/clean.py` have the same sha256 as `validation.json` records. Only two files outside `onboarding/` changed (see item 9).
- Regenerated offline: `ownership_queue.csv`, the inventory summary and the review ledger are byte-identical. The `--login-markup-experiments` candidate regenerates to `e5268c3e`, matching the committed sha.
- I ported the pr-guard checks to a script: no file over 5 MB, no data or archive files, no secret or email matches, all paths in allowed folders. This is my port, not the workflow run.
- The README counts (156 executed / 11 blocked, 8,832 inputs and 8,811 retained, 162/167 metadata, 56 agreements / 111 disagreements) match the evidence files.

### Findings

**Decide before adoption**

1. **One large markup document aborts the whole clean job.** `_b2_protect` gives each protected span a private-use code point. Past about 65,000 spans it raises `ValueError: privacy protection capacity exceeded`. I ran the real `pipeline/clean_job.py` with the `e5268c3e` candidate on a part with a 917 KB HTML document (60,000 tags). The job exited with code 1, `cleaner error … doc_id=BIG-html-2 type=ValueError`, wrote `failure.json`, kept 0 parts, and never processed the other documents or the next part. The same error occurs on a 1.8 MB Markdown document. This affects only the experimental candidate, not production, but it blocks adoption. A route that raises should fall back (keep or drop) for that document.
2. **Runtime is quadratic in document size.** A 458 KB HTML document took 10.9 s and a 898 KB Markdown document took 19.9 s (5,000 to 10,000 repeats took 3.5 s to 10.9 s). I suspect the `while chr(point) in text` loop in `_b2_protect`, which scans the whole text per span, but I did not profile it.
3. **The markup and web-code route masks little phone or address text in ordinary prose.** It uses the pinned `_f1_prose`. In 7 test strings it masked emails and an Indian-format mobile, but US and UK phone numbers and US street addresses passed through unchanged. The English F1 used for `en-dclm` masks both. The docs list only math and embedded-code phone/address gaps, which understates this. The reviewers should decide whether these packs should use the English F1.

A synthetic-data repro script for 1 and 2 (it builds the candidate, runs the real job on a small and a large HTML document, and prints the timings) is available on request.

**Smaller**

4. **Stale committed files.** `proposal.json` records `builder_sha256` `1846f3a2…`, but the current builder hashes to `3ae2e234…`, so regenerating isn't byte-identical (only that field differs). `results/tests.txt` says 355 passed (374 now). The integration README says 323 in one place and 355 in another.
5. **`cleaning_decisions.py` no longer regenerates the committed v2 CSV.** The regenerated file has a different column set. The baseline is meant to be immutable, so a one-line README note would do.
6. **`validation.json` is assembled by hand with no generator.** The three newest sampling nodes (`markup_replay_refresh`, `opc_notebook_issues_sampling`, `nemotron_sft_math_v4_sampling`) were built with local scripts that aren't in the repo, so they can't be regenerated from it. The nodes say so.
7. **Open evidence gaps.**
   - The markup Parquet part hashes differ from the original run for a cause not yet found (the sidecar hashes and document IDs match).
   - The Nemotron adapter leaves tool turns out on purpose, and it was only tested against 24 sampled rows.

**Nits.** `production_dispatch_bundle.py` re-imports `clean_job` and edits `sys.path` inside a per-part loop. `hub_url` doesn't validate the repo name (trusted input). Unauthenticated Hub reads follow redirects without the HTTPS check that authenticated reads have.

### Not reviewed
The 45 evidence JSON files line by line, most of the historical conversion code, the content of the 167 reviewed decisions, and I did not rerun any sampling.