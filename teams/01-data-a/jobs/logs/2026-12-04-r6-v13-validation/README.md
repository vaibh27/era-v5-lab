# Cleaner v1.3 validation on all of tokenizer sample v0 (4 Dec 2026)

This compares cleaner v1.3 (`spec_v1_3/clean.py` `5136c82d…`, #1342 at head `9a273554`) with cleaner v1.2 (`spec_v1_1/clean.py` `d2fc1ee5…`). It is the validation of the final v1.3 candidate, asked for when #1342 superseded #1049.

**Data:**
- tokenizer sample v0: 86 parts, 1,444,766 documents, 75,579 of them cadj-commits;
- #898's 1% slice: 14,450 rows;
- the 38 sample packs: 19,000 documents;
- the 33 gold sets.

**Runs:** one laptop, CPU only. Python 3.12.10, pyarrow 23.0.1, tree-sitter 0.26.0, tree-sitter-language-pack 1.22.1, ftfy 6.3.1.

## Results

| Check | v1.2 `d2fc1ee5` | v1.3 `5136c82d` | Log |
|---|---|---|---|
| Rebuild from `specv1_3.md` | | `5136c82d`, byte-identical to the committed file and to `pipeline/clean.json` | `rebuild.txt` |
| Full sample, clean stage (86 parts, 6 workers) | 0 errors, 414.5 s | 0 errors, 371.8 s | `clean_v1*_full_sample.log` |
| Documents dropped / fixed / kept unchanged | 34,490 / 367,545 / 1,042,731 | 34,490 / 373,764 / 1,036,512 | same |
| Documents written | 1,410,276 | 1,410,276, the same documents | `compare_v12_v13_9a273554_full_sample.*` |
| Documents whose text differs | | 7,918 | same |
| `<EMAIL>` tags | 38,090 | 52,397 | same |
| `<SECRET>` tags | 0 | 634 | same |
| Documents holding `EXAMPLE_SECRET` | 350 | 0 | same |
| Documents holding an address with a Latin ligature | 5 | 0 | same |
| Documents matching an ASCII address pattern | 7,613 | 97 (mostly file names; see the gap below) | `leftover_v13_summary.txt` |
| Second pass on every fixed document changes it | 295 of 367,545 (108 dropped, 187 changed) | 429 of 373,764: the same 295 and 134 more | `idempotence_v12_full_sample.json`, `compare_v12_v13_9a273554_full_sample.json` |
| Whole pipeline, 1% slice: rows read / dropped by clean / cleaned / removed by dedup / dropped by F2 / final | 14,450 / 344 / 14,106 / 0 / 14 / 14,092 | the same | `run_1pct_v1*.log` |
| 1% pipeline checks | 54 of 54 | 54 of 54 | `compare_1pct_v12_v13_9a273554.*` |
| 1% train documents in shards / left out by the writer for a key | 13,916 / 32 | 13,948 / 0 | `run_1pct_v1*.log` |
| 1% cleaned and final parts, document by document | | 77 differ in each (72 e-mail, 4 placeholder, 1 key), 0 other, 0 keep/drop changes | `compare_1pct_*_docs.json` |
| 1% wall time | 199.8 s | 204.0 s | `run_1pct_v1*.log` |
| Gold harm, `spec_v1_3/scripts/run_current_harm.py` (38 packs) | | 28 PASS, 5 FAIL, 5 not testable; identical to #1342's `harm.txt` line for line | `harm_9a273554*` |
| 38 sample packs, `spec_v1_3/scripts/compare_v1_2_v1_3.py` | | 18,830 the same, 5 placeholder only, 165 e-mail, 0 other; identical to #1342's `compare_v1_2_v1_3.txt` apart from its header | `compare_38_9a273554.log` |
| `clean()` on the 19,000 sample documents, best of 5 alternating rounds | 29.11 s | 30.71 s (+5.5%; medians +5.8%) | `timing_9a273554.*` |
| Documents dropped because of e-mail, ind-gu-fw2 and ind-sa-fw2 | | 0 of 346 and 0 of 242 drops | `indic_email_drops_9a273554.*` |
| Tests at `9a273554` | | `spec_v1_3` 2,176 passed (17 subtests), `spec_v1_1` 2,050 (26 subtests), `pipeline` 998 passed and 2 skipped, `ke2` 141 | `tests_9a273554.txt` |

**Document-by-document comparison** (`compare_clean_runs.py`): every one of the 7,918 changed documents was aligned span by span.

By document:
- 7,527 changed only by addresses written as `<EMAIL>`;
- 349 only by `EXAMPLE_SECRET` written as `<SECRET>`;
- 40 by keys newly masked;
- 1 by a key and a placeholder;
- 1 by an address and a key.

By span:
- 14,307 addresses;
- 569 placeholders;
- 65 keys.

0 spans are anything else, and 0 documents fail to align.

**The 134 new second-pass changes** come from rule order. The shared cards run after each family's rules, so on a second pass a family rule sees `<EMAIL>` where it saw the address. 5 were read by hand:
- In sci-finepdfs (`568627afa7c92da8`, `2ad10ef43ad576e1`, `5b012fda363ac798`), the address rule now masks a street address next to the e-mail.
- In ind-mr-fw2 (`70b3858facfe9ffe`) and ind-te-fw2 (`7573cbd45643601d`), the repeated-line rule removes a line that masking made identical to the one before.

The pipeline cleans once, and its output differs from v1.2 only in the masks.

**The pipeline test count** is 998 here against 1,002 on #1342: the F2 test files collect their fork-start-method variants (four tests) only where that start method is used.

## The gap, with a suggested fix (not implemented)

DA-F1-007's boundaries use Python's `\w`. So it keeps an address that a digit, a hyphen or a letter of another script touches with no space. On the full sample that is 109 addresses in 27 documents.

The fix is on #1342 (comment 7405315974): Latin-only boundaries, with the relaxed end limited to common top-level domains. It was measured by loading main's `clean.py` unchanged and swapping the card in memory (`scripts/f1_007_candidate.py`). The swapped card with v1.3's own pattern gives v1.3's exact output on all 204,764 documents that hold an `@`.

With the fix:
- TSAI's six forms on 38 packs: unchanged;
- 109 more addresses masked in 27 documents, nothing else changed, no keep/drop change, a second pass changes none of them;
- 0 of 4,768 gold documents change;
- `clean()` time 30.53 s against 30.62 s (`fix_*`).

Its tests (`scripts/test_note_snippet.py`): on v1.3, 7 fail and 10 pass; with the fix, 17 pass (`tests_fix_note.txt`).

## Commands

Run from a checkout's root. The v1.2 runs used main at `640dc179`; the v1.3 runs used #1342's head `9a273554`.
- `inputs/tokenizer_sample_v0` holds the raw parts at the manifest's `train/<pack>/` and `heldout/<pack>/` paths.
- `inputs/sample_1pct` is #898's slice.
- `L` stands for `teams/01-data-a/jobs/logs/2026-12-04-r6-v13-validation`.

```
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/clean_job.py --config L/cfg/clean_v12_full_sample.json      # at 640dc179
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/clean_job.py --config L/cfg/clean_v13_full_sample.json      # at 9a273554
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/run_pipeline.py --config L/cfg/run_1pct_v12.json           # at 640dc179
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/run_pipeline.py --config L/cfg/run_1pct_v13.json           # at 9a273554
python3 -I -B L/scripts/compare_clean_runs.py --manifest teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json \
    --a <v1.2 checkout>/out/r6-v12-full-sample --b out/r6-v13-9a273554-full-sample --clean-b teams/01-data-a/spec_v1_3/clean.py \
    --sha256-b 5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a --input-root inputs/tokenizer_sample_v0 --workers 6 --out compare.json
python3 -I -B L/scripts/compare_clean_runs.py ... --a <run> --b <run> --clean-b teams/01-data-a/spec_v1_1/clean.py --sha256-b d2fc1ee5... # v1.2 second pass
python3 -I -B L/scripts/compare_runs.py <v1.2 checkout>/out/pipeline/r6-1pct-v12 out/pipeline/r6-1pct-v13-9a273554 --out compare_1pct.json
python3 -I -B L/scripts/compare_clean_runs.py --manifest inputs/sample_1pct/sample_manifest.json --a <v1.2 run>/clean --b <v1.3 run>/clean --out compare_1pct_clean_docs.json
python3 -I -B teams/01-data-a/spec_v1_3/scripts/run_current_harm.py --packs <38 sample packs> --out <folder>
python3 -I -B teams/01-data-a/spec_v1_3/scripts/compare_v1_2_v1_3.py --packs <38 sample packs>
python3 -I -B L/scripts/time_clean.py --packs <38 sample packs> --cleaner v1.2=teams/01-data-a/spec_v1_1/clean.py --cleaner v1.3=teams/01-data-a/spec_v1_3/clean.py --rounds 5 --out timing.json
python3 -I -B L/scripts/indic_email_drops.py --clean teams/01-data-a/spec_v1_3/clean.py --sha256 5136c82d... --input-root inputs/tokenizer_sample_v0 --out drops.json
python3 -I -B L/scripts/leftover_addresses.py out/r6-v13-9a273554-full-sample   # only the summary lines are kept: the listing holds addresses
python3 -B -m pytest teams/01-data-a/spec_v1_3/tests -q -rs -p no:cacheprovider   # and spec_v1_1/tests (two ignores, as on #1342), pipeline/tests, ke2/tests
python3 -I -B L/scripts/f1_007_candidate.py cases --packs <38 sample packs> --out fix_cases.json
python3 -I -B L/scripts/f1_007_candidate.py full --input-root inputs/tokenizer_sample_v0 --v13-out out/r6-v13-9a273554-full-sample \
    --manifest teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json --workers 6 --out fix_full_sample.json --listing <local file>
python3 -I -B L/scripts/f1_007_candidate.py sample --packs <38 sample packs> --gold teams/01-data-a/gold teams/02-data-b/gold --rounds 5 --out fix_sample_gold_timing.json
VARIANT=v13 python3 -B -m pytest L/scripts/test_note_snippet.py -q --tb=no -rN -p no:cacheprovider   # and VARIANT=B
```

Last lines of the main runs:
```
clean v1.2:  414.51 real  1953.51 user  56.66 sys      (86 parts, 1,444,766 in, 1,410,276 out, 0 errors)
clean v1.3:  371.83 real  2024.95 user  13.73 sys      (86 parts, 1,444,766 in, 1,410,276 out, 0 errors)
1% v1.2: {"raw": 14450, "dropped_by_clean": 344, "cleaned": 14106, "removed_by_dedup": 0, "dropped_by_f2": 14, "final": 14092, "shards_written": 48}
1% v1.3: {"raw": 14450, "dropped_by_clean": 344, "cleaned": 14106, "removed_by_dedup": 0, "dropped_by_f2": 14, "final": 14092, "shards_written": 48}
1% checks: {"a": {"checks": 54, "ok": 54}, "b": {"checks": 54, "ok": 54}}
```

## Speed

`scripts/compare_runs.py` is #97's comparison (#1049's branch), unchanged. The other scripts were written for this validation. All of them are validation, not pipeline code.
- **Comparison:** each part's two outputs are joined and compared in pyarrow. Python walks only the documents whose text differs.
- **Cleaners:** they are run through their own per-document `clean()`, as `clean_job.py` runs them.
- **Suggested fix:** one regular expression replaces another; it adds no loop.

The `clean()` times are in the table. No GPU is used.

## Not covered

- 129 of the 134 new second-pass changes were not read by hand.
- The listing of the 97 documents that still match the address pattern is not committed, because it holds addresses (redacted). Its counts are in `leftover_v13_summary.txt`.
- The runs were on one laptop, not on Linux. The pipeline suite's fork-start-method variants were therefore not run.
