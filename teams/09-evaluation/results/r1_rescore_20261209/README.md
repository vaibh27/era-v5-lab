# Independent re-score of the R1 records (Team 9, 9 Dec)

Team 10's closure note (`teams/10-post-training/results/g10_closure_note_20261205.md`) lists "Independent re-score
of the R1 records" as not started. This is that re-score for the 3 Dec records in
`teams/10-post-training/results/r1_benchmark_20261203/` (#1290, #1305). It does not cover the production run.

"Independent" here means: Team 10's own checkers, rerun by a Team 9 member on the saved outputs, with the result
compared to the stored one record by record. It is not a separate implementation of the checkers.

## Verdict per category

One verdict per category: agrees, partly, or not. "Agrees" means every record that ran has the same verdict
(correct or not) and the same reason as the stored one.

| Checker | Category | Records | Ran | Did not run | Same verdict and reason | Correct, stored | Correct, recomputed | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `answer_key` | general | 96 | 88 | 8 | 88 | 27 | 27 | agrees |
| `api_call` | tool_agentic | 176 | 168 | 8 | 168 | 49 | 49 | agrees |
| `indic` | indic | 272 | 256 | 16 | 256 | 5 | 5 | agrees |
| `math` (math-verify 0.9.0) | math | 32 | 16 | 16 | 16 | 9 | 9 | agrees |
| code (`stdio`, in Docker, `python:3.12-slim`) | code | 32 | 16 | 16 | 16 | 0 | 0 | agrees |
| all | | 608 | 544 | 64 | 544 | 90 | 90 | agrees |

The folder holds 608 records in 9 files. 544 ran and all 544 are re-scored. The other 64 did not run and have no
completion, so there is nothing to score: each carries Team 10's `unsupported_reason`, that the context cannot hold
the prompt plus the label's budget.

| Records file | Records | Ran | Did not run | Labels that did not run |
| --- | ---: | ---: | ---: | --- |
| `stageB` | 180 | 180 | 0 | |
| `stageC` | 24 | 18 | 6 | 64k (context 32768) |
| `stageC_code_math` | 32 | 24 | 8 | 64k (context 32768) |
| `indic_spread_stageB` | 60 | 60 | 0 | |
| `indic_spread_stageC` | 8 | 6 | 2 | 64k (context 32768) |
| `dryrun2/stageB` | 180 | 180 | 0 | |
| `dryrun2/stageC` | 56 | 14 | 42 | 4k, 16k, 64k (context 2048) |
| `dryrun2/indic_stageB` | 60 | 60 | 0 | |
| `dryrun2/indic_stageC` | 8 | 2 | 6 | 4k, 16k, 64k (context 2048) |

Every saved completion matches its recorded sha256. Every source file matched the sha256 pinned in the manifest
before scoring.

## What this does and does not show

- It shows the stored scores can be reproduced from the records with Team 10's checkers. It does not show that the
  checkers are right.
- Code: no record is correct in either run (11 wrong answer on a test, 1 error on a test, 4 with no code block), so
  agreement on a passing program was not exercised.
- The dryrun2 tool and multiple-choice records (124) are all cut off and all score zero. A plain pattern search,
  separate from Team 10's code, finds no bracket call and no answer letter in any of them.
- Indic: 245 of 256 fail with "no answer tag". A plain search for an answer tag in each completion gives the same
  245. For the other 11 the answer key comes from Team 10's own generator.

## Manifest versions

The records were written against three versions of `eval/effort_manifest_v3_proposed.json`. Each file is re-scored
with the code and templates of its own version.

| Manifest sha256 (first 8) | Commit | Records files |
| --- | --- | --- |
| `b7c85f50` | `2a8c6005` (main, #1290) | `stageB`, `stageC`, `stageC_code_math` |
| `e75f05fd` | `9ee33c07` (main, #1305) | `indic_spread_stageB`, `indic_spread_stageC`, `dryrun2/indic_stageB`, `dryrun2/indic_stageC` |
| `7eebc085` | `99de7190` (branch of #1305, not on main) | `dryrun2/stageB`, `dryrun2/stageC` |

The slot definitions outside Indic are the same in all three.

## How to repeat (CPU, Docker for code)

1. For each commit above, check out `teams/10-post-training` into its own folder (`git archive COMMIT
   teams/10-post-training | tar -x -C TREE`) and link `teams/03-tokenizer` from a current checkout into it.
2. `python fetch_sources.py RECORDS_DIR SRC TREE1 TREE2 TREE3` downloads the 47 pinned files (about 803 MB, public,
   no token) for the slots that ran and checks each sha256. Keep `SRC` outside the repo.
3. With `math-verify==0.9.0` importable: `python rescore.py TREE RECORDS.jsonl SRC --exec` for each records file
   with the tree of its manifest version. It prints one JSON line per checker (counts, and every record whose
   recomputed verdict or reason differs) and one line with the file's records, ran and not run. Without `--exec`
   the code records are skipped and reported as skipped.

Source files, completions and the per-file output lines are not committed.
