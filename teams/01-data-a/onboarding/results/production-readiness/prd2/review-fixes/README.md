# prd2 / review-fixes: review of `cee3d4b3`

Fixes for the two findings in the review of `cee3d4b3` (PRD-2, #101). The PRD-2 evidence one level up is kept
unchanged as the record of candidate `7c742493`; this folder records the fixed candidate `1e62d8ab...` (LF).

## Findings and fixes

- **[P1] Passwords ending in `:` skipped masking.** `_B2_NOT_SECRET` exempted every value matching `.*:`, so
  `mysql -pSynth3tic9: app`, `sshpass -p Synth3tic9: ssh host` and `DB_PASSWORD=Synth3tic9:` were kept. The colon
  exemption is removed. The one prompt form it stood for, a batch `set /p NAME=prompt text`, is now recognised
  by its `set /p` context in the rule's pattern, whatever the prompt text is. A plain `set PASSWORD=...:` is masked.
  Regressions run through the built candidate's real `clean()` (`test_built_candidate_applies_prd2_rules_on_the_real_route`)
  and through the helper (`CLI_COLON_SUFFIX`, `CLI_PROMPTS` in `tests/test_candidate_privacy.py`).
- **[P2] `_b2_cli_credentials()` rebuilt the string once per match (quadratic).** Replacements are now assembled
  in one pass, with the same idiom PRD-1 (#100) uses for `_b2_url_credentials`. `_b2_url_credentials` is made
  byte-identical to PRD-1's version so the later merge does not conflict there.
  `test_one_pass_cli_rule_matches_reviewed_output_on_existing_fixtures` pins the output to the reviewed
  `cee3d4b3` rule on all existing fixtures; `test_cli_rule_scales_linearly` checks the 2k to 8k growth.

## Scaling benchmark

`python prd2_sampling.py bench --candidate <7c742493 candidate_clean.py> --candidate <1e62d8ab candidate_clean.py>`
([cli_benchmark.json](cli_benchmark.json)); synthetic `DB_PASSWORD=Synth3tic<i>` lines, best of 3,
Windows laptop, CPU. Each candidate's own embedded rule is timed and the outputs are checked equal.

| Assignments | `7c742493` (s) | `1e62d8ab` (s) |
|---:|---:|---:|
| 2,000 | 0.023 | 0.018 |
| 4,000 | 0.059 | 0.028 |
| 8,000 | 0.180 | 0.070 |

The review measured 0.15 / 0.54 / 4.06 s for 2k / 4k / 8k on its own document and machine.

## Real rows, regenerated

`prd2_sampling.py run --baseline <7c742493 candidate_clean.py>` on the same packs, assets and seeds
([summary.json](summary.json), [pack_reports.json](pack_reports.json)). The "Differs from 2 Dec candidate"
column here is against `7c742493`: **0 of 93,839 scanned rows differ.**
No scanned row held a colon-ending literal password, so the P1 fix changes no real row here. Samples: 428 rows,
1 changed, 0 second-pass changes; the historical 168-row replay is unchanged (168 kept).

| Pack | Kind | Assets / groups | Sampled rows (changed, 2nd pass) | Scanned rows | Rows changed | `<EMAIL>` | `<SECRET>` | `<PHONE>`/`<ADDRESS>` | Differs from 2 Dec candidate | Differs from pinned email-only |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b2-issues-kaggle-notebooks-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 9 | 7 | 5 | 0/0 | 0 | 4 |
| `b2-opc-fineweb-code-corpus` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 116 | 158 | 6 | 1/1 | 0 | 103 |
| `b2-starcoder2data-extras-issues-kaggle-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 11 | 16 | 26 | 0/0 | 0 | 7 |
| `b2-starcoder2data-extras-issues-kaggle-kaggle` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-github-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 15 | 11 | 13 | 0/0 | 0 | 9 |
| `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-julia` | notebook-script | 3 / 6 | 24 (0, 0) | 75 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-python` | notebook-script | 3 / 6 | 24 (0, 0) | 5,811 | 20 | 14 | 20 | 0/0 | 0 | 14 |
| `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-r` | notebook-script | 3 / 6 | 24 (0, 0) | 44 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-jupyter-jupyter-structured-clean-dedup` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 22 | 12 | 34 | 0/0 | 0 | 15 |
| `b2-starcoderdata-other-languages-awk` | shell/build | 1 / 6 | 24 (0, 0) | 5,289 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-other-languages-batchfile` | shell/build | 1 / 6 | 24 (0, 0) | 6,000 | 18 | 36 | 29 | 0/0 | 0 | 16 |
| `b2-starcoderdata-other-languages-cmake` | shell/build | 1 / 6 | 24 (0, 0) | 6,000 | 2 | 2 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-other-languages-dockerfile` | shell/build | 1 / 6 | 24 (0, 0) | 6,000 | 39 | 5 | 40 | 0/0 | 0 | 36 |
| `b2-starcoderdata-other-languages-makefile` | shell/build | 2 / 6 | 24 (0, 0) | 6,000 | 22 | 1466 | 28 | 0/0 | 0 | 10 |
| `b2-starcoderdata-other-languages-powershell` | shell/build | 2 / 6 | 24 (0, 0) | 5,814 | 5 | 2 | 3 | 0/0 | 0 | 4 |
| `b2-starcoderdata-other-languages-shell` | shell/build | 3 / 6 | 24 (0, 0) | 6,000 | 33 | 10 | 59 | 0/0 | 0 | 32 |
| `b2-starcoderdata-other-languages-tcsh` | shell/build | 1 / 5 | 20 (1, 0) | 4,806 | 12 | 2 | 24 | 0/0 | 0 | 11 |
| `b2-the-stack-github-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 89 | 173 | 5 | 0/0 | 0 | 6 |
| **total** | | | 428 (1, 0) | 93,839 | 413 | 1914 | 292 | 1/1 | 0 | 267 |

| Credential form left unmasked (scan) | `curl_user_password` | `mysql_p_flag` | `password_env_assignment` | `password_option` | `sshpass_p` |
|---|---:|---:|---:|---:|---:|
| matches | 0 | 1 | 49 | 15 | 3 |

## Tests

Full onboarding suite, Windows laptop, CPU, Python 3.12.7, declared dependencies installed:
`python -m pytest -q -p no:cacheprovider tests`: **573 passed, 2 subtests passed in 79.97s (0:01:19)**.

## Limits (unchanged)

- Julia and R: 75 Julia and 44 R rows in the selected groups; masking on them is not exercised by real rows.
- Combined PRD-1 + PRD-2 cleaner: to be regenerated once #100 lands.
- Gold/harm, source adoption, cleaner-owner approval and TSAI decisions remain pending.
