# prd2 / integrated-9dabf2a9: PRD-2 on the integrated base

`g1-b2-prd2-privacy-sampling` merged with `g1-b2-production-readiness` at `9dabf2a9`: the merge of PRD-1 (#100,
head `1a34d8cb`), which also brings `f6591481` (onboarding migrated to cleaner v1.2, approved baseline pin `d2fc1ee5`).
The evidence in `prd2/` (`7c742493`), `review-fixes/` (`1e62d8ab`) and, on the trial branch, `integrated-prd1/`
is kept as the record of those candidates.

Combined candidate: **`a29a90b5...`** (LF). #100's own generated cleaner on `9dabf2a9` (built by `integration_proposal.prepare`
with the same experiments): `0e2817ad...` (LF).

## Merge

Three conflict hunks, resolved as on the trial branch `g1-b2-prd2-on-prd1`:

- `candidate_privacy.py`, `ExperimentalProfile.clean`: PRD-1's blank-text `B2_DROPS.record` and `_b2_guarded(doc, work)`
  kept; inside `work()` the text is `_b2_entity_emails(_b2_cli_credentials(_b2_url_credentials(text)), ...)`.
- `integration_proposal.py`, `EXPERIMENTAL_F1`: both routes run under `_b2_guarded` with the entity-masked text. The
  markup route reports `fix`/`keep` against the rule's input text, since `_b2_markup_clean` now compares against the
  text it is given.
- `candidate_privacy.py` CLI-rule block and `results/README.md` rows: both sides kept.

The review fixes of `1cba3ccd` stay: no `.*:` exemption, `set /p` recognised by context, one-pass replacement.
`_b2_url_credentials` was already identical on both sides.

## Real rows

Same 18 packs, assets and seeds, cleaned twice in memory, once against each baseline, row by row.

| | vs PRD-2 `1e62d8ab` | vs #100 `0e2817ad` |
|---|---:|---:|
| Scanned rows | 93,839 | 93,839 |
| Rows that differ from the baseline | 3 | 84 |
| Rows changed by the combined candidate | 414 | 414 |
| `<EMAIL>` / `<SECRET>` / `<PHONE>` / `<ADDRESS>` | 1917 / 292 / 1 / 1 | 1917 / 292 / 1 / 1 |
| Second-pass changes (scan) | 0 | 0 |
| Samples: rows (changed, second pass) | 428 (1, 0) | 428 (1, 0) |

All differences were read in the local review file (short masked contexts, not committed):

- **vs `1e62d8ab` (3 rows):** all in `b2-opc-fineweb-code-corpus`, each with one more `<EMAIL>` (1,917 against 1,914):
  addresses next to an organisation name in support-page prose. This is the base cleaner's v1.2 rule from #1154
  (an e-mail next to an organisation word is masked, not kept), not a PRD-2 change. Nothing else moved.
- **vs #100 (84 rows):** the PRD-2 rules. 73 rows are in the shell/build packs, where the differing contexts are
  almost all literal command-line or variable passwords now `<SECRET>`. The other 11 are in OPC web code, issues and
  notebooks: entity-encoded e-mails and template URL users.
- No drops, no quarantines and zero second-pass changes in either comparison; PRD-1's breaker did not trigger.
- The historical 168-row replay (7 packs) reads the same assets and row groups as `1e62d8ab`'s run; all 168 rows are kept
  unchanged. All 18 packs read the same assets as before.

Per pack, against `1e62d8ab` ([pack_reports.json](pack_reports.json); "Differs from 2 Dec candidate" is against `1e62d8ab` here):

| Pack | Kind | Assets / groups | Sampled rows (changed, 2nd pass) | Scanned rows | Rows changed | `<EMAIL>` | `<SECRET>` | `<PHONE>`/`<ADDRESS>` | Differs from 2 Dec candidate | Differs from pinned email-only |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b2-issues-kaggle-notebooks-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 9 | 7 | 5 | 0/0 | 0 | 4 |
| `b2-opc-fineweb-code-corpus` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 117 | 161 | 6 | 1/1 | 3 | 100 |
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
| **total** | | | 428 (1, 0) | 93,839 | 414 | 1917 | 292 | 1/1 | 3 | 264 |

| Credential form left unmasked (scan) | `curl_user_password` | `mysql_p_flag` | `password_env_assignment` | `password_option` | `sshpass_p` |
|---|---:|---:|---:|---:|---:|
| matches | 0 | 1 | 49 | 15 | 3 |

Per pack, against #100's cleaner ([vs-pr100-pack_reports.json](vs-pr100-pack_reports.json)):

| Pack | Kind | Assets / groups | Sampled rows (changed, 2nd pass) | Scanned rows | Rows changed | `<EMAIL>` | `<SECRET>` | `<PHONE>`/`<ADDRESS>` | Differs from 2 Dec candidate | Differs from pinned email-only |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b2-issues-kaggle-notebooks-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 9 | 7 | 5 | 0/0 | 2 | 4 |
| `b2-opc-fineweb-code-corpus` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 117 | 161 | 6 | 1/1 | 4 | 100 |
| `b2-starcoder2data-extras-issues-kaggle-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 11 | 16 | 26 | 0/0 | 1 | 7 |
| `b2-starcoder2data-extras-issues-kaggle-kaggle` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-github-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 15 | 11 | 13 | 0/0 | 1 | 9 |
| `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-julia` | notebook-script | 3 / 6 | 24 (0, 0) | 75 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-python` | notebook-script | 3 / 6 | 24 (0, 0) | 5,811 | 20 | 14 | 20 | 0/0 | 1 | 14 |
| `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-r` | notebook-script | 3 / 6 | 24 (0, 0) | 44 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-jupyter-jupyter-structured-clean-dedup` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 22 | 12 | 34 | 0/0 | 1 | 15 |
| `b2-starcoderdata-other-languages-awk` | shell/build | 1 / 6 | 24 (0, 0) | 5,289 | 0 | 0 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-other-languages-batchfile` | shell/build | 1 / 6 | 24 (0, 0) | 6,000 | 18 | 36 | 29 | 0/0 | 7 | 16 |
| `b2-starcoderdata-other-languages-cmake` | shell/build | 1 / 6 | 24 (0, 0) | 6,000 | 2 | 2 | 0 | 0/0 | 0 | 0 |
| `b2-starcoderdata-other-languages-dockerfile` | shell/build | 1 / 6 | 24 (0, 0) | 6,000 | 39 | 5 | 40 | 0/0 | 29 | 36 |
| `b2-starcoderdata-other-languages-makefile` | shell/build | 2 / 6 | 24 (0, 0) | 6,000 | 22 | 1466 | 28 | 0/0 | 5 | 10 |
| `b2-starcoderdata-other-languages-powershell` | shell/build | 2 / 6 | 24 (0, 0) | 5,814 | 5 | 2 | 3 | 0/0 | 5 | 4 |
| `b2-starcoderdata-other-languages-shell` | shell/build | 3 / 6 | 24 (0, 0) | 6,000 | 33 | 10 | 59 | 0/0 | 18 | 32 |
| `b2-starcoderdata-other-languages-tcsh` | shell/build | 1 / 5 | 20 (1, 0) | 4,806 | 12 | 2 | 24 | 0/0 | 9 | 11 |
| `b2-the-stack-github-issues` | historical-168-replay | 3 / 6 | 24 (0, 0) | 6,000 | 89 | 173 | 5 | 0/0 | 1 | 6 |
| **total** | | | 428 (1, 0) | 93,839 | 414 | 1917 | 292 | 1/1 | 84 | 264 |

| Credential form left unmasked (scan) | `curl_user_password` | `mysql_p_flag` | `password_env_assignment` | `password_option` | `sshpass_p` |
|---|---:|---:|---:|---:|---:|
| matches | 0 | 1 | 49 | 15 | 3 |

## CLI benchmark

`prd2_sampling.py bench`, synthetic `DB_PASSWORD=Synth3tic<i>` lines, best of 3, Windows laptop, CPU
([cli_benchmark.json](cli_benchmark.json)); each candidate's own embedded rule, outputs checked equal.

| Assignments | `7c742493` (s) | `1e62d8ab` (s) | `a29a90b5` (s) |
|---:|---:|---:|---:|
| 2,000 | 0.024 | 0.016 | 0.021 |
| 4,000 | 0.077 | 0.043 | 0.041 |
| 8,000 | 0.228 | 0.074 | 0.080 |

## Tests

Full onboarding suite on the merge, Windows laptop, CPU, Python 3.12.7, declared dependencies installed:
**656 passed, 6 subtests passed in 169.45s (0:02:49)** ([tests.txt](tests.txt)).

## Limits (unchanged)

- Julia and R: masking is not exercised by real rows in the selected groups.
- Gold/harm, source adoption, cleaner-owner approval and TSAI decisions remain pending.
