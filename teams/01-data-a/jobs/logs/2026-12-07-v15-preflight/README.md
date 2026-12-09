# T01 preflight: cleaner v1.5 (`2cac1622`)

The preflight of the cleaner the data run now pins, cleaner v1.5 (#1590, #1605), run once, as TSAI asked on #1449. It replaces the v1.3
and v1.4 preflights of #1449, which checked pins that are no longer the run's. The only changes outside this folder are test-only fixes
for tests that fail on main (below). IDs, hashes and counts only; no document text.

| | |
|---|---|
| Commit | **The results are for upstream main `607894d9`** plus this PR's changes. The commit line in [`environment.txt`](environment.txt) is the local checkout the run was on, not a commit of upstream main; no file outside this folder was changed. |
| Cleaner | `spec_v1_5/clean.py`, SHA-256 `2cac16221740604c830c5e68d63c803d243d5b5acd8fec6fe2bf6ff2f9cb4b25` (#1605), `CLEANER_VERSION = "1.5"`; compared with v1.4 `5589d8f4…` |
| Run of record | `jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/`: the run of record that pins v1.5 (#1590 and #1605 moved it from v1.4; MinHash off, #1582). There is no folder named for v1.5. |
| Inputs | the 38 sample packs (500 documents each), byte-identical to the v1.3 and v1.4 preflights' ([`input_packs_expected.sha256`](input_packs_expected.sha256), from #1449; checked by the script) |
| Environment | [`environment.txt`](environment.txt): Python 3.12.16, tree-sitter 0.26.0, tree-sitter-language-pack 1.22.1, pytest 9.1.1, macOS arm64 |
| Baselines | v1.4: [`harm_baseline_v1_4.json`](harm_baseline_v1_4.json), the v1.4 results #1449 recorded. v1.5: the rules of [`harm_expected_v1_5.json`](harm_expected_v1_5.json), written before the run from #1590 |

## Command

```bash
PY=<python with the packages of environment.txt> PACKS=<folder with the 38 sample pack Parquets> \
  bash teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/run_preflight.sh
```

It runs, in order: the input hashes; [`config_check.py`](config_check.py); [`harm_v1_4_v1_5.py`](harm_v1_4_v1_5.py) (the loop of
`spec_v1_3/scripts/run_current_harm.py`, once per cleaner, with main's engines) and [`check_harm.py`](check_harm.py);
[`compare_v1_4_v1_5.py`](compare_v1_4_v1_5.py); eight test suites. It exits non-zero when any check fails (`set -o pipefail`).

## What changed from v1.4 to v1.5, and the result

| # | Change | Expected | Result | |
|---|---|---|---|---|
| 1 | **Pin** `5589d8f4` → `2cac1622` (#1590, #1605) | `pipeline/clean.json`, `pins_v1.json` (G2) and the run of record name `2cac1622`; v1.3 and v1.4 files unchanged | all agree; checked by value | ✅ |
| 2 | **Five rules switched off** (`DISABLED_RULES`: `DA-A6-001`, `DA-B4-001`, `DA-D3-005`, `DA-D6-001`, `DB-C5-007`; audit PA-002/003/004/008) | v1.5 = v1.4 plus that set and its test in `_run`; on gold, no pack worse; on the samples every difference from a disabled rule | byte for byte; gold harm unchanged on all 38 packs; 21 of 19,000 sample docs differ, each from one disabled rule, 0 other | ✅ |
| 3 | **Two packs registered** (#1605: `math-nemotron-cc-math`, `en-finepdfs-edu`) | the cleaner's table = `shards/pack_table.json` (78) | 78 = 78 | ✅ |

## Results

| Check | Result | File |
|---|---|---|
| `pipeline/clean.json` names `spec_v1_5/clean.py` and pins its SHA-256; pin and file equal `2cac1622…` (constant in the script) | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| G2 agrees: `cleaner_sha256` in `pins_v1.json`; the run of record's `cfg/clean.json` and `pipeline_manifest.json` | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| v1.5 = `spec_v1_4/clean.py` with `CLEANER_VERSION "1.5"`, the `DISABLED_RULES` block, its test in `_run` and #1605's two packs, byte for byte; `DISABLED_RULES` is #1590's five rules. (`spec_v1_5` has no builder; this takes the place of the rebuild.) | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| `spec_v1_3/clean.py` (`5136c82d`) and `spec_v1_4/clean.py` (`5589d8f4`) unchanged | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| Run configs take the clean stage from `pipeline/clean.json`; `refuse`, `minhash: true`; the run of record has the same settings apart from `minhash: false` (#1582, checked by value) | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| `load_clean` refuses a wrong pin and the v1.4 pin; the table has the 78 packs of `shards/pack_table.json`, with the 38 of `approved_inputs.json` and #1605's two; unregistered pack refused | PASS (27 of 27 checks) | [`pin_and_config.txt`](pin_and_config.txt) |
| Gold harm, v1.4 run here | 38 of 38 packs equal to #1449's recorded v1.4 results (status, gold count, failing rules, `clean()` documents, 7 cards alone) | [`harm_check.txt`](harm_check.txt) |
| Gold harm, v1.5 against v1.4 (33 packs with gold, 4,768 gold docs) | **SAME**: 29 PASS / 4 FAIL / 5 NOT_TESTABLE, as v1.4; the same failing rules on 38 of 38 packs; `clean()` changes or drops the same gold documents on 33 of 33 (the five disabled rules change no gold document) | [`harm_check.txt`](harm_check.txt), [`harm_summary_v1_5.csv`](harm_summary_v1_5.csv) |
| `DA-F1-007` alone, v1.5 | the same 3 gold docs as v1.4: en-nemotroncc `45b126bd3b538779`, `48cb07c100d0d901` (the waiver of #1449), cadj-commits `47bb35e905ade74d` | [`harm_check.txt`](harm_check.txt) |
| `DA-E3-005` and the five cards new in v1.4, alone, v1.5 | 0 changed, 0 dropped, 0 errors | [`harm_check.txt`](harm_check.txt) |
| v1.4 vs v1.5, 19,000 sample documents | 18,979 identical; **21 differ, each from one disabled rule**: `DA-A6-001` 1 (code-go), `DA-B4-001` 2, `DA-D3-005` 9, `DA-D6-001` 1 (math-finemath, math-megamath), `DB-C5-007` 8 (ind-bn-fw2); 1 drop → keep, 10 fix → keep; none in gold; **0 other**: v1.5 with `DISABLED_RULES` empty equals v1.4 on every document | [`compare_v1_4_v1_5.txt`](compare_v1_4_v1_5.txt) |
| `spec_v1_5/tests` | 9 passed | [`tests.txt`](tests.txt) |
| `spec_v1_4/tests` | 180 passed (1 failure on main before the test fix) | [`tests.txt`](tests.txt) |
| `spec_v1_3/tests` | 2176 passed (failures on main before the test fixes) | [`tests.txt`](tests.txt) |
| `spec_v1_1/tests` | 2050 passed (failures on main before the test fix) | [`tests.txt`](tests.txt) |
| `pipeline/tests` | 1073 passed, 9 skipped (2 for behaviour this OS does not have, 7 need `SUPERTOK_ENC`/`TOP1M_DICT`) | [`tests.txt`](tests.txt) |
| `ke2/tests` | 141 passed | [`tests.txt`](tests.txt) |
| `shards/tests/test_streaming_provenance.py` | 63 passed | [`tests.txt`](tests.txt) |
| G2: `teams/02-data-b/pipeline/test_stream_v1.py`, `test_pack_stages.py` | 231 passed | [`tests.txt`](tests.txt) |

## Test-only fixes

Tests that fail on main, not because of a cleaner:
- `spec_v1_1/tests/test_f1_org_email.py`, `spec_v1_3/tests/test_f1_org_email.py`: read `SECRET` from the shard writer, which #1276 replaced
  with `KEY_PATTERN`. They now read `KEY_PATTERN` and check, with their own address pattern, that the cleaner masks the address and that
  `KEY_PATTERN` matches neither text (from #1449).
- `spec_v1_3/tests/test_clean_v1_3.py`, `spec_v1_4/tests/test_clean_v1_4.py`: asserted that `pipeline/clean.json` pins their cleaner. They
  now check their cleaner by a frozen SHA-256 (`V13_PIN` `5136c82d`, `V14_PIN` `5589d8f4`), as the files already check v1.2. The agreement of
  `pipeline/clean.json` and `pins_v1.json` stays as a test of its own, for whichever cleaner is pinned. A later pin move then changes no path.

## Not covered

- **The four-real-part check** (`spec_v1_3/scripts/real_part_keys.py`): the raw TSAI parts are not available here.
- **The production input manifest** (`manifest_sha256` of the run config): only the 38 sample packs.
- **Harm on the 40 packs without a sample here** (11 of #1450, 27 of #1558, 2 of #1605): no gold set; their registration is checked.
- **For information, out of scope:** no cleaner has a card for three of the writer's newer key formats (#1276; Stripe live keys and JWTs on
  non-code packs, Slack webhook URLs); the writer's key backstop leaves such a document out as `secret` (2 on raw sample v0).
