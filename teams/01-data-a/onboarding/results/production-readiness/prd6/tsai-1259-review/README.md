# TSAI #1259 review fixes

B1 correction #1263 is pinned at `c8cfa1784f18826ec1f45bed8f68a2f06a787266`.
Current eligibility reads the new inventory snapshot; historical snapshots and
replay outputs remain unchanged. The unchanged ranking still matches supply.
The new regression checks current supply equality, old/new identity agreement,
the corrected revision and rejection of a modified snapshot.

Five proposed exact-path hygiene exceptions cover synthetic retina filenames,
a portable temporary-output example and a synthetic reserved-domain login URL. They are recorded in
[pr_hygiene_allowlist.txt](pr_hygiene_allowlist.txt), a full copy of the base list
plus the five proposed entries. The required guard prohibits student edits to
`tools/`, so TSAI must apply these entries to the central allow-list. The central
file is unchanged by this PR. The local hygiene check with this proposed list
passes; CI continues to use its base list and reports eight advisory false
hits until TSAI applies the exceptions. No detector or path restriction changes.

Validation command (repository environment with PyArrow, jsonschema and
tree-sitter-language-pack installed):

```bash
python3 -m pytest teams/01-data-a/onboarding/tests teams/01-data-a/spec_v1_1/tests/test_clean_regressions.py tests/test_pr_hygiene_check.py -v -ra
```

Full output: [tests.txt](tests.txt). Interpreter/checkout paths and synthetic email/token values in parametrized
test IDs were replaced with placeholders; trailing whitespace was stripped.
Every test result remains present. Result: 485 passed,
2 subtests passed, zero skipped. All six code-language parser regressions and
the generic-code clean-path regression ran. A focused intake rerun passed all
13 tests after a test-expression readability edit. No production configuration,
cleaner pin, accepted source or historical evidence changed.

## Eight-finding reproduction

Reproduced against head `37ed2204491383a0c35f7e2f8cb740e11743e606`
and base `82895f11dd4e5ed64192b23bb7934ba3462f5bd7`, using the checker
and central allow-list extracted from that base. This scan covers changed Git
blobs; the PR body was not supplied. Output: [hygiene-base.txt](hygiene-base.txt).

Paths below are relative to `teams/01-data-a/onboarding/`.

| Path | Line | Rule | Reason for proposed exception |
| --- | ---: | --- | --- |
| results/integration-proposal-v1/README.md | 188 | EMAIL | Historical discussion of a synthetic retina image filename. |
| results/integration-proposal-v1/validation.json | 8052 | EMAIL | Historical evidence quoting the same synthetic filename. |
| results/production-readiness/prd6/README.md | 20 | TEMP_PATH | Portable temporary-output example for baseline generation. |
| tests/test_candidate_privacy.py | 195 | EMAIL (two hits) | Two synthetic image filenames used as preservation inputs. |
| tests/test_candidate_privacy.py | 198 | EMAIL (two hits) | Assertions that those two image filenames survive cleaning. |
| tests/test_prd3_count_real_rows.py | 74 | EMAIL | Synthetic reserved-domain login URL tests exclusion of protected login spans from prose counts. |

The final row is the additional finding beyond the previously documented seven.
It requires a fifth exact-file exception. Each entry has a reason in the proposed
allow-list. These are whole-file content exemptions under the existing checker;
future changes to those files still require review.

Reproduce (extract the base checker and allow-list to a scratch directory first):

```bash
BASE=82895f11dd4e5ed64192b23bb7934ba3462f5bd7
HEAD_SHA=37ed2204491383a0c35f7e2f8cb740e11743e606
SCRATCH=$(mktemp -d)
git show "$BASE:tools/pr_hygiene_check.py" > "$SCRATCH/check.py"
git show "$BASE:tools/pr_hygiene_allowlist.txt" > "$SCRATCH/allowlist.txt"
python3 "$SCRATCH/check.py" --base "$BASE" --head "$HEAD_SHA" --allowlist "$SCRATCH/allowlist.txt"
# Expected: eight findings, exit 1.
python3 "$SCRATCH/check.py" --base "$BASE" --head "$HEAD_SHA" --allowlist teams/01-data-a/onboarding/results/production-readiness/prd6/tsai-1259-review/pr_hygiene_allowlist.txt
# Expected: zero findings, exit 0.
```

The test results above are the earlier recorded run, not a new test run for this
documentation update. TSAI's request for fresh tree-sitter test output remains
separate from this hygiene reproduction.

## Fresh validation with tree-sitter

Tested head `37ed2204491383a0c35f7e2f8cb740e11743e606` plus the local
hygiene documentation and proposed allow-list changes. Used the requested llm
environment: tree-sitter 0.26.0, tree-sitter-language-pack 1.22.1,
pytest 9.2.0 and PyArrow 23.0.1. Its missing jsonschema dependency was installed
into a temporary dependency directory (jsonschema 4.26.0); the shared environment
was unchanged. The initial run stopped with three collection errors before this
missing dependency was supplied.

Reran the full validation command above with the temporary dependency directory
on PYTHONPATH. Result: **279 passed, 45 failed, 196 errors, 4 subtests passed**.
All 20 cleaner regressions passed, including all six tree-sitter language cases.
The onboarding failures repeatedly report a cleaner hash mismatch against the
approved pin. This run does not establish a passing full suite.

The failing run was retained locally for diagnosis. The earlier 485-pass result
is historical evidence only.

## Cleaner mismatch investigation

All 241 unsuccessful cases (45 failures and 196 setup errors) in the fresh run
end with `cleaning_trial.TrialError: cleaner hash mismatch; use approved revision`.
This is a stale onboarding baseline pin, not an installation or local-file issue:

- `cleaning_trial.py:17` still requires SHA-256
  `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10`.
- `integration_proposal.py:22` selects the live `spec_v1_1/clean.py`, and its
  `prepare` calls the pinned loader at line 149.
- Upstream #1154, commit `82895f11dd4e5ed64192b23bb7934ba3462f5bd7`
  (an ancestor of the tested head), changed that cleaner to v1.2 and updated
  both `pipeline/clean.json` and `spec_v1_1/jobs/tokenizer_sample_v0_clean.json`.
- The working cleaner SHA-256 is
  `d2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0`,
  exactly matching both live pins. Git reports no local cleaner change.
- Reading `spec_v1_1/clean.py` from commit `15e9d578` reproduces the old
  `b9e78f73` hash exactly.

The upstream behavior change masks prose emails near organisation words;
historical B2 comparisons were made against the earlier behavior. In addition,
`integration_proposal.py` writes the imported PIN into candidate provenance.
Changing the constant alone would therefore change the baseline of future
candidate runs without revalidating historical evidence.

Next implementation step: explicitly separate historical replay from the current
approved cleaner baseline, migrate current candidate construction to v1.2, and
rerun candidate comparisons and the full suite. Keep historical evidence and
its old hashes intact. No loader, baseline pin or production file was changed
as part of this investigation. The full-suite review remains unresolved.

## Migration to the approved v1.2 baseline

Current onboarding loads and reports the approved `d2fc1ee5` baseline. The old
`b9e78f73` is retained as `HISTORICAL_PIN`; historical evidence and review ledgers
are unchanged. The diagnostic CLI accepts an explicit historical baseline:
extract the old cleaner from commit `15e9d578` to a separate file, then supply
both `--cleaner` and `--cleaner-sha256` to `cleaning_trial.py`. The supplied bytes
must match the selected pin. The default remains the current approved baseline.

Old reviewer votes remain visible but inapplicable to v1.2. Default consensus
candidate construction therefore refuses to proceed until current reviews exist.
Explicit hypothesis routes remain available for diagnostics. Opt-in privacy
experiments can use matching historical change requests as context, but their
votes remain inapplicable, their subject remains changed and admission remains
blocked. The synthetic handoff now explicitly requests its single fixture pack.
The privacy experiment selects 26 explicit experimental routes rather than the
old 52 routes, which included 26 historical consensus selections.

Cache replay accepts source evidence pinned to either known baseline while
checking the original manifest, identity and row hashes. New replay reports carry
both the source cleaner hash and the current execution cleaner hash. This permits
revalidation of old converted caches without relabelling their original results.

The regression suite checks that the active baseline agrees with the pipeline,
that old votes do not apply and that default consensus refuses them. Existing
real-job, parser, control-pack, harm, tamper and handoff checks run against v1.2.
Production cleaner/configuration files and all historical result files remain
unchanged. This migration does not grant source acceptance or production approval.

Final migration validation: **521 passed, 6 subtests passed, zero skipped**;
one anyio plugin deprecation warning. Full output: [tests-v12.txt](tests-v12.txt),
with the same environment and command as the fresh run above. Output placeholders
remove environment paths and synthetic email/token values; no test result is
omitted. This supersedes the failing fresh run for the current working changes.

## Hygiene exceptions for TSAI ruling

The current diff yields six advisory hits across three files with the central
list and zero with the proposed list. All five proposed file entries are
listed here for TSAI to rule on. Paths are relative to `onboarding/`.

| File | Current hits | Reason |
| --- | ---: | --- |
| `tests/test_candidate_privacy.py` | 4 | Two synthetic retina image filenames used in inputs and assertions are detected as email addresses. |
| `results/production-readiness/prd6/README.md` | 1 | A portable temporary-output path appears in the baseline-generation example. |
| `tests/test_prd3_count_real_rows.py` | 1 | A reserved-domain login URL is a synthetic fixture for excluding protected login spans from prose counts. |
| `results/integration-proposal-v1/README.md` | 0 | Historical discussion of a retina filename. The wording change in #100 removed its detector hit. |
| `results/integration-proposal-v1/validation.json` | 0 | Historical evidence for the same retina filename. The wording change in #100 removed its detector hit. |

The two zero-hit exceptions can be omitted from the central allow-list unless
TSAI rules otherwise. #1259 uses the previously approved production v1.2 bytes
as its diagnostic baseline. The production pin change to v1.3 belongs to R6.

## Runner split validation

The runner and its standalone regressions moved to
[#1340](https://github.com/theschoolofai/era-v5-lab/pull/1340). The #1259 suite
passed 741 tests and 6 subtests with tree-sitter installed and no skips after
removing runner-dependent checks. The independent runner PR passed 128
`clean_job` and MinHash tests. Candidate performance and historical combined
validation remain in the recorded PRD-1 evidence.
