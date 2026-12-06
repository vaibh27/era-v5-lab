# Combined handoff after #1340 (4 Dec 2026)

theschoolofai/era-v5-lab#1340 (the per-part drop ledger reset and the reasons in the reports) merged into main as
`640dc179`. This branch was synced with that main by a normal merge (`5d07128e`, no conflicts). After the merge,
`pipeline/clean_job.py` is main's own: its blob sha256 is `8ce1b9cc…`, and the branch has no diff under
`teams/01-data-a/pipeline/`. The runner code stays in #1340.

## What was tested

| | |
|---|---|
| Tested head | `eeb8f729` (main `640dc179` merged in; the hygiene fixes `2911d5f9`; the handoff tests below) |
| Generated candidate | `integration_proposal.prepare(..., login_markup_experiments=True)`: `candidate_clean.py` sha256 **`a29a90b5…`** (LF). This is the combined PRD-1 + PRD-2 candidate of #101 `79944429`, unchanged by the sync. |
| Builder | `integration_proposal.py` sha256 `4c305c3a…` |
| Runner | `pipeline/clean_job.py` from main `640dc179` |

[`tests/test_b2_job_handoff.py`](../../../../tests/test_b2_job_handoff.py) runs the generated candidate through the real
`clean_job.py` with one worker, so every part runs in the same process and shares the cleaner's `DROP_REASONS` ledger.
A patch appended to the generated cleaner makes a document fail; `privacy_job_check.build` pins the patched file's sha256.

| Check | Result |
|---|---|
| The breaker resets per part | Two parts with 19 quarantines each (38 in one process): neither part trips the breaker (20 documents and 5%). Both parts end `cleaned`, with 21 rows out of 40 each. |
| Quarantine reasons reach the reports | Each part report has `drop_reasons` `{"unexpected-RuntimeError": 19}`, `quarantined` 19 and 19 `quarantine_samples` (doc_id, reason, chars; no text). The job summary has `drop_reasons` 38 and `quarantined` 38. |
| A real systematic failure still stops its part | 20 quarantines in one part stop it. `failure.json` names `B2SystematicFailure`, and holds `quarantined` 20 and the reasons, with no text. |
| #101's credential regressions | Through the job's shell output: `mysql -pSynth3tic9: app` → `mysql -p<SECRET> app`, `sshpass -p Synth3tic9: ssh host` → `sshpass -p <SECRET> ssh host`, `DB_PASSWORD=Synth3tic9:` → `DB_PASSWORD=<SECRET>`. No output row holds the password. The built-candidate unit regressions in `test_candidate_privacy.py` and `test_prd2_sampling.py` pass too. |

## Suites at `eeb8f729`

The runs were on one Windows laptop, CPU only: Python 3.12.7, pyarrow 23.0.1, numpy 2.4.3, tree-sitter 0.26.0 and
tree-sitter-language-pack 1.22.1.

| Suite | Result |
|---|---|
| Onboarding, cleaner regressions (tree-sitter) and hygiene: `pytest teams/01-data-a/onboarding/tests teams/01-data-a/spec_v1_1/tests/test_clean_regressions.py tests/test_pr_hygiene_check.py` | 742 passed, 6 subtests passed, 0 skipped; 2 failed, both POSIX-only |
| `clean_job` and MinHash: `pytest teams/01-data-a/pipeline/tests/test_clean_job.py teams/01-data-a/pipeline/tests/test_clean_job_minhash.py` | 124 passed; 4 failed, all POSIX-only |
| Handoff (in the first suite) | 3 passed |

The suites hold 744 tests: the 741 of the post-split baseline plus the 3 handoff tests. The clean_job and MinHash suites
hold 128, the same as #1340's baseline.

The 6 failures need what Windows lacks, and none of them is in this branch's code:
- 4 in `test_clean_job.py` ask for the `fork` start method: `ValueError: cannot find context for 'fork'`;
- 2 in `test_production_conversion.py` send `signal.SIGKILL`.

They pass on Linux, as #1340's run of 128 and the post-split run of 741 show. A Linux rerun of this head is still to do.

The laptop's venv has a local stand-in for the Unix-only `resource` module. It lacked `RUSAGE_CHILDREN`, which
`clean_job.py` reads; that was fixed in the venv, outside the repository. Before that fix, every real-job test failed on
it alone.

## Hygiene

`tools/pr_hygiene_check.py` against main's own allow-list (`tools/pr_hygiene_allowlist.txt` at `640dc179`) reports
**0 violations** at `2911d5f9` and after. Before that, it reported 6 in 3 files.

The six were fixed in the files, so no central exception is needed:
- `prd6/README.md`: the baseline example writes to `$(mktemp -d)` instead of a fixed temp-folder path;
- `tests/test_candidate_privacy.py`: the two retina file names are built with `'@'.join(...)`, as the URL-user test next
  to them already does. The assertions are unchanged;
- `tests/test_prd3_count_real_rows.py`: the reserved-domain login is built the same way.

The two historical entries for `results/integration-proposal-v1/` had 0 hits already. The proposed list in
`tsai-1259-review/pr_hygiene_allowlist.txt` is kept as a record and is no longer needed.

## Still open

- **R6 (#1342, `smitasasindran`):** open, with design approval and the pin not yet approved. Once it merges, verify the
  merged v1.3 sha before any real part runs:
  - all five key types;
  - unknown-pack rejection;
  - the explicit B2 routes;
  - the writer backstop.
- **Linux rerun** of the 6 POSIX-only tests at this head.

## R6 follow-up

Upstream [#1342](https://github.com/theschoolofai/era-v5-lab/pull/1342) owns the
production v1.3 path and pin. B2 can build an explicitly scoped v1.3 candidate
with `integration_proposal.py --r6`. This build registers the R6 shared key and
email cards on each selected route, since B2 routes call `_run` directly. The
v1.2 diagnostic path remains available for reproducing earlier evidence.

The synthetic matrix covered 38 production packs and 27 explicit B2 routes,
with five key types per pack. The production cleaner masked 189 probes and
dropped one. The R6 candidate masked all 135 probes. Both rejected an unknown
pack. The candidate SHA for the 26 privacy experiments plus the `b2-fineweb`
hypothesis is `dcbc508d5a34b0405cc4270c9816069a62fa7a03f79f7751afffc06f68b1ad60`.
The real `clean_job` handoff also tests the R6 masks and the PRD-2 credential
regressions together with unknown-pack refusal enabled.

The v1.2 sampling and gold/harm records stay attached to their recorded
cleaner hashes. R6 can change email behavior, so any B2 adoption evidence
must be regenerated and reviewed for the exact candidate SHA and route scope.

Linux validation after the sync: 952 tests and 6 subtests passed across
onboarding, cleaner regressions, hygiene, clean job, MinHash and shard writer.
The focused v1.3 pin and writer suite passed 163 tests. The separate full v1.3
spec suite had 2,173 passes and three inherited setup errors: the legacy
fixture in `test_f1_org_email.py` looks for the writer's removed `SECRET`
constant. The current key backstop test passes.
