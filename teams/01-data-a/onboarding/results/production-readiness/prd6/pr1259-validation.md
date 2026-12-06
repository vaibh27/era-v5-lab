# PR #1259 engineering readiness validation

Validated on December 6, 2026.

- Tested B2 commit `85438eec7837c341c348679a6eb0faf0b0b96aa9`.
- Upstream main baseline `c488f903fd9439bce544ee47f50cd906c84a9931`.
- Ubuntu 24.04 LTS, Linux x86_64, CPU only. Python 3.12.12, pytest 9.2.0,
  PyArrow 26.0.1, NumPy 2.5.5, PyTorch 2.9.1+cpu, tokenizers 0.23.3,
  Pygments 2.21.0, jsonschema 4.26.0, tree-sitter 0.26.0 and
  tree-sitter-language-pack 1.22.1. Parsers loaded locally for C++, Go, Java,
  TypeScript, Python and Rust.
- R6 production cleaner SHA-256
  `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a`.
  The pipeline, shard tools, dedup algorithms, tokenizer release and cleaner
  files match upstream main. #1340 and #1511 are inherited from main.

## Linux results

| Suite | Main | B2 |
| --- | --- | --- |
| Cleaner parser regressions, clean job, MinHash, R2b, shard writer, sampler and hygiene tests | 305 passed | 306 passed |
| Frozen v1.3 suite | 2,173 passed, 17 subtests passed, 3 setup errors | 2,173 passed, 17 subtests passed, the same 3 setup errors |
| #1511 piece provenance in the shard manifest and done marker | 2 passed | 2 passed |
| B2 onboarding, including real clean-job handoff and readiness refusals | Suite introduced by this PR | 721 passed, 43 subtests passed |

The three inherited setup errors are in `test_f1_org_email.py` for
`math-finemath`, `math-megamath` and `sci-finepdfs`. The fixture searches
the shard writer for `SECRET` and raises `StopIteration` because the
writer uses `KEY_PATTERN`. The separate shard-writer regression passes.
The shared suite reports the same 75 Python fork deprecation warnings
on both heads. The recorded suites had zero skips and no new failures.

The focused parser rerun passed all seven cases, including real parsers for
C++, Go, Java, TypeScript, Python and Rust.

The standalone synthetic handoff preserved 4 records and provenance across
part sizes, ran through the real cleaner job, and checked 38 existing-pack
controls and one B2 fixture. The unified sampler checked the release
tokenizer's 356 texts against all 4 fixture rows and found zero matches.
Synthetic acquisition preflight passed. Missing special-token evidence,
tampered evidence and pending approvals blocked. Production and training
remained blocked. The onboarding suite separately exercised conversion
resume, R6 candidate routes and the #1340 reporting and breaker controls.

The current intake test matches upstream supply against the #1263 snapshot;
both the corrected snapshot and the #959 replay inputs retain their pins.
TSAI closed the snapshot blocker. [TSAI disposition](https://github.com/theschoolofai/era-v5-lab/pull/1259#issuecomment-7391296190)

## Commands

Run from the repository root in each checkout, with the environment above and
a writable tree-sitter grammar cache. The recorded runs used a separate pytest
base temp directory for each suite. The onboarding suite and standalone handoff
run on B2.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
A=teams/01-data-a
SAMPLE=$A/jobs/logs/2026-12-05-special-tags-reasoning-packs
python -m pytest -q -ra "$A/spec_v1_1/tests/test_clean_regressions.py" \
  tests/test_pr_hygiene_check.py "$A"/pipeline/tests/test_clean_job*.py \
  "$A/dedup/tests/test_minhash_overlap.py" "$A/dedup/tests/test_global_dedup_sharded.py" \
  "$A/shards/tests/test_shard_writer.py" "$SAMPLE/test_sample_special.py"
python -m pytest -q -ra "$A/spec_v1_3/tests"
python -m pytest -q -ra "$A/shards/tests/test_streaming_provenance.py" \
  teams/02-data-b/pipeline/test_stream_v1.py -k 'piece_sha256 or pieces_sha256'
python -m pytest --no-header -v -ra "$A/spec_v1_1/tests/test_clean_regressions.py" -k generic_code
python -m pytest -q -ra "$A/onboarding/tests"
sha=$(git rev-parse HEAD)
repo=$(pwd)
scratch=$(mktemp -d)
(cd "$scratch" && python "$repo/$A/onboarding/synthetic_handoff.py" \
  --out out/b2-handoff --implementation-revision "$sha")
python3 tools/pr_hygiene_check.py --base "$BASE_SHA" --head HEAD \
  --allowlist "$MAIN_ALLOWLIST" --body-file "$PR_BODY_FILE"
```

Hygiene used upstream main's central allowlist. The branch and PR description
reported zero violations. The PR diff contains no em dashes. The archived
review text from #974 is retained at its original bytes.

## Production admission

Accepted B2 sources remain **zero**. A real source needs current sampler
evidence and the applicable TSAI disposition before bulk acquisition or
tokenization, plus real source terms, downstream registrations, candidate
cleaner gold/harm evidence and TSAI execution and admission decisions.
Production job wiring remains required for admitted sources. The draft request
schema blocks production conversion. The #974 bounded-evidence decision remains
separate. Test-only evidence grants no production admission.
