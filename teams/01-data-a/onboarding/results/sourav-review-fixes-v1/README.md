# Sourav review: implementation fixes and remaining gates

Response to the [review of 57b09123](https://github.com/theschoolofai/era-v5-lab/pull/974#issuecomment-7320047846).
This snapshot records code fixes, regression checks and an offline production
baseline. It does not reconcile the two proposal-review PRs or approve a cleaner.

## Implemented

- Eligibility canonicalises Hub IDs, including whitespace, trailing slashes,
  `datasets/` and HTTPS Hub URLs. It checks both hub/source IDs, rejects unknown
  or conflicting identities, and preserves the explicit local-fixture mode.
  Held aliases are rejected before conversion and source reads.
- Asset discovery and stratified sampling reject `val`, `valid` and `eval`
  assets as well as the existing held-out spellings.
- Newly emitted candidate metadata uses `candidate_packs`, without the production
  `packs` key. The production table rejects all 167 candidate IDs. Both JSON
  writers and the overlay CLI refuse the production table path, including aliases.
  Historical candidate tables remain inspection artifacts; do not use them as
  production pack tables.
- Raw batch/conversion/replay/sampling/dispatch directories create a `*` ignore
  boundary before writing document payloads. This does not depend on the user's
  untracked root ignore file. Raw outputs are refused under published results.
  Forced Git adds can override ignore rules.
- Conversion preserves available repository/path/licence, url/source and related
  attribution in `document_provenance.local.jsonl`, keyed by document ID and
  original row ordinal. The manifest pins its hash and row count; verification
  checks the hash and document identity/order. Text schema, sample checksum and
  provisional document IDs are unchanged by adding the sidecar. Missing upstream
  attribution is not invented; downstream adoption of the sidecar remains open.
- Accepted registry entries require an approved generator/licence review record
  with generator, licence, source and approval reference. Human text explicitly
  records no generator/not-applicable model terms. This is a recorded-review gate,
  not an automatic licence determination.
- New catalogs retain current pinned licence/generator claims separately from
  their historical claims. Fresh decisions flag stale historical licence values
  for reconciliation, retain the original metadata, and distinguish missing
  intake revisions from conflicting pins. Translated QA is unresolved, with no
  English profile proposed: 162 complete / five incomplete metadata rows.
- Personal machine prefixes in the two implementation reports are replaced by
  `LOCAL_RAW_ROOT/`; original hashes and measured counts are retained. The
  dispatch README command now points to decisions-v2. The main README identifies
  code-parser proposals as F1 only; full code/secret-rule parity is not claimed.

## Dispatch contract and evidence

Synthetic candidate fixtures use the converter's NFC implementation before the
clean job. Production rule checks require transferred cleaner rules, not the
pilot-only `B2-NFC-001` and `B2-BLANK-001` IDs. Blank fixtures remain present and
the proposed drop behavior remains required by the text comparison; no blank
policy has been silently adopted or waived.

[Internal F1 probes](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/sourav-review-fixes-v1/actual_id_f1_probes.json) compare actual candidate IDs with
the diagnostic reference ID using the pinned shared rule. They reproduce 130
mismatches (118 email-only, five science, seven math), 15 matching parser routes,
17 non-applicable English profiles, and five blocked metadata rows. These probes
do not replace full clean-job dispatch tests, gold or harm evaluation.

[Production baseline](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/sourav-review-fixes-v1/dispatch_summary.json) checks all 211 parts: 167 synthetic
candidate parts, 38 existing-pack controls and six hash-verified cached pilot
parts. Fixture verification passes; all 173 candidate parts report passthrough,
so the dispatch gate fails as expected. Existing controls retain their current
32 cleaned / six passthrough behavior. Counts/hashes appear in
[part checks](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/sourav-review-fixes-v1/dispatch_part_checks.json); no document text is published.

[Tests](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/sourav-review-fixes-v1/tests.txt): **209 passed, zero skipped**. Regression coverage includes
held identity aliases, missing/unknown/conflicting identities, held-out assets,
generator review, candidate-table refusal, protected writers, ignore boundaries,
attribution preservation/tampering, actual-ID F1 and translated-language metadata.
[Verification](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/sourav-review-fixes-v1/verification.json) records implementation hashes, regeneration
checks and unchanged production pins.

## Still requires decisions or evidence

1. Agree explicit internal F1 routing for actual candidate IDs with the cleaner
   owner. Scope-only integration is insufficient; do not broaden all `cadj-*` IDs
   into email-only treatment. No frozen cleaner, production scope or pin changed.
2. Agree the blank-drop implementation for record-routed blank-allowed sources.
3. Reconcile both reviewers' independent votes, including notebooks/issues,
   prose/markup/LaTeX, secret rules, language scope and access readiness.
4. Obtain representative subgroup samples and independent gold/harm; inspect
   masked spans locally. Resolve the historical OpenWebMath second-pass finding.
5. Resolve generator/model terms, missing attribution, source-revision/access
   blockers and downstream dedup/F2/leak/shard/source admission. This update adds
   no sources or acquisition and does not alter production admission.

The reviewed decisions-v2 CSV/JSON stay at their review baseline. Fresh diagnostic
decisions were generated under ignored local storage; they are not substituted
for human review feedback. The generator still requires a separate review-import
workflow before any future regeneration of reviewed decisions.

## Reproduce with fresh destinations

```bash
B2=teams/01-data-a/onboarding
python "$B2/cleaning_decisions.py" --out out/b2-review-decisions-next
python "$B2/production_dispatch_bundle.py" prepare \
  --decisions out/b2-review-decisions-next/pack_cleaning_decisions.json \
  --out out/b2-review-dispatch-next --cached-pilots out
python "$B2/production_dispatch_bundle.py" run \
  --bundle out/b2-review-dispatch-next --evidence out/b2-review-dispatch-next-evidence
python -m pytest "$B2/tests" -q --disable-warnings
```

Cached pilot data must already exist locally. Omitting `--cached-pilots out`
exercises only the 205 synthetic/control parts.
