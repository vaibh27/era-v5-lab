# Independent proposal reviews: pinned import

This import preserves the votes from [Tejaskumar's PR #93](https://github.com/patilvijay23/era-v5-lab/pull/93)
at `ad554735` (all 167 packs) and [Aneesha's PR #94](https://github.com/patilvijay23/era-v5-lab/pull/94)
at `3b436d18` (all 167 packs). Both reviewed baseline `57b09123`.
The [manifest](../../reviews/import_manifest.json) pins the baseline, cleaner,
review heads, local snapshot SHA-256 values and upstream Git blob hashes.

| Coverage at the reviewed baseline | Packs |
|---|---:|
| Both votes agree | 56 |
| Votes differ | 111 |
| Missing votes | 0 |

Aneesha proposes 33 proceed / 123 changes needed / 11 blocked. Tejaskumar proposes
127 proceed / 29 changes needed / 11 blocked. Individual submission statuses
(`IN_REVIEW` or `COMPLETED`) are retained without treating them as final approval.

The [ledger](review_ledger.json) is the committed authority for each reviewer's
vote, notes, reviewed commit, PR head, source PR, snapshot hash and proposal
fingerprint. The import command generates a comparison CSV and count summary
locally when needed; those are views of the same ledger, not separate evidence.
All 167 final decisions remain `PENDING`; proposal review is not independent
document gold or harm evaluation.

`review_import.py` rejects hash/blob mismatches, duplicate or reordered identities,
changed columns, edits outside the review fields, unexpected/duplicate reviewers,
conflicting votes and baseline-commit mismatches. It writes only to a fresh output
directory. The input snapshots and the original reviewed CSV/JSON stay unchanged.

Tejaskumar's earlier 84-pack snapshot at `2a9a4725` is retained unchanged. The
new revision adds 83 votes and changes nine notebook/issues votes from proceed
to changes needed. It documents the pinned email-only rule corrupting synthetic
system logins; upstream PII masking does not establish preservation safety.

The new CSV contains 57 synthetic system-login examples matching the PR guard's
email pattern. Only their display uses the reserved ` [at] ` marker. The manifest
pins both the stored display SHA-256 and the original source SHA-256/Git blob.
The importer reverses the marker and verifies the exact original bytes before
parsing; it permits only the declared synthetic `postgres`, `token` and `git`
login names. These displayed notes remain separately attributed to Tejaskumar.

## Regeneration

`cleaning_decisions.py` imports this ledger by default. Its CSV and JSON retain
both votes, notes and provenance, with separate reviewer columns and
`review_disposition=PENDING`. Matching votes are not promoted into a final
disposition. The generator exposes agreement separately from applicability.

Applicability compares source identity/revision, metadata, profile/rules, reference
and terms claims, intake revision and the pinned cleaner. Changed subjects keep
their historical votes but mark them inapplicable. In current decisions, translated
QA is the one changed subject: its old English metadata/profile has been replaced
by unresolved language routing. Regeneration reports 166 requiring reconciliation and one changed subject;
there are no missing reviewer votes.

```bash
B2=teams/01-data-a/onboarding
python "$B2/review_import.py" --manifest "$B2/reviews/import_manifest.json" \
  --out out/b2-review-import-next
python "$B2/cleaning_decisions.py" \
  --reviews out/b2-review-import-next/review_ledger.json --out out/b2-reviewed-decisions-next
```

Use `--without-reviews` only for an explicitly unreviewed diagnostic baseline.
A missing requested ledger is an error; votes are never silently discarded.
Do not edit generated final-decision cells as a substitute for a separate,
attributed reconciliation record.

To ingest a later review, save a new immutable snapshot at its PR head, update the
manifest's hashes/commit pins, and import to a fresh destination. Keep the old
snapshots as provenance. New review subjects require new votes; do not relabel an
old vote as reviewing newer code or metadata.

See the [isolated integration proposal](../integration-proposal-v1/README.md) for
the experimental 26-pack subset. Nothing in this import grants source acceptance,
cleaner adoption or training admission.
