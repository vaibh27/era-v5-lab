# Cleaning decisions with latest stage eligibility and B2 ranks

This directory preserves the immutable `57b09123` review baseline CSV and its
summary. The matching historical JSON is available through commit-pinned links;
generate current CSV/JSON into a fresh local directory instead of committing
both representations. Current independent feedback is in the
[review ledger](../review-import-v1/README.md), which the generator imports by
default without assigning final approval.

[CSV](pack_cleaning_decisions.csv) and [JSON](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/cleaning-decisions-v2/pack_cleaning_decisions.json) retain
the **167 historical pack proposals** and add the pinned #959 intake revision,
source eligibility, B2 rank and revision-match status. Cleaning rules, reference
coverage and approval status have not been upgraded by inventory inclusion.

Coverage remains: 15 matching code-parser references, five science-prose,
25 shared math/English, 118 proposed email-only transfers and four unresolved
metadata/language rows. Production dispatch is unsupported for all 167;
approval is pending, gold/harm is not testable and training admission is blocked.
Inventory/source-revision mismatches also remain admission blockers.

**Assigned reviewers:** Tejaskumar (`TEJASKUMAR-REDDY-J`) and Aneesha
(`aneeshads`) jointly review the per-pack decision CSV. Sourav (`sourav-dhar`)
reviews the full PR. These roles are populated in every row and in the summary;
`review_status` is `REQUESTED`, `review_disposition` is `PENDING`, review notes
are blank and the adoption approver/pin remain unset. Assignments are not review
completion, cleaner approval or training admission.

Reviewers can return an annotated CSV or commit-pinned PR findings, grouping
identical profile/reference proposals and recording exceptions per pack. The
main open decisions remain the 118 email-only transfers and four metadata gaps.
Regenerate into fresh output only, so recorded human findings are not overwritten.

The `intake_*` columns retain latest source licence/generator/provider-token
claims separately from the historical pack metadata. For gated NVIDIA sources,
provider-tokenizer numbers are not p1536 measurements or supply credits. Model
redistribution/use clauses and Team 10/TSAI decisions remain pending; see the
[gated-card handoff](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/inventory-v3/gated_card_metadata.csv).

The [source queue](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/cleaning-decisions-v2/unclassified_source_queue.csv) contains **14 source/domain
rows** outside the original 35: seven held and seven eligible. The filename is
retained for compatibility; stages have now been classified, but executable pack
definitions and source-specific mappings have not. Held rows must not enter
pretraining pilots. The [ranked handoff](../inventory-v3/README.md) identifies
the five eligible sources new to the ranked B2 list and the next preparation work.

The [earlier decision snapshot](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/cleaning-decisions-v1/README.md) and
[production dispatch baseline](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/production-dispatch-v2/README.md) remain
historical review evidence. This update does not adopt a cleaner, mutate a
production scope/pin or add accepted sources. Coordinate the sheet/build and
dispatch changes through the cleaner owner, complete independent gold/harm,
then verify an explicitly pinned integration candidate before adoption.

See [summary](summary.json) for the input hashes. The default generator now uses
the latest pinned intake, and refuses overwriting an existing output directory:

```bash
python teams/01-data-a/onboarding/cleaning_decisions.py --out out/b2-decisions-next
```
