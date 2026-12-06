# G1 B2: candidate source onboarding

Owner: Vijay Patil (`patilvijay23`), Team 01 Data A. PR #974 remains a draft.
Conversion, proposal review and fixture checks do not grant source acceptance,
cleaner adoption or permission to train.

## Current state

- Merged #959 is pinned at `7c142847`: 81 source/domain rows, comprising 49
  non-Indic rows tracked by Data A and 32 Indic rows owned by Data B task 4.
  Data A has 42 eligible candidates and seven held post-training rows.
- Historical execution covers 35 sources / 167 candidate packs: 156 executed
  and 11 blocked pilots, 8,832 input / 8,811 retained documents, zero accepted
  sources. These are bounded pilots, not full-source conversion.
- Historical metadata was 163 complete / four incomplete. Current proposals
  additionally mark translated QA's language unresolved: 162 complete / five
  incomplete. Missing intake revisions are distinct from conflicting pins.
- The cached privacy replay covers 138 packs / 7,680 inputs: 7,568 kept, 109
  fixed and three blank drops, no retained preservation alerts or second-pass
  changes, and zero remote reads. Prefix sampling remains a limitation.
- Broader Kaggle/FineMath pilots cover 48 inputs across six files and twelve row
  groups, seed 974. Forty-seven records are retained, including three fixes;
  one is dropped. These counts are separate from the historical combined pilot.
- Both reviewers cover all 167 packs: 56 matching vote pairs and 111
  disagreements, with no missing votes. Translated QA retains its historical votes marked
  inapplicable. All final dispositions remain pending.
- The isolated proposal selects 26 executed packs with applicable unanimous
  proceed votes. Its 29 synthetic/cached parts pass the real job; 38 existing
  controls retain their behavior. The whole-inventory gate still fails for
  withheld candidates. Production cleaner, configuration and pack table remain
  unchanged; Data A's F2 pin stays at v2 pending adoption decisions.

The opt-in [login/markup experiment](results/integration-proposal-v1/README.md#login-preservation-and-eight-markup-packs)
adds eight login-preservation and eight markup routes for fresh review. All 232
semantic controls pass; bounded seeded pilots retain 124 markup rows unchanged.
This does not change the default 26-pack proposal or establish human gold/harm.
It now also routes the ten agreed change requests for [OPC web code, notebooks and
GitHub issues](results/integration-proposal-v1/README.md#opc-web-code-notebooks-and-github-issues)
(synthetic controls and the real job pass; an in-memory replay of 47,939 real rows
shows only kept logins, masked URL credentials and prose masks).

Start with the [evidence index](results/README.md). Committed reports now keep
one authoritative collection for per-pack/per-asset evidence. Filtered tables,
duplicate JSON/CSV views and intermediate test logs are generated locally.
[Cleanup provenance](results/cleanup_manifest.json) preserves original hashes
and the pushed commit containing retired files; immutable review links remain
valid. The reviewed CSV and reviewer snapshots have not been regenerated.

## Source-to-admission workflow

1. Classify stage, owner, overlap, access, licence and generator/model terms.
   Use the [ownership queue](results/inventory-v3/ownership_queue.csv). Held
   sources are refused before acquisition/conversion, including identity aliases.
2. Pin revisions, inspect actual training assets and schemas, and define text and
   language mappings. The acquisition catalog remains on the original 35 sources;
   new queues do not silently create executable adapters or accept access terms.
3. Acquire bounded samples with explicit byte caps. Prefer seeded sampling across
   files and row groups; never substitute a prefix when a sampling budget fails.
   Preserve original ordinals, stable provisional IDs and available attribution.
4. Diagnose source-specific cleaning and privacy/preservation. The 15 code-parser
   proposals transfer F1 only, not the entire code family or its secret rules.
   Email-only, prose, notebook and LaTeX policies need their own evidence.
5. Reconcile reviewer votes and obtain independent two-reader gold/harm. The
   [review ledger](results/review-import-v1/README.md) preserves each vote and note
   separately. Agreement is not a final cleaning decision or a gold result.
6. Review explicit scopes, actual-ID F1 routing and blank handling with the cleaner
   owner. Test a pinned integration candidate through the real production entry
   point. The [isolated proposal](results/integration-proposal-v1/README.md) is an
   experiment; it changes no production scope, pin or source admission.
7. After source acceptance, agree canonical IDs, full-source scale and execution
   requests. Accepted registry entries require recorded generator/licence review.
   Complete provenance, exact/near-copy dedup, adopted F2, shard verification,
   leak checks and downstream acceptance before training admission.

## Reproduce metadata and review handoffs offline

Use the existing repository Python environment, including PyArrow, the pinned
cleaner's dependencies and pytest. All destinations below must be fresh.

```bash
B2=teams/01-data-a/onboarding
python "$B2/consolidate_coverage.py" --check
python "$B2/inventory_handoff.py" --out out/b2-inventory-next \
  --privacy-evidence "$B2/results/privacy-v2-final"
python "$B2/review_import.py" --manifest "$B2/reviews/import_manifest.json" \
  --out out/b2-review-import-next
python "$B2/cleaning_decisions.py" \
  --reviews out/b2-review-import-next/review_ledger.json --out out/b2-decisions-next
python "$B2/integration_proposal.py" \
  --reviews out/b2-review-import-next/review_ledger.json --out out/b2-proposal-next
python -m pytest "$B2/tests" -q --disable-warnings
```

The inventory command generates ranked, eligible, held, new-source and gated-card
views from the ownership rows. They need not be committed separately. Provider
card token counts remain separate from measured p1536 supply. New ranked sources
start with OpenCodeReasoning-2 preparation; no acquisition or completed adapter is
claimed for those additions. The separate North-East inventory belongs to Data
B/Team 10 routing and is outside current Indic allocation/rates.

The review importer verifies baseline/head/file pins and rejects edits to evidence
or approval fields. New reviewer submissions require a new immutable snapshot,
updated manifest and fresh import. Regeneration preserves votes and notes; changed
review subjects retain old votes marked inapplicable. `--without-reviews` is only
for an explicitly unreviewed diagnostic baseline.

## Bounded conversion, replay and dispatch

`batch_onboarding.py prepare` builds a candidate catalog from inspected discovery
metadata. `run` executes bounded pilots or reuses hash-verified caches.
`stratified_sampling.py` samples supported multi-asset Parquet packs; its committed
[broader-pilot recipe](results/broader-local-v1/README.md) records the seed and caps.
`authorized_sources.py` and `nemotron_math.py` use existing authorized access only.
Use each tool's `--help` for required paths and limits.

Raw acquisition/conversion/replay/dispatch directories create their own Git-ignore
boundary and are refused under published results. Conversion applies NFC only,
preserving compatibility characters, indentation and joiners. Available repository,
path, licence and url/source metadata is retained in an ID-keyed local sidecar
whose hash/count is pinned by the manifest. Missing upstream attribution is not
invented; downstream adoption of the sidecar remains open.

New candidate table exports use `candidate_packs`, not the production loader's
`packs` key. B2 writers refuse the production table path, including aliases. The
production table rejects all 167 candidate IDs. No raw text, expected text,
Parquet, model files or original personal terminal logs belong in this PR.

`privacy_replay.py` reads verified converted caches and writes `pack_reports.json`
plus a summary. `stratified_sampling.py` writes `asset_reports.json` plus a summary.
Readers also accept older local per-pack/per-asset output layouts.

Follow the [integration instructions](results/integration-proposal-v1/README.md)
to prepare a real clean-job bundle with the six existing cached pilot parts.
Synthetic candidate inputs use converter NFC. Production checks require actual
transferred rule IDs, not pilot-only normalization/blank IDs; blank behavior still
has to match. Existing-pack regressions fail the check. The whole-inventory run
exits unsuccessfully while withheld rows remain unsupported.

## Remaining decisions and evidence

Reviewer reconciliation, representative samples, masked-span inspection and
independent gold/harm remain open. Investigate the historical
[OpenWebMath second-pass finding](results/openwebmath-pilot/cleaning_trial.json).
Resolve notebook/issues, mixed prose/code, secret-rule and LaTeX policies, plus
language scope, source access/retrieval, attribution and generator/model terms.

TSAI's B2 submission-criteria question remains on #974; broader source selection,
run size and production adoption questions are already in G1. Source inclusion,
fixture success and review agreement do not resolve those gates. Historical
commands and original reports remain accessible through the evidence index's
commit-pinned provenance instead of being repeated in this README.

### Current intake after B1 correction #1263

`inventory/new_sources_c8cfa178.csv` pins the supply inventory at TSAI main
commit `c8cfa1784f18826ec1f45bed8f68a2f06a787266`. `inventory_intake.current_rows()`
verifies its Git blob pin and uses it for acquisition/conversion eligibility
guards. The unchanged ranking snapshot still matches the current supply ranking.
The merged-supply regression compares this current inventory snapshot with
`supply/new_sources_preliminary.csv`; later B1 changes require an explicit refresh.

The `7c142847` inventory, its pins, `inventory()`/`ranking()` readers and existing
handoff/catalog/decision outputs remain historical replay inputs. They are not
current metadata reconciliation or approval. No historical evidence is rewritten;
PRD-3 must regenerate current reconciliation separately. No source acceptance,
production configuration or cleaner pin changes accompany this refresh.
