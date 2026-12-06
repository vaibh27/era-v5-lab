# Evidence index

This directory keeps the inputs and evidence needed to reproduce current
coverage, review provenance and integration checks. Per-pack and per-asset
reports are collections; derived views are generated into ignored local `out/`.

| Evidence | Authoritative files |
|---|---|
| Historical 35-source / 167-pack coverage | [current summary](current/summary.json), [pack CSV](current/pack_coverage.csv), [source CSV](current/source_coverage.csv), [input pins](current/evidence_inputs.json) |
| Five pilot input snapshots | Each pilot directory's `source_evidence.json`, `summary.json` and execution `source_catalog.json` |
| Pilot schemas, routing and implementation provenance | [pilot provenance collection](pilot_provenance.json), keyed by run and original filename |
| 138-pack cached privacy replay | [pack reports](privacy-v2-final/pack_reports.json), [summary](privacy-v2-final/summary.json), [replay verification](privacy-v2-final/replay_verification.json) |
| Six broader-sampling assets | [Kaggle reports](broader-kaggle-v1/asset_reports.json), [FineMath reports](broader-finemath-v1/asset_reports.json), [combined context](broader-local-v1/README.md) |
| Latest 81-row inventory | [ownership queue](inventory-v3/ownership_queue.csv), [summary](inventory-v3/summary.json) |
| Immutable proposal-review baseline | [reviewed CSV](cleaning-decisions-v2/pack_cleaning_decisions.csv), [context](cleaning-decisions-v2/README.md) |
| Independent reviewer votes | [ledger](review-import-v1/review_ledger.json), [import instructions](review-import-v1/README.md) |
| Isolated 26-pack integration proposal | [route proposal](integration-proposal-v1/proposal.json), [validation collection](integration-proposal-v1/validation.json), [instructions](integration-proposal-v1/README.md) |
| OpenWebMath unresolved second-pass finding | [cleaning trial](openwebmath-pilot/cleaning_trial.json), [conversion evidence](openwebmath-pilot/onboarding_evidence.json), [manifest](openwebmath-pilot/manifest.json) |
| Seven eligible additions: metadata step and OCR-2 footers (proposals, not registry entries) | [metadata and mappings](new-source-prep-v1/metadata.json), [OCR-2 footer inspection](new-source-prep-v1/ocr2_footers.json) |
| PRD-3 item 1: metadata and licences reconciled against B1 (open decisions, none taken) | [reconciliation](prd3-metadata-v1/reconciliation.csv), [findings and command](prd3-metadata-v1/README.md) |
| PRD-3 item 2: generator terms and attribution as recorded (all PENDING) | [terms and attribution](prd3-terms-v1/terms_attribution.csv), [rules, findings and command](prd3-terms-v1/README.md) |
| PRD-3 item 3: per-pack rule transfers and the DA-C8-002 exception request (all PENDING) | [transfers](prd3-transfers-v1/rule_transfers.csv), [findings and command](prd3-transfers-v1/README.md), [DA-C8-002 exception](prd3-transfers-v1/da_c8_002_exception.md) |
| PRD-3 item 3: phone and address probe of the B2 routes, and a proposed policy | [probe results](prd3-privacy-v1/probe_results.csv), [findings and policy](prd3-privacy-v1/README.md) |
| PRD-3 item 3: OpenWebMath second-pass changes explained (DA-D3-005 order, DA-C3-005) | [diagnosis](prd3-owm-idempotence-v1/second_pass.json), [findings and commands](prd3-owm-idempotence-v1/README.md) |
| PRD-3 item 4: existing gold mapped to B2, proposed gold strategy, workflow and B2 gold and harm tools (no B2 gold yet) | [gold coverage](prd3-gold-harm-v1/gold_coverage.csv), [strategy for TSAI](prd3-gold-harm-v1/gold_strategy_proposal.md), [workflow](prd3-gold-harm-v1/workflow.md), [findings](prd3-gold-harm-v1/README.md) |
| PRD-3: per-pack readiness and blockers in the six readiness gates (none ready) | [readiness](prd3-readiness-v1/pack_readiness.csv), [summary and command](prd3-readiness-v1/README.md) |
| PRD-2 privacy and sampling: shell/build, Julia/Python/R language-filtered samples, 168-row replay, group scans | [pack reports](production-readiness/prd2/pack_reports.json), [summary](production-readiness/prd2/summary.json), [README](production-readiness/prd2/README.md) |

The five pilot snapshots are `batch-43854e40`, `algebraicstack-901a9273`,
`opc-078e4bc1`, `bigcode-authorized-9fc30b57` and `nemotron-math-397a2502`.
Their ten aggregation inputs are byte-identical to the pre-cleanup files.
At cleanup, the reviewed CSV, reviewer snapshots and ledger were also
byte-identical. Subsequent review refreshes are recorded separately in
`integration-proposal-v1/validation.json` under `review_refresh`. The reviewed
baseline CSV and earlier snapshots remain immutable.

## Delivery checklist: metadata, cleaning, Parquet evidence

One row per source group, as of 2 Dec. Every cleaning route is an opt-in proposal
(`--login-markup-experiments`) and nothing here is approved, accepted or admitted to
training. Production `pack_table.json`, `clean.json` and `sources.json` are unchanged.

| Source group | Packs | Metadata | Cleaning route (proposed) | Parquet evidence (seed 974, bounded sample) |
|---|---:|---|---|---|
| StarCoder markup (HTML, Markdown, reStructuredText, TeX, RMarkdown, literate Agda/CoffeeScript/Haskell) | 8 | complete; rows pass `pack_table.row` | prose F1 outside code/math, login-safe | 124 rows, all kept unchanged: `markup_replay_refresh` |
| OPC web code, StarCoder Jupyter structured, GitHub issues (four packs) and Kaggle notebooks | 7 | complete; rows pass `pack_table.row` | web code on the markup/prose route; notebooks and issues on the login-safe email-only route | 168 rows, all kept unchanged: `opc_notebook_issues_sampling` |
| StarCoder Jupyter scripts (Julia, Python, R) | 3 | complete | login-safe email-only | 24 rows per language, seeded and filtered by `lang`/`ext` before rows are chosen (PRD-2, in memory; not converted): [prd2](production-readiness/prd2/README.md) |
| Nemotron-SFT-Math-v4 | 1 | proposed in `new-source-prep-v1/metadata.json` | source-specific `nemotron-sft-math-v4-v1`, excluding `DA-C8-002` | Latest complete-message replay retains 24/24, including 8 tool-call groups and 8 outputs in 2 tool-using rows. Available authors remain in local sidecars; earlier omission-based runs are historical |
| OpenCodeReasoning-2, xLAM, Nemotron-Pretraining-SFT-v1, PG-19 | 7 | proposed in `new-source-prep-v1/metadata.json` | not proposed | **blocked** on access, terms or a non-Hub reader; the decisions rest with TSAI and Team 10 |

The evidence nodes are in [validation.json](integration-proposal-v1/validation.json).
Candidate pack-table rows for the 15 sampled packs are the rows already in the
[reviewed decisions CSV](cleaning-decisions-v2/pack_cleaning_decisions.csv); they were
checked against the production loader's `pack_table.row`, and no second table is kept.

Open before any row moves to a production table: a firmer licence statement for
the three Kaggle/issues packs whose licence text is "not stated on the card"; the
`license_source` of `b2-the-stack-github-issues` (the reviewed CSV cites the pinned dataset
card, a rebuilt catalog cites an intake CSV note and a terms-acceptance date); fresh
reviewer votes on the changed profiles; gold/harm; and cleaner-owner approval.

For the bounded Nemotron-SFT-Math-v4 delivery, the author now chooses complete
user/assistant/tool trajectories, including instructions, follow-up questions,
reasoning, answers, serialized tool calls and linked tool outputs. Tool content is
rendered as text, never executed. This supersedes the omission choice after N1/N2. Production
adoption and source terms, including attribution completeness and CC BY-SA
ShareAlike obligations, remain unresolved.

**`DA-C8-002` disposition: exclude its transfer to this source's reasoning profile.**
The rule detects numeric rows as evidence of lost web-extraction layout. The sampled
trigger is a legitimate arithmetic sum in structured model reasoning. The
`nemotron-sft-math-v4-v1` candidate excludes only that rule and retains all other
shared math rules, including F1, NFC and the blank guard. Its acquisition path is
restricted to the exact pack, pinned source revision and messages mapping; the
profile also refuses other pack IDs. Existing math profiles and production scopes
are unchanged.

The earlier layout-only replay of the same 24 cached documents retained **24/24**,
with zero diagnostic second-pass changes. In that historical replay, converted documents, manifests and attribution
sidecars match the preceding run; all 23 previously retained outputs are unchanged,
and the formerly dropped document is restored unchanged. This resolves the measured
rule-transfer defect for the bounded candidate. It is an author disposition, not a
reviewer vote, source-wide quality claim or production adoption. Evidence and the
executable source catalog are in `nemotron_layout_rule_disposition` in validation.json.

The author-attribution follow-up fixes both Parquet readers and the converter's
local sidecar projection. A fresh pinned-revision, seed-974 pilot converts 24 rows
from the same three assets and preserves all 16 nonempty upstream `username` and
`user_url` values exactly. The other eight rows have neither value upstream; this
change cannot recover absent attribution. Author fields stay outside rendered text
and published evidence. The run reads 113,010,524 bytes within the existing
64 MiB per asset / 160 MiB total caps and reproduces the 23 keep / one drop result,
with zero second-pass changes. See `author_attribution_capture` in validation.json.
This resolves loss of available author fields, not source-wide attribution or
licence compliance. Historical samples are preserved.

### Fresh reviews and prioritized fixes

[Aneesha's CSV](../reviews/fresh-218737cf/aneeshads.csv) and
[findings](../reviews/fresh-218737cf/aneeshads.md) match the original PR #95 Git blobs
exactly. [Tejaskumar's comment snapshot](../reviews/fresh-218737cf/tejaskumar-comment-7345978473.md)
preserves his text, including the conflict of interest on the ten routes he authored.
Neither reviewer's vote is rewritten or upgraded.

The replacement experimental cleaner is
`7d46f0bb6a120658f4bb9bb770ed938d69961d80365d339ed5002174bd367883`.
Reviews remain pinned to `218737cf` / `e5268c3e...`.

**Update 3 Dec (PRD-1).** Later changes to `candidate_privacy.py` and the generated
cleaner template gave the experimental cleaner new hashes: `c27323c5dc3c3f7b...` and, after
the drop-reason hook for `pipeline/clean_job.py`, `0170541687cbc9f4b2988184bd90f9cfe9ce59d449e0ecb44ab0feae3980dd62`.
The hashes and counts above record runs made at their own hashes and are kept as written.
The `prd1_cleaner_revalidation` node (at `c27323c5...`, 52 selected parts) is kept; the
`prd1_drop_reasons_revalidation` node in [validation.json](integration-proposal-v1/validation.json)
re-runs the real-job experiment at the latest hash (26 packs, 58 selected parts, 211 parts in all, no
failures), the 124-row markup replay and the 168-row notebook/issues/web-code replay: all rows kept
unchanged, zero second-pass changes. The six cached Kaggle/FineMath pilot parts were re-acquired
from Hugging Face at their pinned revisions (45 MB of range reads, the byte counts of the original
pilots) and are part of those 58. Test log: [privacy-cleaner-performance/tests-drop-reasons.txt](privacy-cleaner-performance/tests-drop-reasons.txt)
(532 passed). Performance and control evidence: [privacy-cleaner-performance](privacy-cleaner-performance/README.md).
`fresh_review_reconciliation` in validation.json records original votes, applicability,
fix evidence and remaining findings.

- A2/A4: preserve the listed Make/Batch/PowerShell/Jinja/Julia template forms;
  mask literal URL passwords with templated hosts, shell defaults containing
  literals, and lowercase dollar-prefixed passwords. Bare uppercase `$NAME` syntax
  remains ambiguous; this is not a general credential-safety guarantee.
- A3: add reproduced Docker/CMake/shell wrappers and plink/pscp/mosh forms.
  Unsupported commands, keyword arguments and nested quoting remain.
- B1/B4: restrict dollar math to supported syntaxes without multiline inline spans;
  preserve retina image names only and mask md/py/rs-domain contacts on both routes.
- N1/N2/N3: retain complete message content and the source-specific rule exclusion.
  Network-disabled replay retains 24/24: all 24 user turns, all assistant text fields,
  8 tool-call groups and 8 tool outputs are verified. No sampled row has a follow-up
  user turn; a synthetic regression covers that case.

**Remaining packs are not approved by these fixes.** Aneesha's 19
`CHANGES_NEEDED` votes remain `CHANGES_NEEDED`; her Nemotron `BLOCKED` vote remains
historical `BLOCKED`, with code fixes recorded separately. Her seven proceed votes
retain their exceptions at the old subject and require reconciliation for the new
candidate. Tejaskumar's votes retain their exceptions and authorship qualification.
No automatic vote upgrade occurs.

Open findings include representative shell samples (A1), reStructuredText literal
blocks (B2), unsupported fence privacy (B3), marker capacity/performance and
per-document failure handling (B5), real-row masking coverage and Windows hash
differences (B6), HTML entities/attributes (B7), Julia/R sampling, source terms and
secret rules. Smita reproduced the large-document job abort and slow scaling at the
reviewed revision; these remain unresolved. Her [original full review](../reviews/fresh-218737cf/smita-comment-7346266251.md)
is preserved, including its stated scope. Her checks of her own sampling/adapter
work are author verification. All remaining findings stay `CHANGES_NEEDED`.

### Deadline verification and author decisions

At execution revision `218737cf`, the complete onboarding suite passed **374 tests,
zero skipped**; the prior [test log](https://github.com/patilvijay23/era-v5-lab/blob/24a3aa191a02925702b7b072b79e9a38d1814f26/teams/01-data-a/onboarding/results/tests.txt)
records that run. The author-attribution change passed **375 tests, zero skipped**.
The source-specific layout-rule fix passed **380 tests, zero skipped**. The
prioritized fresh-review fixes pass **431 tests, zero skipped**
([current test log](tests.txt)). The new experimental candidate
`7d46f0bb6a120658f4bb9bb770ed938d69961d80365d339ed5002174bd367883` also
replayed the original 124 markup documents unchanged, with zero second-pass changes
and zero network reads. All 16 original manifests, Parquet parts and attribution
sidecars passed hash, schema, count and document-identity verification against the
committed original evidence. See `deadline_verification` in
[validation.json](integration-proposal-v1/validation.json).

This original-cache replay does not explain the separate Windows regeneration's
different Parquet hashes. Canonical document-row hashes are recorded for a later
comparison without publishing source text. The Windows discrepancy remains open.

The task owner accepts **#974 as a bounded candidate-software and evidence delivery**
for submission. This is the final author scope decision; it is not TSAI acceptance,
a reviewer vote, source acceptance or production adoption. Per-pack decisions are
recorded in `final_delivery_disposition` in validation.json.

| Source group | Final author delivery disposition |
|---|---|
| Eight shell/build, eight markup and OPC web-code profiles | `CHANGES_NEEDED`; retain diagnostic proposals and evidence, withhold adoption for unresolved findings |
| Three notebook-script language packs, including Python | `CHANGES_NEEDED`; seeded language-filtered Parquet evidence remains incomplete |
| Two sampled notebook and four issues packs | Accept bounded historical evidence with limitations; complete 168-row collection has not been replayed against the new candidate; adoption withheld |
| Nemotron-SFT-Math-v4 | Accept complete-message 24/24 pilot and source-specific rule fix as bounded evidence; source terms/attribution limitations and adoption remain unresolved |
| Unchanged historical candidate groups | Accept their recorded evidence at its stated limits; no source-wide completion or new source acceptance |
| Sources with unresolved metadata, access, source-stage or terms | Keep blocked; carry the four historical metadata gaps and eleven blocked pilots explicitly |

The accepted submission contains candidate software, metadata/mappings, cleaning
proposals, bounded Parquet evidence, immutable reviews and recorded fix dispositions.
The final experimental cleaner hash is
`7d46f0bb6a120658f4bb9bb770ed938d69961d80365d339ed5002174bd367883`.
All three requested reviews have arrived. Their original votes remain unchanged;
author follow-up is separate. In particular, the historical Nemotron BLOCKED vote
is preserved, even though the author accepts its corrected bounded pilot evidence.

The author recommends merge at this explicitly bounded delivery scope. The
large-document job-abort/performance defect and other open findings remain
`CHANGES_NEEDED`; none is waived for production. Production still contains the
original 38 packs, and accepted B2 sources remain zero. Full onboarding and full-source
conversion are not claimed. Gold/harm is not performed or scheduled. Dedup, F2 and
training admission remain separate. TSAI's unanswered scope/volume/adoption questions
are documented, without treating this author decision as TSAI acceptance.

## Removed and consolidated files

[cleanup_manifest.json](cleanup_manifest.json) records every removed path, its
original SHA-256 and, where consolidated, the replacement file and JSON keys.
Consolidated records are value-identical to their originals. Superseded tables,
repeated test logs and redundant CSV/JSON views are retired rather than copied
into another archive.

Every original remains available at pushed commit
[`4d21a512`](https://github.com/patilvijay23/era-v5-lab/tree/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results).
For an old relative path, use
`git show 4d21a512:teams/01-data-a/onboarding/results/<path>` or the corresponding
commit-pinned GitHub URL. Existing review comments with immutable links continue
to refer to the exact reviewed files.

Regenerate filtered inventory views and decision JSON/CSV into a fresh local
destination using `inventory_handoff.py`, `review_import.py` and
`cleaning_decisions.py`. The generated review comparison CSV is a local view of
the ledger; final decisions remain pending. Keep the ledger as the committed
authority for votes and notes.

Fresh privacy replay and stratified sampling write one `pack_reports.json` or
`asset_reports.json` collection, plus a summary. Readers also support older
local per-pack/per-asset outputs. Raw text, expected text and Parquet stay in
ignored local directories.

[cleanup verification](cleanup_verification.json) records unchanged evidence
hashes, semantic preservation of collections, dependency checks and validation.
The cleanup changes packaging, not measured outcomes, reviewer dispositions,
source acceptance, production pins or training admission.
