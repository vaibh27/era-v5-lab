# Corpus-v1 data card

**Status:** draft; production measurements and contributor review pending.

**Owner:** Team 01 / Data A — @patilvijay23.

**Evidence cutoff:** 29 November 2026, 09:49 IST (UTC+05:30).

**Repository baseline:** `46ef97fb74b4b82cc9841e0a5e204958d078ff97` (#948 merged).

The merged-policy updates below also incorporate #952 (`3a11aa4b`) and #973
(`00172bb9`), both merged on 29 November 2026 at 08:42 IST. These merges do not
establish which revision TSAI has staged or executed.

This card describes Data A's corpus-v1 preparation for foundation-model pretraining.
It records the supported methods and remaining evidence needed for the data go/no-go.
It is not a completed production delivery or a claim that the corpus passes all audits.
Sample-v0, diagnosis-pack tests and synthetic smoke runs do not establish corpus-v1
counts, quality or leakage results.

## Source scope, composition and provenance

The [approved input contract](jobs/2026-11-19-first-training/approved_inputs.json)
allows the 38 sample-v0 pack IDs as the source universe, using the same source/subset
definitions for expanded raw inputs. The current production selection is the
[33-pack staged list](jobs/2026-11-19-first-training/staged_packs_33.json), confirmed
by TSAI; the [preparation guide](jobs/2026-11-19-first-training/README.md) records
the five deferred packs. The exact files, upstream revisions/configs, document
counts and hashes must come from the actual staged input manifest.

| Family | Approved packs | Selected packs | Selected content |
|---|---:|---:|---|
| Code | 6 | 6 | Go, JS/TS, Java, C++, Rust, Python |
| English | 4 | 1 | FineWeb-Edu |
| Math | 2 | 1 | MegaMath, restricted to the approved `megamath-web` subset |
| Science | 1 | 1 | FinePDFs |
| Code-adjacent | 3 | 3 | Commits, notebooks, Stack Exchange |
| Indic | 22 | 21 | Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Sanskrit, Tamil, Telugu packs |
| Total | 38 | 33 | Source scope, not document/token mixture weights |

Deferred: `en-dclm`, `en-nemotroncc`, `en-nemotroncc-synth`,
`math-finemath`, `ind-hi-hplt`. Sample-v0's 86 parts and row counts are historical
reference data, not the expanded corpus inventory. B2 source-onboarding proposals
do not add sources to this selection without a separate scope ruling.

Raw inputs use `<raw>/<train|heldout>/<pack_id>/part-<number>.parquet` and require
`doc_id`, `text`, `pack_id` and `lang_label`. The preparation guide defines
schema, file-identity and row-value checks. Source labels are pack metadata, not
proof that every document has the stated language or domain.

**Production evidence pending — VP/TSAI:** actual run ID and code commit;
source revisions/configs and subset verification; selected/deferred pack list;
`input_manifest.json` and `expected_inventory.json` paths and SHA256; complete
per-pack raw part, row and byte counts.

## Licences and attribution

[G10's licence table](../10-post-training/licences/licence_table.md) owns source
eligibility decisions. The approved input contract records the policy revision,
pack restrictions and licence provenance. The [dedup configuration](dedup/dedup.json)
explicitly lists all 38 allowed packs and defaults unlisted packs to unusable.
Eligibility in that map is a pipeline decision; it does not grant a uniform
licence to all source text or waive upstream attribution and subset requirements.

Code needs per-file upstream licensing/attribution; the other source-specific
restrictions remain those in the approved input contract and G10's table. No
single blanket licence or permission to redistribute the assembled corpus is
asserted here.

**Pending — VP with G10:** reviewed Data A licence/attribution paragraph, final
selected-pack licence/source table, and confirmation that the executed selection
and source restrictions match the policy revision recorded in its manifest.
The [pack-licence follow-up #966](https://github.com/theschoolofai/era-v5-lab/pull/966)
merged on 29 November 2026 at 08:45 IST; its changes must not be treated as executed
production metadata.

## Processing and split policy

The [job request](jobs/2026-11-19-first-training.md) and
[pipeline runner](pipeline/README.md), as amended by the
[merged job policy](https://github.com/theschoolofai/era-v5-lab/blob/00172bb92912af107ba1200ab7d8b1c780d7b2ed/teams/01-data-a/jobs/2026-11-19-first-training.md#current-validation-policy-tsai-ruling-on-952-28-nov-2026), define:

`clean → overlap → H3 → dedup → apply → F2 → survivor loss → raw ledger → shards → reconcile`.

Both input splits pass through cleaning, dedup/application and F2. Dedup retains
held-out documents and removes their qualifying train copies; F2 may drop
held-out hits, which must be accounted for separately. Retaining a held-out copy
during dedup does not imply that every raw held-out document reaches validation.

| Policy | Merged contract at cutoff | Execution evidence still needed |
|---|---|---|
| Cleaner | `pipeline/clean.json` pins the approved cleaner; [#973](https://github.com/theschoolofai/era-v5-lab/pull/973) adds job pin/handoff checks and regeneration instructions | Verify checkout, config pins and adopted clean-output hash |
| Sharding | [#952](https://github.com/theschoolofai/era-v5-lab/pull/952) supplies validation sharding; #973 requests `split: all`, `validation_fraction: 1.0`, `validation_seed: 20261101` | Actual generated configs and train/validation manifests |
| Inventory | Frozen raw file set; #973 requires explicit `written`, `empty` or `all_left_out` outcomes for both splits and rejects heldout `not_sharded` | Regenerated manifest/inventory hashes and reconciled outcomes |

The merged contract requires train and validation shards from the same final
data state, with all eligible held-out documents included and G9 selecting its
evaluation slice later. Before execution, revalidate the combined merged checkout
and record TSAI's actual staged/running revision. Regenerate bundles in fresh
output folders; do not relabel old inventories or provenance. Include both splits
in the job's runtime/storage budget. B4's independent leakage verification and
D4's mixture work remain separate deliverables.

**Pending — VP/SS:** identify which approved job revision actually produced the
release, its effective split policy and validation manifests; provide the
independent leakage-check evidence and final mixture definition.

## Cleaner, privacy and quality limitations

The approved [spec v1.2 cleaner](spec_v1_1/README_clean.md) (#948's cleaner plus the shared-F1 e-mail change of #1154,
adopted by TSAI on 3 Dec 2026) is pinned in [pipeline/clean.json](pipeline/clean.json) to SHA256:

`d2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0`.

It contains 245 scoped rules plus shared F1. #948 deferred the math NFKC-folding
rule `DA-A5-002` and corrected `DA-B4-001` to preserve LaTeX bracket groups.
Dedup's separately normalized matching key does not rewrite stored text.

Coverage is incomplete: the cleaner guide lists packs with no cleaning rules
that pass through unchanged. `cadj-commits` receives shared F1 email handling
only. The recorded cleaner harm checks include failures and untestable packs;
the [harm report](spec_v1_1/results/cleaner/harm_tests.md) must be read with its
pack-level results, rather than summarized as a universal pass.

The cleaner comparison on **sample-v0** found 409 changed documents, all in math.
One disclosed side effect is an email beside a ligature that shared F1 no longer
masks after the compatibility fold was removed. This was accepted with the
corpus-v1 cleaner pin; a fix requires a separate follow-up. The cleaner is not
evidence that all personal data or secrets have been removed.

**Pending — AD:** review this summary, add the scoped cleaner/privacy findings
and audit conclusions, and supply production per-pack keep/fix/drop/error counts
and current harm/audit evidence. Do not carry sample results into production
rows.

## Deduplication and H3

The [dedup design](dedup/dedup_design_v1.md),
[MinHash configuration](dedup/minhash_overlap.json) and
[survivor policy](dedup/source_priority_v1.md) describe H1 exact matching and H2
near-copy filtering within and across packs. Corpus preparation selects MinHash
following [TSAI's decision of 23 November 2026](dedup/README_minhash_overlap.md);
the optional exact-hash stage in [#898](https://github.com/theschoolofai/era-v5-lab/pull/898)
does not replace near-copy detection in the production path.

H1 hashes the normalized matching key. H2 uses family-specific 5-gram Jaccard
rules: prose at least 0.80 with a 50-word minimum; code at least 0.85 with a
20-nonblank-line minimum after comment removal; math at least 0.90 with matching
number multisets. Mixed-family pairs must pass both families' rules.
MinHash candidate discovery precedes exact checks; this is not an exhaustive
all-pairs guarantee.

Survivor priority is held-out, usable licence, source URL, completeness, then
pack order. Dedup never removes held-out documents. F2 can subsequently remove
a survivor without promoting another copy; the survivor-loss report accounts
for this. Limits include short documents receiving H1 only where the H2 length
guard applies, missed containment/truncated copies below the similarity
threshold, and template-driven matches. The [week plan](dedup/dedup_v1_1_plan.md)
records retaining the Indic 50-word minimum after E4 review.

[H3's design and evidence](dedup/h3_design_v1.md) supplement H1/H2 for translations.
The job's effective removal policy is direct **hi–en held-out → train** edges
only; train–train H3 matches are not removed. Sanskrit and Odia pairs remain
report-only. The job uses its recorded H3 config and default sentence threshold
0.7; E5c's provisional Sanskrit 0.55 measurement is not the production removal
threshold. E5d's Sanskrit reader/threshold decision remains pending.

**Pending — KS:** review methods/limits and supply per-pack H1/H2 removals,
cross-pack counts, heldout retention, harm check, apply/remove-list agreement,
survivor loss, and hashes of the executed overlap/dedup configs and reports.

**Pending — AD:** review H3 scope/threshold wording and supply production pair
counts, removals, model revision/hash, harm-check evidence and E5d status.

## F2, tokenization and delivery

[run_f2.py](spec_v1/run_f2.py) and the [F2 reports](results/spec_v1/f2/README.md)
describe benchmark-fingerprint filtering after deduplication. The final card
must name the fingerprint-set SHA256 recorded by the executed run, count hits,
drops and errors by split/pack, and link count/ID/hash evidence. Benchmark text
and raw document text must not be copied into this card.

[shard-v1](shards/shard_format_v1.md) defines document-boundary shards, uint32
token IDs and one appended EOS per document. The frozen p1536 tokenizer SHA256 is:

`e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`.

Manifest token counts include EOS. Final reporting must distinguish payload
tokens including EOS from any content-token total. Under #952's merged byte
columns, G9's bits-per-byte denominator is `n_raw_bytes` (stored cleaned text
before tokenizer normalization), not normalized `n_bytes`; scoring excludes
the appended EOS. Production artifacts must still demonstrate these columns
and their counts.

**Pending — SD; SS verifies; VP publishes:** production F2 set hash/results and
survivor loss; per-pack/split document and token counts; per-language/lane
aggregates; EOS accounting; shard counts, bytes, manifests and hashes. Link the
actual stored artifacts and access instructions. No corpus-v1 total is claimed
until the returned artifacts have been verified.

## Completion evidence and review

The following rows are deliberately pending; merging this draft does not close
them. Every measurement must identify its dataset, run revision and artifact
hash. Keep sample/diagnosis and synthetic evidence labelled separately.

| Required evidence | Owner | Completion condition |
|---|---|---|
| Production identity and sources | VP / TSAI | Actual run, input selection, upstream revisions, config/code pins and manifest hashes recorded |
| Licence and attribution | VP / G10 | Selected-pack policy/restrictions and Data A paragraph reviewed |
| Cleaner and H3 | AD | Sections reviewed; pack-level quality/harm results and H3 counts/limits linked |
| H1/H2 dedup | KS | Methods reviewed; production removals, heldout/harm checks and apply accounting supplied |
| F2 and totals | SD / SS / VP | Fingerprint hash, no-error accounting, survivor loss and reconciled document/token totals supplied and verified |
| Validation and mixture | SS / VP | Executed split policy, independent B4 leakage evidence and D4 mixture status recorded |
| Delivery and acceptance | VP | Artifact locations/hashes, on-disk shard verification, inventory `ok: true`, reconciliation and unresolved issues reviewed |

For final per-pack/split reporting, supply raw documents, cleaning drops,
dedup removals, F2 drops/errors, final documents, sharded documents, documents
excluded by the writer, explicit empty/all-left-out outcomes, shard count,
tokens including EOS and bytes. Use the ledger and reconciliation reports to
explain every difference; stage totals alone do not establish shard accounting.

Return reports follow the [job request's acceptance section](jobs/2026-11-19-first-training.md#return-and-acceptance).
Document text, Parquet, token binaries and model weights stay in job storage;
the repository card carries paths, IDs, counts and hashes. VP integrates the
owner-reviewed sections, records remaining limitations and links this card in
the [evidence-list PR #937](https://github.com/theschoolofai/era-v5-lab/pull/937).
Final corpus readiness requires production evidence and the team's/TSAI's
go/no-go decision.
