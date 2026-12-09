# Corpus-v1 data card

**Status:** draft. Production measurements and contributor review are pending.

**Owner:** Team 01 / Data A.

**Configuration baseline of this draft:** repository commit `7f60971d` (8 December 2026).

This card describes Data A's streamed corpus-v1 preparation for foundation-model
pretraining. The stream introduced as v1.4 still uses the
[`stream-v14` run-of-record directory](jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/).
Its current [cleaner configuration](jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json)
pins cleaner v1.5. The accompanying
[provenance manifest](jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/pipeline_manifest.json)
supplies the expected pins to the shard writer. Its empty stage and check lists
reflect its role as a configuration record. Production execution and counts
must come from the actual queue, committed store and finish receipt.

## Source scope, composition and provenance

The [original 38-pack input contract](jobs/2026-11-19-first-training/approved_inputs.json)
and [33-pack staged list](jobs/2026-11-19-first-training/staged_packs_33.json)
describe the November batch job. For the streamed run, Team 2 builds the queue
from the source file lists, [source registry](../02-data-b/registry/source_registry_v1.csv)
and [lane caps](../02-data-b/supply/source_list_v1_caps_1t.csv). The sealed
`queue.jsonl.admission.json` binds the admitted part records to the queue.
The [shard pack table](shards/pack_table.json) supplies pack metadata.
Registration in the cleaner and shard pack table alone is insufficient for
production source admission or cleaning-quality acceptance. Actual pack
selection, splits and source proportions come from the executed queue and
committed store. See the [stream admission workflow](../02-data-b/pipeline/stream_v1.md#one-launch-makes-queue-admission-and-sample-audit-v3-pk-001-pk-002).

Source converters write parts under `<train|heldout>/<pack_id>/` with
`doc_id`, `text`, `pack_id` and `lang_label`. The part claim binds the
converted Parquet to its row count, byte count and SHA256. Pack language and
domain labels describe the source and can differ from an individual document's
content.

**Pending — Data A lead / TSAI:** record the executed run ID and code
revision, queue and admission hashes, selected packs and splits, upstream
revisions and subsets, and per-pack raw part, row and byte counts.

## Licences and attribution

[G10's licence table](../10-post-training/licences/licence_table.md) and the
[stream source registry](../02-data-b/registry/source_registry_v1.csv) record
source eligibility and restrictions. Apply those restrictions to the packs in
the executed queue, including per-file upstream licensing and attribution for
code. Licence and redistribution terms vary by source.

**Pending — Data A lead / G10 licence owner:** review Data A's attribution and
the selected sources' licences, subsets and restrictions against the admission
record.

## Processing and split policy

The [streamed stages](../02-data-b/pipeline/stages_top1m_v14.json) convert each
source part, clean it with `clean_job.py --claim`, write and verify shards with
`run_shards.py --no-f2 --rt-check`, then retain the cleaned sample and upload
the outputs. Each part's done marker identifies its committed upload. The
[streamed runbook](pipeline/RUNBOOK_streamed_run.md) describes the store checks
and delivery.

Split coverage depends on the executed queue and each pack's shard stage.
The default template shards train inputs. A template that selects held-out
inputs writes them as validation shards, as in the
[peS2o template](../02-data-b/pipeline/stages_packs/stages_top1m_sci-pes2o.json).
Confirm the effective splits from the committed manifests. B4's independent
leakage check and D4's mixture definition remain separate deliverables.

## Cleaner, privacy and quality limitations

`clean_job.py --claim` checks the part claim and uses the cleaner pinned in
the run of record's `cfg/clean.json`. The claim path allows streamed parts
outside the older sample manifest to use the same pinned rules. The
configuration refuses unsupported packs.

The original [v1.4 cleaner](spec_v1_4/clean.py) had SHA256
`5589d8f43a147443217f4fc0eb866cbafa01f2ca23fe3fd38747c7ec13fd68d9`.
The run of record and [worker pins](../02-data-b/pipeline/pins_v1.json) now
point to [v1.5](spec_v1_5/clean.py), SHA256
`caabce2574781dcaf3ddf14bbb0fa5c4d6429ae05706677be90279818c5a26f5`.
Record the executed cleaner and config hashes from the committed part
manifests and use a separate store when pins change.

The [v1.4 cards](spec_v1_4/sheets/specv1_4_cards.md) cover scoped text repairs
and shared email handling. Cleaner v1.5 disabled five rules after the harm audit
(#1590), and audit V2 disabled one more, DA-A4-002 (#1652).
The current cleaner applies family-specific rules where scoped and shared key
and email rules across admitted packs. Privacy coverage is limited to the
patterns handled by these rules and the shard writer's secret backstop.

The [v1.5 preflight](jobs/logs/2026-12-07-v15-preflight/README.md) tested an
earlier v1.5 pin (`2cac1622…`) on 38 sample packs and recorded 29 passing,
4 failing and 5 untestable packs in the gold harm checks. Production
keep/fix/drop/error counts and harm findings for the executed pin remain
pending for the cleaner owner to review.

## Overlap, H3, deduplication and apply

| Stage | Streamed configuration |
|---|---|
| Overlap | Disabled. The run-of-record config sets `minhash: false` by the 7 December decision (#1582), so cleaning emits no MinHash signatures and the batch overlap job is skipped. |
| H3 | Outside the streamed stage list. The earlier batch hi–en held-out-to-train removal policy does not apply to this stream. |
| Deduplication | Disabled. The stream skips batch H1/H2 deduplication and post-stream R2b global deduplication. |
| Apply | Disabled. The writer takes cleaned parts directly. There is no batch remove list or loader-time drop list. The finisher skips R2b, drop-list reconciliation and stamping, and the stamped store check. |

[Streamed provenance](shards/provenance.py) records overlap, dedup and apply
as `minhash_disabled`, with an empty drop-list hash. Exact copies,
near-duplicates and translations can remain, including across splits.
Confirm the disabled-stage records and the absence of a drop list against
the production manifests and finish receipt. The
[H1/H2 design](dedup/dedup_design_v1.md) and [H3 design](dedup/h3_design_v1.md)
document the batch methods.

## F2 and survivor loss

The shard stage runs with `--no-f2` under the 4 December decision. The part
manifest records F2 as `not run by decision`, with an empty fingerprint-set
hash. Benchmark overlap is unmeasured by F2 in this stream. Report F2 as
skipped, with benchmark hit counts marked unmeasured.

Survivor loss is inapplicable. Dedup produces no survivor groups and F2
produces no drop report to join against them.

## Tokenization, accounting and delivery

[Shard-v1](shards/shard_format_v1.md) uses document-boundary shards with uint32
token IDs and one appended EOS per document. The streamed template uses the
top-1M indic3 dictionary and `supertok_enc` v2 in dictionary mode.
The [production shard stage](../02-data-b/pipeline/stages_top1m_v14.json)
configures a vocabulary size of 1,287,967, EOS ID `130822` and 12 forced
placeholder rows starting at ID `1131072`. Record the executed dictionary,
encoder and byte-table hashes alongside the frozen p1536 tokenizer identity.
The expected tokenizer, dictionary and encoder hashes are in the
[worker pins](../02-data-b/pipeline/pins_v1.json).

Manifest token totals include EOS. Report content tokens separately when
available. G9 bits-per-byte uses `n_raw_bytes`, the UTF-8 byte length of the
stored cleaned text before tokenizer normalization, and excludes EOS from
scoring.

The [store check](pipeline/part_invariants.py) verifies queue coverage, pins,
file hashes and row and token balances for committed outputs. Use the part
manifests and shard summaries to reconcile cleaner inputs with cleaning drops
by rule, then cleaned rows with written and writer-excluded rows. Report
shard counts, bytes, tokens including EOS, and empty or all-left-out outcomes
by pack and split. Record converter exclusions separately where applicable.

Workers verify each part's shards before uploading. The finisher repeats
`verify_shards.py --final` on one retained cleaned part per pack, the first
part by ID in the queue. The [finish receipt](pipeline/finish_data_a.py)
records this sample, the store check, the skipped drop-list steps and the
read-only S3 read-back. Team 6 handover requires `status: complete` and
`completion: s3_verified` in that receipt. The loader reads the committed
store without a `drop_list` setting for this configuration.

## Completion evidence and review

| Required evidence | Owner | Completion condition |
|---|---|---|
| Production identity and sources | Data A lead / TSAI | Executed code, effective configuration, queue and admission hashes, pack selection and revisions recorded |
| Licence and attribution | Data A lead / G10 licence owner | Selected-pack licence, source restrictions and attribution reviewed |
| Cleaner | Cleaner owner | Executed pins, pack-level counts and available quality and harm evidence linked |
| Disabled stages | Dedup owner / Cleaner owner / Pipeline owner | Manifests and receipt confirm the overlap, H3, dedup, apply, F2 and survivor-loss statuses applicable to this configuration |
| Store and totals | Pipeline owner / Validation reviewer / Data A lead | Committed manifests and store-check report support document, token and byte totals by pack and split, with lane and language aggregates |
| Validation and mixture | Validation reviewer / Data A lead | Actual split coverage, independent B4 leakage evidence and D4 mixture status recorded |
| Delivery and acceptance | Data A lead | Store location, artifact hashes and access instructions recorded with the complete S3-verified finish receipt |

The [historical November batch-run evidence](data_card_v1_sections_aneeshads.md)
records measurements from that batch job.
Keep sample, preflight and rehearsal measurements tied to their own runs.
The card carries paths, IDs, counts and hashes. Document text, Parquet,
token binaries and model weights stay in job storage. Final readiness
requires production evidence and the team's and TSAI's go/no-go decision.
