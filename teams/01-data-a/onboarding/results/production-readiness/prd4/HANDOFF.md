# PRD-4 handoff for PRD-5 and PRD-6

The prd4 runner converts staged B2 candidate assets into pipeline Parquet, resumably and within a memory budget.
This page is the interface: what it reads, what it writes, what it guarantees, and the decisions it needs.
Updated for the PR #99 review: routed identity, re-verified reruns, bound quarantine evidence, single-pass JSONL,
and the `url`/`source` columns corpus-v2's clean job requires (#1242).
Full evidence and commands are in [README.md](README.md).

```
Vijay: execution request ─┐
registry (sources.json)   ├─► production_conversion.py  plan · acquire · run · verify ─► output root ─► Kunal: dispatch
staged assets             ┘        refuses held, unapproved, pending (null) or mismatched inputs
```

## Vijay, what the runner reads from the execution request

`contracts/execution-request.schema.json` is used unchanged and validated on every run.

| Field | How the runner uses it |
|---|---|
| `sources[].source_id`, `pack_id`, `revision` | Must match the registry entry; `pretraining_blocker` runs before any read |
| Registry `lang_label` (optional) | The parts' production label; must be one of `approved_inputs.json`'s labels, else the reference pack's label is used; a pack with neither is refused before any read |
| Registry `upstream_asset_path` + `text_mapping.row_ordinal_field` (routed staged samples) | IDs and sidecars use the registry's upstream path and the original ordinal from that column, as `onboarding.convert` does; exactly one staged asset; a missing, negative, duplicate or decreasing ordinal stops the run |
| `sources[].assets[]` (`path`, `sha256`) | Every asset is hashed against its pin before conversion. `plan` produces this list from a Hub revision (LFS SHA-256, no download) or a local folder |
| `sources[].selection` | Only `proposed` converts; `pending`/`withheld` are refused |
| `sources[].volume` | `documents` only; the limit is taken from the assets in listed order; a shortfall is reported |
| `resources.part_rows` | Part boundaries (part of the run fingerprint) |
| `resources.batch_rows`, `workers`, `memory_limit_mib` | Read batch, process pool size, per-process peak-RSS guard; may change on `--resume` |
| `resources.transfer_limit_bytes` | Caps `acquire` across all assets |
| `outputs.root` | Must be absolute, empty or a resumable run, outside `results/` and the asset root |
| `outputs.conversion_manifest` | `null` or `conversion_manifest.json` |
| `decision_references`, `status` | Production mode (accepted sources) needs an approved request with every reference; the v1 schema is draft-only, so production stays blocked |

Any `null` the run needs is refused as pending, never read as unlimited.

**Returned for your gates.** `conversion_report.json` binds the run: `execution_request_sha256`, `registry_sha256`,
`implementation_revision`, code SHA-256s, the fingerprint, per-asset row accounting (documents, quarantined by
reason), writer settings, resources and measured performance. The manifest's `input_manifest_sha256` is the
request file's SHA-256, as in `synthetic_handoff.py`.

**Measured sizing** (synthetic, 12-CPU arm64; [benchmark](benchmark/benchmark.md)): ~27k docs/s per worker,
~78k docs/s with 4 workers; ~0.5 GiB peak per converting process at the default 50k-row / 64 MiB output row
groups; 652 MiB of text became 138.9 MiB Parquet plus 123 MiB local sidecars.

## Kunal, what the runner writes

```
<outputs.root>/
  train/<pack>/part-<asset:5><seq:7>.parquet   the data
  provenance/index.json                        every planned part + report hash (the manifest's document_provenance)
  provenance/train/<pack>/part-….jsonl         attribution, one line per document, same order as the part
  quarantine/train/<pack>/part-….jsonl         rejected rows: position, ordinal, reason, no text
  conversion_report.json
  conversion_manifest.json                     written last; if it exists, the run is complete
```

**Parquet parts.** `doc_id, pack_id, text, lang_label` (`string`, never null) then `url, source` (`string`, the
upstream value or **null**, never placeholder text), zstd. `text` is NFC only (indentation, joiners and compatibility
characters kept) and **uncleaned**. `lang_label` follows the production convention of the approved packs' staged
parts (`code`, `en`, Indic language codes): an explicit registry `lang_label`, which must be one of those labels, or
else the label of the entry's cleaning reference pack in `approved_inputs.json`. Fine-grained selectors such as
`ada` or `python` (`metadata.language`) never enter the parts; they are kept per part in `provenance/index.json`
(`language`, with `lang_label_source`) and per asset in the report. The `url`/`source`
columns satisfy the corpus-v2 clean job's `required_columns: ["url", "source"]` (#1242), which carries them through
row for row. Only data parts are Parquet, so `build_inventory.py` and `clean_manifest.validate` see nothing else.

**Manifest** (`contracts/conversion-manifest.schema.json`, validated on every run):

```json
{"schema_version": 1, "candidate_only": true,
 "doc_id_scheme": "sha256-source-revision-split-pack-upstream-path-row-v2-provisional",
 "implementation_revision": "<40-hex>", "input_manifest_sha256": "<request SHA-256>",
 "shards": [{"path": "train/<pack>/part-000000000000.parquet", "split": "train", "pack_id": "<pack>",
             "rows": 50000, "bytes": 11534123, "sha256": "<64-hex>"}],
 "total_docs": 600000,
 "document_provenance": {"path": "provenance/index.json", "rows": 600000, "sha256": "<64-hex>"}}
```

**Sidecar line**: `{"doc_id", "pack_id", "upstream_row_ordinal", "metadata": {url, license, repo_name, path, …}}`.
`provenance/index.json` lists **every planned part**, including parts whose rows were all quarantined, with: source,
revision, upstream split, staged asset path and SHA-256, upstream asset path, ordinal field, planned row positions,
documents, quarantined rows, and the path/rows/bytes/SHA-256 of its data part, sidecar and quarantine list. It also
holds the report's SHA-256, so the chain is manifest → index → parts, sidecars, quarantine lists and report.
**Quarantine line**: `{"row_position", "upstream_row_ordinal", "reason", "detail"}`.

**Guarantees you can test against** (`python production_conversion.py verify --out <root>` checks all of them):

- part rows = sidecar rows, same `doc_id` order; `total_docs` = sum of part rows = index = report
- `doc_id` unique; each one re-derives from source, revision, split, pack, upstream asset path and row ordinal
- every planned input row is a document or a quarantined row **exactly once**, per part, wholly quarantined
  parts included; upstream ordinals increase across the parts of an asset
- every part, sidecar, quarantine list and the report match the hashes the manifest chain binds
- a rerun of a finished output re-verifies all of the above first; damage is refused, and `--resume` redoes only
  the damaged parts, reproducing the same manifest
- identical IDs, records **and bytes** for any `batch_rows`/`workers`, and after a kill and `--resume`
- the dedup drop-list key `(pack_id, split, part, row_in_part, doc_id)` (#1298) is identical across reruns,
  workers, batch sizes and resume. Part names and `row_in_part` depend on `part_rows` and the row-group settings,
  so a corpus pins them in its execution request; a resume refuses to change them
  (`part_rows` changes part bytes, never IDs or records)

**Downstream already exercised.** A test feeds converted parts through `production_dispatch_bundle.py` into the real
`pipeline/clean_job.py` with the isolated candidate cleaner and all 38 existing controls; the pipeline's
`clean_manifest.validate` accepts the manifest with `expected_parts = {"train": <parts>}`.

## Decisions needed

| # | Question | Proposal | Who |
|---|---|---|---|
| 1 | Sidecar shape | **Agreed** (Kunal): index of per-part sidecars. Provenance-index wording for the shared contract proposed to Vijay on PR #99 | Vijay |
| 2 | Heldout | **Train-only** until TSAI approves a heldout policy (Vijay) | Vijay → TSAI |
| 3 | `url`/`source` in the parts | **Done**: nullable columns for #1242's `required_columns`; null when upstream has none, never a placeholder | N/A |
| 4 | `lang_label` | **Done**: production convention in the parts (registry label, else reference pack); fine-grained selectors in the index and report | N/A |
| 5 | Tuning settings outside the request schema (row-group rows/bytes, read buffer, quarantine limit) | **Explicit in the report**; row-group settings also in the fingerprint. Schema treatment coordinated by Vijay before production execution | Vijay |
| 6 | Routed identity (`b2_upstream_row_ordinal`, one staged asset per routed entry, fail-closed ordinals) | Implemented; the PR #99 review finding is closed. Confirm the field name and rules with Aneesha and Kunal | Aneesha, Kunal |

## Try it

```bash
cd teams/01-data-a/onboarding
python -m pytest tests/test_production_conversion.py -q        # 56 tests, synthetic, ~25 s
python production_conversion.py --help
```
