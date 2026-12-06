# PRD-4 production acquisition and conversion

Owner: Narasimha. Branch: `g1-b2-prd4-production-conversion`, for a PR to `patilvijay23/era-v5-lab`
`g1-b2-production-readiness`.
Sprint starting commit: `afa7eb4263e08917c9e2c156bbe90709454a4f1b`.
Implementation parent: `d425d76fc51cd1bf66cebc1a5844bf2948e29532`; synced with the integration branch at
`ed00a5b0` for the PR #99 review. First delivery: `0e028807`.
Implementation revision: use the commit containing this delivery; no self-hash. The evidence below was
produced from these files:

| File | SHA-256 |
|---|---|
| `production_conversion.py` | `1abba051ab90d1e8c18f7b32ed9b116e93ae05ccd9c1c90ec873e702cb538051` |
| `production_conversion_bench.py` | `758d6c12ec9a032a3c16abee497b82b09cda8b68b38e51fed4084dc2ce734d85` |
| `tests/test_production_conversion.py` | `bd23b3508c7b20f40680bb6589b7050802ad6d44b703c579a1391cec8b911830` |

No existing file is changed. Production configurations (`pipeline/clean.json`, `shards/pack_table.json`, the
cleaner, `sources.json`), Vijay's contracts and every other onboarding module are unchanged; a test pins their
hashes around a run. No source is acquired, accepted or admitted by this delivery.

Interface summary for prd5/prd6, inputs, outputs, guarantees and open decisions: [HANDOFF.md](HANDOFF.md).

## PR #99 review (at `0e028807`)

| Finding | Change | Regressions (each fails at `0e028807`) |
|---|---|---|
| [P1] Preserve routed upstream identity | A registry entry with `upstream_asset_path` and `text_mapping.row_ordinal_field` keeps that path and the original ordinals in IDs and sidecars, as `onboarding.convert` does. Exactly one staged asset; a missing, negative, duplicate or decreasing ordinal stops the run before anything is committed | Ordinals 100 and 200 kept; IDs, records and sidecars equal to `onboarding.convert`; four invalid-ordinal cases; several assets refused |
| [P1] Revalidate completed outputs | A rerun of a finished output runs `verify` first. Damage is refused; `--resume` redoes only the damaged parts and reproduces the same manifest | Truncated part, deleted report, deleted sidecar after completion |
| [P2] Quarantine evidence and row accounting | `provenance/index.json` lists every planned part (wholly quarantined ones included) with its row positions and the hashes of its data, sidecar and quarantine list, plus the report hash. `verify` reconciles kept plus quarantined rows against each planned range, and the totals against the report | Wholly quarantined part; deleted or edited quarantine list; deleted or edited report |
| [P2] Compressed JSONL prefix scans | A JSONL asset is one sequential unit committing parts as it goes: decoded once to plan and once to convert | 1,600 rows in 160 parts decode 3,200 rows |
| Sync with `ed00a5b0` | Parts add nullable `url` and `source` columns for #1242's `required_columns: ["url", "source"]`: the upstream string, or null | The real `clean_job.py` with those required columns accepts the output and carries both columns through |

Vijay's re-review at `f90e8e13` closed these four findings.

## Interface follow-ups (Kunal and Vijay on PR #99)

| Point | Change | Evidence |
|---|---|---|
| Production `lang_label`; selectors separate | Parts carry the production label: an explicit registry `lang_label` (checked against `approved_inputs.json`'s labels), else the cleaning reference pack's label. `metadata.language` (`ada`, `python`) goes to the index and report only; `verify` checks every row's label | `test_parts_carry_the_production_lang_label_and_keep_the_selector_separate`, `test_explicit_registry_lang_label_wins_and_must_be_a_production_label` (both fail at `f90e8e13`) |
| Drop-list key stability (#1298) | `(pack_id, split, part, row_in_part, doc_id)` identical across reruns, workers, batch sizes and resume for fixed `part_rows` and row-group settings, which the fingerprint pins | `test_drop_list_keys_are_stable_across_reruns_workers_batches_and_resume` (a guard: it also held at `f90e8e13`) |
| Sidecar shape | Agreed; provenance-index wording for the shared contract proposed to Vijay before any contract edit | PR #99 comment |
| Heldout; tuning settings | Train-only until TSAI approves a heldout policy; tuning settings stay explicit in the report and fingerprint | N/A |

Routed identity is implemented and tested; the field name, one-asset rule and fail-closed handling are to be
confirmed with Aneesha and Kunal.

## What it adds

`production_conversion.py`, one runner with four commands:

| Command | What it does |
|---|---|
| `plan` | Metadata only. Lists a pinned Hub revision's assets (path, size, SHA-256 from the LFS oid; non-LFS files stay unresolved) or a local folder's (hashed, with Parquet footer rows), in the shape of the execution request's `sources[].assets`. Held sources are refused before any request. |
| `acquire` | Downloads the request's pinned assets with bounded range reads into a local staging root, verifies each SHA-256, and moves it into place. Requires acquisition preflight. Resumable per asset; the request's `transfer_limit_bytes` caps the whole call. |
| `run` | Converts staged assets into pipeline Parquet parts, per-part attribution sidecars, quarantine lists, a report and the contract manifest. |
| `verify` | Re-checks a finished output from its files alone. |

Reused, not copied: `onboarding.py` (`validate_registry`, `extract_text` NFC, `doc_id`, hashing, `write_json`),
`adapters.py` (`RangeFile`, `TransferBudget`, `hub_url`, `render_record`, `hub_token`),
`inventory_intake.pretraining_blocker`, `output_safety`, `pipeline/arrowtools.batch_rows` (footer-bounded batch
sizes) and `pipeline/runlock.exclusive` (one writer per output folder).

### Inputs

- **Execution request** (Vijay's `contracts/execution-request.schema.json`, validated as is). Every value the run
  needs must be resolved: null resources, revisions, asset hashes, volume limits or `outputs.root` are refused as
  pending, never read as unlimited. Only `selection: proposed` sources convert; volume unit `documents` only.
- **Registry** in the existing `sources.json` format (`validate_registry`): text mapping (adapters `text`,
  `messages`, `commit`), metadata, status.
- **Staged assets** under `<assets-root>/<pack_id>/<asset path>`: Parquet, JSONL, `.jsonl.gz`, `.jsonl.zst`.

Modes follow the converter's existing gates: fixture sources need `--allow-fixture`; candidate sources need
`--allow-candidate-test` and at most 100,000 documents per run; accepted sources need an approved request with
every decision reference, which the draft v1 schema cannot express, so production runs stay blocked.

### Output layout

```
<outputs.root>/
  .gitignore                                   ignore boundary (output_safety.protect_raw_directory)
  train/<pack>/part-<asset:5><seq:7>.parquet   doc_id, pack_id, text, lang_label (non-null; production label)
                                               + url, source (nullable)
  provenance/index.json                        every planned part and the report hash = the manifest's document_provenance
  provenance/train/<pack>/part-….jsonl         one attribution record per document, in part row order
  quarantine/train/<pack>/part-….jsonl         rejected rows: position, ordinal, reason code, text-free detail
  conversion_report.json                       accounting, settings, code hashes, resources, timings
  conversion_manifest.json                     written last, the run's commit point
  _checkpoint/                                 state, plan, one record per committed part
```

Only data parts are Parquet, so `build_inventory.py` and the clean stage, which scan or list `*.parquet`, see
nothing else. Part names match the sharder's `part-[0-9]+\.parquet`.

## Completion criteria

| Criterion | How | Evidence |
|---|---|---|
| Bounded-memory conversion | Row-group reads in footer-bounded batches (`arrowtools.batch_rows`), output row groups flushed at fixed rows/bytes, per-process peak-RSS guard (fails closed, resumable), bounded workers | `test_memory_guard_fails_closed`; benchmark peak RSS |
| Interruption/resume without duplicates | Parts staged under per-process temp names, moved into place, then a checkpoint record; resume re-hashes committed parts and redoes the rest; a killed parent's pool workers stop before their next commit | SIGKILL tests (inline and 3-worker pool), corrupted-part redo, benchmark recovery |
| Idempotent reruns | A finished output with the same configuration is re-verified, then returns `already_complete` and writes nothing; damage is refused (repair with `--resume`); another configuration is refused | `test_finished_run_is_idempotent_and_refuses_other_configuration`, `test_completed_output_is_reverified_before_a_rerun_succeeds` |
| Stable IDs across batch sizes and workers | IDs are the existing provisional upstream-path scheme (`sha256-source-revision-split-pack-upstream-path-row-v2-provisional`); part and row-group boundaries depend only on `part_rows` and row-group settings | Identical IDs, records and **bytes** for batch 1/7/1000 × workers 1/2/3; identical IDs and records across part sizes |
| Compatible output schema | Draft `conversion-manifest.schema.json` validated on every run; the pipeline's own `clean_manifest.validate` accepts the manifest; records pass the dispatch bundle and the real `clean_job.py` unchanged, with 38 existing controls; the corpus-v2 clean job's required `url`/`source` columns are present | `test_fixture_conversion_meets_contracts`, `test_converted_parts_pass_the_real_clean_job_through_dispatch`, `test_url_and_source_columns_satisfy_the_corpus_v2_clean_job` |
| Traceable provenance | Per-part sidecars keyed and ordered by `doc_id`; routed inputs keep their upstream path and original ordinals; `verify` recomputes every `doc_id` from source, revision, split, pack, upstream asset path and row ordinal | `test_verify_detects_tampering`, routed-identity tests |
| Every input row accounted for | Every planned row is a document or a quarantined row exactly once, per part, and `verify` checks it from the files; quarantine lists and the report are hash-bound; quarantine above `--max-quarantine-fraction` (default 0) fails the run | `test_quarantine_accounts_for_every_row_and_fails_closed`, `test_wholly_quarantined_part_is_listed_and_accounted_for`, `test_verify_binds_rejection_evidence_and_report` |
| Unapproved sources blocked | `pretraining_blocker` before any read; explicit mode flags; candidate volume cap; production blocked; outputs refused under `results/`, overlapping the assets, or in a non-empty folder; production pack table never written | Guard tests (held source, modes, pending/inconsistent requests, output safety, hash mismatch) |

## Results

**Tests** ([tests.txt](tests.txt)): `506 passed` for `teams/01-data-a/onboarding/tests` after the sync with
`ed00a5b0`, i.e. the 450 existing tests (unchanged, `test_intake_matches_merged_supply` included) plus 56 in
`test_production_conversion.py` (36 original, 17 review regressions, 3 interface follow-ups). Environment: Python 3.12.11, PyArrow 23.0.1, pytest 9.1.1, the cleaner's pinned
ftfy/tree-sitter, `huggingface_hub` and `jsonschema` from `onboarding/requirements.txt`.

**Benchmark** ([benchmark/benchmark.md](benchmark/benchmark.md), [benchmark.json](benchmark/benchmark.json)):
synthetic text, Apple arm64, 12 CPUs. Each conversion ran as its own process.

| Scenario | Result |
|---|---|
| 4 Parquet assets, 600,000 docs, 652 MiB text | 1 worker ≈ 27k docs/s (29 MiB/s); 2 workers ≈ 53k; 4 workers ≈ 78k docs/s (84–85 MiB/s) |
| Determinism | All six worker/batch settings produced **byte-identical** parts and provenance entries |
| Storage | 652 MiB text → 138.9 MiB Parquet (zstd, with `url`/`source`) + 123 MiB sidecars for 600k docs |
| Peak memory | 461–536 MiB per converting process; the parent of a pool stays at ~66 MiB |
| One 75k-row row group (323 MiB text) | pre-buffered read 557 MiB peak; streamed 8 MiB buffer 481 MiB, about the same speed |
| `.jsonl.zst`, 150,000 docs | ≈ 22–25k docs/s across runs, 387 MiB peak, one decoding pass |
| Recovery | SIGKILL of a 4-worker run after 31 of 120 parts; resume reused 32, finished 600,000 docs, verified, identical to the uninterrupted run |

Observations for the execution request:

- `batch_rows` barely changes speed or memory. Peak memory is set by the **output row-group buffer** (default
  50,000 rows / 64 MiB of text, held as Python strings before each flush) plus the input row group. Lower
  `--row-group-rows`/`--row-group-mib` to cut per-worker memory, then benchmark again; these settings change
  output bytes, so they are part of the run fingerprint.
- Workers scale close to linearly up to 4 on this machine. Size `workers` × ~0.5 GiB at the current settings
  for `memory_limit_mib`.
- Streaming reads (`--read-buffer-mib 8`) help single large row groups slightly and cost nothing here.
- Sidecars are about as large as the Parquet text; they are local attribution data and are not shipped to Git.

## Commands

From `teams/01-data-a/onboarding`, in an environment with `requirements.txt` installed:

```bash
# 1. Resolve assets for the execution request (metadata only)
python production_conversion.py plan --hub-id <owner/dataset> --revision <40-hex> --prefix <subset/> --out plan.json
python production_conversion.py plan --local <folder> --out plan.json

# 2. Acquire pinned assets (blocked for fixtures; candidates need --allow-candidate-test)
python production_conversion.py acquire --request request.json --registry registry.json \
    --assets-root <staging, outside the repository> --allow-candidate-test \
    --assessment current-assessment.json --decisions reviewed-decisions.json \
    --decisions-sha256 <reviewed-registry-sha256> --evidence-root <safe-reports>

# 3. Convert; rerun with --resume after any interruption
python production_conversion.py run --request request.json --registry registry.json --assets-root <staging> \
    --implementation-revision "$(git rev-parse HEAD)" --allow-candidate-test \
    [--resume] [--read-buffer-mib 8] [--row-group-rows 50000 --row-group-mib 64] [--max-quarantine-fraction 0]

# 4. Re-check a finished output
python production_conversion.py verify --out <outputs.root>

# Tests and benchmark
python -m pytest tests/test_production_conversion.py -q
python production_conversion_bench.py --work <fresh folder outside the repository> \
    --results results/production-readiness/prd4/benchmark
```

Recovery procedure: after a crash or kill, run the same `run` command with `--resume`. Committed parts are
re-hashed and kept, anything else is redone. `workers`, `batch_rows`, `memory_limit_mib` and
`transfer_limit_bytes` may change on resume; any other change to the request, registry, code or writer settings is
refused. A finished output is never rewritten. Part names and `row_in_part`, which the dedup drop list keys on,
depend on `part_rows` and the row-group settings: pin them for a corpus and keep them for every rerun.

## For interface agreement (Kunal, Vijay)

Conforms to the draft contracts as committed; nothing in `contracts/` is changed. Points to settle:

1. **Sidecar shape, agreed.** `provenance/index.json` lists every planned part with its data, sidecar and
   quarantine hashes and the report hash. Wording for the shared contract is with Vijay.
2. **Heldout, train-only** until TSAI approves a policy.
3. **`url`/`source` columns, added**, nullable, for the corpus-v2 clean job (#1242).
4. **`lang_label`, production convention** in the parts; fine-grained selectors in the index and report.
5. **Tuning settings** (row-group rows/bytes, read buffer, quarantine limit), explicit in the report, row-group
   settings also in the fingerprint; Vijay coordinates their schema treatment before production execution.
   `input_manifest_sha256` is the request file's SHA-256, as in `synthetic_handoff.py`.
6. **Routed identity.** Field name `b2_upstream_row_ordinal`, one staged asset per routed entry, and fail-closed
   ordinals, to be confirmed with Aneesha and Kunal.

## Limitations

- Benchmarks use synthetic text and a local fixture source; no authorized upstream inputs were converted.
- `acquire` and remote `plan` are exercised only against an in-process fake of the Hub; the tree API's pagination
  and LFS fields follow the Hub's documented responses but were not run live. Acquisition resumes per asset,
  not within a partially downloaded file.
- The memory guard checks peak RSS between batches (macOS/Linux); it fails closed but is not a hard cap.
- A JSONL asset is one sequential unit, decoded once (no parallelism within it); Parquet units split at
  row-group boundaries.
- Volume unit `input_bytes`, heldout output and production mode are not supported (see above).
- IDs keep the provisional scheme; canonical ID adoption remains open.
