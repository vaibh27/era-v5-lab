# Offline readiness preflight v1

`readiness_gate.py` reads a draft execution request, a separate current assessment,
a hash-pinned decision registry and local safe evidence reports. It launches no
jobs and modifies no registry, configuration or training admission state.
Install the onboarding requirements into the existing Python environment first.

```bash
B2=teams/01-data-a/onboarding
python3 "$B2/readiness_gate.py" \
  --request /path/to/execution-request.json \
  --assessment /path/to/current-assessment.json \
  --decisions /path/to/reviewed-decisions.json \
  --decisions-sha256 <independently-reviewed-registry-sha256> \
  --evidence-root /path/to/safe-reports \
  --stage production
```

Exit 0 means offline preflight PASS; exit 1 means BLOCKED. Stdout is JSON.
The success report pins the request, assessment and decision registry. Do not
publish local input files containing private metadata. File pins bind exact bytes;
even reformatting a request requires re-binding evidence and decisions.

The execution-request schema remains draft/unapproved. Its status is never treated
as an authorization. All pins, limits, output locations and source selections must
be resolved for preflight; acquisition conservatively requires those fields too.

Current assessment shape (keep the historical baseline unchanged):

```json
{
  "schema_version": 1,
  "execution_request_sha256": "<request file hash>",
  "packs": [{
    "pack_id": "<actual B2 ID>",
    "implementation_revision": "<40 hex commit>",
    "gates": {
      "metadata_terms": {
        "status": "PASS", "blockers": [],
        "evidence": [{"path": "metadata-report.json", "sha256": "<file hash>"}]
      }
    },
    "approvals": {
      "source_selection": {"status": "APPROVED", "decision_reference": "decision-001"}
    }
  }]
}
```

Populate all gates and approvals needed by the requested stage. Put the release
tokenizer SHA-256 in `tokenizer_sha256` and a `{path, sha256}` reference to the
converter's registry in `source_registry`. Registry entries bind the source ID,
upstream train revision and mapped text fields. Bulk acquisition verifies the
actual registry bytes against this pin before it stages or downloads anything.
Requests used only for conversion of existing bounded fixtures can omit those
two fields. If a registry pin is supplied, conversion checks it. Pack IDs must
match the request exactly, without duplicates. Each report is JSON containing
`result: PASS`, `gate`, `pack_id`, `implementation_revision`, `cleaner_sha256`
and `execution_request_sha256`. A report hash is verified before parsing. Paths must stay inside the evidence root,
including after symlink resolution. Evidence reports must be metadata only.

## Special tokens before acquisition or tokenization

Run the unified sampler from #1491 on a bounded sample before bulk acquisition
or tokenization. For a B2 pack outside the supply lists, supply a reviewed CSV
with `pack_id,hub_id,revision,path,bytes` and the request's pinned upstream assets.
For routed assets, sample the named upstream asset. Use the exact B2 pack ID
and the release tokenizer. The sampler scans the requested file sample and emits
document counts and field coverage without including source text.

```bash
SAMPLE=teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py
python3 "$SAMPLE" --packs "$PACK" --file-list "$FILE_LIST" --all-parquet-fields \
  --out "$SAMPLE_CACHE" --evidence "$SPECIAL_SAMPLE"
```

Post the number of documents containing any of the 356 special-token texts
and the sampled document count in the pack's PR for Team 1 review. In the
`special_tokens` PASS report include `count_reference` with the published count
URL, `sample` with the sampler JSON path and SHA-256, and `sampled_fields` with the
exact mapped field names. Every mapped field must have nonempty sample coverage.
The sampler may count other fields for the pack-wide prevalence. Only the stated
mapped fields are covered by the readiness report. For Parquet the gate requires
`--all-parquet-fields`, including nested fields. The sampler's `--field` option
only selects its single-field display summary.

The gate checks the sampler result format, source and tokenizer pins, completed
file count, per-file document and field counts, and their pack summary. Format 5
counts the union of think and tool-call documents once per document. Earlier
results lack that exact count and need a fresh bounded sample for B2 preflight.
At more than 0.1% for the pack-wide sample, include `tsai_disposition` referencing
an `APPROVED` decision of kind `special_tokens`, with authority `TSAI`, the same
request and pack scope, and `sample_sha256` matching the count evidence. A
pending, rejected, or stale decision blocks acquisition and production.

## Downstream registration

For production and training, put the two config pins `global_dedup` and `r2b`
and the approved table hash `caps_sha256` under `downstream` in the request. Each
config must give the actual output pack ID one `pack_order` rank and an explicit
`licence_usable: true` value for that pack. This verifies the dedup setting. The
metadata and decision gates govern licence approval.

In `dispatch_downstream` supply the queue's proposed `lane` and `lane_cap_b`.
R2b must reference the #1406 caps table at
`teams/02-data-b/supply/source_list_v1_caps_1t.csv`. The pack's lane and cap must
match its approved table row. An explicit null cap is valid only if the table
has a blank cap for that lane. Code packs must also resolve through the dedup
runner's code classification and lexer registration under the output pack ID.
Reference-pack labels do not provide that registration for a B2 ID.

R2b H2 near-duplicate matching runs within a lane. Near copies between
`opc-fineweb-code-corpus` in a code-adjacent lane and FineWeb or DCLM in a web lane
would survive H2. H1 still removes exact copies across lanes. Nemotron-CC-Math
overlap with MegaMath and FineMath is within the math lane and is eligible for H2.

## Gold and harm

For gold/harm, the reviewed `cleaner_adoption` decision must contain
`gold_harm_tiers`, a map keyed by pack ID. Set the value to `["R", "T"]` for
reference regression plus a transfer review, or `["R", "N"]` for reference
regression plus new gold. This field records the approved plan for the pack
under the same request hash. It does not approve the proposed quality strategy.

Submit each tier as a separate report under the pack's `gold_harm` evidence,
with `gate: gold_harm` and `tier: R`, `T` or `N` as appropriate. Every tier
report must bind the actual candidate cleaner, implementation and request.
Use the deployed candidate's `clean()` entry point for evidence used for
acceptance. A reference result describes the run on reference gold. The T or N
report must include nonempty `authors` and at least two distinct `reviewers`
who did not author the evaluated route. The validator compares those IDs
ignoring case and surrounding whitespace.

The preflight accepts exactly one scoped PASS report per approved tier.
A legacy PASS without a tier, reference-only evidence, a duplicate tier,
or an unapproved tier combination blocks production and training.
Acquisition requires both metadata and special-token gates and its own approval records.

Decision registry shape:

```json
{
  "schema_version": 1,
  "decisions": [{
    "id": "decision-001",
    "kind": "source_selection",
    "status": "APPROVED",
    "execution_request_sha256": "<request file hash>",
    "pack_ids": ["<actual B2 ID>"],
    "authority": "<authorized decision maker>",
    "reference": "<reviewable decision URL or immutable record>"
  }]
}
```

Each approval reference must match both the request and a registry entry with the
correct kind, exact request hash and applicable pack. Maintain this registry as a
separate reviewed orchestration artifact. Supply its expected hash from that
review, not from an untrusted contributor submission. Revocations require a new
registry/hash and a fresh check. The tool cannot authenticate a human identity,
decision URL, reviewer independence or authority; these are human review inputs.
It checks recorded bindings, not external approval authenticity.

Stage requirements:

| Stage | Required evidence gates | Required decisions |
| --- | --- | --- |
| acquisition | metadata_terms, special_tokens | source_selection, acquisition |
| production | All seven tracker gates | source_selection, acquisition, cleaner_adoption, production_execution |
| training | All seven tracker gates | All five, including training_admission |

PENDING, BLOCKED and NOT_APPLICABLE all block required gates in v1. No silent
waivers are supported. Historical votes cannot substitute for current reports.
Every report binds the whole request, conservatively requiring refreshed evidence
when its scope changes. No wall-clock expiry is inferred; an otherwise current
approval may require human revocation in the decision registry.

The B2 `production_conversion.py acquire` entry point calls this validator
before complete-asset reads, including candidate-test acquisition. Bounded source
sampling and conversion of already-staged fixture or candidate-test inputs are
available independently. B2 production conversion remains blocked by the draft
request schema and there is no approved B2 tokenization route. Production job
integration must enforce production preflight before tokenization and dispatch.
Resource limits, queue generation and execution authorization belong to the
runners and reviewed orchestration. Preflight verifies the supplied registration
facts and their pins.
