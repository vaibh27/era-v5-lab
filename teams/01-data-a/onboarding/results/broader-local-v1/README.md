# Small local broader-sampling pilots

Seed **974**, three training assets per pack, two randomly selected row groups
per asset, four random records per group. Each file/group list is divided into
contiguous strata before selection. This is broader bounded coverage, not uniform
or representative source sampling.

| Pilot | Assets / groups | Inputs | Kept / fixed / dropped | Data transfer |
|---|---:|---:|---:|---:|
| StarCoder2 extras, Kaggle content | 3 / 6 | 24 | 24 / 0 / 0 | 23,972,428 bytes |
| FineMath 3plus | 3 / 6 | 24 | 20 / 3 / 1 | 20,993,988 bytes |
| Total | 6 / 12 | 48 | 44 / 3 / 1 | 44,966,416 bytes (42.9 MiB) |

Both pilots stayed within **12 MiB per asset / 32 MiB per pilot** caps, with a
combined data cap of 64 MiB. Metadata-only inspection used another 4,214,770
reserved bytes within a separate 8 MiB cap. Inspected IR and arXiv groups were
too large for these small caps and were deferred; their costs are retained in
[footer inspection](sampling_context.json). Inspection used three groups per
asset; actual pilots used two, with actual selections/costs in the asset reports.

All 48 candidate IDs are distinct. Converted/cleaned parts passed physical
hash/schema/ID validation. The retained texts produced no preservation alerts
or diagnostic second-pass changes. FineMath's dropped document was counted by
`DA-C7-001`; its three fixes are recorded by rule in the per-asset reports.
Kaggle uses `preserve-f1-v2` with the **proposed email-only `cadj-commits`
transfer**; phone/address coverage and transfer approval remain pending. FineMath
uses `math-shared-v1`. Gold harm remains `NOT_TESTABLE` for both pilots.

The [combined summary](summary.json) records counts, input evidence hashes,
transfer budgets and replay verification. Original asset reports are consolidated in [Kaggle evidence](../broader-kaggle-v1/) and
[FineMath evidence](../broader-finemath-v1/), as `asset_reports.json`. Replay comparison counts/hashes remain in the combined summary; the original replay files are indexed in [cleanup provenance](../cleanup_manifest.json).
Each records immutable source identity, selected paths/groups, original ordinals,
sample/provenance hashes, cleaning diagnostics and manifest hashes. Source text
and Parquet remain in ignored local output directories.

Both cached replays used **zero remote reads**. All six converted and six cleaned
manifest pairs matched byte for byte, including part hashes. Selected ordinals,
sample/provenance hashes and cleaning diagnostics also matched. The replay used
the committed [scoped catalog](source_catalog.json), whose source/pack objects
are exact selections from the original prepared catalog;
[catalog derivation](sampling_context.json) records both catalog hashes.

Reproduce from the repository root in the existing Python environment, using
fresh output/evidence destinations:

```bash
B2=teams/01-data-a/onboarding
CATALOG="$B2/results/broader-local-v1/source_catalog.json"
python "$B2/stratified_sampling.py" --catalog "$CATALOG" \
  --pack b2-starcoder2data-extras-issues-kaggle-kaggle \
  --seed 974 --assets 3 --groups 2 --rows 4 --asset-mib 12 --total-mib 32 \
  --out out/b2-broader-kaggle-new --evidence out/b2-broader-kaggle-new-evidence
python "$B2/stratified_sampling.py" --catalog "$CATALOG" \
  --pack b2-finemath-3plus \
  --seed 974 --assets 3 --groups 2 --rows 4 --asset-mib 12 --total-mib 32 \
  --out out/b2-broader-finemath-new --evidence out/b2-broader-finemath-new-evidence
# Add --reuse-data out/b2-broader-kaggle-new (or the FineMath output) with fresh
# destinations to replay a matching acquisition without network reads.
python -m pytest "$B2/tests" -q
```

Validation: **166 passed, zero skipped**; see [test log](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/broader-local-v1/tests.txt) and
[runtime versions](sampling_context.json). Sampler tests
cover repeatable multi-file/group selection, original ordinals, held-out refusal,
budget refusal, network-free replay and seed/hash mismatch refusal.

These pilots remain separate from the historical consolidated **156 executed /
11 blocked, 8,832-input** baseline. No source is accepted; source-specific terms,
gold/harm, transfer approval and downstream gates remain open. No F2 execution,
full-source conversion or new access agreement was performed.
