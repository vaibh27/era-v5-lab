# First-training input preparation

`approved_inputs.json` allows the 38 unique sample-v0 pack IDs, with their pinned
dedup policy, source restrictions and licence provenance. Scope confirmed by TSAI on 22 Nov 2026 (corpus-v1): additional production Parquets use these same sources and
`<raw>/<train|heldout>/<pack_id>/part-<number>.parquet` layout. Sample-v0's 86 parts
are a reference, not the production part count.

TSAI's 28 Nov ruling on #952 requires **train and validation shards in the same
job**, from the same final data state: `stages.shards.split: all` and
`validation_fraction: 1.0`. Raw `heldout/` parts become `validation` shards;
G9 chooses its evaluation slice later. Merge #952 before this job-owner update
and production execution. The current scope hash includes this split policy.

Use the recorded subsets: MegaMath is `megamath-web`; code retains per-file
licensing and attribution; notebook, Stack Exchange and Nemotron configs must
match `subset_requirements`. Other pack IDs are rejected.

## Prepare the manifest and inventory

Stage the complete selected raw-file set, with at least one train and one heldout
part per selected pack. By default all 38 approved packs are required. Numeric part indices must be unique within a pack/split.
Record upstream revisions/configs and verify the fetch against its source catalog.
With PyArrow installed, run from the repository root:

```bash
python -I teams/01-data-a/jobs/2026-11-19-first-training/build_inventory.py --input-root /path/to/raw --out out/first-training-inputs --packs-file teams/01-data-a/jobs/2026-11-19-first-training/staged_packs_33.json
```

TSAI confirmed the exact selection in G1 at **24 Nov 2026, 08:23:26 IST**.
The committed [`staged_packs_33.json`](staged_packs_33.json) contains that list.
The five blocked packs are **en-dclm, en-nemotroncc, en-nemotroncc-synth,
math-finemath and ind-hi-hplt**; exclude their files from this run's raw root.
This selects a subset of the approved 38-source universe, without changing
`approved_inputs.json` or its policy hash. Local audit-pack availability does
not change the confirmed production selection. To prepare all 38 for a separate
rehearsal, omit `--packs-file`.

For a partial run, supply `--packs-file staged_packs_33.json` to
`build_inventory.py`. That file must be a JSON array naming exactly 33 distinct
IDs from `approved_inputs.json`, confirmed against TSAI's staged source catalog.
Do not infer the list from an incomplete download. Stage only those selected
packs under the supplied raw root; files from deferred packs are rejected.
The manifest records the selected 33 and deferred five in `pack_selection`,
while retaining the hash and licence provenance of the full approved scope.
Every selected pack still requires both splits. Omitting a selected pack or
split fails; the builder never silently shrinks the inventory.

`prepare_run.py` consumes this frozen selection without another selection flag.
It writes metadata for exactly the selected packs and selects
`minhash_overlap.py` with `minhash_overlap_partial.json`. Full-scope preparation
also selects MinHash, with `minhash_overlap.json`. The existing inventory gates
continue to require exactly the selected parts through ledger and sharding.
H3 keeps its existing measurement scope; it removes only hi–en matches (below).

The output folder must be new. The builder reads all staged Parquets, checks the
allowlist, schema columns and file identities, and publishes:

- `input_manifest.json`: actual paths, raw rows/bytes/SHA256, source metadata and
  the approved-scope hash and split policy.
- `expected_inventory.json`: all parts with raw SHA256/rows and expected status,
  bound to the exact input manifest's SHA256.

These files are generated before cleaning. The builder cannot verify upstream
subset identity or discover files omitted from the fetch; check those against the
source catalog. The clean preflight validates row values and per-part doc_id
uniqueness.

**Regenerate old bundles.** The updated scope invalidates manifests generated
under the previous train-only shard policy. Use a new bundle folder, rerun
`build_inventory.py` and `prepare_run.py` (with a new `--run-id` if the example's
output folders already exist), and use the newly generated manifest,
inventory and all three run configs together. Preparation rejects a mismatched
scope/split policy or inventory expecting heldout `not_sharded`. Keep old logs
and manifests as historical evidence; do not edit their hashes or provenance.
Regenerate clean outputs and sizing under the current manifest and cleaner pin
before adoption, as specified in the job request.

After TSAI stages the pinned offline LaBSE model, use the shard metadata in `approved_inputs.json` (accepted lanes plus licence
provenance) to generate the pinned run config without hand-copying hashes or part counts:

```bash
python -I teams/01-data-a/jobs/2026-11-19-first-training/prepare_run.py --bundle out/first-training-inputs --input-root /path/to/raw --tokenizer /path/to/p1536/tokenizer.json --f2-workers 30 --run-id first-training-v1
```

The generator materializes `out/first-training-inputs/pack_metadata.json` from
`approved_inputs.json`; there is no second committed table. `--pack-table` can
optionally select an explicit table, whose licences are checked against the scope. `--f2-workers` defaults
to 1; choose 30 only on a host with enough CPU and RAM (the rehearsal used 32 vCPU).
The generator checks the published LaBSE weight/config sizes and SHA256 before
writing `run.json`; model revision and staging commands are in the job request.

Use one Python 3.12 environment with `requirements_pipeline.txt`; the overlap
and H3 requirements agree on NumPy 2.4.3 and PyArrow 23.0.1.

## Pipeline settings

| Setting | Value |
|---|---|
| `inventory` | Generated `expected_inventory.json` |
| `stages.clean.manifest` | Generated `input_manifest.json` |
| `stages.clean.manifest_sha256` | Inventory's `input_manifest_sha256` |
| `stages.clean.input` / `stages.ledger.raw` | Same staged raw root |
| `stages.clean.expected_parts` | Actual generated train/heldout counts |
| `stages.shards.packs` | All allowed IDs, or omit to select all |
| `stages.shards.dataset_version` | `corpus-v1` (fixed by `prepare_run.py`; independent of `--run-id`) |
| `stages.shards.split` | `all`: train and validation in one job |
| `stages.shards.validation_fraction` | `1.0`: every eligible held-out document |
| `stages.shards.validation_seed` | `20261101` (recorded; fraction 1.0 does not sample) |
| `stages.reconcile` | Enabled |
| `stages.f2.workers` | Selected with `--f2-workers` |
| `stages.clean.required_columns` | Left out for corpus-v1 (its staged parts had no `url` or `source`). `--require-url-source` writes `["url", "source"]` (corpus-v2: TSAI, 29 Nov, "staging keeps url and source in the parts"): the clean job stops before writing anything when a staged part lacks either, and names the parts (it checks the column, not its values: a document with no url has a null there (not an empty or blank string), never the placeholder text `not in source data`, which dedup rule 2 would rank as a real url; see `pipeline/README.md`). Both columns then come through clean, dedup, F2 and `final/` unchanged |
| `stages.shards.workers` | Left out (1 writer) unless `--shard-workers N` is given. N is to be measured on the job machine first, with `shards/time_writers.py` (below), not taken from #1010's 12-core Mac |
| `stages.clean.text_hash` | Left out (off) for corpus-v1. `--text-hash` writes `true` (corpus-v2): the clean job adds `text_hash` and `key_words` to every cleaned part, for `dedup/hash_overlap.py` |
| `stages.shards.pack_table` | Generated `out/first-training-inputs/pack_metadata.json` |

Timing step for `stages.shards.workers` (TSAI, 29 Nov, on #1010: a recommendation from a 12-core Mac is to be
measured on the job machine first). After the F2 stage has written `final/`, on the machine that will run the shard stage:

```
python -I teams/01-data-a/shards/time_writers.py --input <run>/final --manifest <run>/pipeline_manifest.json \
    --tokenizer <p1536>/tokenizer.json --dataset-version corpus-v1 --pack-table <pack_metadata.json> \
    --work-dir out/time_writers --workers 1 8 16 32 --split all --strict
```

Give it at least max(N) jobs. `run_shards.py` makes one job of each (split folder, pack), with the pack's parts in order, and
runs at most N at once, so a count above the number of jobs runs no more writers than there are jobs (and, with
`RAYON_NUM_THREADS` not set, only cuts each writer's tokenizer threads to CPUs / N, which makes a large N look slower than it
is). The command above has no `--pack`, so every pack is a job (two with `--split all`: its train and held-out parts), and it
stops (`--strict`, exit 2, nothing written) when a count is above the number of jobs; without `--strict` it only warns on
stderr. Do not pick a few packs for 32 writers: `--pack` must give at least 32 jobs. The step writes every part it is given once per
count, so on a full `final/` it is not short: corpus-v1's 66 parts (one per pack and split) took 11,435 writer-seconds
(`jobs/results/2026-11-19-first-training/shards_summary.json`), so `--workers 1` alone takes hours, and no count is faster
than the longest part (`train/code-cpp`, 1,180 s); leave out 1 if time is short. Where a pack has more than one part, a slice
of every pack is shorter: the first part of each pack and its sidecar (`<part>.parquet.f2.json`), linked into a new folder that
becomes `--input` (with one part per pack and split, as in corpus-v1, the slice is all of `final/`):

```
RUN=<run, as an absolute path>; mkdir slice
for d in "$RUN"/final/*/*/; do rel=${d#"$RUN"/final/}; f=$(ls "$d"*.parquet | head -1); mkdir -p "slice/$rel"; ln -s "$f"* "slice/$rel"; done
```

It writes the same shards once for each number of writers and prints, for each, the writers that ran (`running` =
min(N, jobs), also `concurrency` in `timing.json`), wall seconds, tokens per second, tokens per second per running writer, and
each writer's peak memory (the running writers times it bounds the run), and checks the shards are identical for every
number. Put the number that is fastest and fits in memory into the job request (`--shard-workers N`); #1010 measured 4.78 to
4.97M tokens per second with 12 writers on 12 cores, and a writer peaks at 1 to 4 GB, so 12 writers fit a 64 GiB machine.
Set `RAYON_NUM_THREADS=1` first to time one tokenizer thread per writer. It prints the CPUs the process may use, the
machine's, and the container's CPU limit (cgroup v2 `/sys/fs/cgroup/cpu.max`, or v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`:
quota / period vCPUs, `none` when the quota is `max`, `n/a` when the files are not there; also `cgroup_vcpu_limit` in
`timing.json`). On a pod limited by a quota (Runpod) both CPU counts can be the host's, so CPUs / N would oversubscribe the
tokenizer threads: when the limit is below the CPU count and `RAYON_NUM_THREADS` is not set it warns. On the job machine, if the
limit is below the CPU count, set `RAYON_NUM_THREADS` (or give `--threads`) explicitly, to the same value in the timing step
and in the job.

Process both splits through clean, overlap, dedup/apply, F2 and the raw ledger.
For H3, add `"h3": {"mode": "run", "settings":
"teams/01-data-a/jobs/2026-11-19-first-training/h3.json", "remove": {"hi-en": true}}`
to `stages`, as `prepare_run.py` writes it.
The runner runs H3 after overlap on the same cleaned parts, verifies its completed
summary and match-file hash, then supplies that match file to dedup with
`stages.h3.remove`. `prepare_run.py` sets it to `{"hi-en": true}` (TSAI, 27 Nov):
a hi–en train document matched directly to a held-out document is removed (rule
H3, priority rule 0); sa–en and sa–hi stay report-only until E5d sets the
Sanskrit thresholds, and Odia stays report-only. The runner fails the run if
dedup recorded another setting.
The job requests a CUDA host; H3 retains the rehearsed `device: auto`, fp16 on
CUDA, and default sentence threshold 0.7 for every pair. E5c's provisional
Sanskrit 0.55 threshold is deferred to a separate measurement.
Stage the offline LaBSE model at the `model_path` in `h3.json` and install
`dedup/requirements_h3.txt` in the job environment. This setting currently
measures the Sanskrit, Hindi and English packs named in `h3.json`; expand the
pack/language-pair scope only after reviewing thresholds and compute cost.
Dedup protects heldout rows; F2 may remove fingerprint matches from either split.
The shard runner receives the complete `final/` root and writes train and
validation shards together. Inventory part names retain `train/` or `heldout/`;
heldout shard IDs/manifests use `validation`. Both input splits must end as
`written`, `empty` (no final rows) or `all_left_out` (all final rows excluded for
recorded writer reasons). Reconciliation must account for each final document;
`not_sharded`, failed or skipped parts are not accepted. Fraction 1.0 permits
no `not_in_slice` exclusions. Use a pack table with lane and licence metadata
for all selected packs. G9's bits-per-byte denominator is `n_raw_bytes` in
`docs.parquet` (stored, cleaned text before tokenizer normalization); `n_bytes`
counts normalized text. The separate B4 leak check and D4 mixing remain follow-ups.

The clean settings retain Parquets and enable five audit samples per pack/rule.
`clean/rule_examples.csv` contains IDs, actions and character counts; per-part
sidecars live in `clean/audit/`. See the job request for the return contract.

## Tests

```bash
python -m pytest -q teams/01-data-a/jobs/2026-11-19-first-training/tests
```

The synthetic train/validation integration test requires #952; it skips with an
explicit dependency reason on a checkout without validation-shard support.
Run it after rebasing onto merged #952 before production. It uses adopted
synthetic upstream stages, the existing fake F2, and the real raw ledger,
shard writer/verifier and reconciliation with the generated job shard settings.
