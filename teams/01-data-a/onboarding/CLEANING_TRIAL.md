# B2 next increment: OpenWebMath cleaning diagnostics and #959 intake

Base PR #974 head `fb1aefec956f0f0eb983b6a1f1e3683518931335`. This is a diagnostic-only increment, not cleaner approval or a training handoff. The prior real pilot has 1,000 NFC-normalized documents in four parts, 30 tests passed, no skips. The committed pilot manifest SHA-256 is `143a2cb376ccba43ce30ac22b19829c4941715c0a1982b18854684b7121557e1`.

## 1. Reconcile the 35 preliminary #959 rows

TK's [inventory snapshot](https://github.com/TEJASKUMAR-REDDY-J/era-v5-lab/blob/e31e5d60e032ac18ba879d1354f37b27837c9c51/teams/01-data-a/supply/new_sources_preliminary.csv) contains 35 new **rows**, not necessarily 35 independent datasets. Its `counted` column is supply accounting, not B2 acceptance. Keep the original nine `candidates.csv` licence notes; the generated queue preserves inventory labels and their provenance and provides upstream card links to verify. No automatic registration. The queue is pinned to the exact Git blob, not mutable branch contents.

OpenWebMath inventory revision is `fde8ef8de2300f5e778f56261843dab89f230815`, whereas the completed pilot used `2467608a559a4cf3e23b69c8d4e99fb94eb44e09`. Do not silently update the pilot revision or reuse its checksums for a different asset. Inventory marks OpenWebMath as not counted due to overlap with MegaMath and InfiWebMath. Reconcile the revision and incremental supply with TK before accepting. Diagnostic cleaning remains useful even if this candidate is subsequently excluded.

From the repo root (GitHub CLI authenticated as needed):

```bash
B2=teams/01-data-a/onboarding
mkdir -p out/b2-input "$B2/results"
gh api 'repos/TEJASKUMAR-REDDY-J/era-v5-lab/contents/teams/01-data-a/supply/new_sources_preliminary.csv?ref=e31e5d60e032ac18ba879d1354f37b27837c9c51' --jq .content | base64 -d > out/b2-input/new_sources_preliminary.csv
python "$B2/reconcile_inventory.py" --snapshot legacy --input out/b2-input/new_sources_preliminary.csv --out "$B2/results/new_sources_review_queue.csv"
```

Expected: 35 rows, zero accepted, one pilot row (revision reconciliation pending). The queue is a planning artifact, not verified licences or a final list; gated, overlap, generator, adapter and schema checks remain open. Use it to coordinate acceptance and G2 ownership; reconcile later revisions separately.

## 2. Run the pinned diagnostic on the existing pilot

```bash
B2=teams/01-data-a/onboarding
python "$B2/cleaning_trial.py" \
  --pilot out/b2-openwebmath-pilot \
  --out "$B2/results/openwebmath-pilot/cleaning_trial.json"
```

The command checks the independently committed manifest hash, the repo `clean_manifest.validate` contract, four part hashes, sizes and Parquet row counts, required columns, candidate pack, language, NFC input and unique IDs. It loads the exact approved cleaner pin `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10` and compares three profiles in sheet execution order:

| Profile | Rules | Purpose |
|---|---:|---|
| shared | 13 (12 shared math + F1) | Baseline for transfer review |
| megamath | 15 | Shared + C5-001 and C7-002 |
| finemath | 20 | Shared + seven FineMath-specific rules |

The cleaner is generated and scopes are pack-specific. The diagnostic uses a temporary in-memory reference pack ID so the existing factories and their guards really execute. Full reference profiles are cross-checked against `cleaner.clean()` using that reference ID. Candidate dispatch is checked separately. No candidate rows are written with a changed ID, no raw or cleaned text is output, no scope is mutated, and no cleaned Parquet is emitted. This does not prove future new-pack dispatch. Any approved scope extension must be generated from the sheet with AD and separately pinned/reviewed.

The report includes actual first-pass action counts per rule (earlier drops prevent later rules from being reached), per-profile keep/fix/drop, first-pass timing, retained-doc second-pass changes, Unicode/LaTeX count alerts, synthetic F1 and Unicode probes and profile differences. The alerts are conservative review signals, not proof of semantic harm or Unicode safety. Investigate nonzero equivalence mismatches, candidate dispatch changes, second-pass changes, and retained-output alerts. Synthetic probes can fail: report them as observed, not as automatic acceptance. No F2 or cross-source dedup check is performed.

## 3. Gold harm test

Without manually reviewed gold, the diagnostic says `NOT_TESTABLE`. Do not treat all 1,000 docs as clean or use low drop counts as evidence of low harm. Select approximately 200 documents across the pilot parts using a fixed seed, have two readers independently label the original text clean (exclude disagreements), and save only agreed IDs and distinct reader identifiers in a CSV with `doc_id,reader_1,reader_2`. Keep review text local; no PII or benchmark contents in Git. The prefix pilot is not representative of the full source; future random/multi-asset evidence is still needed.

```bash
python "$B2/cleaning_trial.py" --pilot out/b2-openwebmath-pilot \
  --gold out/b2-input/openwebmath_gold.csv \
  --out "$B2/results/openwebmath-pilot/cleaning_trial_gold.json"
```

This measures any text change/drop on the agreed clean IDs both for the whole profile and for each rule independently, with threshold `max(1 doc, 1% of gold)`. Empty gold is not testable; unknown IDs, duplicate IDs and missing/same reader identifiers are refused. A PASS on this local gold is not TSAI approval. Review shared rules first; test source-only additions separately, including math layout, D3, C7/C8, F1 and idempotence. Select a profile only after human review and acceptance of the source.

## 4. Tests and evidence

```bash
python -m pytest "$B2/tests" -q -rs
```

Run in the repo environment, using PyArrow and the pinned cleaner. The new tests include synthetic diagnostic profiles, gold thresholds/refusals, preservation alerts, hash refusal, revision reconciliation and a real-cleaner dispatch/equivalence smoke. Commit the actual logs, generated review queue and aggregate JSON reports (not the raw downloaded inventory if unnecessary, nor any parquet/text). No results are claimed for the actual trial or reconciliation until the commands have executed. Do not alter `sources.json`, production cleaner, dedup configuration or corpus-v1 for this increment.
