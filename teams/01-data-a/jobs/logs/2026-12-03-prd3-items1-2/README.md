# PRD-3 items 1 and 2: builder runs and tests (3 Dec 2026)

Two builders under `teams/01-data-a/onboarding/results/` read committed metadata files and write one CSV each:
`prd3-metadata-v1/build_reconciliation.py` (item 1: B2's metadata and licences against B1) and
`prd3-terms-v1/build_terms.py` (item 2: generator terms and attribution as recorded). Neither reads document text.

Every run started from the repository root on one laptop, CPU only, with Python 3.12, on branch
`g1-b2-prd3-cleaning-quality` over base `d425d76f` (`g1-b2-production-readiness`).

## Inputs and builders (git blob IDs)

| File | From | Blob |
|---|---|---|
| `onboarding/results/cleaning-decisions-v2/pack_cleaning_decisions.csv` | B2 | `82d262077fae` |
| `onboarding/results/new-source-prep-v1/metadata.json` | B2 | `6fbe807b9e70` |
| `onboarding/inventory/new_sources_43854e40.csv` | B2 (older intake) | `928236f476dd` |
| `supply/new_sources_preliminary.csv` | B1 (#959, `7c142847`) | `77afba04fe29` |
| `supply/b2_candidates.csv` | B1 (#959, `7c142847`) | `b37f68135675` |
| `teams/10-post-training/licences/licence_table.md` | G10 (read only) | `377bf2992a4e` |
| `onboarding/results/prd3-metadata-v1/build_reconciliation.py` | item 1 builder | `a6cf6e88321e` |
| `onboarding/results/prd3-terms-v1/build_terms.py` | item 2 builder | `38b86c67de6c` |

Paths without `teams/` are under `teams/01-data-a/`.

## Run

```
/usr/bin/time -p python3 -I teams/01-data-a/onboarding/results/prd3-metadata-v1/build_reconciliation.py
/usr/bin/time -p python3 -I teams/01-data-a/onboarding/results/prd3-terms-v1/build_terms.py
```

Output: `run.txt`.

| Stage | Wall time (s) | Result |
|---|---:|---|
| item 1 builder | 0.10 | `reconciliation.csv`: 28 rows |
| item 2 builder | 0.07 | `terms_attribution.csv`: 37 rows, 175 packs |
| onboarding tests | 27.28 | 449 passed, 2 subtests passed |

| Output | sha256 |
|---|---|
| `reconciliation.csv` | `773f2c361798d815442db2cc3841c072ef0df978dfbdd5521239a0d7878092e6` |
| `terms_attribution.csv` | `f7899ea910f6e4f6abeb7a8b01b80abf33da98fb3b9507cec3ec012db08cea8d` |

Two runs from a cold start gave the same two hashes.

The builders loop over metadata rows only (175 packs, B1's source rows, the lines of G10's table); neither reads
documents or tokens. There is no GPU code, so no sync check applies.

## Tests

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
449 passed, 2 subtests passed in 26.64s
```

Output: `tests.txt` (the run was wrapped in `/usr/bin/time -p`). The suite has no test of the two builders; their
outputs are checked by the hashes above.

## B1 refresh (3 Dec, after merging `g1-b2-production-readiness` at `2ff9f929`)

patilvijay23 synced TSAI main into `g1-b2-production-readiness` at `2ff9f929`, with B1's correction
theschoolofai/era-v5-lab#1263 (merge `c8cfa178`). #98 merged that branch (`85c76801`). The two builders then ran
again, with the three item 4 builders that read their outputs. The first run above, with its inputs and hashes, stays as
history.

| Input or builder | First run | B1 refresh |
|---|---|---|
| `supply/new_sources_preliminary.csv` (B1) | `77afba04fe29` (`7c142847`) | `cc839f9ed182` (#1263) |
| `onboarding/results/prd3-metadata-v1/build_reconciliation.py` | `a6cf6e88321e` | `049f8c889be0` (runs 4–7 ran `5fdf407fe80e`, which differs only in its docstring) |
| every other input above, and `build_terms.py` | as above | unchanged |

One builder change, in item 1: B1 now names the dataset card in the additions' licence source, with the D8 note (#941)
as a cross-reference. So the note that B1 "cites the D8 note, not the card" now fires only when no card is named.

```
python3 -I -B teams/01-data-a/onboarding/results/prd3-metadata-v1/build_reconciliation.py
python3 -I -B teams/01-data-a/onboarding/results/prd3-terms-v1/build_terms.py
```

Output: `run.txt`, section "B1 refresh". It holds seven runs:
- **Run 1:** its hash lines failed, because the shell did not split the file list.
- **Runs 2–3:** before the item 1 note fix.
- **Runs 4–5:** before item 4's readiness fix.
- **Runs 6–7:** the final pair, with the same hashes.
- **Run 8:** after the item 1 builder's docstring was brought up to date. The same five hashes.

| Stage | Wall time (s) | Result |
|---|---:|---|
| item 1 builder | 0.43 (cold), 0.05 | `reconciliation.csv`: 26 rows (28 at `7c142847`) |
| item 2 builder | 0.05 | `terms_attribution.csv`: 37 rows, 175 packs |
| onboarding tests | 27.09 | 464 passed, 1 failed, 2 subtests passed |

| Output | sha256 | First run |
|---|---|---|
| `reconciliation.csv` | `3258b8c9ca89c23bb36e75716b5d9e1c9637541b1a2385f8dad2276b6166ba66` | `773f2c36…` |
| `terms_attribution.csv` | `f26a446968a9998367367fabf06cc4ab789eff45ca291f2ea68717b4077ed97f` | `f7899ea9…` |

What changed:
- **Item 1, revision:** both rows close. B1 now records the revisions B2 pins for `b2-the-stack-v2-dedup` and
  `b2-stack-edu`.
- **Item 1, licence source:** `b2-the-stack-github-issues` stays "recorded three ways". B1 and B2 now name the same
  card; only the older intake copy differs. The decision stays pending.
- **Item 1, additions:** B1's licence source for OpenCodeReasoning-2 (two packs), Nemotron-SFT-Math-v4, xLAM and PG-19
  now names the dataset card at the revision B2 pins. B1 now gives PG-19's rule check. TSAI's and G10's decisions on
  the additions stay pending.
- **Item 2, B1 cells:**
  - Cosmopedia's attribution reads "yes (Apache-2.0 notice)" (was "no").
  - The four compiler-IR packs and documentation stay "unclear", now with B1's reason (no licence section on the
    card; the licence owner is to rule).
  - PG-19's rule check reads "passes" (was blank in B1).
  - Every row stays PENDING.

The one failing test is `test_intake_matches_merged_supply`. It compares B2's historical intake snapshot
(`onboarding/inventory/new_sources_7c142847.csv`, `b2_candidates_7c142847.csv`) with the corrected supply CSV. It is
the integration branch's baseline failure (448 passed, 1 failed there; the 16 more passes here are item 4's tools). The
snapshot is left as it is. Output: `tests.txt`, section "B1 refresh".

## Merge of `ed00a5b0` (3 Dec)

patilvijay23's `g1-b2-production-readiness` moved to `ed00a5b0`. `ddb04852` refreshes B2's intake after B1's
correction (`onboarding/inventory/new_sources_c8cfa178.csv`, read by `inventory_intake.current_rows()`; the `7c142847`
snapshots stay as replay inputs), which fixes `test_intake_matches_merged_supply` and adds one test. `ed00a5b0` adds
`results/production-readiness/prd6/tsai-1259-review/`. #98 merged it (`5f908a18`).

B1 is the same blob (`cc839f9e`), and neither builder reads the changed files, so the builders were not run again and
the hashes above stand.

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
466 passed, 2 subtests passed in 43.28s
```

The run was not wrapped in `/usr/bin/time`; the time is pytest's own. Output: `tests.txt`, section "Merge of
ed00a5b0".
