# PRD-3 item 4, gold coverage and strategy: runs and tests (3 Dec 2026)

The follow-up to `2026-12-03-prd3-item4`: existing gold mapped to the B2 packs (`build_gold_coverage.py`), the
readiness table rebuilt with each pack's proposed gold tier, a regression mode in `b2_harm.py`
(`--reference-pack`) and a targeted reading list (`b2_reading_list.py`). Run from the repository root on one laptop,
CPU only, with Python 3.12, on branch `g1-b2-prd3-cleaning-quality`. The builders read committed files only; the tools
were tested on synthetic fixtures, because no B2 gold exists yet.

## Inputs and scripts (git blob IDs)

| File | Blob |
|---|---|
| `spec_v1_1/results/cleaner/harm_2026_11_23/reports.json` (main's per-rule harm results) | `86673eab875a` |
| `onboarding/results/prd3-gold-harm-v1/gold_plan.csv` (item 4) | `7a6b3de9eddc` |
| `onboarding/results/prd3-terms-v1/terms_attribution.csv` (item 2) | `404243b400f1` |
| `onboarding/results/prd3-transfers-v1/rule_transfers.csv` (item 3) | `c51856336571` |
| `build_gold_coverage.py` | `3a7bfafd6e49` |
| `build_readiness.py` | `e23e1ce93d67` |
| `b2_harm.py` | `79973c379cb5` |
| `b2_reading_list.py` | `eba7d8f10ae1` |
| `b2_gold.py` (unchanged) | `0f26541957a2` |
| `tests/test_b2_harm.py` | `dca22b536174` |
| `tests/test_b2_reading_list.py` | `92b541d5528f` |
| `tests/test_b2_gold.py` (unchanged) | `0d28d459600b` |

Paths without `teams/` are under `teams/01-data-a/`; the scripts are in `onboarding/` and its `results/` folders.

## Runs

Every command and its output is in `run.txt`.

| Stage | Wall time (s) | Result |
|---|---:|---|
| `build_gold_coverage.py` | 0.10 | 175 packs: 131 R+T, 27 R+N, 17 blocked; 3,945 documents to read, 79 reviewers at 100 reviews each |
| `build_readiness.py` | 0.23 | 175 packs, none ready, 18 with a BLOCKED gate (unchanged); the gold gate now names each pack's tier |
| the three tools' tests | 3.53 | 16 passed |
| onboarding tests | 27.61 | 465 passed, 2 subtests passed |

| Output | sha256 |
|---|---|
| `gold_coverage.csv` | `b9b12600890c8f43b6bfd2062c7f96064ee4a13670544ff93857a32dd9e65003` |
| `pack_readiness.csv` | `96e406f0cf11e420e287edb5a22978706ad5925d265c7f78b04601ddd68c150a` |

A second run of both builders gave the same two hashes. The builders loop over metadata rows (175 packs); the tools
loop over a sample's or a gold set's documents. None runs on a GPU, so no sync check applies.

## Tests

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
465 passed, 2 subtests passed in 26.86s
```

Output: `tests.txt`. New: one regression test in `test_b2_harm.py` and three in `test_b2_reading_list.py`.

## B1 refresh (3 Dec, after merging `g1-b2-production-readiness` at `2ff9f929`)

#98 merged the integration branch with B1's correction (theschoolofai/era-v5-lab#1263), and items 1 and 2 were
regenerated ([jobs/logs/2026-12-03-prd3-items1-2](../2026-12-03-prd3-items1-2/README.md), section "B1 refresh"). The
three item 4 builders that read B1 or items 1–2 ran again in the same runs. The sections above, with their inputs and
hashes, stay as history.

| Input or builder | Above | B1 refresh |
|---|---|---|
| `supply/new_sources_preliminary.csv` (B1, read by `build_gold_plan.py`) | `77afba04fe29` | `cc839f9ed182` |
| `onboarding/results/prd3-terms-v1/terms_attribution.csv` (item 2) | sha256 `f7899ea9…` | sha256 `f26a4469…` |
| `onboarding/results/prd3-metadata-v1/reconciliation.csv` (item 1) | sha256 `773f2c36…` | sha256 `3258b8c9…` |
| `build_readiness.py` | `e23e1ce93d67` | `e37cc37088c2` |
| `build_gold_plan.py`, `build_gold_coverage.py` | as above | unchanged |

**One fix, in `build_readiness.py`.** B1 now gives a reason after some attribution values, for example "unclear: card at
1ba0d4f3 has no licence section…". The builder compared the whole cell with "unknown", "unclear" or "no", so the
compiler-IR and documentation packs lost their pending attribution flag. It now compares only the value before the
reason.

```
python3 -I -B teams/01-data-a/onboarding/results/prd3-gold-harm-v1/build_gold_plan.py
python3 -I -B teams/01-data-a/onboarding/results/prd3-gold-harm-v1/build_gold_coverage.py
python3 -I -B teams/01-data-a/onboarding/results/prd3-readiness-v1/build_readiness.py
```

The full output of all eight runs is in `jobs/logs/2026-12-03-prd3-items1-2/run.txt`, section "B1 refresh". Runs 6 and
7 are the final pair, and run 8 (after a docstring-only change to the item 1 builder) gives the same hashes. Each
builder takes about 0.05 s. `prd3-readiness-v1/README.md`'s "Not covered" note now says items 1 and 2 read the
corrected B1.

| Output | sha256 | Above |
|---|---|---|
| `gold_plan.csv` | `5246e3982c5e563b2fa061730daf3f8d18f07a236720dd5debb1977a1228aefe` | `3dfea458…` |
| `gold_coverage.csv` | `b9b12600890c8f43b6bfd2062c7f96064ee4a13670544ff93857a32dd9e65003` | the same |
| `pack_readiness.csv` | `bfca1d4d736f60f8f7ed9a25b383ed54b20b18905c8ede8b63e8e0865e2580de` | `96e406f0…` |

What changed:
- **`gold_plan.csv`:** one cell. B1's access text for `the-stack-github-issues` now reads "gated-auto (terms
  accepted 30 Nov 2026)". The tiers, groups and reading costs are unchanged.
- **`gold_coverage.csv`:** no change.
- **`pack_readiness.csv`:** the totals are unchanged (175 packs, none ready, 18 with a BLOCKED gate). In the
  metadata-and-terms gate:
  - the eight Cosmopedia packs lose "B1 attribution: no";
  - `b2-the-stack-v2-dedup` and `b2-stack-edu` lose "item 1 revision: missing in B1";
  - the compiler-IR and documentation packs keep "B1 attribution: unclear", now with B1's reason.

  Every gate stays PENDING or BLOCKED as before.

Tests: 464 passed, 1 failed (`test_intake_matches_merged_supply`, the historical-snapshot test; see the items 1–2 log).

## Merge of `ed00a5b0` (3 Dec)

#98 merged `g1-b2-production-readiness` at `ed00a5b0` (`5f908a18`), which refreshes B2's intake and fixes
`test_intake_matches_merged_supply`. None of the three builders reads the changed files, so they were not run again and
the hashes above stand. Tests: 466 passed, 2 subtests passed (see the items 1–2 log).

## Review findings 1 and 2, and the rule owner's ruling (4 Dec)

patilvijay23's review of `c8ae0bb0` on #98 found that `b2_harm.py` tested a rebuilt profile, not the supplied
cleaner's `clean()` (finding 1), and that `--reference-pack` wrote a final-shaped `gold_harm: PASS` (finding 2). His
PRD-6 contract, merged into the branch at `b922d888` (`a62239ac`), requires one report per tier. kunal2016's answer as
owner of the approved rules keeps DA-C8-002 on for Nemotron-SFT-Math-v4 and transfers the secret rules; item 3 records
it, and item 4's builders were run again on that record.

| File | Blob |
|---|---|
| `b2_harm.py` | `f70515e75a45` |
| `tests/test_b2_harm.py` | `b3c7b0008fcc` |
| `results/prd3-transfers-v1/build_transfers.py` (item 3) | `c2a81bedc847` |
| `build_gold_coverage.py` (docstring only) | `8f5140bd584a` |
| `build_readiness.py` | `cb3d18a5bb63` |
| `readiness_gate.py` (`b922d888`, read only) | `5ef22410a007` |

- **`b2_harm.py`:** acceptance runs the supplied candidate's own `clean()` under the B2 pack's ID, and its result is
  the report's result; a cleaner with no route for the pack is refused, since `clean.py` keeps an unknown pack's
  documents unchanged. The route rebuilt from item 3's record is a diagnostic. `--tier` (R, T or N) is required: R
  takes one `--sample` and `--gold` per `--reference-pack` and passes only if every set passes; T and N run on the
  pack's own gold with authors and two reviewers who are not authors. Every report records the overall gold/harm
  result as PENDING, for the gate to decide from one PASS per approved tier.
- **Tests:** `test_b2_harm.py` has 13 (was 8). New: a candidate whose `clean()` drops every gold document fails with
  its own matching hash; the pinned cleaner, with no B2 route, is refused; tier and reference packs must agree; R over
  two reference packs fails when one does; and `readiness_gate.require_gold_harm_tiers` accepts R+T together and
  blocks R alone, T alone, R twice and an untiered report.
- **Rule owner's ruling:** `build_transfers.py` adds `rule_owner_ruling` and gives Nemotron-SFT-Math-v4
  `math-shared-v1` as is; `build_readiness.py` lists the ruling among each pack's pending items.

| Stage | Wall time (s) | Result |
|---|---:|---|
| onboarding tests after the merge of `b922d888` | 29.02 | 479 passed, 4 subtests passed |
| `test_b2_harm.py` | 2.79 | 13 passed |
| `build_transfers.py` | 0.26 | 175 rows; Nemotron on `math-shared-v1` |
| `build_gold_plan.py` | 0.06 | one cell: Nemotron's route |
| `build_gold_coverage.py` | 0.06 | Nemotron R+N to R+T; T 132 packs, 1,691 documents; N 26 packs, 1,161; 2,852 documents, 58 reviewers (was 3,945, 79) |
| `build_readiness.py` | 0.06 | 175 packs, none ready, 18 with a BLOCKED gate (unchanged); the ruling in each pack's pending items |
| second run of the four builders | 0.27, 0.06, 0.06, 0.05 | the same four hashes |
| onboarding tests, full suite | 26.71 | 484 passed, 4 subtests passed |

| Output | sha256 | Before |
|---|---|---|
| `rule_transfers.csv` | `eae37d033a6539ff61761e709b3ad0698fd36a28b7e41a9c0cb92cba1c4d70f7` | `308b3bb1…` |
| `gold_plan.csv` | `631c4f532fcb18f2c98bd0b5d1eb514e9efdfd1c90d82a660263843f7687a837` | `5246e398…` |
| `gold_coverage.csv` | `c0dec2ffb2e136fdaefa04ed2f3300a7b3de15b348b39a98663dc0590fd784df` | `b9b12600…` |
| `pack_readiness.csv` | `6f85c3c5196d723725c64b1e3335c2f842b3311b0ca26d9f22b446a3d439ec0d` | `bfca1d4d…` |

The first hash line of run 1 failed (the shell did not split the file list); the hashes after run 1 are on the next
lines of `run.txt`. The static speed audit of `b2_harm.py` and its test has no hit; nothing runs on a GPU, so no sync
check applies. Output: `run.txt`, section "Review findings 1 and 2, and the rule owner's ruling (4 Dec)".
