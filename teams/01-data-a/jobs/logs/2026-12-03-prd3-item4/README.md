# PRD-3 item 4: runs and tests (3 Dec 2026)

Item 4's two builders and the tests of its two tools, run from the repository root on one laptop, CPU only, with
Python 3.12, on branch `g1-b2-prd3-cleaning-quality`. Both builders read committed metadata files only; the tools
were tested on synthetic fixtures, because no B2 gold exists yet.

| File | What it is |
|---|---|
| `onboarding/results/prd3-gold-harm-v1/build_gold_plan.py` | part A: which source groups need gold first, and the reading it costs |
| `onboarding/results/prd3-gold-harm-v1/workflow.md` | part B: the gold and harm workflow and acceptance criteria |
| `onboarding/b2_gold.py`, `onboarding/b2_harm.py` | part C: the gold aggregator and the harm runner |
| `onboarding/results/prd3-readiness-v1/build_readiness.py` | part D: per-pack readiness and blockers |

## Inputs and scripts (git blob IDs)

| File | Blob |
|---|---|
| `onboarding/results/prd3-transfers-v1/rule_transfers.csv` (item 3) | `c51856336571` |
| `onboarding/results/privacy-v2-final/pack_reports.json` | `a73cf8f941e6` |
| `onboarding/results/current/pack_coverage.csv` | `c4cfc7430edb` |
| `onboarding/results/production-readiness/prd6/readiness-baseline.json` | `0e3a499dfa04` |
| `supply/b2_candidates.csv` (B1) | `b37f68135675` |
| `gold/gold_coverage.csv` | `049581c85333` |
| `teams/02-data-b/gold/cadj-commits_gold.csv` | `a1c9cbd60019` |
| `tools/build_gold.py` (imported unchanged) | `c70592f6d959` |
| `harmtest/harm_test.py` (imported unchanged) | `6b80ffaaab5d` |
| `build_gold_plan.py` | `e588024da002` |
| `build_readiness.py` | `d2389a219e5c` |
| `b2_gold.py` | `0f26541957a2` |
| `b2_harm.py` | `cf4bee3857ef` |
| `tests/test_b2_gold.py` | `0d28d459600b` |
| `tests/test_b2_harm.py` | `04ee92254388` |

Paths without `teams/` are under `teams/01-data-a/`.

## Runs

Every command and its output is in `run.txt`.

| Stage | Wall time (s) | Result |
|---|---:|---|
| `build_gold_plan.py` | 0.10 | 42 groups, 175 packs |
| `build_readiness.py` | 0.07 | 175 packs, none ready, 18 with a BLOCKED gate |
| `test_b2_gold.py`, `test_b2_harm.py` | 2.06 | 12 passed |
| onboarding tests | 25.62 | 461 passed, 2 subtests passed |

| Output | sha256 |
|---|---|
| `gold_plan.csv` | `3dfea458c07c6a0a71bc919990ee17ae52b58ec106b54900b3f28ffb586dc02b` |
| `pack_readiness.csv` | `7e4f9e5dc452b1fd2e15bc80e9152fe15ab5b272dc42f6319a7420aea65ec35d` |

A second run of both builders gave the same two hashes. The builders loop over metadata rows (175 packs, 42 groups);
the tools loop over a pack's gold documents and rules. None runs on a GPU, so no sync check applies.

## Tests

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
461 passed, 2 subtests passed in 25.19s
```

Output: `tests.txt`. The 12 tests of the two tools build their own Parquet, label and gold files in a temporary folder;
the builders have no tests of their own, and their outputs are checked by the hashes above.
