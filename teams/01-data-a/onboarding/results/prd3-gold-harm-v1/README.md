# PRD-3 item 4: gold and harm for B2

No B2 pack has gold. Every one of the 167 B2 packs records `gold_harm_status` NOT_TESTABLE, and so do the eight
addition packs. `harm_test.py` reports an empty gold set as NOT TESTABLE, and the production stage of the readiness
gate (`contracts/readiness-gate.md`) needs a `gold_harm` PASS for every pack, with no waivers. This folder maps the gold
that already exists onto the B2 packs, proposes how to fill the gaps, and provides the workflow and tools. Nothing is
decided here: every tier, size and option is a proposal for patilvijay23 and TSAI.

## Existing gold mapped to the B2 packs

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-gold-harm-v1/build_gold_coverage.py
```

Speed and tests: 0.10 s wall time on one laptop, CPU only; the tools' 16 tests pass, and the onboarding suite passes
465. The run log, pins and output hash are in
[jobs/logs/2026-12-03-prd3-item4-coverage](../../../jobs/logs/2026-12-03-prd3-item4-coverage/README.md).

`gold_coverage.csv` has one row per pack (175). For each pack it gives the gold sets of its route's reference packs,
main's result for each rule of the route on that gold (`spec_v1_1/results/cleaner/harm_2026_11_23/reports.json`: every
rule alone on every in-mix pack, for cleaner `d275556e`), the B2 guard rules the pinned cleaner does not have, the
pack's class and tier, the pilot change rate and the reading the tier needs.

| Class | Packs | Tier |
|---|---:|---|
| unchanged transfer: pinned rules applied as they are; every one passes alone on its reference gold | 138 | 132 R+T; 6 blocked (manual-gated Nemotron-CC-v2) |
| new profile: B2 code the pinned cleaner does not have (the markup and email experiments) | 26 | R+N |
| modified rules: a rule left out by exception | 0 | R+N |
| no route | 11 | blocked |

Nemotron-SFT-Math-v4 was the one pack with modified rules. The rule owner keeps DA-C8-002 on for it (kunal2016 on #98,
3 Dec; item 3's `rule_transfers.csv`), so it is now an unchanged transfer on `math-shared-v1`, R+T, until the 1,000-row
seeded count chooses option A or B.

- **R (regression):** the route runs on its reference packs' existing gold; no reading. It is also the first test of
  the B2 guards (NFC, blank drop, URL passwords), which no gold has tested yet.
- **T (targeted):** for unchanged transfers, the documents the route changes in a fresh 500-document sample (50 at
  most per pack), mixed with 20 unchanged controls per source group, read blind.
- **N (new gold):** only for new or modified cleaning behaviour, one pooled set per route, to 200 gold.

| Reading | Documents | Reviews (two per document) | Reviewers, at most 100 reviews each |
|---|---:|---:|---:|
| T: 132 packs in 27 groups | 1,691 | 3,382 | 34 |
| N: email-login (17 packs, 710 documents), markup (9, 451) | 1,161 | 2,322 | 24 |
| **Total** | **2,852** | **5,704** | **58** |

Before the ruling, Nemotron was N (1,163 documents at the math references' yield), for 3,945 documents and 79
reviewers in all. T sizes come from each pack's pilot change rate (Dolma and Nemotron-SFT-Math-v4 have none and take the
cap). N sizes use the reference packs' gold yield, or Data A's median yield (28%) for `cadj-commits`, whose yield is not
recorded. 31 of the T packs are model-made text (Cosmopedia, SmolLM, Nemotron-CC-Math, OpenCoder annealing,
Nemotron-SFT-Math-v4); their rows say so, in case the owners want new gold there instead.

## The strategy for TSAI

[gold_strategy_proposal.md](gold_strategy_proposal.md) sets out the existing gold, the three tiers, the reading and
reviewer totals, and six decisions for TSAI, for patilvijay23 to take forward. No volunteer is asked before TSAI
approves.

## The workflow

[workflow.md](workflow.md): roles (authors never read their own route; two blind readers, at most 100 reviews each;
two reviewers who are not authors), the three tiers, ten steps from approval to the gate check, where B2 labels and
gold go, the acceptance criteria per pack, and the commands.

## The tools

- `onboarding/b2_harm.py`: runs the candidate cleaner's own `clean()` under the B2 pack's ID on gold, through
  `harmtest/harm_test.py`'s `run_rule`, `_result` and limit, unchanged, and writes one tier's `gold_harm` report for
  the gate (`tier` R, T or N): counts, IDs and hashes only. R covers every reference pack's existing gold in one report
  and passes only if each set passes; T and N run on the pack's own gold. It refuses a cleaner with no route for the
  pack. The route rebuilt from item 3's record, rule by rule, is a diagnostic that decides nothing (patilvijay23's
  findings 1 and 2 on #98).
- `onboarding/b2_reading_list.py`: T's reading list, the changed documents and the controls of a sample, shuffled, by
  ID only.
- `onboarding/b2_gold.py`: builds `<pack_id>_gold.csv` and a coverage file from the B2 label files by calling
  `tools/build_gold.py`'s `build_gold` unchanged.
- Tests on synthetic fixtures: `tests/test_b2_gold.py` (5), `tests/test_b2_harm.py` (13) and
  `tests/test_b2_reading_list.py` (3). No B2 gold exists yet, so none of the tools has run on real data.

## The upper bound: new gold for every pack

`gold_plan.csv` (`build_gold_plan.py`) groups the packs by source, route and reference, in three tiers by whether
their routes changed sampled text and whether they are blocked, and prices new gold for all of them. With each pack's
own gold that is at least 37,947 documents read twice, and at least 18,347 with one pooled set per group, before the
109 packs whose reference (`cadj-commits`) records no yield. The coverage matrix above replaces it as the proposal;
it stays as the comparison.

## Decisions this needs

The six decisions for TSAI are listed in the proposal. Besides those:

| Question | Who |
|---|---|
| What is `cadj-commits`' gold yield? | Data B, who own its gold |
| Who reads, within the 100-review limit, and who reviews? | patilvijay23 |

## Not covered

- Main's per-rule results are for cleaner `d275556e`; the current pin `b9e78f73` (#948) changed DA-A5-002 and a B4
  rule, so the R rerun on the current pin is the check.
- Pilot change rates come from bounded historical pilots (64 rows per pack in most cases), not representative samples.
- The 500-document reference packs are the Week 1 diagnosis packs and are not in the repository; each B2 sample has to
  be rebuilt from the Hub with the command its evidence records.
