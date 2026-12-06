# PRD-3 item 3, part A: per-pack rule transfers

For every B2 pack, the cleaning route proposed for it, the rules that route runs, its reference packs, the rules those
reference packs run in the pinned cleaner that the route leaves out, and the rule owner's ruling as it applies to the
pack. `rule_transfers.csv` has one row per pack: the 167 B2 packs and the eight addition packs. Every status is
PENDING; the ruling changes no pinned cleaner and no B2 profile.

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-transfers-v1/build_transfers.py
```

It reads `cleaning-decisions-v2/pack_cleaning_decisions.csv`, `new-source-prep-v1/metadata.json`,
`review-import-v1/review_ledger.json`, the experimental route map in `integration_proposal.py` and the profiles in
`source_profiles.py`. It loads `spec_v1_1/clean.py` in memory after its sha256 pin check (`b9e78f73…`) to read the
rule scopes; the cleaner file is not written.

Speed and tests: 0.26 s wall time on one laptop, CPU only; onboarding tests 484 passed. The run log, pins and output
hash are in [jobs/logs/2026-12-03-prd3-item3](../../../jobs/logs/2026-12-03-prd3-item3/README.md).

## The rule owner's ruling (kunal2016, 3 Dec)

Kunal, owner of the approved rules, answered item 3 on patilvijay23/era-v5-lab#98
([comment](https://github.com/patilvijay23/era-v5-lab/pull/98#issuecomment-7376880353)). Nothing in it changes the
pinned cleaner. `rule_owner_ruling` gives the part that applies to each pack:

| Ruling | Packs |
|---|---:|
| DA-E3-003 and DA-E3-004 transfer to the code-parser packs; trigger counts per route sample for the record, not a gate | 15 |
| DA-E3-003 transfers to the issue, notebook and commit packs (counts for the record); DA-E3-004 needs trigger counts and a two-person read first | 11 |
| DA-E3-004 needs trigger counts and a two-person read first, on the other email-only and experiment routes | 107 |
| beyond the reference intersection, to count on OpenWebMath, FineMath 3+ and InfiWebMath 3+: the fixes DA-A1-005, DA-A6-003, DA-C1-001 and DA-C2-001 (counts are enough), and the drops DA-C3-004, DA-C5-001, DA-C7-002 and DA-D6-001 (counts and a two-person read) | 3 |
| DA-A8-003/004 on the new English packs only if counts show run-together words | 18 |
| DA-C8-002 stays on for Nemotron-SFT-Math-v4 (see below) | 1 |
| none | 20 |

- **Intersection default: agreed.** A route takes only the rules all its references share; anything more is added
  per route, with evidence.
- **DA-C8-002 stays on.** Nemotron-SFT-Math-v4's route is `math-shared-v1` as is, not `source_profiles.py`'s
  `nemotron-sft-math-v4-v1`, whose exclusion of DA-C8-002 is not agreed. Before counting, the sample and decision rule
  are fixed: at least 1,000 seeded rows across all 12 assets; option A (exclude it) if no `problem`-field trigger is
  real lost layout, option B (`problem` only) if any is ([part C](da_c8_002_exception.md)).
- **OpenWebMath's second-pass note:** noted; a single pass is unaffected, so no edit.
- Trigger counts and reads are not run yet; each is evidence for a later transfer, kept apart from the language
  routing proposal (`results/production-readiness/prd3/routing_decision.md`).

## Routes and what each leaves out

| Route | Packs | Reference packs | Phone and address (as recorded) | Reference rules not transferred |
|---|---:|---|---|---|
| `preserve-f1-v2`, email-only | 92 | `cadj-commits` | not covered | none: `cadj-commits` runs only the shared F1 |
| `preserve-f1-v2`, code parser | 15 | `code-cpp`, `code-java`, `code-js-ts`, `code-python` | the code pack's F1, in comments and strings | the code pack's own 11 to 15 rules, including the secret rules DA-E3-003 and DA-E3-004 |
| `preserve-f1-v2`, science | 5 | `sci-finepdfs` | not recorded | 24 `sci-finepdfs` rules, including DA-F1-006 (a quarantine list of nine `sci-finepdfs` document IDs) |
| `email-login-safe-v1` (opt-in experiment) | 17 | `cadj-commits` | not covered | none; secret-rule coverage recorded as pending |
| `markup-prose-login-v1` (opt-in experiment) | 9 | `sci-finepdfs` | prose F1 outside markup; math and unknown code email-only | the same 24 `sci-finepdfs` rules |
| `english-shared-v1` | 18 | `en-dclm`, `en-fineweb-edu`, `en-nemotroncc` | DA-F1-005, the English F1, is transferred | DA-A8-003, DA-A8-004 (`en-nemotroncc` only) |
| `math-shared-v1` | 8 | `math-megamath`, `math-finemath` | not recorded | nine source-specific rules: seven FineMath, two MegaMath |
| none proposed | 11 | | | four packs with incomplete metadata (item 1's gaps) and seven blocked addition packs |

## Findings

- **The recorded transfers match the pinned cleaner.** All 163 recorded rule lists recompute identically with
  `source_profiles.Profile`; the other 12 rows have no rules recorded or are additions.
- **Phone and address:** 109 packs (the 92 email-only and the 17 on the email experiment) run F1 for emails only, as
  recorded. The 9 markup packs run prose F1 outside markup. Of the other 46, the 18 English packs carry DA-F1-005,
  the English F1 that Smita's review of `218737cf` found masks phones and street addresses; for the code-parser,
  science and math routes the coverage is not recorded. Part B measures every route on the same synthetic strings.
- **Secret rules:** the 15 code-parser packs' routes still leave out DA-E3-003 and DA-E3-004, which the rule owner
  has now transferred to them. The 109 email-only packs have no secret rules either, but the reference comparison
  cannot show it, because `cadj-commits` has none; the reviewers' notes in the review ledger record it instead.
- **Source-specific rules** are left out by design: `math-shared-v1` and `english-shared-v1` take only the rules all
  their references share, the default the rule owner agreed.
- **DA-C8-002** was the only rule excluded beyond that intersection, for one pack; the exclusion is not agreed, and the
  rule stays on (the ruling above; [part C](da_c8_002_exception.md)).
- **The 26 experiment packs' ledger votes were cast on `profile_v2`.** Their route has changed since, so those votes
  do not cover it, as `integration_proposal.py` marks.

## Columns

`route_basis` says where the route comes from. `reference_rules_not_transferred` lists each left-out rule with the
reference packs that run it; it compares only with the recorded references. `recompute_check` is "matches" when the
recorded rule IDs equal a fresh `Profile` build. `ledger_votes` and `ledger_final_decision` are quoted from the
review ledger. `rule_owner_ruling` quotes the part of Kunal's 3 Dec answer that applies to the pack, or is empty.
`decides`: Kunal for the rules, Tejaskumar for the privacy route, the cleaner owner for any production scope.

## Not covered

- No document was cleaned; the phone and address coverage is as recorded until part B.
- Where the reference is `cadj-commits`, the table cannot show what the in-38 code packs run beyond F1.
- The fresh reviews at `218737cf` (in `reviews/fresh-218737cf/`) are not merged into the vote columns.
