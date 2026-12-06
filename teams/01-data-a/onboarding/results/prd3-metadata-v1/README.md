# PRD-3 item 1: B2 metadata and licences reconciled against B1

B2's per-pack metadata checked against B1's source lists, for the four historical metadata gaps, the seven eligible
additions and the licence sources the [evidence index](../README.md) leaves open.
- **B1 now:** B1's lists (#959) as corrected by theschoolofai/era-v5-lab#1263, read from `g1-b2-production-readiness`
  at `2ff9f929` (`supply/new_sources_preliminary.csv`, blob `cc839f9e`).
- **First build:** it read B1 at `7c142847`. Its rows and hash stay in the job log.
`reconciliation.csv` has one row per pack and field that needs a decision; nothing in it is decided. Every value is
copied from its file, and an empty value stays empty.

```bash
python3 -I teams/01-data-a/onboarding/results/prd3-metadata-v1/build_reconciliation.py
```

It reads `cleaning-decisions-v2/pack_cleaning_decisions.csv` and `new-source-prep-v1/metadata.json` (B2),
`supply/new_sources_preliminary.csv` and `supply/b2_candidates.csv` (B1), the older intake copy
`inventory/new_sources_43854e40.csv`, and the decisions in G10's
`teams/10-post-training/licences/licence_table.md`, and matches B1 rows to a pack by hub ID and subset. Output: 26 rows
(28 against B1 at `7c142847`).

Speed and tests: 0.43 s wall time on one laptop, CPU only.
- **Tests:** 484 passed on 4 Dec, after the merge of `g1-b2-production-readiness` at `b922d888`; its intake refresh
  (`ed00a5b0`) fixed `test_intake_matches_merged_supply`. The `7c142847` snapshot is left as it is.
- **Run log:** the log, input pins and output hashes are in
  [jobs/logs/2026-12-03-prd3-items1-2](../../../jobs/logs/2026-12-03-prd3-items1-2/README.md).

The rule applied is TSAI's Lab Rule 1 (28 Nov), as G10's data request
(`teams/10-post-training/docs/data_request_teams1_2_v1.md`) records it: NC, ND and unstated licences are allowed; the
licence and where it was found are recorded, and for model-made data the generator and its licence.

| Item | Rows | Finding | Decides |
|---|---:|---|---|
| metadata gap | 5 | The four historical gaps (`b2-the-stack-v2-dedup`, `b2-stack-edu`, `b2-nemotron-pretraining-code-v1-synthetic`, `b2-proof-pile-2-algebraic-stack-unresolved`) all lack `language`, because each pack mixes programming languages (the last: an unknown notebook kernel). B1 has no language column, so it cannot fill them. The fifth is translated QA, `en` historically and now unresolved | patilvijay23: split by language or route per record; TEJASKUMAR-REDDY-J on policy |
| revision | 0 (2 at `7c142847`) | Closed by theschoolofai/era-v5-lab#1263. B1 now records the revisions B2 pins for `b2-the-stack-v2-dedup` and `b2-stack-edu`; at `7c142847` it left both blank | none |
| attribution | 2 | B1 records attribution as unknown for the Nemotron code and translated-QA subsets (both gated, manual) | G10 and TEJASKUMAR-REDDY-J |
| licence | 10 | No licence on the card, as B1 and B2 both record: four compiler-IR packs, documentation, Wikipedia, arXiv and the two Kaggle/issues packs of starcoder2data-extras, and the issues pack of issues-kaggle-notebooks (the evidence index names only the three Kaggle/issues packs). TSAI's Lab Rule 1 (28 Nov) allows unstated licences once the licence and where it was found are recorded, and both are, so these are records, not open admission decisions | none for admission; their per-file attribution is PRD-3 item 2 |
| licence_source | 1 | `b2-the-stack-github-issues` is recorded three ways: the pinned card (B2), "dataset card at cc9b33d6, section 'Terms of Use for The Stack' (no Hub licence tag)" (B1, corrected by #1263; at `7c142847` it read "dataset card (terms accepted 30 Nov 2026)") and "no Hub tag; gated-auto" (older intake). B1 and B2 now name the same card; only the older intake copy differs. Accepting terms grants access to the data; it is not a licence decision | patilvijay23 with TEJASKUMAR-REDDY-J |
| addition | 8 | All seven additions are in B1's list, outside the B2 pin. B1 ranks OpenCodeReasoning-2 (3), Nemotron-SFT-Math-v4 (8), xLAM (12) and Nemotron-SFT Code and MATH (after access); it does not rank Nemotron-SFT General or PG-19. For OpenCodeReasoning-2, Math-v4, xLAM and PG-19, B1's licence source now names the dataset card at the revision B2 pins, with the D8 note (#941) as a cross-reference (theschoolofai/era-v5-lab#1263); at `7c142847` it cited only the D8 note. B1 now also gives PG-19's rule check: "passes: Apache-2.0 (card at 4d28bd77), human-written public-domain books before 1919, no generator". G10's licence table records decisions for three of them as post-training sets: OpenCodeReasoning-2 "allowed (TSAI admitted, 11 Nov 2026)", Math-v4 "allowed (CC-BY-SA, attribution needed)", and xLAM "allowed (TSAI ruling 29 Nov 2026; …; model licence and release scope stay with TSAI)". xLAM's card says "research purposes only"; the recorded ruling mentions neither that clause nor pretraining use | TSAI to confirm the post-training rulings for B2 (pretraining) use; TEJASKUMAR-REDDY-J for the listing |

Not covered: the remaining 162 packs whose metadata is complete were not re-read against their cards; licences and
terms are compared as recorded, not re-derived.
