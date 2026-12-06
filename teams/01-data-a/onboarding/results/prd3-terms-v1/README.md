# PRD-3 item 2: generator terms and attribution, as recorded

For every B2 source, the licence, the attribution it asks for, the generator model and its terms, and every decision
recorded for it, as B2, B1 and G10's licence table record them. B1 is #959 as corrected by theschoolofai/era-v5-lab#1263,
read from `g1-b2-production-readiness` at `2ff9f929` (`supply/new_sources_preliminary.csv`, blob `cc839f9e`). The first
build read B1 at `7c142847`; its hash stays in the job log. `terms_attribution.csv` has one row per source and
(generator claim, licence) group of its packs: 37 rows covering all 167 B2 packs and the eight packs of the seven
additions. Every row's status is PENDING: no approval is inferred, and a decision recorded for another subset or for a
post-training set is quoted with its set ID, not applied.

```bash
python3 -I teams/01-data-a/onboarding/results/prd3-terms-v1/build_terms.py
```

It reads `cleaning-decisions-v2/pack_cleaning_decisions.csv` and `new-source-prep-v1/metadata.json` (B2),
`supply/new_sources_preliminary.csv` (B1, matched to packs by hub ID and subset) and
`teams/10-post-training/licences/licence_table.md` (G10), with the readers of `../prd3-metadata-v1/build_reconciliation.py`.

Speed and tests: 0.05 s wall time on one laptop, CPU only.
- **Tests:** 484 passed on 4 Dec, after the merge of `g1-b2-production-readiness` at `b922d888`; its intake refresh
  (`ed00a5b0`) fixed `test_intake_matches_merged_supply`.
- **Run log:** the log, input pins and output hashes are in
  [jobs/logs/2026-12-03-prd3-items1-2](../../../jobs/logs/2026-12-03-prd3-items1-2/README.md).

## The rules, as the repository records them

- **TSAI's Lab Rule 1 (28 Nov):** NC, ND and unstated licences are allowed; record the licence and where it was found,
  and for model-made data the generator model and its licence terms (`teams/10-post-training/docs/data_request_teams1_2_v1.md`).
- **Team 10's generator rule (3 Nov):** no text written by closed or Llama models. Applying it is Team 10's and TSAI's
  call (`teams/01-data-a/data_kinds/lead8_missing_kinds_v1.md`).
- **TSAI, 30 Oct (G10 chat, recorded in the licence table):** CC BY-SA data is allowed with attribution when a
  permissive model made it.
- **Where attribution goes:** G10's decisions place it "in the public model card and training datasheet".

## What the matrix shows

| | Rows | Packs |
|---|---:|---:|
| Not model-made (the claim starts with "none") | 26 | 134 |
| A generator is named | 9 | 22 |
| Model-made, generator not named on the card | 2 | 19 |

- **Generator not named:** OpenCoder's annealing corpus (18 synthetic packs; B1: "unstated generator is excluded by the
  rule") and MegaMath (the refining model; B1: "excluded if the refining model is Llama or closed"). Under the generator
  rule these cannot be shown to pass until the model is known.
- **Generators named:** Cosmopedia and SmolLM (Mixtral-8x7B-Instruct, Apache-2.0), Nemotron-CC-Math (Phi-4, MIT; the card
  says models trained on it may carry Phi-4 terms; B1: "TSAI decides"), Nemotron-CC-v2's synthetic part (Mistral-Nemo-12B,
  Qwen3-30B-A3B), Nemotron-Pretraining-Code (Mixtral-8x22B), and the additions: OpenCodeReasoning-2 (DeepSeek-R1, QwQ),
  Nemotron-SFT-Math-v4 (DeepSeek-V4-Pro), xLAM (DeepSeek-V2-Chat, Mixtral-8x22B) and Nemotron-Pretraining-SFT
  (DeepSeek, Qwen, Mixtral and others; B1: "Nemotron 340B part needs the generator check").
- **Attribution B1 marks unknown or unclear:**
  - **Unknown:** the NVIDIA-licensed Nemotron-CC-v2 (all six packs) and Nemotron code.
  - **Unclear:** five starcoder2data-extras packs (the four compiler-IR packs and documentation). B1 now gives the
    reason: the card at `1ba0d4f3` has no licence section or Hub tag, and the rows carry no per-file licence, so the
    licence owner is to rule.
  - **Corrected by theschoolofai/era-v5-lab#1263:** Cosmopedia, marked "no" at `7c142847` although its licence is
    Apache-2.0, now reads "yes (Apache-2.0 notice)". PG-19's rule check, blank in B1 at `7c142847`, now reads
    "passes".
- **Card terms beyond the licence:** B2 records them only for the additions. xLAM's card says "research purposes only in
  support of an academic paper"; Nemotron-Pretraining-SFT's card says a model trained on it may be subject to the Qwen
  and DeepSeek licence agreements. For the 167 B2 packs, B2's terms review is still PENDING; B1's rule check records the
  same Qwen and DeepSeek clause for Nemotron-CC-v2 and Nemotron code, and B2's licence for Nemotron-CC-Math flags Phi-4
  obligations.
- **Recorded decisions:** 10 of the 37 rows have a row in G10's table for their hub ID. Three are post-training rulings
  for the additions (OpenCodeReasoning-2, TSAI 11 Nov; Nemotron-SFT-Math-v4, CC BY-SA with attribution; xLAM, TSAI
  29 Nov). The other seven (five starcoder2data-extras rows, issues-kaggle-notebooks and FineMath) quote G10's Stage 0
  decisions for the current mix's sets from the same repositories (`cadj-stackexchange`, `cadj-notebooks`,
  `math-finemath`), each "TSAI reserves". None is a decision on a B2 pack.

## Columns

`licence_family` and `generator_named` are read off the recorded text as a guide; they decide nothing.
`card_terms` is the terms text B2 recorded (the additions) or B2's own terms status. `b1_g10_rule_check` and
`g10_table_decisions` are quoted. A B1 cell reads "not listed" when no B1 row matches the packs, and "blank in B1" when
the matching rows leave it empty.

## Not covered

- No card was read again: every value comes from the committed files above.
- The NVIDIA agreements are gated. B1 records attribution under them as unknown for Nemotron-CC-v2 and Nemotron code,
  and neither B2 nor B1 records what attribution the agreements ask for.
- Who writes the attribution text, and the datasheet format, are G10's to set.
