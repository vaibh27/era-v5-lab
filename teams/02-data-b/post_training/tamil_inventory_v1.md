# Tamil post-training inventory v1 (Task 8 / lead 7, Tamil line)

Answers Team 10's Indic ask (#882) for Tamil. Reconciled with merged #1039 (post_training/indic_inventory_v1.csv; the matching rows are lines 3, 17, 18, 20, 24, 31, 44 to 48, 174, 209 and 212) and with Team 10's licence table (teams/10-post-training/licences/licence_table.md). Licences are the Hub tags; where the source data has its own licence, it is added. Row counts were measured on 30 Nov 2026 with the scripts in this folder, at the pinned revisions named in each row. No document text is in this file.

## 1. Instruction data for Tamil

| Source (Hub id @ revision) | What it is | Tamil rows (how counted) | Licence | Who wrote the text; model and terms | Status today |
|---|---|---|---|---|---|
| Aya Dataset (CohereLabs/aya_dataset @ f9ea04583f) | human-written prompt and completion pairs, 65 languages | 14,133 of 202,362 read (7,945 original annotations and 6,188 re-annotations, per #1039); the card says 202,364; the test split has 0 Tamil (ta_counts_purity.py, column language_code) | apache-2.0 | people (crowd-written); the card warns of some mislabelled language rows | TSAI reserves (sft-indic-aya-dataset); my recommendation: use first |
| Aya Collection: Thirukkural and TamilStories (CohereLabs/aya_collection_language_split @ a3af2fde4b) | two Tamil subsets | 3,990 and 1,202 (from #1039; not measured here) | apache-2.0 | templates by fluent speakers over existing data | in sft-indic-aya-collection, "TSAI reserves" |
| Aya Collection: Xlel_wd, IndicSentiment-inst and 19 translated sets (same id and revision) | the rest of the Tamil subsets | 5,114, 1,156 and 4,120,142 (from #1039; not measured here) | apache-2.0 | templates, a benchmark set (IndicSentiment-inst), and machine translation with NLLB-3.3B (CC-BY-NC-4.0, non-commercial) for the 19 translated sets | excluded in #1039 |
| IndicAlign: Dolly_T (ai4bharat/indic-align @ 032b6a9070) | machine-translated Dolly conversations | 15,011 (ta_counts_purity_v3.py, non-empty tam_Taml cells) | cc-by-4.0 tag; the source Dolly is CC-BY-SA-3.0 (share-alike) | human-written Dolly text, translated with IndicTrans2 (MIT); every row also has a romanised copy | allowed (CC-BY-SA, attribution needed), per the licence table; Tamil-script column only |
| IndicAlign: OpenAssistant_T (same id and revision) | machine-translated OpenAssistant conversations | 19,909 (ta_counts_purity_v3.py) | cc-by-4.0 tag; the source oasst1 is apache-2.0 | human-written OpenAssistant text, translated with IndicTrans2 (MIT); romanised copy on every row | "TSAI reserves", per the licence table |
| IndicAlign: WikiHow (same id and revision) | machine-translated how-to articles | 20,313 (ta_counts_purity_v3.py) | cc-by-4.0 tag | human-written wikiHow text, translated with IndicTrans2 (MIT); romanised copy on every row | excluded: flagged in #1039 (wikiHow, DMCA, as in the HellaSwag exclusion of 28 Nov) and covered by the excluded row sft-indic-indic-align |
| IndicAlign: Indic_ShareLlama (same id and revision) | first prompts from a public chat-sharing set, with responses from a model, translated | 21,171 (ta_counts_purity_v3.py) | cc-by-4.0 tag | Llama-2-70B-Chat, under the Llama 2 Community Licence; romanised copy on every row | excluded (Llama, 30 Oct); a re-look is TSAI's call |
| IndicAlign: Wiki_Conv (same id and revision) | short conversations on Wikipedia passages made with a model, translated | 141,435 read; the card says 144k (ta_counts_purity_v3.py) | cc-by-4.0 tag | Llama-2-70B-Chat, under the Llama 2 Community Licence | excluded (Llama, 30 Oct); a re-look is TSAI's call |
| IndicAlign: Wiki_Chat (same id and revision) | long chats simulated between two models | 198,254 rows (#1039, Parquet footers); not read here | cc-by-4.0 tag | model-written: Llama-2-70B-Chat and Mixtral-8x7B (#1039 line 48) | excluded (Llama, 30 Oct); a re-look is TSAI's call |
| IndicAlign: Anudesh (same id and revision) | crowd-written prompts with model responses; no language column | 1,942 of 36,820 rows (ta_counts_purity_v3.py; rule: at least 20 letters and at least 50% Tamil letters). #1039 counts 1,947 by dominant script. The 5-row gap comes from the two rules; the five rows were not identified here, so use 1,947 | cc-by-4.0 tag | people for prompts; Llama-2-70B-Chat for responses, under the Llama 2 Community Licence | excluded (Llama, 30 Oct); a re-look is TSAI's call |
| IndicAlign: IndoWordNet (same id and revision) | word-net based pairs, sorted by language | not measured: the first 300,000 rows are all Hindi, Tamil not reached | cc-by-4.0 tag | automatic | not measured; skip |
| Tamil Alpaca (abhinand/tamil-alpaca @ 9d49f06c40) | Tamil translation of Alpaca-cleaned; a larger version adds a subset of OpenOrca | 51,876 pairs (the card; not read here) | gpl-3.0 | the translator is not stated; the English source is Alpaca, written by text-davinci-003 (as the licence-table row sft-indic-tamil-alpaca-orca records) | the licence table marks the larger sft-indic-tamil-alpaca-orca as excluded; do not use without a TSAI ruling |
| Indic-Instruct-Data v0.1 (ai4bharat/indic-instruct-data-v0.1) | English and Hindi only | none | no Hub tag (read as "mixed") | not applicable | skip |

Rows in IndicAlign are conversations, not single prompt and answer pairs. HHRLHF_T and Toxic_Matrix are safety and toxic-prompt sets and are left out. These counts match #1039: Aya Dataset 14,133, Dolly_T 15,011, OpenAssistant_T 19,909, WikiHow 20,313, Indic_ShareLlama 21,171, Wiki_Conv 141,435 and Tamil Alpaca 51,876.

## 2. RL prompts with checkable answers for Tamil

| Source | Tamil? | Note |
|---|---|---|
| MGSM (juletxara/mgsm, 11 language folders) | no | Tamil is not one of them |
| Global-MMLU (42 language folders) | no | the folder list has Telugu, Bengali, Hindi, Nepali and Sinhala but no Tamil |
| Vishal0407/GSM8K_TAMIL | yes | contains the GSM8K test set, so it is a benchmark (#1039 section 2) |
| CohereLabs/global-mgsm, Tamil split | yes | a benchmark (#1039 section 2) |
| AI4Bharat translations of GSM8K, MATH-500 and JEE | yes | benchmarks (#1039 section 2) |
| Updesh math and tiny-aya reasoning | yes | model-written text (#1039 section 2) |
| Tamil exam multiple-choice set (sft-indic-tamil-tnpsc-exam, 516 questions) | yes | a benchmark: Team 9 found 325 of its 516 questions byte-identical to INCLUDE items (30 Nov); excluded |
| "Beyond Translation: Evaluating Mathematical Reasoning Capabilities of LLMs in Sinhala and Tamil" (arXiv 2602.14517) | yes, written natively by fluent speakers | an evaluation set; release and licence not checked, so not usable until confirmed |
| Person-written Tamil templates in indic_templates.yaml | yes: 2 (ta_appalam_sub, ta_pen_mult), both F1, signed off and set to train | the only Tamil RL source usable now |

Finding: every ready Tamil source with checkable answers is a benchmark or model text, apart from the 2 person-written templates. Tamil RL prompts have to be written.

Tamil coverage by family (rl/indic_prompts_v0.md): the file lists F1, F3, F4 and F6 for Tamil; F5 covers te, hi, kn and mr, not ta. Signed-off Tamil templates today: 2, both F1.

What must be written (by a native Tamil writer, never by a model, per TSAI's rule): three Tamil templates, in PR #1202 (ta_templates_draft.yaml): ta_f1_change (two-step rupees) and ta_f6_minutes (hours and minutes to minutes), which use the mechanics signed off for Hindi (hi_f1_change, hi_f6_minutes), and ta_f6_centimetres (metres and centimetres to centimetres), which has the answer and wrong list of the Marathi mr_f6_metres_cm on main (still eval), with metres 1–9. Only the prompt wording is new; the numbers and the answer check are code. generate.py --check passes on all three (15 items generated, seed 4). Eligibility stays eval until @truesrini, a Team 2 native reader who is not the writer, OKs each template by id.

What must be translated or written for instruction data: nothing, if Aya Dataset gives enough rows. Coding and maths reasoning in Tamil have no usable source and must be written.

## 3. Language purity (as in task 0)

Script share only, for the instruction sources. It was measured on a random sample of up to 1,000 Tamil rows per source (seed 4). A row counts as Tamil script when at least 90% of its letters are Tamil. A row counts as English-heavy when at least 25% of its letters are Latin.

| Source | Sample | At least 90% Tamil script | English-heavy | Too short |
|---|---|---|---|---|
| Aya Dataset | 1,000 | 978 | 6 | 0 |
| IndicAlign: Dolly_T | 1,000 | 996 | 2 | 0 |
| IndicAlign: OpenAssistant_T | 1,000 | 987 | 2 | 0 |
| IndicAlign: Anudesh | 1,000 | 895 | 26 | 0 |
| IndicAlign: WikiHow | 1,000 | 998 | 0 | 0 |
| IndicAlign: Indic_ShareLlama | 1,000 | 991 | 2 | 0 |
| IndicAlign: Wiki_Conv | 1,000 | 999 | 0 | 0 |

The two-model language-ID check of task 0 (b) is not run on these instruction sources. The task 0 result below is for pre-training web text and does not cover any Aya or IndicAlign row. The Anudesh rows were picked by script, so they are Tamil script by construction and not checked as Tamil. For the IndicTrans2 sets the translator fixes the target language, so language ID adds little; their open issue is translationese, which language ID does not measure. The Aya Dataset card warns of mislabelled language rows, so Aya Dataset and Anudesh are the first to run. Whether script share alone is enough for this deliverable is TSAI's decision.

Task 0 result for the three Tamil pre-training packs (18,057 documents; audit/task0_pack_report.csv; method and thresholds in lang_label_check.md section 8 and task0_thresholds.json):

| Pack | Documents | In the claimed language | In another language | English-heavy | Short | Other script | Models split |
|---|---|---|---|---|---|---|---|
| ind-ta-fw2 | 6,824 | 99.59% | 0.00% | 0.32% | 0.00% | 0.09% | 0.00% |
| ind-ta-sangraha-s | 4,372 | 98.95% | 0.00% | 0.14% | 0.87% | 0.00% | 0.05% (2 docs) |
| ind-ta-sangraha-v | 6,861 | 99.71% | 0.00% | 0.19% | 0.00% | 0.10% | 0.00% |

Task 0 used one reading sheet per language: 50 random Tamil rows across the three packs, not 50 per pack (task0_reader_summary.csv, ta, random_read 50). All 50 read as Tamil, and 7 of the 50 (14%) are marked mixed with English.

## 4. Open points for TSAI

1. Is script share alone enough for the purity of the instruction sources, or should the two-model language-ID check be run on Aya Dataset and Anudesh first?
2. Is a GPL-3.0 dataset (Tamil Alpaca) acceptable at all? The recommendation here is no.
3. Romanised Tamil copies exist for every row in Dolly_T, OpenAssistant_T, WikiHow, Indic_ShareLlama and Wiki_Conv. They are left out here because of the 1% romanised cap.

## 5. Commands

The two scripts are in teams/02-data-b/post_training/ and pin the Hub revisions named in section 1 (Aya Dataset f9ea04583f; indic-align 032b6a9070e7f85f1a38e0506419f4590a20455a). Run them from the repository root.

```
pip install datasets
python teams/02-data-b/post_training/ta_counts_purity.py                          # Aya Dataset only (see the note below)
python teams/02-data-b/post_training/ta_counts_purity_v3.py Dolly_T OpenAssistant_T
python teams/02-data-b/post_training/ta_counts_purity_v3.py WikiHow
python teams/02-data-b/post_training/ta_counts_purity_v3.py Indic_ShareLlama Wiki_Conv
python teams/02-data-b/post_training/ta_counts_purity_v3.py Anudesh
```

Note: the first script also has an IndicAlign pass, but it expects a language column and counts 0 on the wide parts (Dolly_T, OpenAssistant_T, WikiHow, Indic_ShareLlama, Wiki_Conv). Use ta_counts_purity_v3.py for every IndicAlign part; only its Aya numbers are used here.

The scripts print counts and shares only and write a CSV of counts. Counts marked "lower bound" in the printed output stopped at 300,000 rows scanned.