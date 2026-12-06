# Data B, Lab 5: evidence list

TSAI's Lab 5 brief for Team 2 (G2, Sat 28 Nov 2026). Due Wed 2 Dec, 7:00 AM IST; 70% of the work by day 3 (Mon 30 Nov).
The Data B lead (`shankarpandala`) keeps this file and updates it as each pull request lands.

**Inputs.** TSAI's corpus-v1 shards of 30 Nov (G1): the 22 Indic train shards of the 21 staged packs, `dataset_version:
corpus-v1`, tokenizer p1536 sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; every downloaded
file matched its manifest sha256. Before 30 Nov the work used TSAI's sample-v0 shards of 16 Nov (18 Indic packs); rows
marked *sample-v0* are from those.

**Status:** *done* = merged on main · *in review* = PR open · *working* = no PR yet · *blocked* = waits for an input.
All statuses as of Wed 2 Dec, 14:15 IST.

## Design tasks from TSAI

| # | Task | Owner | PR or file | Command, log or hash | TSAI's check | Status |
|---|---|---|---|---|---|---|
| 0 | Language truth (a to e, d2) | `keshavamurali`. Readers for (c), #1060: hi `riteshverma` and `mittalutkarsh` (rows 1 to 50), ta `truesrini`, te `oddjoker91`, kn `keshavamurali`, ml `umeshnmenon`, sa `rjvim`, or `nitinranjansharma` | #1061 (done): IndicLID-FTN + GlotLID v4 + stop words, one config; #1012 bn marker words (done); #1178 and #1215 (done): readers' labels, `audit/task0_confusion.csv`, `task0_reader_summary.csv`, `task0_pack_report.csv`, `task0_thresholds.json`, 102 tests | 345,890 docs of 22 packs; the two models agree on 99.9% of judged docs; 49 docs that both models call another language (40 sa, 6 mr, 1 as, 2 outside the label set), ids only in `audit/lang_label_both_say_other_ids.csv`. (c to e) 98.33% of documents in the claimed language (94.71% to 99.91% per pack); the keep/relabel rule against the readers' rows: keep 95.2%, relabel 4 of 4; 47 relabelled, 616 tagged Latin-heavy, none dropped on language alone. (d2) Team 5's `heldout_v1`: all 353 judged Indic docs in their slice's language (#1061); every Heldout document labelled (`task0_heldout_labels.csv`, 3,346 docs) | the confusion tables, the per-pack purity table, the threshold file | done (#1061, #1178, #1215). Sheets of hi, sa and ml are machine-assisted, then reader-checked, and kept out of the line fits. bn, mr and gu: no reader sheet, reported with the tools only and marked "not reader-checked" |
| 1 | How Indic text enters every batch (unit of the share, floor) | `shankarpandala` | #1038 (done); corpus-v1 rerun #1094 (done): `mix/share_unit_v1.md`, `.csv`, `.py` | `share_unit_v1.py --shards-dir <corpus-v1 shards> ...`, 315 s; bytes/token hi 8.47, mr 9.33, ta 10.10, sa 6.15 | `mix/indic_share_v1.md` | done. Proposes a byte split and a supply-capped floor; TSAI decides |
| 2 | What a word costs | `rjvim` | #923 | `python word_cost.py --docs 100000 --out out --ke2`, 1,277 s; `ke2_words_v1.csv` sha256 `10313459…5565` | TSAI approved | done |
| 3 | Stop waste in the Indic path | `shankarpandala` (taken over on 1 Dec: no PR from `ut101295` by the 6 PM ask) | #1157: `waste/indic_path_v1.md`, `.csv`, `.py`, 4 tests | `indic_path_v1.py --shards-dir <corpus-v1 shards> ...`, 27.1 s: 1% content sample (13,220 docs, 7.19M tokens), one core, Data A's production cleaner `b9e78f73`: read 23.2M, hash 137M, clean 1.61M, count 1.71M, tokenize 0.91M tokens/s/core; 0 exact copies in all 1,310,700 corpus-v1 Indic docs; a hash stage before clean pays for itself above 1.18% copies (corpus v1 had 0.29% of documents, #1083); a second clean changes 2 docs (two `ind-mr-sangraha-v` rules, medicines 231 and 254); 533.3B-token figures are extrapolations from `supply/supply_v1.md` | rows, seconds, tokens/s/core per stage on a 1% sample | done (#1157) |
| 4 | Two unit types on bits per byte, 2 seeds | `oddjoker91` | #1152: `mix/telugu-tokenizer-experiments/` | 12 layers, width 384, 71.68M parameters, 100M training targets, 600 held-out Telugu docs, seeds 1010 and 2026: frozen p1536 bpb 0.562284, p1536 with 128 Telugu entries swapped in 0.561342 (0.17% lower: 0.02% and 0.31% per seed, inconclusive); a second run against a 32K Telugu tokenizer at unequal size | bits per byte as in #971 (`metric_v1`), on the same held-out bytes | done (#1152) |
| 8 | Post-training data (Indic) for Team 10 | hi `riyaagrahari`, bn `sourav-dhar`, te `shankarpandala` and `ANkumar-ai`, mr `rjvim`, ta `Dharshanthaigu`, the rest `shankarpandala` | #938, #970, #1004 (done); #1039 te ta kn mr gu ml or pa (+ as) (done); #1094 long documents on corpus v1 (done); ta sources #1201 and ta RL templates #1202 (in review); RL templates: #932 hi F2, F4 (done), #1065 mr mechanics (draft) | #1039 CSV with dataset id, revision and count method per row; `inventory_v1/` fetch and count scripts; `long_docs_v1.py` on corpus v1, 0.06 s: 3,054 native docs of 8k to 32k tokens (42.4M tokens), 317 over 32k; 611 translated | Team 10's `data_request_teams1_2_v1.md` §4 | done (#1039, synced by Team 10 in #1040). te F1 and F6 templates: `shankarpandala` writes the text; mr: Team 10 writes the Marathi fields, then two Data B Marathi readers |

## Tasks

| # | Task | Owner | PR or file | Command, log or hash | TSAI's check | Status |
|---|---|---|---|---|---|---|
| 1 | Dataset list and supply check (Indic, code-adjacent) | `shankarpandala` | #1037: `supply/supply_v1.md`, `.csv`, `.py` | `supply_v1.py --share ../mix/indic_share_v2.csv ...`, 3 s; staged Indic 108.4B tokens; 8% of 20T at 3 reads needs 533.3B: 425.0B short; Sanskrit read a 4th time past 20.9B training tokens at v2's split | Team 1's D1 (#959); TSAI: unique tokens per Indic language; 3 reads (G6, 28 Nov) | done |
| 2 | `share_split.py` on the real Indic shards; the split file for Team 6 | `shankarpandala` | #1038 (interim); #1094: `mix/indic_share_v2.csv` on corpus v1 | `share_split_v2.py --shards-dir <corpus-v1 shards> ...`, 0.02 s; 713,181,479 tokens (75,799,857 translated), 21 of 21 staged packs; hi 1.24, gu 0.83, bn 0.77, mr/ml/or 0.76, kn 0.74, te/ta 0.73, sa 0.68; sums to 8.00 | TSAI, 28 Nov: translated `sangraha-s` inside the 8%, 0.3-point floor, sample-v0 numbers in a separate column | done (#1094) |
| 3 | Romanised cap on the full corpus | `shankarpandala` | #1041: `romanised/cap_shards.py`, `romanised_cap_v3.md`, `romanised_cap_corpus_v1.md`, 18 tests | `cap_shards.py ...` on corpus v1, 483.7 s: 10 of 1,310,700 docs romanised (0.0015%; kn 0.0103% highest), 0 dropped | 1% cap (`romanised_policy_v1.md`) | done |
| 4 | Clean rules, pack_table rows, parquet for new sources | `shankarpandala` | #1037: `supply/new_sources_v1.md` | `supply_v1.py` (task 4 columns): no new source for corpus v1; 6 staged packs have no pack rule | TSAI, 22 Nov: the 38 packs are the corpus-v1 sources | done. TSAI ruling (#1037): the 6 packs pass corpus v1 with the universal rules only, marked "not testable"; before corpus v2 each needs a pack rule or a written reason |
| 5 | ml, or, ta (no shard yet) | `shankarpandala` | #1037: `audit/no_shard_check_v1.md`, `.csv`, `.py` | `no_shard_check_v1.py ...`, 20 s; 94 to 99.5% of docs at least 90% own script; F1 does not cover the 4 packs; `ind-ta-fw2` gold 218, harm PASS. All four packs have corpus-v1 shards now (#1094) | | done. Ruled (#1037): "not testable" for corpus v1 |

## Lead additions

| # | Item | Owner | PR or file | Status |
|---|---|---|---|---|
| 5 | Indic quality score | `sourav-dhar` | #1126: language ID (both models), script share, a small per-language perplexity, cross-doc boilerplate; on the 22 Indic packs of sample v0 it removes 3,145 of 345,890 docs (0.91%; 1.46% of p1536 tokens); the harm test passes on all 19 packs with gold | done. TSAI: the Bengali removals are unread; mark them unreviewed |
| 6 | Transliteration and code-mixing, per language | `shankarpandala` | #1041: `codemix_share_v1.csv` (sample v0), `codemix_share_v2.csv` (corpus v1), `codemix_thresholds_v1.json` (also design 0(e)) | done. Code-mixed 3.09% of tokens on corpus v1 (ml 4.88%, mr 4.61%); no TSAI rule for code-mixed text (Gap) |
| 7 | Indic instruction and reasoning data, 11 languages | `shankarpandala` | #1039 (with #938, #970) | done |

## TSAI requests after the brief

| Item | Owner | PR or file | Command, log or hash | Status |
|---|---|---|---|---|
| Indic languages that corpus v1 lacks, in the scripts p1536 covers (TSAI, 2 Dec; list due 7 PM IST) | `shankarpandala` | #1223: `supply/new_langs_v1.md`, `.py`, `.csv`, `new_langs_v1_pack_table.json`, 12 tests | `new_langs_v1.py --tokenizer <p1536> ...`, 1,609.9 s, Hub metadata and samples only, nothing downloaded: Punjabi 3.68B native + 5.68B translated tokens, Assamese 0.71B + 5.46B, Nepali 11.46B + 5.00B; Maithili, Konkani, Bodo, Manipuri, Dogri under 0.1B each; 29 more FineWeb-2 folders; 58 proposed pack_table rows | done (#1223). Downloads wait for TSAI's approval by name and size |

## Pending items named in the brief

| Item | Status |
|---|---|
| Marathi pack #795 | read: `fw2` #818, `sangraha-v` #868; `gate3_indic.md` updated in #1035 (done) |
| Indic RL template OKs #781 | hi F1, F6 (`riteshverma`) and hi F2, F4 (#932) done. te F1 and F6: `shankarpandala` writes the text (TSAI rule: written by people only). mr: Team 10's 37 Marathi templates are in #1170; their 185 review items had a first Marathi read on saitej123/era-v5-lab#226, and `patilvijay23` takes the second; #1065 closes after that |

## For Team 4 (KE2)

| Request | PR | Status |
|---|---|---|
| R1, R2, R5 | #923 | done |
| R4 names | hi, sa, mr #1013 (`rjvim`); bn #969 (`sourav-dhar`); te #978 (`ANkumar-ai`); ta #1086 (`truesrini`) | #1013 done; mr rows not for training or scoring until a Marathi reader reads them; the ZWJ and ZWNJ that the Wikidata query service dropped are restored in follow-up #1225. #1086 done (TSAI merged 2 Dec); follow-up #1224 (114 same-words pairs, 3 lost ZWNJ). #969: TSAI's point fixed in `1936a2d6`; Data B requested changes on 2 Dec (the 14 Bengali labels with a ZWJ or ZWNJ lost it). #978: TSAI approved; Data B requested changes on 2 Dec (3 militant-leader ids, 22 religious buildings typed `place`, a repeated column, ZWNJ lost on about 6% of rows) |
| R6 misspellings | hi, sa, mr #1013; bn #1042 (`sourav-dhar`) | #1013 done. #1042 approved by TSAI and Data B, merges after #969; not for training until a second Bengali reader checks it. ta: no licensed source chosen yet |
