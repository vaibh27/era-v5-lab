# KE2 R4 and R6 for Hindi, Sanskrit and Marathi (ke2_names_hi_sa_mr_v1, ke2_misspell_hi_sa_mr_v1)

Data B, Lab 5. Reply to KE2's (Team 4) design task 00 request: R4 (names with Indic and Latin spellings) and R6 (misspellings), for hi, sa and mr. Telugu R4 is in `ke2_names_te_v1.md` (#978). R1/R5 are in `ke2_words_v1.md` (#923).

## How these were checked (read this first)

- **Model-prepared.** Both files were drafted and pre-checked by a model (Claude), using pattern rulings given by Rajiv (RajivSeelam), and then **spot-checked by Rajiv** on a random 60-row sample (20 per language: 8 names, 8 misspellings, 4 real-word pairs). Every row Rajiv fixed was corrected in the file.
- **Hindi:** reviewed by Rajiv (rulings + spot check, 20 of 20 ok after fixes).
- **Sanskrit:** reviewed by Rajiv as a medium-expert reader (rulings + spot check, 20 of 20 ok after fixes).
- **Marathi:** model-checked, partial review by Rajiv. **Still needs a Marathi reader** before anyone relies on it.
- Every row has a `reader` column that says this per row. All mr rows say `unreviewed: needs Marathi reader (19 rows spot-checked)`.
- Column `checked` (names) and `spot_checked` (misspellings) say which rows were in a checked sample.
- **Validator:** `ke2_validate.py` runs 35 checks over every row of both files and this md, and exits 1 if any fails (see "Validate" below).

## Files

| file | rows | sha256 |
|---|---:|---|
| `ke2_names_hi_sa_mr_v1.csv` | 14,324 | `5169b6393d790e24713a0fe48616856f3e2ba0bfe3cb69573de3305fb542d45d` |
| `ke2_misspell_hi_sa_mr_v1.csv` | 489 | `3101c27249021fbae32fa2d6ed58ac79629de4c39ae6b410ab510d5b3f40e11b` |
| `ke2_names_hi_sa_mr_v1_dropped.tsv` | 1,977 | `13d2a8e988fe7c3b481387754a79ef5a9975142f6ceab8f6d17a32638f5d1bd4` |
| `ke2_wd_place_p31.tsv` | 3,094 | `78285f19ffc22d5d046d3daedb74188304ea0dea7ccd5212c1777246bb33ba58` |
| `ke2_hi_sa_mr_wd_label.tsv` | 14,238 | `0d5016cecdd267e07ebb61c70864f5fd7264f11dfa45a7fda8446dbbaff4ac94` |

Scripts: `ke2_validate.py` (checks), `ke2_hi_sa_mr_fix.py` (the review cleanup), `ke2_misspell.py` (R6 candidate generator), `ke2_hi_sa_mr_joiners.py` (puts back the ZWNJ/ZWJ, #1225; tests in `test_ke2_hi_sa_mr_joiners.py`).

## Validate

```
python3 teams/02-data-b/mix/ke2_validate.py teams/02-data-b/mix
```

Standard library only, about 20 s. The last lines must read `checks failed: 0 of 35`.

## Rebuild: what can and cannot be rerun

The two CSVs are **model-prepared and hand-edited**. They were drafted in a Google Sheet from Wikidata queries and the #923 word counts, then reader fixes were typed in by hand. **They cannot be rebuilt end to end by one script.** What can be rerun:

- `ke2_misspell.py`: the R6 candidate generator (needs `out/word_freq_<lang>.csv` from #923's `word_cost.py`). Command used: `python ke2_misspell.py --out out --n 700 --langs hi,sa,mr` (ratio 20, min-wrong 3, min-right 200 are the defaults), then Rajiv's pattern rulings below were applied by hand.
- `ke2_hi_sa_mr_fix.py`: the cleanup made after the #1013 reviews. Input is the names CSV of commit 4cb4c8c1 and `ke2_wd_place_p31.tsv`. Command: `python3 ke2_hi_sa_mr_fix.py OLD.csv ke2_wd_place_p31.tsv ke2_names_hi_sa_mr_v1.csv ke2_names_hi_sa_mr_v1_dropped.tsv` (about 20 s).
- `ke2_hi_sa_mr_joiners.py`: puts back the ZWNJ/ZWJ (step 8 below). `fetch` reads the labels from Wikidata into `ke2_hi_sa_mr_wd_label.tsv` (needs the network, about 10 minutes); `restore` runs offline from that file: `python3 ke2_hi_sa_mr_joiners.py restore ke2_names_hi_sa_mr_v1.csv ke2_hi_sa_mr_wd_label.tsv ke2_names_hi_sa_mr_v1.csv`. Tests (no network): `python3 test_ke2_hi_sa_mr_joiners.py`.
- `ke2_validate.py`: the checks above.

## R4 names: `ke2_names_hi_sa_mr_v1.csv`

Same layout as the Telugu file, plus four columns.

| Column | Meaning |
|---|---|
| name_deva | the name in Devanagari, NFC; ZWNJ (U+200C) and ZWJ (U+200D) as in the item's own Wikidata label (#1225) |
| name_latin | the same name in Latin script |
| lang | `hi`, `sa` or `mr` |
| kind | `person` or `place` |
| source | `wikidata` |
| source_id | Wikidata Q-id |
| licence | `CC0-1.0` (Wikidata) |
| form | `main` (the well-known form), `latin_variant` or `deva_variant` (an extra common spelling of the same item, same Q-id) |
| checked | `sample` = in the 60-row checked sample per language; `+spot` = also in Rajiv's spot check; `rule` = kept by the rules only |
| wd_class | place rows only: the Wikidata "instance of" (P31) class used for the place check |
| reader | who read the row (see top). mr: `unreviewed: needs Marathi reader (19 rows spot-checked)` |

| lang | main pairs | people | places | latin variants | deva variants |
|---|---:|---:|---:|---:|---:|
| hi | 6,606 | 5,250 | 1,356 | 38 | 2 |
| sa | 1,816 | 1,174 | 642 | 26 | 0 |
| mr | 5,816 | 5,202 | 614 | 19 | 1 |

How it was built (Wikidata Query Service, 29 Nov 2026; Wikidata changes, so a rerun can differ a little):

1. People: Indian citizens (P27 = Q668) with an English label and a Hindi label (hi), or with a Marathi Wikipedia article (mr); for sa, people with a Sanskrit Wikipedia article. Each query had `LIMIT 6000` and no `ORDER BY`, and the hi people query returned exactly 6,000 rows, so hi people are an arbitrary subset of the far more than 6,000 Indian people with a Hindi label, not the best-known ones (see "Coverage and known biases"). Places: hi in the Hindi-belt states (UP, Bihar, MP, Rajasthan, Haryana, Uttarakhand, Jharkhand, Chhattisgarh, HP, Delhi); mr in Maharashtra; sa places with a Sanskrit Wikipedia article and coordinates in India.
2. Cleaning: strip a trailing "(...)", NFC, Devanagari label only Devanagari letters/marks/space/./- (and ZWNJ/ZWJ since step 8), Latin label only Latin letters/space/.'-; dedupe. The query service drops ZWNJ and ZWJ from labels, so the names had none until step 8. Constituency labels cut to the place name; place rows dropped when the English has a generic word the Devanagari does not spell (district, temple, river, university, ...); sa places ending in a Sanskrit geographic word dropped.
3. Checked sample: 30 people + 30 places per language at random. Wrong pairs were corrected using the Wikidata description, or dropped (hi 7, sa 9, mr 2 dropped).
4. Dropped: pairs whose Latin and Devanagari lengths differ a lot (ratio outside 0.6 to 2.6) and were not checked: hi 163, sa 111, mr 145.
5. Place rows whose Latin still has an English word the Devanagari only translates (Sanctuary, Wildlife, Reservoir, Island, Institute, Taluka, ...) are dropped: hi 3, sa 2, mr 28 (same rule as the Telugu file).
6. English-variant rule (Rajiv): the main row keeps the well-known spelling; common variants (Deo/Dev, v/w, J/Y, sh/s, ee/i, oo/u, aa/a, final -a, th/t, dh/d) are extra rows.
7. **Review cleanup (30 Nov, after the Data B and TSAI reviews), `ke2_hi_sa_mr_fix.py`.** Every dropped row is listed with its reason and its old line number in `ke2_names_hi_sa_mr_v1_dropped.tsv`:
   - `not_a_place`: place rows whose Wikidata P31 class is not a place (architecture styles, statues, courts, dioceses, societies, "culture/history/geography of ...", battles, post offices, companies, schools, languages, festivals, power stations, ...), or with no P31. The class of every place item is in `ke2_wd_place_p31.tsv`; kept place rows carry it in `wd_class`.
   - `crime_or_victim`: crime-event rows (murder, massacre, kidnapping, "case"/प्रकरण/मामला/हत्याकांड), people whose English Wikidata description says they were a crime victim, and people known mainly for a crime (description says terrorist, gangster, convicted of ..., assassin, rapist, serial killer or mafia: 24 items; politicians and others only accused are kept). Old line 6859 (Q116687309) is one of these.
   - `regnal_number`: a Devanagari digit or ordinal and the Latin Roman numeral disagree, or only one side has one (old lines 7696, 8039, 8080 to 8085, 8087, 7943, ...).
   - `extra_of_text`: person rows whose Latin adds "of ..." text the Devanagari lacks (all 33 such rows; 8 of them were already dropped as `regnal_number`).
   - `not_word_aligned`: every Latin word must line up, in order, with a Devanagari word (a consonant-skeleton match; initials must match initials; one word may match two or three joined words only at similarity 0.9 or more, so a dropped title such as Baba, Dr. or Swami is caught). Rows where the Latin adds or drops a name, expands initials, swaps the order, or translates a word are dropped. This covers the ratio-band rows (old 1818, 3627, 6508) and the latin_variant rows that drop words (old 23, 7447, 7466). A random 45-row sample of these drops had about 2 to 3 pairs that were fine; we drop them anyway.
   - `duplicate`: same pair twice after the whitespace fix.
   - `not_a_place:man-made structure (...)` (30 Nov, TSAI re-review): place rows whose Wikidata class is a road, street, dam, barrage, museum, building, mausoleum, monument, tower, palace, stepwell, station, airport, venue, observatory, garden or official residence. The class list is `STRUCTURE_CLASSES` in `ke2_validate.py` (one exception: Shivgad, a hill fort that Wikidata labels "built structure"), and the validator checks that no kept place row has one of these classes.
   - `reader_review_3` (30 Nov, TSAI re-review): 12 rows whose Latin adds a word the Devanagari does not have (Brian David Josephson, Jaya Rudravarman III, Malladihalli Sri Raghavendra Swamiji, Po Saktiray Daputih, Jean-Baptiste de Lamarck, Alexei Abrikosov (here the Devanagari adds an initial), Vyasatirtha / व्यासरायः (a different name), Ch. Birender Singh, Pu Zoramthanga, Rajkumari Dubey). Found by checking that every Latin word's consonants appear in the Devanagari; the list is `ADDED_WORD` in `ke2_validate.py`, and the validator checks these rows are gone.
   - **Drop log and personal data:** for every `crime_or_victim` row, `ke2_names_hi_sa_mr_v1_dropped.tsv` keeps only the line number, reason, language, kind and Wikidata id. The `name_deva` and `name_latin` cells are empty, and the validator checks this.
   - `reader_review_2`: a second, reader-style read of the whole file after the first cleanup (every place row with an uncommon class, the person rows that the checks pass only narrowly, every Devanagari name with a stray space or dot). Rows dropped by hand, each with its reason in the drop log: translated words the word check let through (Agra Province, Bhander/Kaas Plateau, New Delhi, Mahim/Thane/Malad Creek, Bhimbetka rock shelters, Jammu and Kashmir, Gwalior Rural), different names or people (जालौर / Ajmer, टीना मुनीम / Tina Ambani, सुनीता / Surita Narain, ...), an added or missing title or name part (Baba Gurdit Singh, Dr. Rajasekhar, Swami Muktananda, Jiddu / जे., ...) and 4 garbled Hindi labels. 14 Devanagari fixes (stray spaces किन् नर → किन्नर, अमृतानन् दमयी → अमृतानन्दमयी, कर् हाड → कऱ्हाड; typos गरु → गुरु, ज्योतिर्लिग → ज्योतिर्लिंग, कारण → शरण; " ." spacing in initials) and 5 Latin fixes (Kohoj → Kohojgad, Suamargad → Sumargad, initials spacing). The table is `REVIEW2` in `ke2_hi_sa_mr_fix.py`.
   - Latin tidying (all rows): a lowercase word is capitalised (Navya nair → Navya Nair, Sawai madhopur → Sawai Madhopur; particles de, da, van, von, bin, al, ki, ka stay lowercase) and a space is put after the dot of an initial (I.V.Chalapati Rao → I. V. Chalapati Rao).
   - Text fixes kept in place: double and edge spaces collapsed (old 293, 620, 13705, ...); a danda or ० used as the dot of an initial replaced by `.` (17 rows).
   - 16 rows that had been in the checked sample were dropped by these rules (mostly latin_variant rows like "Lal Ded" and "P. B. Pandit" that are other names, not other spellings, and the 2 rows of a crime victim).

| reason | hi | sa | mr | all |
|---|---:|---:|---:|---:|
| reader_review_2 | 27 | 18 | 31 | 76 |
| not_a_place | 223 | 50 | 92 | 365 |
| crime_or_victim | 28 | 5 | 13 | 46 |
| regnal_number | 4 | 32 | 1 | 37 |
| extra_of_text | 4 | 19 | 2 | 25 |
| not_word_aligned | 487 | 306 | 621 | 1414 |
| duplicate | 1 | 0 | 1 | 2 |
| **total** | 774 | 430 | 761 | **1977** |

8. **Joiners restored (4 Dec 2026, #1225), `ke2_hi_sa_mr_joiners.py`.** The query service of step 1 drops ZWNJ (U+200C) and ZWJ (U+200D), so no name had them. The label of every kept (Q-id, lang) pair was read again with the Wikidata API (wbgetentities, 4 Dec 2026) and saved as `ke2_hi_sa_mr_wd_label.tsv` (14,238 pairs, all with a label). Each label was cleaned as in step 2. Where the cleaned label equals `name_deva` once its joiners are taken out, `name_deva` now has the label's joiners; for a constituency label cut to the place name, only the joiners inside the kept words. Nothing else changed: every new `name_deva` equals the old one without its joiners, and the other columns are the same. Row counts are unchanged.

| lang | rows restored | rows with a ZWJ | rows with a ZWNJ | label differs in other ways (left as is) |
|---|---:|---:|---:|---:|
| hi | 14 | 14 | 0 | 27 |
| sa | 5 | 4 | 2 | 2 |
| mr | 7 | 5 | 2 | 10 |

   - The 39 rows in the last column are reader fixes from steps 3 and 7 (typos, stray spaces, other names), a few Wikidata edits made since 29 Nov, and 2 mr labels that end in a left-to-right mark (U+200E). None of these 39 labels has a joiner, so no row is still missing one.
   - Most restored joiners follow a virama: a half form (ZWJ) or a visible virama (ZWNJ). The mr अ + ZWJ + ॅ rows are the usual way to write ॲ. In 5 rows the label has a joiner with no virama before it, and it is kept as Wikidata has it: names CSV line 296 (2 of 3), 8392 (a ZWNJ before the first letter), 8538, 8580 and 8701. A reader may want these dropped.
   - The validator allows ZWNJ and ZWJ in `name_deva` (written as escapes in the code). Its length-ratio check does not count them. Its crime-word check removes them before matching.

Limits: Sanskrit labels often carry case endings or Sanskritised forms of modern names; Latin spellings follow Wikidata's English labels (often the official spelling, not a transliteration). Outside the checked samples, rows are rule-filtered only.

**Personal data.** Only names and Wikidata Q-ids, no other personal data. For hi, people only needed a Hindi label on Wikidata (no Wikipedia article required), so some are less well known; all 9,583 person items were screened on their English Wikidata description (29 Nov 2026) and crime victims (3 items) and people known mainly for a crime (24 items) dropped. Crime-event rows that name a person are dropped (see `crime_or_victim`). The drop log keeps no name text for any of these rows, only the Wikidata id and the reason.

## R6 misspellings: `ke2_misspell_hi_sa_mr_v1.csv`

| Column | Meaning |
|---|---|
| wrong, right | the misspelt form and the standard form |
| lang | `hi`, `sa`, `mr` |
| kind | `misspelling`, or `real_word_confusion` when both forms are real words (for example पीता/पिता, केबल/केवल) |
| pattern | vowel_length, nukta, sibilant (श/ष/स), halant, ba_va, na_nna, ri |
| wrong_count, right_count | counts in FineWeb-2 public text (hi and mr: first 100k docs; sa: all 21,453 docs of its public split; same counts as #923) |
| source, licence | `fw2-public word counts (#923)`, `ODC-By-1.0` |
| spot_checked | `y` if in Rajiv's spot check |
| reader | who read the row (see top). mr: `unreviewed: needs Marathi reader (19 rows spot-checked)` |

| lang | misspelling | real_word_confusion |
|---|---:|---:|
| hi | 117 | 41 |
| sa | 127 | 33 |
| mr | 115 | 56 |

Rows per pattern (not capped evenly; see below):

| lang | pattern | rows |
|---|---|---:|
| hi | ba_va | 25 |
| hi | halant | 20 |
| hi | na_nna | 4 |
| hi | nukta | 28 |
| hi | sibilant | 30 |
| hi | vowel_length | 51 |
| sa | ba_va | 20 |
| sa | halant | 41 |
| sa | na_nna | 9 |
| sa | nukta | 4 |
| sa | sibilant | 22 |
| sa | vowel_length | 64 |
| mr | ba_va | 26 |
| mr | halant | 19 |
| mr | na_nna | 36 |
| mr | nukta | 22 |
| mr | ri | 1 |
| mr | sibilant | 28 |
| mr | vowel_length | 39 |

How it was built: `ke2_misspell.py` (rule-based edit candidates where the "right" form is much more frequent), 700 candidates per language, then filtered by Rajiv's pattern rulings:

- Pairs where both forms are accepted spellings of the same word are dropped (missing nukta in hi, ँ/ं in hi and sa, ॉ loanwords like बॉलिवुड/बॉलीवुड, tatsama final halant like महान्/जगत्).
- Kept: stray or wrongly added nukta (फ़िर, इलाज़), ई-for-इ in loanwords (मोबाईल), ब/व (जबाब), halant on a non-Sanskrit word (तहत्).
- Pairs of two different real words are kept but tagged `real_word_confusion`; sa valid inflection pairs (भवती/भवति) are tagged the same way.
- sa: standalone stem forms used as words (पत्नि, विष्णू, योगि) count as misspellings.
- mr: ण-for-न and final short -u/-i (चालु for चालू) are kept as misspellings (standard Marathi spelling); pairs where both are words (वाहणे/वाहने, and राहु/संधि/जाति, which are also words) are `real_word_confusion`; names that collide (वरूण) are dropped.
- Second read (30 Nov) of all rows: 6 rows whose "wrong" form is itself a word are now `real_word_confusion` (hi बाले, sa शर्वेण, mr अस्त, क्रू, ब्रीच, शिटी); 3 rows dropped: hi पर्त/परत (both are accepted spellings) and hi and mr दोशी/दोषी (दोशी is a common surname, like वरूण). The validator checks these rulings.
- At most 2 rows per "right" word. The generator caps each pattern at 30% of the 700 candidates; after the rulings the per-pattern counts are uneven (table above). An earlier version of this note said "36 per pattern"; that was wrong.

## Coverage and known biases (for KE2 users)

What the lists over- and under-represent, so KE2 can read scores on them correctly. Gender and sitelinks are from Wikidata (P21, sitelink count), 29 Nov 2026.

| | hi | sa | mr |
|---|---|---|---|
| people (Q-ids) | 5,250 | 1,174 | 5,202 |
| women | 24% | 17% | 28% |
| median Wikimedia sitelinks per person | 9 | 31 | 10 |
| people with 2 or fewer sitelinks (less known) | 341 | 16 | 213 |
| places | 1,364 | 650 | 623 |
| places that are assembly or Lok Sabha constituencies (cut to the town name) | 57% | 0% | 0% |
| person rows with an initial, kept vs dropped | 7.6% vs 17.4% | 4.4% vs 11.4% | 8.1% vs 13.0% |
| person rows of 3+ words, kept vs dropped | 23% vs 53% | 18% vs 46% | 22% vs 46% |

- **People outnumber places** about 4 to 1 (11,687 person rows, 2,637 place rows). Score people and places separately.
- **Women are 17 to 28%** of people, as on Wikidata. Do not read a gap between men's and women's names as a tokenizer effect without matching on length and fame.
- **The word check drops long names and initials more often** (table above), so the kept rows lean to 2-word names that are spelt word for word. The lists test spelling, not expansion of initials or added titles.
- **hi people are a capped, unordered sample** (see "How it was built", step 1). sa people all have a Sanskrit Wikipedia article, so they are better known (median 31 sitelinks).
- **Hindi places are mostly constituency names** (57%); these are usually the town's name, but the mix differs from sa and mr, which are mostly settlements.
- **Same item in more than one language:** 2,720 Q-ids appear in two or three of hi, sa and mr (often with the same Devanagari). If KE2 holds out part of a list, split by `source_id`, not by row, or the same name lands on both sides.
- **One spelling per item by default:** use `form = main` for one pair per item; `latin_variant` and `deva_variant` rows are extra spellings of the same item.
- **Precision over recall:** about 15 of the 183 extra `not_word_aligned` drops (and 2 to 3 per 45 of the earlier ones) were fine pairs. We kept them out on purpose: a wrong pair in a scoring list costs more than a missing one.
- **Schema:** the first seven columns are the Telugu file's (#978), with `name_deva` in place of `name_te`; the extra columns can be ignored. The Bengali file (#969) uses a different layout (one row per script).

## Not covered

- Telugu R6, and bn/ta R4/R6.
- A Marathi reader pass on both mr lists.

## Reader fixes and limits (added after the TSAI review)

Names, in the 60-row checked sample per language (before the spot check):

| lang | ok as drafted | fixed | dropped |
|---|---:|---:|---:|
| hi | 42 | 11 | 7 |
| sa | 44 | 7 | 9 |
| mr | 53 | 5 | 2 |

Fixes were wrong or extra initials, a missing or extra middle name, a title or translated word, or an old/other place name; drops were different names, languages labelled as places, and translations.

Spot check by Rajiv (after the fixes above): hi 2 changes (a Devanagari variant added), sa 3 (one main Latin spelling changed to Jayasimha Varman; two Sanskrit pairs moved from real_word_confusion to misspelling), mr 2 (वरूण dropped as ambiguous; विणा moved to real_word_confusion).

The Marathi spot check covers 19 rows of the final files, not 20: one of its 20 rows (वरूण) was dropped from the list.

**Marathi rows have no Marathi reader yet. Do not use the `mr` rows of either file for training or scoring until a Marathi reader has checked them.**
