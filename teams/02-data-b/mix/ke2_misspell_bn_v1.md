# KE2 data request R6, Bengali: misspellings as wrong/right pairs

Data B's reply to KE2's (Team 4) Lab 5 request (design task 00), item R6, for Bengali. File: `ke2_misspell_bn_v1.csv`.
Same columns as Rajiv's #1013 (`ke2_misspell_hi_sa_mr_v1.csv`: hi, sa, mr), in the same order (including its per-row `reader`
column), so the files concatenate (`kind` has a third value here, `old_spelling`; see the column table). R4 (names) for Bengali is #969 (`ke2_names_bn_v1`). `bn_word_sheets.py` of #969 (merged 4 Dec, `339f629f`) mined the candidates (Source, below).

**Status: not for training or scoring use yet.** All 205 marks were proposed by a model; 190 of the 205 rows have not been read by a Bengali reader, and no row has been read by a second Bengali reader. The model was Claude Opus 5.5 (see "Generator", below).

## How these were checked (read this first)

- **Model-prepared.** The candidate pairs were mined by a script (Source, below); a model (Claude Opus 5.5, model id `claude-opus-5-5`, by Anthropic; details,
  terms of use and TSAI's ruling in "Generator (model-proposed marks)", below) then proposed a mark for each pair: it judged whether `wrong` is a
  misspelling of `right` under Bangla Academy standard spelling (প্রমিত বানান: ি/ী and ু/ূ for tatsama and non-tatsama
  words and loanwords, the -ইন্ stem to ী, ণত্ব/ষত্ব, ণ never in loanwords or verb endings, য়/য, ড়/র, ঁ), after reading
  up to 4 random hits of each `wrong` form in the two packs (up to 12 for a few forms with many look-alikes).
- **Reader-checked, 30 rows.** On 29 Nov 2026 `sourav-dhar` (Bengali reader) read 30 of the 350 rows, the 13
  low-confidence rows and 17 random rows, and accepted every proposed mark. He also accepted four group rulings, below. On 29 Nov 2026 at 23:25 IST, after the recheck below, he
  ruled five rows `drop`, one of them among the 30 (p102 শে / সে).
- **All 350 marks were model-proposed.** The reader did not read the other 320 rows, except seven he ruled `drop` (p328, p290, p344, p200 on 29 Nov; p211, p245, p324 on 30 Nov, after Rajiv's check, on drawn hits), none in the file; on 30 Nov he also kept four flagged rows (p016, p310, p300, p203) on drawn hits, which are not counted as reader-checked. Of the 205 rows in the file, 15 are reader-checked
  (`spot_checked` = `y`) and 190 are not. One reader, not a linguist; no second reader.
- Not an Academy ruling: where the Academy's list was not known to us (পুলিস), the row is left out.
- Every row has a `reader` column that says this per row: the 15 rows the reader read say `read by one Bengali reader
  (sourav-dhar); needs a second Bengali reader`; the other 190 say `unreviewed: model-proposed; needs a Bengali reader (15 rows
  spot-checked)`.

**All 205 marks were proposed by a model; 190 of the 205 rows have not been read by a Bengali reader, and no row has been read by a second Bengali reader. Do not use this file for training or scoring until a second Bengali reader has checked it.**

## Files

| file | rows | sha256 |
|---|---:|---|
| `ke2_misspell_bn_v1.csv` | 205 | `34622b1bad7489e377417d8b193fd3950080d8bc5dff8428e5fc71cbde55efef` |
| `ke2_misspell_bn_marks_v1.csv` (input: the 350 candidates with their marks, and the reader's rulings in the last column `reader_ruling`) | 350 | `7873eb98b54634ebc2f624772b82eb6506019b831f59ac3de93a9da871171c9b` |
| `ke2_misspell_bn.py` (build), `test_ke2_misspell_bn.py` (tests) | | |

205 rows, 47,584 bytes, UTF-8, NFC, `\n` line ends.

The marks file has one column more than the first version: `reader_ruling`, last. It is blank except on p211, p245 and p324, which hold `drop after caps (Rajiv's check of 30 Nov 2026)`; the build removes these three rows after the caps (see "Changes after Rajiv's check").

| Column | Meaning |
|---|---|
| `wrong`, `right` | the misspelt form and the standard form |
| `lang` | `bn` |
| `kind` | `misspelling`; `old_spelling` for the old spellings that are no longer standard (the reader's group ruling 1, 16 rows); or `real_word_confusion` when `wrong` is itself a real word (দীন "poor" / দিন "day", কড়া / করা, যাঁর / যার). Three values, because KE2 asked for a column to filter on and to keep the old spellings marked in it ("Changes after KE2's request"). #1013 uses only the first and the last, so a concatenated file has three `kind` values |
| `pattern` | `vowel_length` (ি ী, ু ূ), `sibilant` (শ ষ স), `na_nna` (ন ণ), `ja_ya` (জ য), `ra_rra` (র ড়), `chandrabindu` (ঁ). The first three are #1013's names; `ja_ya`, `ra_rra`, `chandrabindu` are new for Bengali |
| `wrong_count`, `right_count` | whole-word occurrences in the train text of the two bn packs together (see Source) |
| `source`, `licence` | `bn packs of sample v0 word counts (ind-bn-fw2 + ind-bn-sangraha-v)`, `ODC-By-1.0 AND CC-BY-4.0` (SPDX style, one id per pack) |
| `spot_checked` | `y` if the Bengali reader read this row (15 rows), else blank (as in #1013) |
| `reader` | who read the row, per row, in the form of #1013's `reader` (whose mr rows say `unreviewed: needs Marathi reader (19 rows spot-checked)`). The 15 rows with `spot_checked` = `y`: `read by one Bengali reader (sourav-dhar); needs a second Bengali reader`. The other 190: `unreviewed: model-proposed; needs a Bengali reader (15 rows spot-checked)` |

The `wrong_count` and `right_count` are combined over both packs: the file does not say in which pack a form occurs.

## Counts

Per kind and pattern, before the caps, after them, and in the file. The caps (at most 2 rows per `right` word, at most 36 per pattern)
count both kinds together, as Shankar counted them on #1013 (an `old_spelling` row counts as a misspelling there; "misspellings marked" includes the 17 old spellings):

| pattern | misspellings marked | real-word marked | after the caps | removed after the caps | in the file: misspelling | in the file: old_spelling | in the file: real_word_confusion | in the file: all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vowel_length | 88 | 5 | 36 | 0 | 27 | 8 | 1 | 36 |
| na_nna | 43 | 6 | 36 | 0 | 35 | 1 | 0 | 36 |
| sibilant | 34 | 10 | 36 | 0 | 33 | 1 | 2 | 36 |
| ja_ya | 31 | 8 | 36 | 2 | 25 | 5 | 4 | 34 |
| ra_rra | 17 | 27 | 36 | 0 | 17 | 0 | 19 | 36 |
| chandrabindu | 20 | 8 | 28 | 1 | 18 | 1 | 8 | 27 |
| **all** | **233** | **64** | **208** | **3** | **155** | **16** | **34** | **205** |

The three rows in "removed after the caps" are the reader's rulings on Rajiv's check (p211 and p245 in `ja_ya`, p324 in `chandrabindu`; see "Changes after Rajiv's check"). They are removed after the caps and nothing takes their slots, so `ja_ya` has 34 rows and `chandrabindu` 27.

The other 53 of the 350 candidates are left out by their mark: 12 `unsure` (they need a reader; all 12 were among the 30 the
reader read, and he left them unsure) and 41 `drop` (not a misspelling of `right`: fragments of split words, a wrong target
word, OCR look-alikes, encoding artefacts, accepted name variants, and the 16 rows re-marked after the recheck, below).

The caps cut 89 of the 297 accepted rows (60 misspellings, 29 real-word). When a cap must choose, a reader-checked row
stays first, then a misspelling before a real-word confusion, then a row of a pattern with fewer candidates, then the more
frequent `wrong` form, then the id (`apply_caps` in `ke2_misspell_bn.py`). So the caps cost real-word rows first: in
`na_nna` the 36 slots all go to misspellings, and the real-word rows that remain are the reader-checked ones and those in
patterns the cap leaves room in.

Reader-checked rows: 30 read, **15 in the file** (12 `misspelling`, 1 `old_spelling`, 2 `real_word_confusion`). The other 15 are left out by
their mark, not by the caps: the 12 `unsure` rows (p031 p076 p091 p108 p138 p228 p239 p244 p246 p247 p261 p316) and three
`drop` rows (p332 খানঁ, p342 তাঁঁদের, and p102 শে, which the reader ruled `drop` on 29 Nov after the recheck). The 15 in
the file: p011 p013 p023 p027 p041 p075 p082 p083 p126 p156 p161 p198 p207 p222 p257.

## Changes after the recheck

A separate recheck (a fresh run of the same model, given the files, not the first run's conclusions) of the first version of this file (254 rows) led to these changes:

- **Eleven rows re-marked `drop`** (they were real-word confusions; none of the 30 the reader read): p329 দেশঁ (name:
  Deschamps), p347 চাঁন (name: a given name), p213 জারা (name: Zara), p262 কড়িয়া (place: a village), p204 হাযার
  (transliteration: Hajar, ruling 2), p037 পারী (place: Paris), p248 জাহা (Urdu: jahān), p206 আয (Arabic: the article,
  ruling 2), p348 স্ত্রীঁ and p101 শময় (mantra: syllables of a mantra, not a slip), p018 লিগের / লীগের (backwards: one
  word in two spellings, and লিগ is the Academy's loanword form, so the pair runs the wrong way). The `category` of
  these rows in the marks file now holds that one word.
- **Five more rows `drop` after the reader's ruling on 29 Nov** (they were the rows left open by the recheck):
  p328 টিঁ and p290 ঘড় (onomatopoeia), p344 ইঁ (fragment, like the dropped এঁ), p102 শে (fragment: the date suffix written
  apart; reader ruled `drop` on 29 Nov after the recheck, later than his first reading of it as a real-word pair), p200 জে
  (name: the initial J).
- **Caps now count both kinds together** (before: each kind on its own), and **a misspelling wins a cap over a real-word
  confusion** (after the reader-read rows). Together with the 16 re-marked rows, 254 rows became 208 (3 more are removed after the caps, below: 205 in the file).
- **Column `reader_checked` is now `spot_checked`** with `y` or blank, #1013's name, in #1013's position.
- **Licence** is `ODC-By-1.0 AND CC-BY-4.0` (before: two ids with the pack names in brackets).

## Changes after TSAI's review (29 and 30 Nov 2026)

TSAI asked for the generator to be recorded and for the same status as #1013, and ruled on the generator question on 30 Nov:

- **New section "Generator (model-proposed marks)"**: model, version, terms of use, and TSAI's ruling, quoted.
- **New status sentence** (bold, in "How these were checked") and a short status at the top: not for training or scoring use until a second Bengali reader has checked the file.
- **New column `reader`**, last, after `spot_checked`: #1013 added it to its misspellings file after our first version. The file has 11 columns now; the rows and their order did not change (then 208 rows).
- **No "TSAI decides" mark:** TSAI's ruling of 30 Nov answered the generator question raised on #1009, so the mark asked for in the review was not added.
- **Pin of `bn_word_sheets.py`**: see "How candidates were mined" (that file is in main since #969 merged; its sha256 is the pin).

## Changes after Rajiv's check (30 Nov 2026)

Rajiv's full-file check of this PR (comment of 30 Nov 2026, 06:29 UTC) passed 24 of 24 checks. It found one inconsistency (জেন: "Mining problems" item 6 lists it among the names and loans that are not slips, yet the row was in the file) and warned about six rows. The rulings below were proposed by the model and accepted by the Bengali reader, on up to 8 hits of each `wrong` form and 2 of each `right` form, drawn from the packs with `random.Random(20261130)` (p324 has only 1 hit in all). He did not read the rows one by one.

- **Three rows dropped:**
  - p211 জেন / যেন (`real_word_confusion`): mostly names or loans (Jane, Gen Z, Zen).
  - p245 জাক / যাক (`misspelling`): all drawn hits are the name Jacques.
  - p324 মাঁ / মা (`misspelling`): a single hit, a valid affectionate form, not a slip.
- **Four rows kept** (one-akshara forms that Rajiv's check flagged):
  - p016 টী / টি (`old_spelling`): the old spelling of the classifier; group ruling 1.
  - p310 বাঁ / বা (`real_word_confusion`): "left", a real word, as its kind says.
  - p300 ওঁ / ও (`real_word_confusion`): the mantra or honorific, a real word.
  - p203 জা / যা (`real_word_confusion`): the kinship word, a real word.
- **The four kept rows are not counted as reader-checked:** `spot_checked` stays blank and `reader` keeps its value, because the reader accepted a summary ruling, not a row read.
- **Drops after the caps, no refill.** A row the reader drops now is removed after the caps, and nothing takes its slot. Without this rule, dropping p211 would pull in p221 জাতে / যাতে, which is also not a slip. The marks file records the three rulings in its last column `reader_ruling` (`drop after caps (Rajiv's check of 30 Nov 2026)`; blank on every other row), and `ke2_misspell_bn.py` applies it after `apply_caps`. The 16 earlier re-marks stay `drop` in `ke2_kind` and act before the caps.
- **Result:** 208 rows became 205 (171 `misspelling` rows, 16 of them now `old_spelling`, 34 `real_word_confusion`; `ja_ya` 34, `chandrabindu` 27, the other patterns as before). 15 rows are reader-checked and 190 are not.

## Changes after KE2's request (30 Nov 2026)

KE2 (`subramanyanaik`) wrote in G2 (30 Nov 2026, 14:27 IST): "Thanks for #1042. The layout is fine. Please keep both kinds, with a column saying misspelling or real-word confusion, so we can filter. Keep the old spellings too, marked in that column."

- **`kind` has a third value, `old_spelling`,** for the rows of group ruling 1 (old spellings that are no longer standard): 16 rows in the file (p021 is cut by a cap). The 17 ids are the rows of the marks file with `category` = `old-orthography`, which is the reader's group ruling 1 of 29 Nov 2026; the marks file did not change.
- **Nothing else changed.** The caps, their priority and the order treat `old_spelling` as `misspelling`, so the same 205 rows come out in the same order. Only 16 `kind` cells differ from the version before (`misspelling` to `old_spelling`); with `old_spelling` read as `misspelling`, the file is that version byte for byte (sha256 `b0996ee7…`).
- **Counts in the file:** 155 `misspelling`, 16 `old_spelling`, 34 `real_word_confusion`.
- **#1013 uses only `misspelling` and `real_word_confusion`,** so a file that concatenates the two has three `kind` values.

## Source

- **Text.** The train text of two packs of sample v0, the same raw parts that #923 (R1) and #969 (R4) use:
  `ind-bn-fw2` (FineWeb-2 Bengali, 11,205 documents, part sha256 `fda2605f…`) and `ind-bn-sangraha-v`
  (Sangraha verified, 10,328 documents, sha256 `84a59d86…`), 21,533 documents, 7,671,191 Bengali word tokens, 352,131
  distinct words. Both parts are listed with these hashes and row counts in the sample-v0 manifest (sha256 `7fd647c8…`,
  as recorded in `teams/01-data-a/ke2/results/r1/r1_summary.json`). The text is the raw train split, before cleaning.
- **Only word forms and counts** left the packs: no document, sentence or doc id is in the file or in the marks file.
- **How candidates were mined** (`bn_word_sheets.py`, in main since #969 merged on 4 Dec (`339f629f`); first used at #969's commit
  `f60fdc96`, file sha256 `629763be1b6c987014a06ee4d9356a554ef67eda4bb227eefd760d70f35ef575`, the same in main today): the text is put in NFC, split on whitespace, Unicode
  punctuation and symbols (ZWJ and ZWNJ stay in a word), and a word is kept only if every letter is in the Bengali
  block. For each word `W` seen at least 30 times, every form `V` that differs from `W` by **one** edit of a common
  Bengali confusion is looked up: ি↔ী, ু↔ূ, শ/ষ/স among themselves, ন↔ণ, জ↔য, র↔ড়, and a ঁ added or dropped. `V`
  counts as a candidate if it occurs at least once and at most a tenth as often as `W`. The 50 most frequent `W` per
  rule give 350 pairs (`bn_misspell_candidates.csv`, sha256 `3c668875…`). The run was repeated on 29 Nov 2026 from the two
  parts: it gives the same 350 rows byte for byte.

## Method

1. **Model-proposed marks** for the 350 pairs: `good` (`wrong` is not a valid standard word and is a plausible slip for
   `right`), `bad` (`wrong` is a real word, or the pair is not a misspelling of `right`), `unsure` (a reader is needed),
   with a category and a confidence. `good` becomes `kind = misspelling`; `bad` where `wrong` is a real word becomes
   `real_word_confusion`; the other `bad` rows are `drop`; `unsure` is `needs_reader`. The marks file keeps the marks,
   category and confidence of every row; the model's free-text reason per row is not part of it (it quoted hits from the
   packs).
2. **Reader check, 29 Nov 2026**: the 13 low-confidence rows plus 17 rows drawn at random from the other 337
   (`random.Random(20261129).sample(ids_of_the_non-low_rows_in_file_order, 17)`). The reader accepted every proposed mark (29 Nov; see "Changes after the recheck" for p102).
3. **Four group rulings**, accepted as proposed:
   1. **Old spellings that are no longer standard count as misspellings** (marked `old_spelling` in `kind`, since KE2's request of 30 Nov; 17 rows: একটী, এটী, টী, বিষয়টী, দুটী,
      কয়েকটী, তৈরী, কোটী, বিক্রী, সুরু, পাণ, জত, হাঁসপাতালে, কায, কাযে, কাযের, কাযেই; p000 p004 p016 p021 p024 p040 p005
      p013 p038 p105 p191 p234 p330 p202 p220 p224 p249). The Academy no longer lists them; they come from old books, not
      careless typing. For careless slips only, drop the rows with `kind` = `old_spelling` (16 of the 17 are in the file; p021 বিষয়টী is cut by a cap). The 17 ids are the rows of the marks file with `category` = `old-orthography`.
   2. **Islamic transliterations stay `unsure` and are left out**: আবূ, আবূল, হাযির, কাযী, নযর. The ূ for Arabic ū and the
      য for ض/ظ are deliberate conventions, not slips, and not Academy standard.
   3. **Names**: established spellings (সেখ, খাঁন) are not misspellings (left out); clear name typos are (আওয়ামি, চৌধূরী,
      আব্দূল, হোসেণ). চৌধুরি stays `unsure` (left out).
   4. **পুলিস / পুলিসের stay `unsure` and are left out.** A long-standing spelling; we could not confirm what the Academy
      lists.
4. **Real-word confusions are tagged `real_word_confusion`** and kept as a separate block, as in #1013 (34 rows in the file).
   The largest group is the ড়/র pairs (কড়া / করা, বর / বড়); the honorific pairs যাঁর / যার, এঁর / এর, তাঁহা / তাহা are here too.
5. **Caps** of #1013 (above), over both kinds together. Text is **NFC** only, never NFKC. য় ড় ঢ় are stored as the base letter plus U+09BC, which is
   the NFC form (U+09DC, U+09DD and U+09DF are composition exclusions). No pair differs only by Unicode composition, and
   the four encoding artefacts of the candidates (ঁ before the vowel sign, a doubled ঁ) are `drop`.

## Generator (model-proposed marks)

TSAI's licence rule asks for the model name, version and terms of use of generated data. The marks of all 205 rows were proposed by a model (all 350 candidates were); 15 of the 205 were then read by one Bengali reader, who accepted them, and 190 have not been read by a Bengali reader.

- **Model:** Claude Opus 5.5, model id `claude-opus-5-5`, by Anthropic, run through Claude Code on 29 Nov 2026 at about 17:02 UTC, effort setting extra-high. The separate recheck that proposed the 11 re-marks (see "Changes after the recheck") was a fresh run of the same model, given the files, not the first run's conclusions; the re-marks were then written into the marks file.
- **Terms of use** (account: an individual Claude subscription, under Anthropic's Consumer Terms):
  - Anthropic Consumer Terms of Service, effective 8 Oct 2025 (https://www.anthropic.com/legal/consumer-terms). Section 3, "Use of our Services", after its lead-in "You may not access or use, or help another person to access or use, our Services in the following ways:", item 2: "To develop any products or services that compete with our Services, including to develop or train any artificial intelligence or machine learning algorithms or models or resell the Services."
  - The same terms, section 4: "Subject to your compliance with our Terms, we assign to you all of our right, title, and interest—if any—in Outputs."
  - Anthropic Usage Policy, effective 12 Nov 2026 (https://www.anthropic.com/legal/aup). Under "Do Not Abuse Our Platform": "Use outputs to train an AI model (e.g., “model scraping” or “model distillation”) without prior authorization from Anthropic"
- **TSAI's ruling** (Rohan, 30 Nov 2026, on the generator question raised on #1009): "TSAI ruling (Rohan, 30 Nov) on the generator question: model-proposed rows are allowed, because the lab models are not for commercial use. The other two points stand: record the model name, version and terms in the md, and the Bengali reader check before the rows are used."
  - TSAI on #1009 (30 Nov 2026, comment of 03:22 UTC): "text generated by closed models (OpenAI, Anthropic, Google, and models under the Llama licence) is ALLOWED in the lab's data, pre-training included, because the lab models are not for commercial use."
- **What the model saw:** the 350 candidate pairs; up to 4 random hits of each `wrong` form from the two raw packs (up to 12 for a few forms); document counts of 6 forms in the same packs; the row counts of the packs' clean/train and clean/heldout splits; the source of `bn_word_sheets.py` (the miner); Rajiv's #1013 md and CSV, for layout and categories; a local working note, `.local/g2-bn/README.md`, which is not in the repo; and Bangla Academy spelling rules (named in the prompt; the rest is the model's own knowledge). No document text from the packs is in the files.

TSAI ruled on 30 Nov, on #1009 and on this PR (both quoted above), that text generated by closed models, and model-proposed rows, are allowed in the lab's data, because the lab models are not for commercial use. We quote the clauses above because the licence rule asks for the terms of use of generated data; neither the Consumer Terms §3 item nor the Usage Policy clause has separate wording for non-commercial use (our reading, not a legal opinion). The status above stands: not for training or scoring use until a second Bengali reader has checked the file.

## Licences

Both packs come from the shared licence table (`teams/10-post-training/licences/licence_table.md`, Stage 0), as copied
into `teams/01-data-a/shards/pack_table.json`:

| pack | source | licence in the table | decision in the table |
|---|---|---|---|
| `ind-bn-fw2` | `HuggingFaceFW/fineweb-2` | ODC-By v1.0 (commercial use permitted with attribution) | TSAI reserves |
| `ind-bn-sangraha-v` | `ai4bharat/sangraha` | CC-BY-4.0 (commercial use permitted with attribution) | TSAI reserves |

**What this means for the file (our reading, not a legal opinion).** The file holds single word forms, a pattern name
and two counts; it holds no sentence, document or doc id. Both licences allow commercial use with attribution, so
we attribute both packs in the `source` and `licence` columns and in this note (FineWeb-2 by Hugging Face, Sangraha
by AI4Bharat); a user of the file passes that attribution on. Because counts are summed over both packs, one row can
rest on either, so the column names both (`AND`). The decision column of the table says "TSAI reserves": the use of
the packs is TSAI's to decide, and so is any change to the two licence strings here. #1013 labels its fw2-based list
`ODC-By-1.0` in the same way.

## Mining problems, and fixes for a second run

The 350 candidates are mixed in quality (233 `misspelling`, 64 `real_word_confusion`, 41 `drop`, 12 `unsure`; the first marking had 80 real-word and 25 drop).

1. **Two rules give mostly non-misspellings.** ড় (`ra_rra`): 32 of 50 `bad`, most ড় forms are real words. ঁ
   (`chandrabindu`): 29 of 50 `bad`: honorific pairs, ওঁ, বাঁ "left", fragments and encoding artefacts.
2. **Wrong target (10 rows).** The rarer form is a slip for another word: নিযে is নিয়ে with the nukta dropped (the
   ja/ya rule cannot see য vs য়), ষে is OCR for যে, and a misplaced ঁ of the honorific (তারঁ, তাদেঁর, যারঁ, খানঁ).
3. **Fragments of split words (9 rows)**: নী, দূ, ণা, ড়, ড়ে, এঁ, তাঁ, যাঁ, কঁ come from words split by stray spaces;
   ranking by the count of `right` pushes one-akshara forms to the top.
4. **Old books and OCR in Sangraha** give the archaic -টী and কায spellings, OCR look-alikes (ষ/য, ত/চ, য/ঘ), legacy
   ঁ ordering and a stray ঁ (p311 পরঁ).
5. **Thin evidence.** 63 of the 205 rows have `wrong_count` = 1 (all misspellings); a few forms sit in very few
   documents (খূবই 3 uses in 1 document). Treat `wrong_count` as a weak signal.
6. **Names and loans** (জে, জেন, জারা, পারী, হাযার, দেশঁ, চাঁন, and জাক) are names or loanwords, not slips, and none is in the
   file: the recheck found that some of them had been tagged `real_word_confusion` and moved them to `drop`, and the
   reader's rulings on Rajiv's check removed জেন and জাক after the caps.

Fixes: minimum `wrong_count` of 2 and 2 documents; drop one-akshara `wrong` forms; normalise য to য় before the ja/ya
rule; skip honorific ঁ pairs; tag `real_word_confusion` automatically when `wrong` is a frequent word or is in a word
list.

## Personal data

The file holds word forms and counts only. No row is the name of a private person, and no row is a rare full name. Three
rows are name spellings of a common kind: two surnames or given names (চৌধূরী, হোসেণ) and a party's name (আওয়ামি). The rows
that were names or foreign forms (দেশঁ, চাঁন, জারা, কড়িয়া, পারী, হাযার, জাহা, আয) were re-marked `drop` after the recheck, and
জেন and জাক were dropped after Rajiv's check; none of them is in the file; the established name spellings সেখ and খাঁন were already left out. The model's per-row
reasons, which quoted some hits from the packs, are not in the file or in the marks file.

## R4 names

R4 (names with Bengali and Latin spellings) is #969 (`ke2_names_bn_v1`), not this file.

## Rebuild

```bash
cd teams/02-data-b/mix
python ke2_misspell_bn.py --marks ke2_misspell_bn_marks_v1.csv --out ke2_misspell_bn_v1.csv
python -m unittest test_ke2_misspell_bn      # no network, no packs needed
```

The build reads only the marks file and writes the CSV byte for byte (the last line printed is a JSON summary with the
row count, the byte count and the sha256 above: 205 rows, 47,584 bytes, `34622b1b…`). The marks file is the proposals file of 29 Nov 2026 (sha256 `240c9a98…`) without its
free-text `reason` column, and with the 16 rows of "Changes after the recheck" re-marked, and with the last column `reader_ruling` added (3 rows, "Changes after Rajiv's check"). To redo the mining from the packs (about 10 seconds), run `bn_word_sheets.py` of #969 on the two
raw parts: `python -I bn_word_sheets.py --parts <raw>/train/ind-bn-fw2/part-00000.parquet
<raw>/train/ind-bn-sangraha-v/part-00000.parquet --config ../audit/lang_label_config.json --stopwords <out>/sw.csv
--misspell <out>/ms.csv`; the marks then have to be redone for any new candidate.

## Not covered

- Apart from seven rows he ruled `drop` (none in the file; four on 29 Nov, three on 30 Nov after Rajiv's check, on drawn hits), and four flagged rows he kept on drawn hits (p016, p310, p300, p203; not counted as reader-checked), rows outside the 30 were not read by a Bengali reader. A second reader would help most for the `na_nna` and `ja_ya`
  rows with a `wrong_count` of 1.
- The four one-akshara rows kept after Rajiv's check (p016, p310, p300, p203) were accepted by the reader on a summary
  ruling, not read row by row, so they are not counted as reader-checked.
- Whether the Academy accepts পুলিস, and the Islamic transliterations, are open.
