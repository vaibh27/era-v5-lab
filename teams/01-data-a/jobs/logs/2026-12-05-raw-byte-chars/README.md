# Raw-byte characters and the cleaner (#1444, point 2), 5 Dec 2026

#1444 (finding 4) found that the characters p1536 can only write as raw bytes are mostly text-quality problems,
not words:
- the zero-width space `U+200B`;
- `U+202F` in Nepali;
- C1 controls (`U+0080`–`U+009F`) from Windows-1252 text;
- Vedic signs in Sanskrit.

This folder measures them, before and after cleaner v1.3, records TSAI's answers on how to treat each one (#1463), and
checks the read fixtures against cleaners v1.4 and v1.5. No cleaner, pipeline or pack-table file changes here; the
rules go into cleaner v1.4 (#1450).

## Inputs

| Input | Pin |
|---|---|
| Tokenizer sample v0: 38 packs, 86 parts, 1,444,766 documents | the parts of `teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json` (sha256 `7fd647c8…`), each part matched by sha256 |
| Gold sets | `teams/01-data-a/gold/*_gold.csv` and `teams/02-data-b/gold/*_gold.csv`, read against the week-1 pack files `<pack>.parquet` that the harm tests read (`spec_v1_3/scripts/run_current_harm.py --packs`) |
| Nepali | FineWeb-2 `data/npi_Deva/train/000_00000.parquet` at `af9c1333` (row groups 0 and 1748 of 3,496, read by HTTP range); IndicCorpV2 `data/ne.txt` at `2d7285e6` (eight 1 MiB ranges, cut to whole lines). These are `ind-ne-fw2` and `ind-ne-indiccorp` in `source_list_v1_files*.csv` |
| New IndicCorp packs | IndicCorpV2 at `2d7285e6`, the files `source_list_v1_files.csv` lists: `pa.txt`, `ne.txt`, `as.txt`, `mai.txt`, `gom.txt`, `bd.txt` (brx), eight 1 MiB ranges each, cut to whole lines (one `gom.txt` range lies inside a line longer than 1 MiB and is read on to 2 MiB); `dg.txt` (doi), the whole file (1.4 MB) |
| Cleaner v1.3 | `teams/01-data-a/spec_v1_3/clean.py`, sha256 `5136c82d1fdd663f…`. The runs loaded a copy with the same sha256. Cleaner v1.4 (#1450) adds the `U+202F` cards (on sample v0's 38 packs they change 34 documents in en-dclm, 7 in math-finemath, 16 in sci-finepdfs) and, from its commit `733c7399` (`clean.py` `82346075…`), the C1 repair cards `DA-A3-003` and `DA-A3-004` from `C1RP` |
| Cleaner v1.4 | main's `teams/01-data-a/spec_v1_4/clean.py`, sha256 `5589d8f43a147443…` (`CLEANER_VERSION` 1.4), the pin on main from #1558 (`9488e098`) to #1590. This branch does not hold it; the v1.4 check loaded a copy with the same sha256 |
| Cleaner v1.5 | main's `teams/01-data-a/spec_v1_5/clean.py`, sha256 `2cac16221740604c…` (`CLEANER_VERSION` 1.5), the pin on main since #1590 (`3bb52cd5`) and #1605 (`e442be20`): v1.4 with five rules switched off (`DISABLED_RULES`: `DA-A6-001`, `DA-B4-001`, `DA-D3-005`, `DA-D6-001`, `DB-C5-007`) and two more packs registered. This branch does not hold it; the v1.5 check loaded a copy with the same sha256 |
| Code | main `26d9855d`; scripts `count_raw_byte_chars.py` (`c2a8eb27…`), `count_after_clean.py` (`5df4f6b6…`), `c1_vedic_gold.py` (`e9e352eb…`), `gold_exposure.py` (`75cc4cd8…`), `nepali_sample.py` (`5a943375…`), `nepali_nnbsp_context.py` (`6c8ba310…`), `zwsp_contexts.py` (`84658fcd…`), `range_read.py` (`8a447c94…`; the range runs were made with `3267684a…`, before the end check below, and rerun with `8a447c94…`), `joiner_trace.py` (`53ba9a31…`), `candidate_rules.py` (`7e2b3ede…`), `harm_candidates.py` (`ba6002b4…`), `c1r_option2_count.py` (`74f217b0…`), `joiner_check_candidates.py` (`3e1af155…`), `c1_controls.py` (`654ec8ef…`), `fixtures_team1.py` (`73504fc5…`), `c1_repair_option1.py` (`ab335ac2…`), `c1r_protection_check.py` (`15493dfb…`), `v14_check.py` (`d0db5dbf…`; the v1.4 check was run with `d61b7abb…`, before it skipped `DISABLED_RULES`, and again with `d0db5dbf…`: the same JSON); `teams/01-data-a/harmtest/harm_test.py` (`4dcc04bf…`), imported, not changed |

**Range reads.** `nepali_sample.py`, `nepali_nnbsp_context.py` and `zwsp_contexts.py` read the HTTP ranges through
`range_read.py`, as in #1491:
- every answer must give the file's size as the source list's bytes, and be a 206 whose range starts at the byte asked
  and ends inside the range asked; a range that ends past the last byte asked, or a body longer than its range, stops
  the run, and a range that ends early is a short read (below);
- every byte received counts against the run's download cap, including the bytes of a request that breaks;
- a short read or a network error is asked again for the bytes still missing, up to three requests a range;
- a range that is still short, a window with no whole line in 16 MiB, or text that is not UTF-8 stops the run with the
  file and the byte offset: the script prints `FAILED`, writes no result and exits 1. Nothing is skipped or replaced.

The check that a range ends inside the range asked came after the range runs, which used `range_read.py` at
`3267684a…`. **Rerun with the final range reader (`8a447c94…`): same counts.** All three scripts were run again (6 Dec);
`nepali_counts.json`, `zwsp_contexts.json` and `nepali_nnbsp_context.py`'s output are the same, apart from the times
(`range_rerun_run.log`).

## Results on sample v0

`raw_byte_chars_sample_v0.json` has the raw counts per pack (`U+200B`, `U+202F`, C1, and for reference `U+FEFF`, `U+00AD`,
`U+2060`, ZWNJ and ZWJ). `after_clean_v13.json` has the counts before and after `clean()` on the 7,310 documents that hold
`U+200B`, `U+202F`, a C1 control, ZWNJ or ZWJ (3,018 of them hold one of the first three).

| Character | Raw: docs / chars | Left after v1.3 | Where it is left |
|---|---:|---:|---|
| `U+200B` | 2,357 / 10,583 | 1,453 | cadj-stackexchange 469, **ind-hi-indiccorp 435**, cadj-notebooks 137, code 362 (python 125, js-ts 124, cpp 53, java 39, rust 12, go 9) |
| `U+202F` | 97 / 695 | 649 | **en-dclm 365**, code-js-ts 103, cadj-stackexchange 80, math-finemath 45, sci-finepdfs 40 |
| C1 controls | 574 / 20,849 | 17,486 | **math-finemath 17,188**, code-js-ts 107, cadj-notebooks 50, code-go 47, ind-hi-indiccorp 39 |

What v1.3 already does:
- **The A1 rules remove `U+200B`** in English (`DA-A1-004`, 6,168 → 0), math (`DA-A1-005`, 2,112 → 0) and science
  (`DA-A1-006`, 766 → 0), and in part in code (`DA-A1-001`). There is no A1 rule for Hindi, and `ind-hi-indiccorp` keeps
  435 of its 449. The Marathi and Telugu A1 rules (`DB-A1-001`, `DB-A1-002`) remove it too.
- **`U+202F` has no rule.** Only math (90 → 45) and code-cpp (1 → 0) lose any, as a side effect of other rules.
- **Our Malayalam and Kannada packs** (FineWeb-2, sangraha) hold no `U+200B`. #1444's counts for those languages come from
  IndicCorpV2 files that are not corpus packs.

## ZWNJ and ZWJ: v1.3 already changes them in six packs

Every sample-v0 document that holds a joiner is in the selection (the counts before `clean()` equal the raw whole-sample
counts), so these are whole-sample numbers. They are counted on the same documents before and after, leaving out the
documents `clean()` drops.

| Pack | ZWNJ (`U+200C`) | ZWJ (`U+200D`) |
|---|---:|---:|
| ind-hi-indiccorp | 571 → 571 | **11,211 → 11,171** |
| en-dclm | 43 → 35 | 38 → 35 |
| math-finemath | 17 → 7 | 22 → 22 |
| code-java | 47 → 27 | 20 → 0 |
| code-go | 5 → 0 | 22 → 17 |
| code-js-ts | 24 → 22 | 40 → 38 |

Every other pack keeps both counts.

**Which rules, and how.** `joiner_trace.py` replays `clean()`'s loop one rule at a time on the 375 sample-v0 documents of
Team 1's packs (English, code, math, science) that hold a joiner; its result equals `clean()` on all 375. Where a rule's
output holds fewer joiners, it aligns the rule's input and output and sorts each lost joiner into a **strip** (removed on
its own, the characters on both sides kept) or a **span** (removed with the text next to it).

| Pack | Rule | What the rule removes | ZWNJ / ZWJ removed (documents) |
|---|---|---|---:|
| code-java | `DA-E4-009` | licence-header comment blocks | 20 / 20 (20) |
| code-go | `DA-E4-005` | licence-header comment blocks | 5 / 5 (5) |
| code-js-ts | `DA-E4-007` | licence-header comment blocks | 2 / 2 (2) |
| en-dclm | `DA-D3-003` | lines whose letters are mostly non-Latin | 8 / 3 (4) |
| math-finemath | `DA-D3-005` | lines mostly in another script (Cyrillic, Indic, CJK, Arabic …) | 10 / 0 (6) |
| ind-hi-indiccorp | `DB-C1-018` | the "Also Read - …" link at the end of a document | 0 / 40 (26), traced below (#1463) |

- **No joiner is stripped.** Every one leaves together with text the rule removes on purpose (whole lines or comment
  blocks).
- **`en-nemotroncc` and `en-nemotroncc-synth` keep all their joiners** (274 ZWNJ and 658 ZWJ; 116 and 220).
- **Dropped documents** take their joiners with them: 10 Team 1 documents, 5 ZWNJ and 7 ZWJ (`DA-E1-001`, `DA-E1-004`,
  `DA-D4-001`, `DA-C3-001`, `DA-C3-003`, `DA-B4-010`).

**The Indic and code-adjacent packs (#1463).** `clean()`'s rule list, replayed one rule at a time on the 4,014 sample-v0
documents (train and heldout) of the 22 Indic and 3 code-adjacent packs that hold a joiner, equals `clean()` on all of
them. Counts are on kept documents.

| Pack | Documents with a joiner | ZWNJ | ZWJ | Documents changed |
|---|---:|---:|---:|---:|
| ind-hi-indiccorp | 3,946 (74 dropped) | 571 → 571 | 11,211 → 11,171 | 26 |
| ind-te-fw2 | 6 | 51 → 51 | 0 → 0 | 0 |
| ind-hi-fw2 | 3 | 0 → 0 | 35 → 35 | 0 |
| ind-or-fw2 | 2 | 4 → 4 | 0 → 0 | 0 |
| ind-kn-fw2 | 1 | 13 → 13 | 0 → 0 | 0 |
| ind-ml-fw2 | 1 | 0 → 0 | 1 → 1 | 0 |
| ind-mr-sangraha-v | 1 | 0 → 0 | 1 → 1 | 0 |
| cadj-commits, cadj-notebooks, cadj-stackexchange | 54 | 47 → 47 | 85 → 85 | 0 |

The other 15 Indic packs hold no joiner in sample v0.
- **Only `DB-C1-018` changes a joiner.** In 26 documents it removes the "Also Read - …" link at the end (the last 81 to
  136 characters, on one line), and the 40 ZWJ inside the link's title go with it: 38 after a virama, 2 between two
  letters. None is removed on its own.
- **The kept text keeps every joiner it had.** It ends at `.` (20 cuts), `U+0964` (5) or `U+0949` (1), so no conjunct or
  half form changes in it, and no native reader is needed for this rule's joiners.
- **Each rule run alone on the raw text** leaves the joiners as they are, except `DB-C1-018` (63 ZWJ: the same 40, and 23
  in documents the pipeline drops anyway). No rule adds a joiner.
- **The 74 dropped documents** hold another 11 ZWNJ and 237 ZWJ, dropped whole by six rules (`DB-C3-025` 166 of the ZWJ).
- **Cuts to check** (code-point offsets in the raw text, train part): `fe47c62ced3689d6` cut 305–405, ZWJ at 383;
  `55a94f7c33e1ae9c` cut 316–419, ZWJ at 330 (between two letters); `74710d2f4ab6b9cd` cut 215–331, ZWJ at 264 and 293;
  `50d31f7adec56130` cut 253–375, ZWJ at 288, 323 and 335.
- **`DB-C1-018` stays as it is** (#1463): exempting the joiners from it would leave stray joiners at the end of the kept
  text.

So every joiner change v1.3 makes on sample v0 is traced, and none is a strip. The joiner check for a new rule is two
counts (#1463): strips, which must be 0 (v1.3 gives 0 on every pack), and joiners that leave with removed text or a
dropped document, which are reported.

## Where `U+200B` sits in the Indic packs

`zwsp_contexts.json` gives each `U+200B` one context, the first that applies: in a run (next to another `U+200B`), at the
start or end of the document, after a space, before a space, between two characters of the same Indic script, or other.
It lists every one that comes after a virama by document and character offset, with no text.

| Pack | Sample | `U+200B` (documents) | Run | Start / end | Space left / right | Same script (after a virama) | Other |
|---|---|---:|---:|---:|---:|---:|---:|
| ind-hi-indiccorp | sample v0 | 449 (270) | 248 | 29 / 4 | 93 / 20 | 52 (1) | 3 |
| ind-hi-sangraha-v | sample v0 | 5 (2) | 0 | 0 / 0 | 0 / 5 | 0 | 0 |
| ind-bn-sangraha-v | sample v0 | 4 (1) | 4 | 0 / 0 | 0 / 0 | 0 | 0 |
| **ind-doi-indiccorp** | whole file, 6,167 documents | 731 (353) | 194 | 1 / 0 | 1 / 0 | **535 (530)** | 0 |
| ind-pa-indiccorp | 8 ranges, 12,143 documents | 113 (53) | 112 | 0 / 0 | 0 / 0 | 1 (0) | 0 |
| ind-brx-indiccorp | 8 ranges, 16,313 documents | 54 (25) | 54 | 0 / 0 | 0 / 0 | 0 | 0 |
| ind-ne-indiccorp | 8 ranges, 14,306 documents | 16 (11) | 10 | 3 / 2 | 0 / 1 | 0 | 0 |
| ind-mai-indiccorp | 8 ranges, 19,345 documents | 4 (3) | 2 | 0 / 0 | 0 / 2 | 0 | 0 |
| ind-gom-indiccorp | 8 ranges, 20,621 documents | 6 (6) | 0 | 0 / 1 | 2 / 1 | 2 (0) | 0 |
| ind-as-indiccorp | 8 ranges, 12,105 documents | 1 (1) | 0 | 0 / 1 | 0 / 0 | 0 | 0 |

No other Indic pack of sample v0 holds a `U+200B`. Two more sit after a virama in a context that comes earlier in the
order (a run, the end of the document, or a space after it): 1 in Dogri and 1 in Nepali (`after_virama_any_context` in
the JSON, which counts them but does not list them). So 533 follow a virama in all: Dogri 531, Hindi 1, Nepali 1.

- **Hindi:** 52 sit between two Devanagari characters and 1 after a virama, the same as the counts on #1463. (The run
  and space numbers differ from those only in the order the contexts are applied.) The one after a virama is
  document `ee4e0a1629d4d751` (sample v0 folder `Part_1`), character offset 325. It is kept, as TSAI answered
  (question 1).
- **Dogri uses `U+200B` after a virama.** 530 of its 731 sit there, in 326 of 6,167 documents (5.3%). There it stops the
  virama from joining the next consonant into a conjunct, the job ZWNJ (`U+200C`) does, so deleting it would change how
  those words render. They are kept, as TSAI answered (question 1).
- **Punjabi and Bodo:** almost all are runs (112 of 113, and 54 of 54). Deleting a run, or a `U+200B` at a document edge
  or next to a space, changes no word, unless it follows a virama (above).
- **Between two letters elsewhere:** 1 in Punjabi and 2 in Konkani. These need a reader, like Hindi's 52.

## C1 controls are mostly broken UTF-8, not cp1252 quotes

`c1_vedic_gold.json` counts each C1 code point per pack, raw and after v1.3.

| Pack | Most frequent (raw → after v1.3) | No cp1252 character (`U+0081`, `U+008D`, `U+008F`, `U+0090`, `U+009D`) |
|---|---|---:|
| math-finemath | `U+009D` 4,526 → 4,483; `U+0091` 3,478 → 3,475; `U+0080` 1,802 → 1,449; `U+0099` 843 → 792; `U+0090` 763 → 760 | 6,068 → 5,978 |
| en-dclm | `U+0092` 483, `U+009D` 381, `U+0080` 369, `U+0099` 198, `U+0094` 194 → all 0 | 413 → 0 |
| en-nemotroncc | `U+009D` 93, `U+0090` 32, `U+008F` 20, `U+008D` 14 → all 0 | 163 → 0 |

- **They are pieces of broken UTF-8, read through a one-byte code page.** In English most are punctuation read as
  Latin-1 or cp1252: `”` is the UTF-8 bytes `E2 80 9D`, which give `â` + `U+0080` + `U+009D`. In math-finemath most
  are math letters and symbols read as Greek (ISO-8859-7) or Thai (cp874): `𝑥` (`U+1D465`) is `F0 9D 91 A5`, which
  read as Greek gives `π`, two C1 controls and one more sign. Of the 7,805 sequences option 1 below repairs in
  math-finemath, 5,895 are read as Greek, 1,433 as Thai and 477 as cp1252. A character-by-character map cannot fix
  any of them; only repairing the whole sequence can.
- **`DA-A3-001` (math) already repairs such sequences,** but it encodes with strict `cp1252`, which has no `U+009D`, so a
  sequence that holds one stays as it is.
- **`DA-A2-008` (English) deletes the C1 characters before `DA-A3-002` (ftfy) runs.** That loses the true cp1252 quotes
  (`don\x92t` → `dont`) and leaves the `â` of a broken sequence in the text.

## Question 2: two ways to repair them

TSAI's answer is to repair whole sequences, like ftfy, before the English and math deletion rule ("TSAI's answers",
question 2). There are two ways to do that. **TSAI chose option 1** (comment 7459798936), with each repaired sequence
protected from the later passes ("Option 1, protected" below), because option 2 risks changing legitimate multilingual
text. Option 2 is not adopted; its code and counts stay here for a later experiment.

`candidate_rules.py` holds both as rules `harm_test.py` can run (`--rule C1R`, `--rule C1R2`). Neither is in the
cleaner. `harm_candidates.py` measures option 1 against v1.3, and `c1r_option2_count.py` option 2 against option 1, on
every sample-v0 document that holds a C1 control.

- **Option 1 (`C1R`):** repair a broken UTF-8 sequence only if it holds a C1 control. It reads the text three ways in
  turn: cp1252 (the five bytes cp1252 leaves undefined let through), Greek and Thai. A sequence is changed only if it
  decodes as strict UTF-8 and gives no control character and no unassigned code point.
- **Option 2 (`C1R2`):** option 1, and in a document where a reading repaired at least one sequence, that reading's
  sequences without a C1 control too, with the same checks.

| Sample v0 | en-dclm | en-nemotroncc | math-finemath |
|---|---:|---:|---:|
| Documents with a C1 control | 221 | 28 | 261 |
| Sequences option 1 repairs | 618 | 3 | 7,805 |
| C1 controls left by option 1 alone | 1,314 of 2,193 | 160 of 163 | 830 of 18,182 |
| More sequences option 2 repairs | 1,600 in 66 docs | 23 in 1 doc | 749 in 82 docs |
| Mojibake letters left, option 1 → option 2 | 1,727 → 375 | 45 → 22 | Thai 555 → 35, Greek 139 → 40, Latin-1 379 → 78 |

The last row counts the letters each reading's mojibake is made of (Latin-1 letters for cp1252, Greek, Thai) in the
documents option 1 repairs under that reading; real accented letters count too. en-fineweb-edu and math-megamath hold
no C1 control in sample v0; en-nemotroncc-synth holds 10, and neither option changes them.

What option 2's extra repairs give: in math-finemath no-break spaces, `²`, `°`, `©`, `³`, `θ`, `μ`, `Σ` (so
`0≤ฮธ≤90ยฐ` becomes `0≤θ≤90°`); in en-dclm quotes, `€`, `™`, `é`, an Arabic name, Polish words and Chinese; in
en-nemotroncc Greek words.

**After cleaner v1.3.**
- math-finemath: v1.3 leaves 17,188 C1 controls; option 1 then v1.3 leaves 680. Option 1 changes v1.3's output in
  172 documents (2 keep → fix). Option 2 differs from option 1 in 76 (9 fix → keep, where option 2 already made the
  repair v1.3 would make; 1 keep → fix, where `clean()` removes a byte-order mark option 2 restored).
- en-dclm: option 1 changes v1.3's output in 92 documents (21 fix → keep, and 1 drop → fix: `fb9ef791d9f8f1ae`, a
  fixture row below). Option 2 differs from option 1 in 65 (42 fix → keep).

**Quotes.**
- **Option 1 keeps quotes v1.3 loses.** `DA-A2-008` deletes the C1 bytes of a broken quote and leaves its `â`; option
  1 restores the quote first. In the 92 en-dclm documents whose output changes, straight quotes go from 4,395 to 4,742
  and curly ones from 1,376 to 1,495.
- **Option 2 changes the quote style in English.** `DA-A3-002` runs ftfy on a whole document only when it finds a
  mojibake marker, and ftfy then makes every quote in it straight. Where option 2 leaves no marker, ftfy no longer runs
  and the document keeps its curly quotes. In the 66 en-dclm documents option 2 repairs beyond option 1, after option
  2 and v1.3 there are 1,349 `’`, 651 `“` and 668 `”`; after option 1 and v1.3, 14, 0 and 1. Documents v1.3 does not
  repair keep their curly quotes already.
- **In math-finemath, many of v1.3's `‘` are not quotes.** ISO-8859-7 shows the byte `A1` as `‘`, so a math letter
  read as Greek can hold one (`𝐡` is `F0 9D 90 A1`). In the 172 documents option 1 changes, v1.3 leaves 253 `‘` and
  option 1 then v1.3 leaves 35. Option 2 changes no quote style in math (`‘` 21 → 19 in its 82 documents).

**Harm.**
- Gold sets: both options pass on all six, but no gold document holds a C1 control, so the gold test checks nothing
  here (next section).
- Real Thai and Greek text: option 1 cannot change it, since real text holds no C1 control. Option 2 can, in a
  document that mixes real Thai or Greek with broken text (`สกลนคร` would become `ʡŹคร`; a test shows it). In sample v0
  it changed none: no document with a C1 control holds a run of 4 or more Thai letters after option 1, and the one
  document with real Greek (en-nemotroncc) keeps every run of 4 or more Greek letters.
- The unusual characters option 2 makes (Arabic, Bopomofo, IPA, Cyrillic, Oriya, Devanagari, Malayalam) were read in
  context, up to two per document and kind: each is what the text held before it broke. This was a first pass; no
  second reader has checked it.
- `U+FFFD`: option 1 makes none; option 2 restores 4 in math-finemath, which the text held before it broke. Neither
  adds a C1 control.
- One en-dclm document encoded twice (`0563d90c498965c4`) stays broken under both; option 2 undoes one layer of it.

## Option 1, protected (`C1RP`)

`C1R` makes its three passes over the whole text, so a later pass reads the characters an earlier pass made: a repaired
character next to a C1 control the earlier pass left can become part of a later reading's sequence. For example, `Ã`,
`U+009D`, `U+0081`: the cp1252 pass repairs the first two into `Ý` and leaves `U+0081`; the Thai pass then reads `Ý`
(byte `DD`, which cp874 leaves undefined) and `U+0081` as one sequence and makes `U+0741` of them.

`c1_repair_option1.py`'s `C1RP` makes the same passes, with the same sequences, decoding and checks, but each pass reads
only the text between the repairs of the passes before it, so every repair reaches the output as it was made. It runs
under `harm_test.py` as `--rule C1RP`.

`c1r_protection_check.json` (`c1r_protection_check.py`), on the 517 sample-v0 documents with a C1 control in the six
English and math packs:
- **No later pass of `C1R` reads a repair** (0 sequences), so `C1RP`'s output is `C1R`'s in every document, and the
  results above and below for option 1 hold for `C1RP`. All 8,426 repairs (en-dclm 618, en-nemotroncc 3,
  math-finemath 7,805) are in `C1RP`'s output as made.
- **The 42 `C1R` fixture rows** pass with `C1RP`: each row's repair at its offsets (by sha256), and the action row
  `fb9ef791d9f8f1ae` (drop → fix).
- **Cleaner v1.3 after `C1RP`** acts on a repaired character as on the same character anywhere. Each repaired character
  was followed through each rule (difflib on the text before and after the rule, by lines, then words, then
  characters). In the documents v1.3 keeps:
  - en-dclm, 181 of 547 kept: `DA-A3-002` (ftfy, which runs where it finds a mojibake marker `C1RP` leaves) makes 358
    repaired quotes straight, as it makes every quote in those documents straight. It also replaces 2 repaired `”`,
    each with 5 characters around it, by `U+2014`, and removes 6 repaired `Â`, `Ã` and `‚` in blocks it rewrites (a
    repair that gives `Â` or `Ã`, itself the start of a broken sequence, marks text encoded twice).
  - math-finemath, 7,333 of 7,357 kept: 24 go with what a rule removes (`DA-C2-001` 14 in repeated passages,
    `DA-D3-005` 7 in lines of other scripts, `DA-A1-005` 3 `U+200B`).
  - en-nemotroncc, 3 of 3 kept.
  - The 17 documents v1.3 drops (en-dclm 5, math-finemath 12) it drops without the repair too.
  - The 5 ZWJ the repair restores (3 math-finemath documents) are all kept.

Keeping repairs from these v1.3 rules would change the rules; `C1RP` keeps them from the C1 repair's own later passes.

## The gold sets hold almost none of these characters

`gold_exposure.json`: all 4,566 gold documents of 32 packs were found in the week-1 pack files. One holds one of these
characters (a `U+202F` in cadj-commits); none holds `U+200B` or a C1 control. sci-finepdfs' gold set is not in this
count (its pack file is not in the folder read); `harm_candidates.py` reads it from that file and finds no `U+202F` in
its 202 documents. A harm test on the gold sets would therefore pass these rules without testing them.
(`c1_vedic_gold.py` also looked for the gold documents in sample v0 and found none: the gold sets come from the week-1
packs.)

## Checks of the candidate rules (question 6)

`candidate_rules.py`'s three rules (`C1R`, `C1R2`, `NNBSP`) are checked on every sample-v0 document, of the packs each
would run on, that holds the character it acts on: the only documents a rule can change.

**`NNBSP` (question 3)**, `harm_candidates.json`: in en-dclm (34 documents, 365 `U+202F`), math-finemath (11, 90) and
sci-finepdfs (16, 40), the rule alone changes only `U+202F` into `U+0020`, and `clean()` after it gives `clean()`'s own
output with that mapping in every document, so no other rule acts differently. The characters around each `U+202F` are
counted in the JSON. The gold sets of all seven packs the rule would run on pass (`harm_test.py`'s functions), and
none holds a `U+202F`.

**Kept-text joiner check**, `joiner_check_candidates.json` (the check of the joiner section above):
- **No rule strips a joiner.** Strips are 0 for `C1R`, `C1R2` and `NNBSP`, alone and with `clean()` after (its
  rule-by-rule replay on the rule's output, which equals `clean()`).
- **`C1R` and `C1R2` add 5 ZWJ** in 3 math-finemath documents (`f48370564db990c9` 3, `8f850300392a7640` 1,
  `f3c45da0f958646b` 1). Each was a broken ZWJ (`E2 80 8D` read through a code page) between two parts of an emoji
  sequence (a person and a gender sign, or a person and an object), and the repair restores it. After `clean()` the
  three hold 6 ZWJ with the rule first and 1 without; these are the only documents where the joiners differ.
- The documents `NNBSP` changes hold no joiner.

**C1 regression controls**, `c1_controls.json`: 24 spans in 19 sample-v0 documents, kept as doc_id, offsets and sha256
(no text), each with what `C1R` and `C1R2` must do with it.
- 9 positive: a sequence with a C1 control that both rules repair (cp1252 punctuation, other cp1252, a math letter read
  as Greek, a character read as Thai, a broken ZWJ in an emoji).
- 4 option 2: a sequence with no C1 control that `C1R` keeps and `C1R2` repairs (read as Thai, or as cp1252).
- 11 negative: a lone C1 control, a sequence that does not decode, a run of real Greek or Thai letters. Both rules keep
  them.

Each document also pins, for each rule, the sha256 of the rule's output and the action and sha256 of `clean()`'s output
after it. `check` maps every span through the rules again and passes all 62 (24 controls, and 19 documents for each
rule). A document broken more than once (after `C1R2` it still holds a sequence that decodes under a reading `C1R2`
found broken) gives no positive or option 2 control.

**Before-and-after fixtures for a reader**, `fixtures_team1.json`: for each rule and pack, up to 20 documents the rule
changes, in the order of the sha256 of their doc_id, with one change each, picked by that hash (`C1R`: a sequence with a
C1 control; `C1R2`: a sequence without one that `C1R` leaves; `NNBSP`: a `U+202F`). Also one row for every document
whose v1.3 action changes to or from drop when the rule runs first. Last, one row for each ZWJ that `C1RP` restores
(R132 to R136): the broken sequence before, the ZWJ after.

| Rule | en-dclm | en-nemotroncc | math-finemath | sci-finepdfs |
|---|---:|---:|---:|---:|
| `C1R` | 20, and 1 action row | 1 | 20, and 5 ZWJ rows | |
| `C1R2` | 20, and 1 action row | 1 | 20 | |
| `NNBSP` | 20 | | 11 | 16 |

That is 136 rows. The other packs give none. Both action rows are `fb9ef791d9f8f1ae` (drop → fix). The ZWJ rows are in
`f48370564db990c9` (3), `8f850300392a7640` and `f3c45da0f958646b`; `C1RP`'s output equals `C1R`'s in every document,
so the `C1R` rows show `C1RP`'s output. Rebuilt with the ZWJ rows, R001 to R131 are the same as before;
`c1r_protection_check.json` read the file before they were added (sha256 `71ac2d0e…`).
- **The file has no text.** Each row keeps the doc_id, the offsets in the document and in the rule's output, and the
  sha256 of the text before and after. `check` reads sample v0 again and passes all 136, also after each sheet's labels
  (`labels_math_run.log`, `labels_english_run.log`, `labels_science_run.log`, `labels_second_run.log`).
- **`build` also writes the reading sheet:** a CSV with the text before and after (60 characters each side, the change
  marked) and an empty label column (right, harm or unsure). It holds document text, so it is kept out of the
  repository. The readers get it in three sheets by family, with the `C1R`, ZWJ and `NNBSP` rows: English 42 (with the
  action row), math 36 (with the ZWJ rows) and science 16. The `C1R2` rows are not read (option 2 is not adopted).
- **`labels` copies the readers' labels** (not the notes) into `fixtures_team1.json`. Each sheet is given as sent, as
  returned, with the reviewer's GitHub handle and the review date; a sheet may hold only some of the rows, and a row on
  no sheet given, or left blank on its sheet, keeps its label. So a second reader labels only the rows read again, on
  the first sheet, and that label replaces the first (answer 7: the second reader's label stands). The standing label
  follows that pass rule: a reading beyond it is imported with `--record-only`, which records the sheet and its row
  labels and changes no row's label.
  - **The returned rows must be the rows sent.** Every column but label and note must equal the sent sheet's (cells
    compared as parsed, so re-quoting does not matter), with no row missing or added; any difference stops the import
    before a label is copied.
  - **What is recorded, per sheet and reviewer,** in the meta's `reviews`: the reviewer's handle, the review date, the
    sha256 of the sheet as sent and as returned, its row ids, the label of each row the reviewer labelled
    (`row_labels`), its label counts, and the sha256 of the fixtures rows the labels went onto (`fixtures_rows_sha256`,
    the rows without their labels; `beaf0149…` for this file). A sheet imported again by the same reviewer replaces
    that reviewer's record; another reviewer's record of the same sheet is added, so both readers stay recorded.
  - **The sheets as sent** (sha256 `50f47c12…` English, `b9736893…` math, `38f588d8…` science) were imported against
    themselves on a copy of this file: all 94 rows match (`labels_sent_sheets_run.log`).
  - **All three sheets are read**, each imported with its record; 0 harm on any.
    - Math (36 rows), by `patilvijay23`, review date 7 Dec 2026 (`labels_math_run.log`): 34 right (`C1R` 24, the 5 ZWJ
      rows among them; `NNBSP` 10), 2 unsure (R040, `C1R`; R114, `NNBSP`).
    - English (42 rows), by `smitasasindran`, review date 7 Dec 2026 (`labels_english_run.log`): 36 right (`NNBSP` 20,
      `C1R` 16), 6 unsure, all `C1R` (R003, R010, R012, R013, R021 the drop → fix row, and R022 in en-nemotroncc).
    - Science (16 rows), by `smitasasindran`, review date 7 Dec 2026 (`labels_science_run.log`): 16 right (`NNBSP`).
    - The 42 `C1R2` rows are not read (option 2 is not adopted).
  - **The second, blind reading** (answer 9), by TSAI as `ke2-tsai`, review date 7 Dec 2026
    (`labels_second_run.log`): the 8 unsure rows and the science sheet, on the first-round sheets as sent. TSAI posted
    the sha256 of each sheet as returned; the sheets rebuilt from the sheets as sent, with only TSAI's labels filled in,
    give the same sha256 (English `4c42d411…`, math `8a09365c…`, science `7f57fb89…`). The science sheet is the same
    file as the first science reading: both readers labelled all 16 rows right, with no notes, and the reading tool
    writes the same bytes for the same labels. 23 right; R021 unsure again, which counts as harm. Before this import
    the three first-round sheets were imported again as they are, so that each first reader's record lists its row
    labels; no label changed. A replay of both imports on copies (`labels_second_replay.log`, `compare` after each step)
    shows the first step changes only the meta's `reviews`, with the rows' sha256 still `beaf0149…` and by card the same
    86 right, 8 unsure, 0 harm, and the second step leaves R021 unsure and makes the 7 other rows right; the replay's
    file equals this one. `labels_second_replay.log` names the fixtures file's commit `db527612`, its SHA before the
    Co-Authored-By lines were removed (TSAI, comment 7476128494); the same tree is `dbe180aa`. Labels now: 93 right,
    1 unsure (R021), 42 not read. A further blind reading of the 8 rows is under way. Under the pass rule, TSAI's
    second-reader labels stand.

## The fixtures under cleaner v1.4

`v14_check.py` checks each of the 136 fixture rows against main's cleaner v1.4 (`clean.py` `5589d8f4…`). For each row it
compares, by sha256, v1.4's output on the row's document (the text kept, or a drop) with the reviewed output: the row's
rule, then v1.3, which is what the readers labelled. The `C1R2` rows (not read) are checked as `C1R` rows, the rule
TSAI chose. First the 136 rows are checked against sample v0 under v1.3, as `fixtures_team1.py check` does, and on
each of the 110 documents `clean()` must give the result of the rules as run here.

Each row is in one class:
- **same:** v1.4's output equals the reviewed output.
- **still broken:** TSAI's still broken rule (answer 10) stops the C1 repair, so the row's change does not happen, and
  v1.4's output equals v1.3's on the document as it came in (after the `U+202F` card where the document holds a
  `U+202F`).
- **other card:** v1.4 also runs another of #1463's cards on the document, and its output equals v1.3's after all the
  document's reviewed rules.
- **v1.4 change:** the rest of v1.4 differs from v1.3 on the text. The rules are named whose v1.4 version, put in place
  of v1.3's one at a time in run order, makes v1.3's run give v1.4's output; a rule both cleaners run alike is not
  named.

Every row must also pass three checks:
- **cards:** #1463's cards in v1.4, run alone in v1.4's order, give the same text as the reviewed rules run in that
  order, with `C1R` under the still broken rule as `DA-A3-003` and `DA-A3-004` run it. The cards run first on their
  packs and are not in v1.3.
- **span:** the row's change, followed through each card, gives the reviewed after text (by sha256), and every other
  card leaves it as it is. Where the still broken rule stops the repair, the span stays as it came in.
- **explained:** the named rules account for the whole difference.

**Result: PASS, 136 of 136 rows** (`v14_check.json`, `v14_check_run.log`), on the fixtures file `2be3fc06…` (rows
`beaf0149…`).

| Card | Rows | Pass |
|---|---:|---:|
| `DA-A1-007` | 20 | 20 |
| `DA-A1-008` | 11 | 11 |
| `DA-A1-009` | 16 | 16 |
| `DA-A3-003` | 22 | 22 |
| `DA-A3-004` | 25 | 25 |
| `C1R2` rows, checked as `C1R` | 42 | 42 |

Classes: same 122, still broken 7, other card 0, v1.4 change 7.
- **The still broken rule stops the C1 repair in 9 rows of 5 documents.**
  - R012 (`C1R`) and R048 (`C1R2`), en-dclm `a07f094e110e812d`: v1.3 drops the document with or without the repair, so
    they are "same".
  - In the other 7 the reviewed repair does not happen, and v1.4 gives v1.3's output: R015 and R050 (en-dclm
    `610201431e8ed457`), R021 and R063 (en-dclm `fb9ef791d9f8f1ae`), R061 (en-dclm `0563d90c498965c4`, the document
    encoded twice), R040 and R072 (math-finemath `7f58e75e82cd91dd`).
- **R021 and R063, the two action rows, go from kept to drop:** v1.3's drop stands, as TSAI ruled (answers 10 and 11).
  No other row's action changes.
- **R015 and R040 are labelled right, and v1.4 no longer makes their repair.** The other rows of their documents, R050
  and R072, are `C1R2` rows, which were not read.
- **The 7 v1.4 change rows** are science `NNBSP` rows (R116, R119, R121, R122, R124, R129, R131, all labelled right).
  The `U+202F` card gives the reviewed text, and on the text after it v1.4's `DA-F1-007` (option A, #1450) alone
  accounts for the difference from v1.3.
- **Only the 110 fixture documents are checked here.** #1557's counts on sample v0 (15 en-dclm and 11 math-finemath
  documents the still broken rule leaves as they came in) are not checked again.

## The fixtures under cleaner v1.5 (7 Dec)

TSAI (comment 7491043834) asked for the same check on cleaner v1.5, the pin on main since #1590 and #1605 (`clean.py`
`2cac1622…`). v1.5 is v1.4 with five rules switched off (`DISABLED_RULES`: `DA-A6-001`, `DA-B4-001`, `DA-D3-005`,
`DA-D6-001`, `DB-C5-007`), which its `_run` skips, and two more packs registered (math-nemotron-cc-math and
en-finepdfs-edu, which hold no fixture row). `v14_check.py` now skips the rules in a cleaner's `DISABLED_RULES` too
(v1.3 and v1.4 have none), so a rule v1.5 switches off counts as a rule only v1.3 runs. A row whose output it changes
is a "v1.5 change" that names it.

**Result: PASS, 136 of 136 rows** (`v1_5/v15_check.json`, `v1_5/v15_check_run.log`), on the same fixtures file
(`2be3fc06…`, rows `beaf0149…`). Every card passes as under v1.4: `DA-A1-007` 20, `DA-A1-008` 11, `DA-A1-009` 16,
`DA-A3-003` 22, `DA-A3-004` 25, and the 42 `C1R2` rows.

Classes: same 120, still broken 7, other card 0, v1.5 change 9.
- **R024 and R065 move from same to v1.5 change, named `DA-D3-005`.** Both are `DA-A3-004` rows of one math-finemath
  document (`f59826f733ebd91a`): R024 (`C1R`, labelled right) and R065 (`C1R2`, not read). The cards and the span pass
  as before. On the text after the cards, v1.3 then runs `DA-D3-005` (lines mostly in another script) and v1.5 does
  not, so v1.5 keeps a different text (sha256 `0997de4d…`; the reviewed output is `1c8aefcc…`). Both keep the
  document.
- **The cause, checked:** v1.5's `clean.py` with only `DA-D3-005` in `DISABLED_RULES` (v1.4 with that one rule off,
  plus #1605's two packs) gives the same rows and summary as v1.5 (`v1_5/v15_only_DA-D3-005_run.log`). The other four
  rules change no fixture row.
- **The rest is as under v1.4:** the still broken rule stops the C1 repair in the same 9 rows; R021 and R063 go from
  kept to drop, and no other action changes. The 7 science `NNBSP` rows are v1.5 changes named `DA-F1-007`.
- **v1.4 again, with this `v14_check.py`:** PASS, 136 of 136. Its JSON equals the committed `v14_check.json`
  (`f9a15474…`), and its log (`v1_5/v14_recheck_run.log`) differs from `v14_check_run.log` only in the times.
- **The `DA-D3-005` counts above** (the joiner table, and the 7 repaired characters in the `C1RP` check) are under
  v1.3, where the rule is on.

## Nepali

`nepali_counts.json`, `nepali_nnbsp_context_run.log` (27.7 MB downloaded, counts only):

| Pack, sample | Documents | `U+202F` | `U+200B` | C1 |
|---|---:|---:|---:|---:|
| `ind-ne-fw2`, 2 row groups | 2,000 | 0 | 0 | 0 |
| `ind-ne-indiccorp`, eight 1 MiB ranges | 14,306 | 801 in 274 documents (1.9%) | 16 | 2 |

Every `U+202F` in the Nepali IndicCorp sample sits between a letter and the punctuation after it: 790 before the danda `।`
(`U+0964`), 10 before `?`, 1 before `!`. It is a thin gap before the sentence-ending mark, not a word separator. There is no
Nepali gold set and no Nepali reader yet. Mapping it to a plain space changes only that code point and keeps the gap the
writer typed, so a byte-level check can show the change without a reader. Deleting it would join the word and the danda,
which needs a Nepali reader to judge. TSAI's answer is to delete it (question 3), so its harm test waits for a Nepali
reader.

How each pack writes the danda after a word (same samples):

| Pack, sample | Letter + space + `।` | Letter + `।` | Letter + `U+202F` + `।` | Letter + no-break space + `।` |
|---|---:|---:|---:|---:|
| `ind-ne-fw2` | 32,507 (1,743 documents) | 12,975 (669) | 0 | 0 |
| `ind-ne-indiccorp` | 17,941 (7,556 documents) | 10,611 (4,649) | 790 (268) | 0 |

A space before the danda is the more common form in both packs (71% and 63% of space-or-nothing). So a plain space also
follows how the pack already writes the danda.

## Vedic signs

`ind-sa-fw2` holds 1,998 Vedic Extensions characters (`U+1CD0`–`U+1CFF`) and 2,102 Devanagari Extended characters
(`U+A8E0`–`U+A8FF`); no other Indic pack holds any. They are Sanskrit's own characters, so they are left out of this
proposal on purpose.

## TSAI's answers (#1463)

Each question as it was asked, then TSAI's answer.

1. **`U+200B` in the Indic packs.** Asked: delete it in a run, at a document edge or next to a space, as the Marathi and
   Telugu A1 rules already do (ZWNJ and ZWJ untouched), but keep every `U+200B` that follows a virama, in a run too,
   until native readers approve a treatment (533 here: Dogri 531, Hindi 1, Nepali 1); between two letters of the same
   script (Hindi 52, Punjabi 1, Konkani 2), delete it only where a reader agrees.
   **Answer:** strip it in every Indic pack in runs, at document edges and next to a space, and keep it after a virama.
2. **C1 controls.** Asked: repair broken UTF-8 as whole sequences, with a cp1252 that lets the five undefined bytes
   through (as ftfy does), in math and in English before `DA-A2-008` deletes them.
   **Answer:** repair them as whole sequences, like ftfy, before the English and math deletion rule.
   **Choice** (comment 7459798936): option 1, with repaired sequences protected from later passes (`C1RP`, "Option 1,
   protected"); option 2 risks changing legitimate multilingual text.
3. **`U+202F`.** Asked: in English, math and science, map it to a plain space or keep it; in Nepali, before the danda,
   make it a plain space (deleting it would need a Nepali reader).
   **Answer:** a plain space in English, math and science; in Nepali, deleted before the danda.
4. **Code, code-adjacent and Vedic characters.** Asked: leave them as they are for now.
   **Answer:** code and code-adjacent packs stay unchanged.
5. **Versioning.** Asked: keep the rules apart from #1450's pack registration until they are approved, and which version
   takes them.
   **Answer:** the rules go into cleaner v1.4 (#1450). A rule moves the `clean.py` pin, so the #1449 preflight reruns
   once.
6. **Harm test.** Asked: targeted before-and-after fixtures reviewed by an independent reader, with a kept-text joiner
   check (no strips); for Nepali, with no reader yet, a byte-level check.
   **Answer:** a second reader's before-and-after review of changed sample documents is the harm test, with ZWNJ and
   ZWJ counts unchanged.
7. **What passes a card** (comment 7470154727, after the math sheet). Asked: how many harm rows a card may have, and
   what an unsure row counts as. Proposed: no harm row, and a second, blind reading of each unsure row.
   **Answer** (comment 7470192049, both proposals accepted): no harm row on a card. One harm row sends the card back;
   the rule is changed and its rows are read again. Another reader reads each unsure row blind, and that label stands;
   unsure again counts as harm. Each card in #1450 records its readers, the review dates and the sha256 of each sheet.
   The pin stays on v1.3 until every card passes.
8. **Joiners a repair restores** (comments 7461161821 and 7469132293). Asked: does "ZWNJ and ZWJ counts unchanged"
   allow the 5 broken ZWJ that `C1RP` restores in 3 math-finemath documents (rows R132 to R136)?
   **Answer** (comment 7473288398): the 5 rows are all labelled right in the review, and TSAI confirms them. In the
   same comment: **the production cleaner is v1.4.**
9. **The second reading of the 8 unsure rows** (answer 7). **Answer** (comment 7473981860): TSAI read them blind as
   `ke2-tsai`, with the science sheet: 23 of the 24 rows right, R021 unsure. Unsure again counts as harm, so R021
   sends `DA-A3-003` back.
10. **R021, a text garbled more than once** (answer 9). **Answer** (#1557, commit `4939ffa6`, merged in `399d214d`): if
    the C1 repair leaves a C1 control, or `Ã` or `Â` followed by a C1 control or `U+00A0`, `DA-A3-003` and `DA-A3-004`
    repair nothing in that document, and v1.3's action stands. On sample v0 this leaves 15 en-dclm and 11
    math-finemath documents as they came in: R021 goes back from fix to drop, and 3 math-finemath documents from fix
    to keep. #1557 also moves the pin to cleaner v1.4, `clean.py` sha256 `6af615c1…`. #1558 (merged in `9488e098`)
    then registers 27 more packs in v1.4, at `clean.py` sha256 `5589d8f4…`. The pin on main has since moved to v1.5
    (#1590, then #1605: `2cac1622…`).
11. **Ready to leave draft** (comment 7476128494, after #1557 and #1558). **Answer:** before this leaves draft,
    rewrite the 10 commit messages that carry a Co-Authored-By line; the pin to check against is `5589d8f4…` (the v1.4
    check above). The 5 restored ZWJ rows are confirmed, R021 is settled by the ruling of answer 10 (a document still
    broken after the C1 repair keeps v1.3's drop), and this PR can then be marked ready.

Not in TSAI's answers: a lone `U+200B` between two letters stays, as Team 2's `DB-A1-003` (#1529) keeps it, and
Sanskrit's Vedic signs stay as they are.

**Still open:**
- **Team 2's cards:** `DB-A1-003` and `DB-A1-004` are not in v1.4: the pin moved without them. Team 1's question on
  #1557 (comment 7474579741), whether they go into v1.4 before the pin moves, is unanswered.
- **Nepali reader:** the harm test for deleting `U+202F` before the danda needs one, and Team 2 has none yet.

## Owners

- **Team 1, `DA-*` rules:** English, math, science and code (C1 controls, `U+202F`).
- **Team 2, `DB-*` rules:** Indic and code-adjacent. Team 2 takes the Indic `U+200B` and Nepali `U+202F` rules (TSAI's
  answers 1 and 3) and their second reader's before-and-after review (6 Dec). Team 2 posted the two cards and their
  checks on #1529 (comment 7473489014). They are not in v1.4: the pin moved without them, and Team 1's question on
  #1557 (comment 7474579741) is unanswered. Team 2 has no Nepali reader yet.

## Plan

1. Write medicine cards for the answered rules into cleaner v1.4 (#1450), regenerated with the builder, so no file on
   main changes. **Done for `U+202F` in English, math and science** (#1450): `DA-A1-007`, `DA-A1-008` and `DA-A1-009`,
   with steps 3 and 5 for them. **Done for the C1 repair** (#1450, commit `733c7399`): `DA-A3-003` and `DA-A3-004`
   from `C1RP`; TSAI added the still broken rule to both in #1557 (answer 10). Team 2's Indic `U+200B` and Nepali
   `U+202F` cards, `DB-A1-003` and `DB-A1-004`, are posted on #1529 (comment 7473489014) and are not in v1.4.
2. Harm test as TSAI answered (question 6): a second reader's before-and-after review of changed sample documents
   (`fixtures_team1.py` for Team 1's rules), with ZWNJ and ZWJ counts unchanged (`joiner_check_candidates.py` and
   `joiner_trace.py` on the rules as written). `c1_controls.py check` runs on the C1 rule as written, and a gold-set
   harm test where gold documents hold the characters. **Pass rule** (TSAI, answer 7): no harm row on a card, and each
   unsure row read again blind by another reader, whose label stands. **All three sheets read** (94 rows: 86 right, 8
   unsure, 0 harm). By card: `DA-A1-007` 20 right; `DA-A1-008` 10 right, 1 unsure (R114); `DA-A1-009` 16 right;
   `DA-A3-003` 16 right, 6 unsure; `DA-A3-004` 24 right, 1 unsure (R040). TSAI confirms the 5 ZWJ rows (answer 8).
   **Second, blind reading** (TSAI, answer 9): 23 right, R021 unsure. By card after it: `DA-A1-007` 20 right,
   `DA-A1-008` 11 right and `DA-A1-009` 16 right, with no harm or unsure row; `DA-A3-003` 21 right and R021 unsure
   (counted as harm), `DA-A3-004` 25 right. TSAI changed both C1 cards in #1557 (answer 10) and settled R021 by that
   ruling (answer 11). **v1.4 check:** all 136 rows pass against main's `clean.py` (`5589d8f4…`). **v1.5 check:** all
   136 rows pass against `2cac1622…`; R024 and R065 change because `DA-D3-005` is off.
3. Run the full sample v0: the output changes only where these characters are, and is byte-identical everywhere else.
4. The `clean.py` pin moved to v1.4 (#1557, then #1558: `5589d8f4…`), so the #1449 preflight reruns once. It has
   since moved to v1.5 (#1590, then #1605: `2cac1622…`).
5. Add tests, the speed-rule timings and logs.

## Speed and runs (one laptop, CPU, Python 3.12)

| Script | What | Wall time |
|---|---|---:|
| `count_raw_byte_chars.py` | 12 RE2 counts over every document's text, in pyarrow batches of 50,000; no Python loop over rows | 105.8 s (1,444,766 docs) |
| `count_after_clean.py` | selects the 7,310 documents with pyarrow, runs `clean()` on each (the cleaner works one document at a time), recounts with pyarrow | 38.0 s |
| `c1_vedic_gold.py` | per-code-point C1 counts and Vedic-sign counts with pyarrow; `clean()` on the selected documents | 70.8 s |
| `gold_exposure.py` | the 4,566 gold documents, selected with pyarrow; `clean()` on the ones that hold a character | 1.4 s |
| `nepali_sample.py` | two row groups and eight ranges over HTTP (27.7 MB, 13 requests), then pyarrow counts | 16.4 s; rerun 23.3 s |
| `nepali_nnbsp_context.py` | eight ranges over HTTP (8.4 MB, 8 requests), then pyarrow counts | 7.8 s; rerun 7.7 s |
| `zwsp_contexts.py` | pyarrow `split_pattern` on the documents that hold a `U+200B`, numpy for each one's neighbours; sample v0's Indic packs in batches of 50,000, and the IndicCorp ranges over HTTP (52.8 MB, 50 requests) | 60.2 s; rerun 60.3 s |
| `joiner_trace.py` | selects the 375 documents with pyarrow, replays the rules one at a time on each (the cleaner works one document at a time), runs `clean()` to check, and aligns texts with difflib only where a rule changes the number of joiners | 55.9 s |
| `harm_candidates.py` | each rule on the gold sets of its packs (13 runs over 7 gold sets) through `harm_test.py`'s functions; on sample v0, selects with pyarrow the documents that hold a C1 control or a `U+202F`, and runs each rule and `clean()` on each (one document at a time, as they work); counts with pyarrow | 17.5 s |
| `c1r_option2_count.py` | the 6 gold sets; the same sample-v0 selection, with `C1R`, `C1R2` and `clean()` after each, one document at a time | 10.6 s |
| `joiner_check_candidates.py` | the same selection; each rule, then `clean()`, one document at a time; difflib only in changed documents that hold a joiner | 19.9 s |
| `c1_controls.py` | `build`: candidate documents of three packs selected with pyarrow, the rules and `clean()` on each; `check`: the 19 documents read again by doc_id | 6.8 s; 2.0 s |
| `fixtures_team1.py` | `build`: the same selection, each rule and `clean()` before and after it on each changed document, and `C1RP` on each document with a C1 control for the ZWJ rows; `check`: the rows' documents read again by doc_id; `labels`: each returned sheet checked against the sheet as sent and the fixtures, no pack files | 24.3 s; 4.6 s; 0.25 s (the 3 sheets as sent); 0.82 s, 0.46 s and 2.39 s (the math, English and science sheets), each then check 3.7 s, 3.5 s and 3.8 s; 0.27 s and 0.27 s (the first-round sheets again, then the second reading), then check 3.4 s; the replay of those two imports on copies, 0.43 s and 0.37 s, with `compare` 0.35 s and 0.38 s |
| `c1r_protection_check.py` | the 517 documents with a C1 control, selected with pyarrow; `C1R` pass by pass and `C1RP` on each, then `clean()` rule by rule on `C1RP`'s output (one document at a time, as they work), checked against `clean()`; difflib (lines, then words, then characters) only where a rule changes a document with a repair | 60.4 s |
| `v14_check.py` | `fixtures_team1.py check` on the 136 rows; the 110 documents selected with pyarrow; on each, v1.3, v1.4 and the reviewed rules (one document at a time, as they work); difflib lines up the two cleaners' rule lists (rule ids, no text) only for a v1.4 change row. Stages: load 0.17 s, fixtures check 3.43 s, read documents 0.47 s, check rows 6.13 s, write 0.01 s | 10.7 s |
| `v14_check.py` on v1.5 (7 Dec) | the same, with v1.5's `DISABLED_RULES` skipped. Stages: load 0.12 s, fixtures check 2.83 s, read documents 0.69 s, check rows 5.93 s, write 0.01 s. v1.4 again: 9.9 s; v1.5 with only `DA-D3-005` off: 10.7 s | 10.0 s |

From the repository root (`<sample v0>` is the folder holding the 86 parts as `<pack>/<split folder>/part-*.parquet`;
`<week-1 packs>` holds `<pack>.parquet`):

```
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_raw_byte_chars.py <sample v0> raw_byte_chars_sample_v0.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_after_clean.py teams/01-data-a/spec_v1_3/clean.py <sample v0> after_clean_v13.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_vedic_gold.py teams/01-data-a/spec_v1_3/clean.py <sample v0> . c1_vedic_gold.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/gold_exposure.py teams/01-data-a/spec_v1_3/clean.py <week-1 packs> . gold_exposure.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/nepali_sample.py nepali_counts.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/nepali_nnbsp_context.py
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/zwsp_contexts.py <sample v0> zwsp_contexts.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/joiner_trace.py teams/01-data-a/spec_v1_3/clean.py <sample v0> joiner_trace.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/harm_candidates.py teams/01-data-a/spec_v1_3/clean.py <week-1 packs> <sample v0> harm_candidates.json --pack sci-finepdfs=<sci-finepdfs.parquet>
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1r_option2_count.py teams/01-data-a/spec_v1_3/clean.py <week-1 packs> <sample v0> c1r_option2_count.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/joiner_check_candidates.py teams/01-data-a/spec_v1_3/clean.py <sample v0> joiner_check_candidates.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_controls.py build teams/01-data-a/spec_v1_3/clean.py <sample v0> c1_controls.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_controls.py check teams/01-data-a/spec_v1_3/clean.py <sample v0> c1_controls.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py build teams/01-data-a/spec_v1_3/clean.py <sample v0> fixtures_team1.json <reading sheet.csv>
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py check teams/01-data-a/spec_v1_3/clean.py <sample v0> fixtures_team1.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py labels fixtures_team1.json --sheet <sent sheet.csv> <returned sheet.csv> <reviewer> <YYYY-MM-DD>
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py compare <fixtures file before.json> <fixtures file after.json>
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1r_protection_check.py teams/01-data-a/spec_v1_3/clean.py <sample v0> c1r_protection_check.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/v14_check.py teams/01-data-a/spec_v1_3/clean.py <v1.4 clean.py> <sample v0> teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.json teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/v14_check.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/v14_check.py teams/01-data-a/spec_v1_3/clean.py <v1.5 clean.py> <sample v0> teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.json teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/v1_5/v15_check.json
```

`<sci-finepdfs.parquet>` is sci-finepdfs' week-1 pack file, which is not in `<week-1 packs>`. `<v1.4 clean.py>` is a
copy of main's `teams/01-data-a/spec_v1_4/clean.py` (sha256 `5589d8f4…`), and `<v1.5 clean.py>` a copy of main's
`teams/01-data-a/spec_v1_5/clean.py` (sha256 `2cac1622…`). The v1.4 check was run again on 7 Dec with its output
outside the repository, then compared with `v14_check.json` by `cmp`. The `DA-D3-005` check ran on a copy of
`<v1.5 clean.py>` whose `DISABLED_RULES` holds only `DA-D3-005` (sha256 `de95b01e…`), with its output outside the
repository. `<reading sheet.csv>` is a path outside the repository. `labels` takes one `--sheet` per reading sheet;
`<reviewer>` is the reader's GitHub handle; `--record-only` records the sheets and changes no label. `compare` reads
two copies of the fixtures file.

The logs are `count_run.log`, `after_clean_run.log`, `c1_vedic_gold_run.log`, `gold_exposure_run.log`,
`nepali_sample_run.log`, `nepali_nnbsp_context_run.log`, `zwsp_contexts_run.log`, `joiner_trace_run.log`,
`harm_candidates_run.log`, `c1r_option2_count_run.log`, `joiner_check_candidates_run.log`, `c1_controls_build_run.log`,
`c1_controls_check_run.log`, `fixtures_build_run.log`, `fixtures_check_run.log`, `c1r_protection_check_run.log`,
`range_rerun_run.log` (the three range scripts again, with `8a447c94…`), `labels_sent_sheets_run.log`,
`labels_math_run.log`, `labels_english_run.log`, `labels_science_run.log`, `labels_second_run.log`,
`labels_second_replay.log` and `v14_check_run.log`; in `v1_5/`, `inputs.txt` (the sha256 of the three cleaners and
the fixtures file, checked before the 7 Dec runs), `v15_check_run.log`, `v14_recheck_run.log` and
`v15_only_DA-D3-005_run.log`. No document text is printed or written, apart from the reading sheet
`fixtures_team1.py build` writes outside the repository.

Tests of the range reader and of the three range scripts through it, with stand-in HTTP answers (no network):

```
python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_range_read.py
```

Output in `tests_range_read.txt`: 27 passed.

Tests of the candidate rules and of the five scripts that check them, on small made-up documents and stand-in cleaners
(no pack files):

```
python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_candidate_rules.py teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_harm_candidates.py teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_c1r_option2_count.py teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_joiner_check_candidates.py teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_c1_controls.py teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_fixtures_team1.py
```

Output in `tests_candidates.txt`: 59 passed.

Tests of `C1RP` and its check, on small made-up documents and a stand-in cleaner (no pack files):

```
python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_c1r_protection.py
```

Output in `tests_c1r_protection.txt`: 11 passed.

Tests of `v14_check.py`, on a small made-up sample v0 and stand-in v1.3, v1.4 and v1.5 cleaners (no pack files):

```
python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_v14_check.py
```

Output in `tests_v14_check.txt`: 10 passed (before the v1.5 test). With it, in `v1_5/tests_v14_check.txt`: 11 passed.
The other tests above, run again in one command on 7 Dec (`v1_5/tests_folder.txt`): 97 passed.

**Audit of `v14_check.py` and `test_v14_check.py`** (the speed rule's three `grep` patterns): no hits, on 7 Dec too.
Its loops are over the 136 rows, the 110 documents (one at a time, as `clean()` works) and the rule lists.

## Not done

Open:
- **Team 2's cards:** `DB-A1-003` and `DB-A1-004` (#1529) are not in v1.4; asked on #1557 (comment 7474579741),
  unanswered.
- **Nepali reader:** Team 2 has none yet for the harm test of deleting `U+202F` before the danda.

Limits of these measurements:
- **The 11 packs from #1450 are measured only in part.** The 7 IndicCorp packs: `U+200B` and where it sits, on range
  samples (eight 1 MiB ranges each; Dogri the whole file); for Nepali also `U+202F`, C1 controls and the danda forms.
  `U+202F`, C1 controls and the joiners are not counted on the other 6 IndicCorp packs. The 2 code, 1 math and 1
  science packs are not measured.
- **The Nepali FineWeb-2 sample is small:** 2,000 of about 3.5 million documents in one of its two files.
- **The IndicCorp samples are small:** eight 1 MiB ranges per file; Dogri's is the whole file.
- **No tests** for `count_raw_byte_chars.py`, `count_after_clean.py`, `c1_vedic_gold.py`, `gold_exposure.py` and
  `joiner_trace.py`, which are measurement scripts.
- **The v1.4 and v1.5 checks cover the 110 fixture documents only,** not #1557's counts on sample v0, nor the rest of
  sample v0 under v1.5.
- **Sync check:** TODO on CUDA. There is no GPU code: every script here, `v14_check.py` included, runs on the CPU.
