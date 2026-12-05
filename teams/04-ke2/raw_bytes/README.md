# T04 task 3: words that fall into raw bytes

Briefing of Sat 5 Dec, Team 4: *Report findings on words that fall into raw bytes.* Tokenizer: the frozen p1536 (`e6b93a93…`).

## Findings

1. **1,135 of p1536's 131,072 ids are only part of a character**: their exact bytes are not valid UTF-8 on their own. 128 are
   single bytes, 493 are fragments with no whole character, and 514 hold whole characters plus the start or end of a neighbour.
2. **In production text, a word falls into raw bytes mostly because a merge cuts one of its characters, not because the
   character is rare.** Common words such as ଅନୁଗୁଳ (Odia), సాంఘిక (Telugu) and सम्झौता (Nepali) are written with a token
   that holds whole letters plus the first bytes of the next letter, and a second token with the rest. Characters that the
   tokenizer can only write as raw bytes are rare: 0.01% to 0.1% of words in most languages.
3. **The share of words with a split character runs from 0.10% (Hindi) to 1.66% (Odia) and 4.70% (Sanskrit)**, against 0.02%
   for English. A split word costs two to three times the tokens of a whole word (Odia 4.04 against 2.07, Telugu 4.83 against
   2.35, Malayalam 8.42 against 2.73).
4. **Where characters have no merge at all, most of them are text-quality problems, not words**: the zero-width space U+200B
   (1,723 of Malayalam's 1,781 such characters, 360 of Kannada's 389), U+202F in Nepali, mis-decoded Windows-1252 quotes (C1
   controls) in English, and Vedic accent signs in Sanskrit.
5. **KE2 keeps every one of these ids exact.** The raw byte table KAS reads has 131,072 distinct rows. The decode table
   (`decode([id])`) turns all 1,135 into U+FFFD and merges 864 of them into 10 rows, so nothing in KE2 should read the decode
   table, and text from generated ids must be decoded as a whole sequence, never one id at a time.
6. **Two findings for the data run.** IndicCorpV2's `hi-1/2/3.txt` are byte splits of one file: `hi-3.txt` starts with the last
   byte of a character whose first two bytes end `hi-2.txt` (ह = `e0 a4 | b9`). And a byte-range cut lands inside a character
   about half the time in Indic text: 23 of the 48 cuts in this sample, and inside a line at 31 of 32 range ends. The `.txt`
   converter for byte-range pieces (due 18:00 IST) needs to cut at a newline and to join the file joints.

## Definitions

A token is **partial** when its exact bytes (the KE2 raw byte table, `results/tables/p1536-s0/raw_table_P32.npz`, file sha256
`e19a6cae…`) are not valid UTF-8. `partial_ids.py` gives each id a kind:

| Kind | Bytes | ids |
|---|---|---:|
| `lone_lead` | one UTF-8 lead byte (0xC2 to 0xF4) | 51 |
| `lone_cont` | one continuation byte (0x80 to 0xBF) | 64 |
| `lone_never` | one byte never valid in UTF-8 (0xC0, 0xC1, 0xF5 to 0xFF) | 13 |
| `fragment` | several bytes, no whole character | 493 |
| `cut_tail` | whole characters, then the first bytes of one more | 420 |
| `cut_head` | the last bytes of a character, then whole characters | 92 |
| `cut_both` | both | 2 |

A **character falls into raw bytes** when no token holds it whole. `words_in_bytes.py` gives each such character a cause:

| Cause | What happened | Example (tokens as bytes) |
|---|---|---|
| bytes (no merge) | every token holding part of it is a lone byte or a fragment | ` वह` + ZWSP: `20 e0 a4 b5 e0 a4 b9`, `e2 80`, `8b` |
| space merge | the space before it was merged with its first bytes | ` ऎसा`: `20 e0 a4`, `8e`, `e0 a4 b8 e0 a4 be` |
| letter merge | a token holding part of it also holds whole letters | ` गर्व`: `20 e0 a4 97 e0 a4 b0 e0 a5 8d e0 a4` (गर् + the start of व), `b5` |

A **word** is a run of non-space characters; it falls into raw bytes when one of its characters does.

## Step 1: the vocabulary

`results/partial_ids_p1536.json` lists all 1,135 ids with their bytes, kind, the script their bytes point at
(`ke2.script_class`), the whole characters inside them, and their count on the tokenizer's training text.

- **Scripts** (the lead-byte hint of `ke2.script_class`, `by_points_at` in the JSON), all 1,135:

| Bytes point at | ids |
|---|---:|
| CJK (3-byte, E4 to E9) | 386 |
| Hangul (3-byte, EA to ED) | 164 |
| Continuation bytes only (no lead byte) | 116 |
| Odia 85, Telugu 55, Gujarati 34, Bengali 31, Malayalam 25, Devanagari 24, Tamil 18, Gurmukhi 18, Kannada 14 | 304 |
| Latin extended, Greek, Cyrillic (2-byte) | 48 |
| Punctuation and math symbols (3-byte, E2) | 36 |
| Emoji and other supplementary planes (4-byte) | 27 |
| Sinhala, Thai, Tibetan and other E0 blocks outside the nine (3-byte, E0) | 15 |
| Georgian, Cherokee and other E1 blocks (3-byte, E1) | 13 |
| Fullwidth forms and specials (3-byte, EF) | 12 |
| Kana and CJK punctuation (3-byte, E3) | 11 |
| A Brahmic block that the bytes do not decide (E0 with no second byte) | 2 |
| Private use (3-byte, EE) | 1 |
- **Decode table**: every partial id decodes to a string with U+FFFD; 864 of them share their decoded row with another id
  (10 groups, 867 ids; the table manifest's `n_colliding_tokens` of 857 counts the ids beyond the first in each group). The raw
  table has 131,072 distinct rows. 9 more ids hold a literal U+FFFD in their vocabulary text, which is why the manifest counts
  1,144 rows with U+FFFD.
- **Use in the tokenizer's own training text** (Team 3's p1536 counts, 144,239,593 tokens, `03-tokenizer/counts/`): 0.50% of
  tokens are partial. **210 partial ids never occur there.** Checked three ways, 210 each: the JSON's
  `train_text.partial_ids_never_used`; the ids in the JSON's `ids` list with `train_count` 0; and the partial ids that appear in
  none of the 15 files of `p1536_counts_by_source.json`. `tests/test_raw_bytes.py` checks the first two agree. By kind: 133
  fragments, 49 cut tails, 13 never-valid bytes (all 13 of them; such bytes cannot occur in UTF-8 text), 9 cut heads, 6 lead
  bytes. By what the bytes point at: 94 Hangul, 70 CJK, 28 continuation bytes only, 18 others. By file:

| File | Partial tokens | File | Partial tokens |
|---|---:|---|---:|
| `corpus_s0/Or.txt` | 2.08% | `corpus60/Kn.txt` | 0.28% |
| `corpus60/Te.txt` | 1.07% | `corpus60/Ta.txt` | 0.27% |
| `corpus_s0/Gu.txt` | 0.73% | `corpus60/Mr.txt` | 0.22% |
| `corpus60/Pa.txt` | 0.42% | `corpus_s0/Mr.txt` | 0.21% |
| `corpus60/Ml.txt` | 0.39% | `corpus60/Hi.txt` | 0.18% |
| `corpus60/Bn.txt` | 0.37% | `corpus_s0/Hi.txt` | 0.16% |
| `corpus60/As.txt` | 0.29% | `usage/Code.txt` | 0.06% |
| | | `usage/En.txt` | 0.03% |

## Step 2: production text

Text: ai4bharat/IndicCorpV2 at revision `2d7285e6`, the source TSAI measured on 5 Dec, one `.txt` file per language (`hi-3.txt`
for Hindi, the file TSAI measured). Two ranges of 1 MiB per file, at the start and at the middle, by HTTP range request. A document
is one non-empty line (TSAI's ruling); each range is trimmed to whole lines. The text stays in memory; only counts are kept.
`results/words_in_bytes_indiccorpv2.json` has every number below and, per language, the most frequent split words and characters
for each cause.

Share of words, sorted by the share with a split character (a word can have more than one cause):

| Lang | Words | Split words | bytes (no merge) | space merge | letter merge | Partial tokens | Tokens per word, whole | Tokens per word, split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sa | 74,177 | 4.70% | 2.59% | 0.21% | 1.98% | 2.85% | 3.98 | 9.55 |
| or | 116,000 | 1.66% | 0.04% | 0.08% | 1.56% | 1.57% | 2.07 | 4.04 |
| te | 96,974 | 1.31% | 0.09% | 0.05% | 1.18% | 1.12% | 2.35 | 4.83 |
| ml | 74,062 | 1.30% | 0.86% | 0.07% | 0.39% | 2.03% | 2.73 | 8.42 |
| ne | 121,328 | 1.22% | 0.03% | 0.01% | 1.19% | 1.25% | 2.14 | 4.66 |
| gu | 132,771 | 0.80% | 0.02% | 0.02% | 0.77% | 0.85% | 1.87 | 4.19 |
| kn | 93,441 | 0.60% | 0.33% | 0.03% | 0.24% | 0.58% | 2.35 | 5.47 |
| mai | 145,410 | 0.55% | 0.08% | 0.05% | 0.42% | 0.51% | 2.20 | 4.65 |
| ta | 84,754 | 0.36% | 0.10% | 0.05% | 0.23% | 0.36% | 2.33 | 6.56 |
| as | 116,857 | 0.33% | 0.06% | 0.04% | 0.23% | 0.32% | 2.08 | 4.53 |
| bn | 118,433 | 0.31% | 0.03% | 0.03% | 0.26% | 0.34% | 2.02 | 4.80 |
| pa | 161,653 | 0.29% | 0.04% | 0.04% | 0.21% | 0.35% | 1.65 | 4.15 |
| gom | 126,186 | 0.23% | 0.03% | 0.02% | 0.18% | 0.22% | 2.06 | 4.89 |
| mr | 114,799 | 0.20% | 0.02% | 0.02% | 0.16% | 0.21% | 1.89 | 4.59 |
| hi | 159,615 | 0.10% | 0.01% | 0.01% | 0.08% | 0.13% | 1.48 | 3.68 |
| en | 343,234 | 0.02% | 0.01% | 0.01% | 0.00% | 0.03% | 1.30 | 4.49 |

Most frequent split characters and words:

| Lang | Letter merge: letters cut | Letter merge: words | No merge: characters |
|---|---|---|---|
| sa | ः ऽ ञ ह | दुर्हार्दो, विदुः, किञ्च | Vedic U+1CDA (1,167), U+A8F3 (510), U+A8F4 (97) |
| or | ଥ ଛ ଙ ଆ | ଦାରିଙ୍ଗବାଡ଼ି, ଅନୁଗୁଳ | U+0B64 (11, unassigned), ଓ, ଠ |
| te | ఘ ఆ జ స | సాంఘిక, బోర్డు, న్యూఢిల్లీ | U+200B (74), ఢ, ఊ |
| ml | ഡ ഗ ഞ ജ | ഡിഗ്രി, സിഇഒ, കോവിഡിന്റെ | U+200B (1,723), U+1F940 (29) |
| ne | छ ँ इ ङ | सम्झौता, फिर्ता, दिइएको | U+202F (167), ÷ (18), Œ (5, legacy-font text) |
| gu | થ શ ગ ઃ | સાજા, અર્થે | U+200B (7), ઁ, ઙ |
| kn | ಫ ಢ ಟ ಜ | ಬ್ಯಾನರ್ಜಿ, ವಿಟ್ಲ, ಗಾಢ | U+200B (360), ಔ (14) |
| hi | ग ए ़ ढ | कुएं, विडियो, गर्व | U+200B (6), U+1F50A (5), ऩ (4) |
| en | | | C1 controls U+0092, U+0094 (Windows-1252 quotes read as Latin-1) |

## What this means for KE2

- **Input (KAS)**: every partial id has its own exact row in the raw byte table, so KAS gives each a distinct input. This holds
  only for the raw table; the decode table would give 864 of them the same row as another id. Team 4's runs read the raw table
  (`raw_table_P32.npz`, as in #1329).
- **Output (the KAS head and its sampled loss)**: a split character takes two or more predictions, and a split word two to three
  times the positions of a whole one. The head scores partial ids like any other; the sampled loss uses the correct row plus the sample,
  so nothing about them needs a special case. Text from generated ids must be decoded as one byte sequence: `decode([id])` of a
  partial id is U+FFFD.
- **The 1M dictionary** (units of base tokens, pin `457fea39`): a unit whose boundary falls between the two tokens of a split
  character has partial bytes too. Not measured here: the dictionary file is not in any repository I can read.

## For the data run

- **IndicCorpV2 file joints.** `hi-1.txt`, `hi-2.txt` and `hi-3.txt` are each 26,661,096,882 bytes: one file split by byte count.
  The `hi-1`/`hi-2` joint cuts a line inside a word (between two characters). The `hi-2`/`hi-3` joint cuts a line and a character:
  `hi-2.txt` ends with `e0 a4` and `hi-3.txt` starts with `b9`. Decoded file by file, the character is lost (a strict decode fails
  at `hi-3.txt` byte 0; a replacing decode gives U+FFFD twice), and the line becomes two fragment documents. Reading the three
  files as one stream, or carrying the last partial line of a file into the next, keeps it.
- **Byte-range pieces.** A cut at an arbitrary byte offset fell inside a character at 7 of 16 middle-range starts and 16 of 32
  range ends, and inside a line at 31 of 32 range ends. Pieces cut at a newline avoid both.
- **Text quality.** The zero-width space U+200B is the largest single source of raw-byte characters in Malayalam, Kannada,
  Telugu, Gujarati, Marathi and Hindi; U+202F in Nepali; C1 controls from Windows-1252 text in English. Whether the cleaner should
  remove or map them is Team 1's and TSAI's call; this only reports what the tokenizer does with them.

## Not covered, and differences from other numbers

- **Parquet sources** (FineWeb-2, sangraha, and the English, code and math lanes) are not measured: reading them needs `pyarrow`,
  which is not in the team's requirements. IndicCorpV2 covers the run's Indic languages and English.
- **Sample size**: 2 MiB of text per language, 74,000 to 343,000 words. The rarest causes rest on tens of occurrences.
- **Team 3's byte fallback** (0.341% of held-out tokens, `03-tokenizer/results/design_units.md`) counts tokens that are only part
  of one character, on Team 3's 12 held-out domains. This report's partial tokens also include the cut tokens (whole characters
  plus part of one), per language, on IndicCorpV2. The two are different measures on different text.
- **The tokenizer cannot change**: p1536 is frozen. These are findings for the head, the decoder, the dictionary and the cleaner.

## Files

| File | What |
|---|---|
| `partial_ids.py` | step 1: every id's kind from the raw byte table; decode-table effect; use in Team 3's training-text counts |
| `words_in_bytes.py` | step 2: IndicCorpV2 by range request; split characters and words by cause, per language |
| `results/partial_ids_p1536.json`, `.log` | step 1 output |
| `results/words_in_bytes_indiccorpv2.json`, `.log` | step 2 output |
| `results/test_raw_bytes_cpu.log` | the tests |
| `../tests/test_raw_bytes.py` | 17 CPU tests, none skipped: the kinds on hand-made bytes, the 1,135 ids on the repo's raw table, the causes on a stand-in tokenizer, the range trimming |

## Commands (from the lab root)

```sh
python -B teams/04-ke2/raw_bytes/partial_ids.py --json teams/04-ke2/raw_bytes/results/partial_ids_p1536.json
python -B teams/04-ke2/raw_bytes/words_in_bytes.py --tokenizer teams/03-tokenizer/release/tokenizer.json \
    --json teams/04-ke2/raw_bytes/results/words_in_bytes_indiccorpv2.json
python -B -m pytest -p no:cacheprovider -q teams/04-ke2/tests/test_raw_bytes.py
```

`tokenizer.json` is not in the repository (over the 5 MB limit); `03-tokenizer/release/README.md` says how to get it, and both
scripts check its sha256.
