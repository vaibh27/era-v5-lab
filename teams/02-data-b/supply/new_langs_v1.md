# Indic languages that corpus v1 lacks: a source list (v1)

TSAI's request to Team 2 of 2 Dec: Punjabi and Assamese have almost no text in the current sample, and a dictionary
built without a language's text gives that language 2.7 to 3.7 units per word. So TSAI asks for packs for the scheduled
languages in the scripts the p1536 tokenizer covers (Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu,
Kannada, Malayalam):
- first Punjabi (Gurmukhi) and Assamese;
- then Nepali, Maithili, Konkani, Dogri, Bodo and Manipuri (Bengali script);
- then any other language written in these scripts.

Urdu, Sindhi and Kashmiri in Arabic script and Santali in Ol Chiki are outside the tokenizer and not listed. For every
source TSAI asks for: Hub id, licence, stored size, token estimate, a pack_table row, and native-speaker review in the
plan. **Nothing is downloaded before TSAI approves the files by name and size**, and this is a source list, not a
change to the 8% Indic share.

## Answer

These are estimates from the Hub's metadata and a small sample. No file was downloaded.

- **Punjabi: 3.68B native tokens** in four sources:
  - FineWeb-2 0.89B;
  - Sangraha verified 1.38B;
  - Sangraha unverified 0.15B;
  - IndicCorpV2 1.25B.
  
  Plus 5.68B tokens translated from English (Sangraha synthetic).
- **Assamese: 0.71B native tokens**:
  - FineWeb-2 0.26B;
  - Sangraha verified 0.29B;
  - Sangraha unverified 0.02B;
  - IndicCorpV2 0.14B.
  
  Plus 5.46B translated, 8 times the native text.
- **Nepali: 11.46B native**, plus 5.00B translated.
- **Native tokens of the five small languages:** Maithili 91M, Konkani 92M, Bodo 13M, Manipuri 13M, Dogri 1.5M. Together they are under 1 GB stored.
- **Section 2:** 29 more FineWeb-2 folders are in covered scripts. The 16 that could be sampled hold 37M tokens together; the largest are Chhattisgarhi (15M), Bhojpuri (12M) and Tulu (2.9M). The viewer serves no sample of the other 13, so their estimate comes from their stored bytes (4 Dec, TSAI's review): 78M together, almost all Angika (57M, 84 MB stored) and Newari (20M, 29 MB). This estimate is rougher (see "What this cannot tell").
- **For scale:** section 1 adds about 16.1B native and 16.1B translated tokens (110 GB stored). The staged Indic supply is 108.4B tokens, 425.0B short of the 533.3B that 8% of 20T needs at 3 reads (`supply_v1.md`, #1037).
- **p1536's tokens per word** in the samples range from 1.7 (Punjabi FineWeb-2) to 3.5 (Bodo FineWeb-2). Bodo and Manipuri need the most: 3.1 to 3.5 tokens per word.

**Proposed for TSAI's approval, by name and size, in this order:**

| # | Packs | Stored | Tokens est. |
|---|---|---:|---:|
| 1 | Punjabi and Assamese native: `ind-pa-fw2`, `ind-pa-sangraha-v`, `ind-pa-indiccorp`, `ind-as-fw2`, `ind-as-sangraha-v`, `ind-as-indiccorp` | 17.75 GB | 4.21B |
| 2 | Nepali native: `ind-ne-fw2`, `ind-ne-sangraha-v`, `ind-ne-indiccorp` | 38.32 GB | 10.81B |
| 3 | Small languages, under 10% Latin in the sample: `ind-mai-fw2`, `ind-mai-indiccorp`, `ind-gom-fw2`, `ind-gom-indiccorp`, `ind-doi-fw2`, `ind-doi-indiccorp`, `ind-brx-fw2`, `ind-brx-sangraha-v`, `ind-brx-indiccorp` | 0.85 GB | 0.17B |
| 4 | Translated (`sangraha-s`) of pa, as and ne: a separate decision, because translated text counts inside the 8% (#1094) and would outweigh the native text of Assamese 8 to 1 | 51.03 GB | 16.15B |
| hold | Small languages with 10% or more Latin letters in the sample: `ind-mai-sangraha-v` (17%), `ind-gom-sangraha-v` (50%), `ind-doi-sangraha-v` (24%), `ind-mni-fw2` (29%), `ind-mni-sangraha-v` (40%). A reader checks first (Konkani is also written in Latin script) | 0.09 GB | 0.04B |
| hold | Sangraha unverified (`ind-pa-sangraha-u`, `ind-as-sangraha-u`, `ind-ne-sangraha-u`): not verified by their makers | 2.39 GB | 0.82B |

`ind-as-fw2` also has 11.3% Latin letters in its sample. The romanised cap (#1041) measures it after download.

## 1. Punjabi, Assamese and the six next languages: every source

| Pack | Language | Kind | Hub id @ revision, path | Stored MB | Docs | Sample | Tokens est. (M) | bytes/token | tokens/word | own script | Latin |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `ind-pa-fw2` | Punjabi (Guru) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/pan_Guru/train` | 1,577.7 | 944,160 | spread, 300 | 894.1 | 7.729 | 1.655 | 92.3% | 6.7% |
| `ind-pa-sangraha-v` | Punjabi (Guru) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/pan` | 4,144.6 | 1,738,597 | none: FineWeb-2 rate | 1,378.3 | 7.729 | 1.655 |  |  |
| `ind-pa-sangraha-u` | Punjabi (Guru) | native, unverified | `ai4bharat/sangraha@8b813c3f` `unverified/pan` | 455.9 | 195,354 | none: FineWeb-2 rate | 153.3 | 7.729 | 1.655 |  |  |
| `ind-pa-sangraha-s` | Punjabi (Guru) | translated from English | `ai4bharat/sangraha@8b813c3f` `synthetic/pan_Guru` | 17,372.9 | 5,824,922 | spread, 300 | 5,682.4 | 7.085 | 1.9 | 99.7% | 0.2% |
| `ind-pa-indiccorp` | Punjabi (Guru) | native news | `ai4bharat/IndicCorpV2@2d7285e6` `data/pa.txt` | 9,480.5 | 14,485,885 | 3 x 100 kB (457 lines) | 1,250.0 | 7.585 | 1.708 | 99.2% | 0.8% |
| `ind-as-fw2` | Assamese (Beng) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/asm_Beng/train` | 385.4 | 267,371 | spread, 300 | 255.9 | 8.239 | 1.992 | 88.7% | 11.3% |
| `ind-as-sangraha-v` | Assamese (Beng) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/asm` | 979.5 | 330,714 | none: FineWeb-2 rate | 293.0 | 8.239 | 1.992 |  |  |
| `ind-as-sangraha-u` | Assamese (Beng) | native, unverified | `ai4bharat/sangraha@8b813c3f` `unverified/asm` | 55.0 | 18,713 | spread, 300 | 16.1 | 8.13 | 2.115 | 93.9% | 6.1% |
| `ind-as-sangraha-s` | Assamese (Beng) | translated from English | `ai4bharat/sangraha@8b813c3f` `synthetic/asm_Beng` | 17,959.7 | 5,626,480 | spread, 300 | 5,463.6 | 7.799 | 2.244 | 99.9% | 0.1% |
| `ind-as-indiccorp` | Assamese (Beng) | native news | `ai4bharat/IndicCorpV2@2d7285e6` `data/as.txt` | 1,182.8 | 3,375,484 | 3 x 100 kB (432 lines) | 141.9 | 8.333 | 2.128 | 99.3% | 0.7% |
| `ind-ne-fw2` | Nepali (Deva) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/npi_Deva/train` | 6,683.4 | 4,888,163 | spread, 300 | 3,690.0 | 7.759 | 2.217 | 98.6% | 1.4% |
| `ind-ne-sangraha-v` | Nepali (Deva) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/nep` | 16,863.9 | 8,588,860 | start, 300 | 5,227.3 | 7.805 | 2.196 | 99.5% | 0.5% |
| `ind-ne-sangraha-u` | Nepali (Deva) | native, unverified | `ai4bharat/sangraha@8b813c3f` `unverified/nep` | 1,880.5 | 966,729 | none: FineWeb-2 rate | 648.5 | 7.759 | 2.217 |  |  |
| `ind-ne-sangraha-s` | Nepali (Deva) | translated from English | `ai4bharat/sangraha@8b813c3f` `synthetic/npi_Deva` | 15,696.5 | 4,880,414 | spread, 300 | 5,001.1 | 7.206 | 2.497 | 99.8% | 0.2% |
| `ind-ne-indiccorp` | Nepali (Deva) | native news | `ai4bharat/IndicCorpV2@2d7285e6` `data/ne.txt` | 14,773.1 | 16,993,241 | 3 x 100 kB (519 lines) | 1,892.8 | 7.805 | 2.184 | 99.5% | 0.5% |
| `ind-mai-fw2` | Maithili (Deva) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/mai_Deva/train` | 47.1 | 22,787 | spread, 300 | 43.2 | 6.338 | 2.21 | 94.8% | 5.2% |
| `ind-mai-sangraha-v` | Maithili (Deva) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/mai` | 46.9 | 20,153 | spread, 300 | 16.3 | 6.137 | 2.045 | 83.5% | 16.5% |
| `ind-mai-indiccorp` | Maithili (Deva) | native news | `ai4bharat/IndicCorpV2@2d7285e6` `data/mai.txt` | 198.4 | 911,550 | 3 x 100 kB (729 lines) | 31.3 | 6.348 | 2.22 | 98.0% | 2.0% |
| `ind-gom-fw2` | Konkani (Goan) (Deva) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/gom_Deva/train` | 11.0 | 5,764 | spread, 300 | 7.86 | 6.72 | 2.723 | 97.4% | 2.6% |
| `ind-gom-sangraha-v` | Konkani (Goan) (Deva) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/gom` | 32.5 | 14,491 | spread, 300 | 14.9 | 5.283 | 2.667 | 50.1% | 49.6% |
| `ind-gom-indiccorp` | Konkani (Goan) (Deva) | native news | `ai4bharat/IndicCorpV2@2d7285e6` `data/gom.txt` | 533.1 | 2,722,456 | 3 x 100 kB (721 lines) | 69.3 | 7.688 | 2.163 | 90.4% | 8.8% |
| `ind-doi-fw2` | Dogri (Deva) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/doi_Deva/train` | 1.9 | 1,174 | spread, 300 | 1.20 | 6.066 | 2.061 | 98.4% | 1.5% |
| `ind-doi-sangraha-v` | Dogri (Deva) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/doi` | 0.1 | 54 | spread, 54 | 0.04 | 5.914 | 2.063 | 74.9% | 24.4% |
| `ind-doi-indiccorp` | Dogri (Deva) | native news | `ai4bharat/IndicCorpV2@2d7285e6` `data/dg.txt` | 1.4 | 12,342 | 3 x 100 kB (1435 lines) | 0.23 | 6.28 | 2.138 | 99.8% | 0.2% |
| `ind-brx-fw2` | Bodo (Deva) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/brx_Deva/train` | 3.2 | 3,262 | spread, 300 | 3.36 | 5.417 | 3.536 | 95.0% | 4.9% |
| `ind-brx-sangraha-v` | Bodo (Deva) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/brx` | 4.5 | 2,956 | spread, 300 | 2.22 | 5.404 | 3.241 | 90.8% | 9.2% |
| `ind-brx-indiccorp` | Bodo (Deva) | native news | `ai4bharat/IndicCorpV2@2d7285e6` `data/bd.txt` | 45.1 | 174,374 | 3 x 100 kB (603 lines) | 7.86 | 5.734 | 3.118 | 98.4% | 1.6% |
| `ind-mni-fw2` | Manipuri (Beng) | native web | `HuggingFaceFW/fineweb-2@af9c1333` `data/mni_Beng/train` | 9.9 | 3,405 | spread, 300 | 10.1 | 5.114 | 3.171 | 69.4% | 29.4% |
| `ind-mni-sangraha-v` | Manipuri (Beng) | native, verified | `ai4bharat/sangraha@8b813c3f` `verified/mni` | 4.6 | 1,128 | spread, 300 | 2.47 | 4.874 | 3.133 | 60.0% | 40.0% |

Columns:
- **Stored MB**: the files at that revision on the Hub (the parquet files of the split, or the one `.txt` file).
- **Docs**: rows of the split in the Hub's dataset viewer (IndicCorpV2: lines).
- **Tokens est.**: p1536 tokens without EOS (see "How the numbers are made").
- **bytes/token, tokens/word**: from the sample (a word is a run of non-space characters).
- **own script, Latin**: the share of the sample's letters in the language's script, and in Latin.

| Language | native tokens (M) | translated tokens (M) | stored GB |
|---|---:|---:|---:|
| Punjabi | 3,675.6 | 5,682.4 | 33.03 |
| Assamese | 707.0 | 5,463.6 | 20.56 |
| Nepali | 11,458.6 | 5,001.1 | 55.90 |
| Maithili | 90.7 | 0.0 | 0.29 |
| Konkani (Goan) | 92.1 | 0.0 | 0.58 |
| Dogri | 1.5 | 0.0 | 0.00 |
| Bodo | 13.4 | 0.0 | 0.05 |
| Manipuri | 12.6 | 0.0 | 0.01 |

Native = FineWeb-2, Sangraha verified and unverified, and IndicCorpV2; translated = Sangraha synthetic.

## 2. Other languages in the covered scripts (FineWeb-2 only)

| Pack | FineWeb-2 folder | Stored MB | Docs | Tokens est. (M) | tokens/word | own script | Latin | Note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ind-hne-fw2` | `hne_Deva` | 21.5 | 12,826 | 15.1 | 1.951 | 97.2% | 2.8% |  |
| `ind-bho-fw2` | `bho_Deva` | 25.4 | 18,467 | 12.4 | 1.751 | 93.3% | 6.6% |  |
| `ind-tcy-fw2` | `tcy_Knda` | 2.7 | 1,410 | 2.90 | 3.396 | 96.5% | 1.4% |  |
| `ind-awa-fw2` | `awa_Deva` | 3.1 | 1,902 | 1.50 | 1.916 | 98.8% | 1.2% |  |
| `ind-thl-fw2` | `thl_Deva` | 1.1 | 265 | 0.75 | 2.355 | 99.9% | 0.1% |  |
| `ind-bpy-fw2` | `bpy_Beng` | 0.7 | 1,531 | 0.73 | 3.03 | 88.3% | 11.6% |  |
| `ind-taj-fw2` | `taj_Deva` | 1.0 | 338 | 0.65 | 3.147 | 99.9% | 0.1% |  |
| `ind-lif-fw2` | `lif_Deva` | 0.5 | 104 | 0.56 | 5.728 | 99.9% | 0.1% |  |
| `ind-grt-fw2` | `grt_Beng` | 0.8 | 381 | 0.56 | 3.822 | 97.5% | 2.5% |  |
| `ind-snd-fw2` | `snd_Deva` | 0.9 | 406 | 0.41 | 2.111 | 96.6% | 3.4% |  |
| `ind-rav-fw2` | `rav_Deva` | 0.5 | 200 | 0.40 | 3.647 | 99.9% | 0.1% |  |
| `ind-suz-fw2` | `suz_Deva` | 0.4 | 206 | 0.36 | 2.723 | 100.0% | 0.0% |  |
| `ind-xsr-fw2` | `xsr_Deva` | 0.4 | 141 | 0.36 | 3.047 | 100.0% | 0.0% |  |
| `ind-mup-fw2` | `mup_Deva` | 0.6 | 290 | 0.33 | 1.964 | 78.6% | 21.1% |  |
| `ind-sck-fw2` | `sck_Deva` | 0.0 | 15 | 0.02 | 2.156 | 99.0% | 1.0% |  |
| `ind-kle-fw2` | `kle_Deva` | 0.0 | 2 | 0.00 | 3.48 | 98.8% | 1.2% |  |
| `ind-anp-fw2` | `anp_Deva` | 84.2 | 57,997 | 57.0 (stored) |  |  |  | no sample (viewer error, HTTP 500): estimate from stored bytes |
| `ind-new-fw2` | `new_Deva` | 29.2 | 17,464 | 19.8 (stored) |  |  |  | no sample (viewer error, HTTP 500): estimate from stored bytes |
| `ind-mag-fw2` | `mag_Deva` | 1.1 | 254 | 0.76 (stored) |  |  |  | no sample (viewer error, HTTP 500): estimate from stored bytes |
| `ind-kas-fw2` | `kas_Deva` | 0.6 | 99 | 0.42 (stored) |  |  |  | no sample (viewer error, HTTP 500): estimate from stored bytes |
| `ind-kff-fw2` | `kff_Telu` | 0.2 | n/a | 0.11 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-syl-fw2` | `syl_Beng` | 0.1 | n/a | 0.09 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-kru-fw2` | `kru_Deva` | 0.1 | n/a | 0.06 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-rjs-fw2` | `rjs_Deva` | 0.0 | n/a | 0.03 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-fmu-fw2` | `fmu_Deva` | 0.0 | n/a | 0.02 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-wsg-fw2` | `wsg_Telu` | 0.0 | n/a | 0.02 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-jun-fw2` | `jun_Orya` | 0.0 | n/a | 0.01 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-dty-fw2` | `dty_Deva` | 0.0 | n/a | 0.01 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |
| `ind-nwx-fw2` | `nwx_Deva` | 0.0 | n/a | 0.00 (stored) |  |  |  | viewer has no rows (HTTP 501): estimate from stored bytes |

"(stored)" marks the 13 estimates made from stored bytes, without a sample. The CSV says the same in `sample_how`
and `note`.

## 3. pack_table rows

`new_langs_v1_pack_table.json` holds 58 rows, one for every source above. On 4 Dec, after TSAI's review, it gained
rows for the 9 FineWeb-2 folders the viewer cannot count: `ind-dty-fw2`, `ind-fmu-fw2`, `ind-jun-fw2`, `ind-kff-fw2`,
`ind-kru-fw2`, `ind-nwx-fw2`, `ind-rjs-fw2`, `ind-syl-fw2`, `ind-wsg-fw2`. The other 49 rows are unchanged. The
format is that of `teams/01-data-a/shards/pack_table.json` (`language`, `script`, `domain`, `lane`, `license`,
`license_source`), and every row has domain and lane `indic`.

The licence strings are those Team 10's `licence_table.md` already uses for the same three datasets' packs:
- FineWeb-2: ODC-By v1.0;
- Sangraha: CC-BY-4.0;
- IndicCorpV2: CC-BY-4.0.

`license_source` gives the dataset at the revision read here. **One conflict:** IndicCorpV2's card has no licence
field, and its README says CC-0, while `licence_table.md` records CC-BY-4.0 for `ind-hi-indiccorp`. The rows keep
CC-BY-4.0, the stricter of the two; Team 10 owns the table.

Language codes are ISO 639-1 where there is one (`pa`, `as`, `ne`), else ISO 639-3 as FineWeb-2 names the folder
(`mai`, `gom`, `doi`, `brx`, `mni`, and the section 2 codes).

## 4. Native readers and checks (plan)

- **Readers.** No Data B member has named Punjabi, Assamese, Nepali, Maithili, Konkani, Dogri, Bodo or Manipuri as a
  reading language. Data B asks the class for one native reader per language. Each reader reads 50 random documents
  per pack on the task 0 sheet (#1060's format: language, mostly English, romanised, can't tell). Until then, a pack is
  "not reader-checked", like bn, mr and gu in task 0 (#1178, #1215).
- **Language ID.** The task 0 tools (#1061, `audit/lang_label_config.json`) map `pa`, `as`, `ne` and `kok` for both
  models. They do not map `mai` (IndicLID-FTN labels plain Hindi as Maithili, so the config counts `mai_Deva` as
  Hindi), `doi`, `brx` or `mni`. Those four need their labels added before a check; until then, the reader is the
  only language check.
- **Cleaning.** No pack above has a clean rule. Under TSAI's ruling on #1037, such a pack passes with the universal
  rules only and is marked "not testable" until it has a pack rule or a written reason.

## What this cannot tell

- **Estimates, not counts.** A sample of at most 300 documents (100 in section 2) can miss long or short documents, so a token estimate can be off by tens of percent. The exact count comes after download, from the shards.
- **No sample at all** for `ind-pa-sangraha-v`, `ind-pa-sangraha-u`, `ind-as-sangraha-v` and `ind-ne-sangraha-u`. Their text bytes are the split's bytes in memory, which include the `doc_id` and `type` columns, so they are an upper bound. Their tokens per byte are FineWeb-2's for the same language, and their script shares are unknown.
- **Overlap between sources.** The three datasets draw on the same web and news sites, and a document can be in more than one of them. A language's sources add up to more than its unique text. Data A's dedup (H1 and MinHash) finds the copies after download.
- **Script is not language.**
  - Maithili, Nepali, Dogri, Konkani and Hindi share Devanagari, so a high own-script share does not show that a document is in the language.
  - The Latin share flags romanised or English text but cannot tell the two apart (task 0 (e), #1178).
  - Section 4 has the language checks.
- **What is left out:**
  - FineWeb-2's `test` splits;
  - IndicCorpV2's Manipuri, which is in Meitei Mayek (`mni_Mtei`), outside the tokenizer;
  - Sangraha's Kashmiri, Sindhi, Santali and Urdu folders. This follows TSAI's correction that Arabic script and Ol Chiki are outside the tokenizer; this run did not sample those folders to confirm their script.

  The Devanagari folders of Kashmiri and Sindhi on FineWeb-2 (`kas_Deva`, `snd_Deva`) are in section 2: the tokenizer covers them, and they are under 1 MB each.
- **IndicCorpV2's documents** are lines (sentences or short paragraphs), not documents in the FineWeb-2 sense. Its token estimate uses the file size, not the line count.
- **13 FineWeb-2 folders in section 2 have no sample:**
  - 9 because the viewer has no rows for them (HTTP 501);
  - 4 (Angika, Newari, Magahi, Kashmiri in Devanagari) because the viewer returns an error on their rows (HTTP 500).

  Their token estimate is their stored bytes times the median tokens per stored byte of the sampled FineWeb-2 folders
  in the same script:
  - Devanagari: 0.678, from 18 folders;
  - Bengali: 0.848, from 4 folders;
  - Odia and Telugu have no sampled folder, so all 24 are used: 0.691.

  How rough this is: applied to each of the 24 sampled folders in turn (that folder left out of the median), it lands
  within 28% of the sample's estimate at the median, and between -43% and +64% of it. Their script shares are
  unknown, and so are the document counts of the 9.

## How the numbers are made

`new_langs_v1.py` reads only what the Hugging Face Hub shows without a download:
- the revision and card licence (`/api/datasets/<id>`);
- the file sizes (`/tree`);
- the rows per split (the dataset viewer's `/size`);
- a sample of the text.

From the sample it keeps only counts: bytes, p1536 tokens, words, and letters per Unicode script. No text is written
anywhere.
- **The sample:** 3 windows of 100 rows at 0, 1/3 and 2/3 of the split (1 window for section 2).
- **Where the viewer serves only the start of a split:** 3 windows from the start.
- **IndicCorpV2:** the viewer serves no rows, so the sample is 3 byte ranges of 100 kB of the `.txt` file, cut to
  whole lines.
- **Four large Sangraha splits** (pa verified and unverified, as verified, ne unverified): the viewer serves no rows,
  because their row groups pass the viewer's scan limit. So the text bytes are the split's bytes in memory (all three
  columns, an upper bound), and the tokens per byte are the same language's FineWeb-2 sample's.
- **13 FineWeb-2 folders with no sample at all:** stored bytes times the median tokens per stored byte of the
  sampled FineWeb-2 folders of the same script (`estimate_from_stored`).

```
token estimate = text bytes x sample tokens per byte
text bytes     = the .txt file size (IndicCorpV2) | docs x sample bytes per doc | bytes in memory (Sangraha verified)
no sample      = stored bytes x median(tokens / stored bytes) of the sampled FineWeb-2 folders, same script
```

## Command

```bash
python3 -I teams/02-data-b/supply/new_langs_v1.py --tokenizer <p1536 tokenizer.json> \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --out new_langs_v1.csv
```

Run on 2 Dec 2026: wall time 1,609.9 s, of which 24.0 s CPU. The rest is the one-second gap between requests and the
waits after the Hub's rate limit. Last line:

```
wrote new_langs_v1.csv and new_langs_v1_pack_table.json: 58 sources; revisions HuggingFaceFW/fineweb-2 af9c1333, ai4bharat/sangraha 8b813c3f, ai4bharat/IndicCorpV2 2d7285e6
```

On 4 Dec, for TSAI's review, the 13 estimates were added to that CSV without the network, so the other 45 rows keep
the numbers of 2 Dec at the same revisions:

```bash
python3 -I teams/02-data-b/supply/new_langs_v1.py --fill-missing new_langs_v1.csv --out new_langs_v1.csv
```

```
estimated 13 sources from stored bytes; wrote new_langs_v1.csv and new_langs_v1_pack_table.json: 58 sources, 58 pack rows
```

A full run now does the same step at its end.

`python3 test_new_langs_v1.py`: 12 tests with the Hub replaced by a stub (no network). All pass.

## Files

| File | What |
|---|---|
| `new_langs_v1.py` | the script |
| `test_new_langs_v1.py` | 12 tests |
| `new_langs_v1.csv` | one row per source: Hub id, revision, path, licence, stored bytes, docs, sample counts, token estimate |
| `new_langs_v1_pack_table.json` | the proposed pack_table rows (not approved) |
