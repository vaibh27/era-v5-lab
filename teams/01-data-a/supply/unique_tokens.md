# D1: unique tokens for a 20T Stage 1, and do they exist (30 Nov)

Team 1 (Data A), Lab 5 design task D1 and build task B1. All token counts are p1536 (sha `e6b93a93...`), in billions (B) unless marked. Every table here is made by `supply.py` (full output: `supply_by_part.md`).

## 1. The answer

| Part | Unique tokens now (the 38) | Most of 20T it can fill, 4 reads | 3 reads | Enough? | Best fix inside the rule | With that fix, 4 reads / 3 reads |
|---|---:|---:|---:|---|---|---:|
| code | 84.3 | 1.7% | 1.3% | **Short** | another source: +121B sure (starcoderdata other languages, compiler IR) | 4.1% / 3.1% |
| synthetic code | 0 | 0% | 0% | **Short** (no pack in the 38) | another source: +37B sure (OpenCodeReasoning-2, opc-annealing); 9B more held for post-training | 0.7% / 0.6% |
| code-adjacent | 11.0 | 0.2% | 0.2% | **Short** | another source: +20B sure; +1,018B that may overlap (commitpack, opc-fineweb-code) | 0.6% to 21.0% / 0.5% to 15.7% |
| math | 219.4 | 4.4% | 3.3% | **Short** | another source: +35B sure; +145B that may overlap (Nemotron-CC-Math, infiwebmath) | 5.1% to 8.0% / 3.8% to 6.0% |
| English real | 3,664 (dclm) | 73% | 55% | Yes | - | - |
| English synthetic | 1,900 (paper count) | 38% | 29% | Yes | - | - |
| science | 1,206.9 | 24% | 18% | Yes | - | - |
| **Indic (fixed 8%)** | **144.1** | **2.9%** | **2.2%** | **Short: 255.9B short at 4 reads, 389.3B at 3** | another source: +99B that may overlap; then translation (809 to 2,426 reference GPU-hours (989 TFLOPS dense bf16) at 4 reads) | up to 4.9% / 3.6%; translation for the rest |

- **How to read it.** "Most of 20T" = unique tokens x reads / 20T. A part given more than this breaks the repeat rule.
- **Verdict rule.** Short = under 5% of 20T; Yes = 20% or more. Indic is judged against its fixed 8%.
- **No part except Indic has a target share** (TSAI, 29 Nov: D6 finds the mix), so for those parts "short" means "cannot take more than this share", not "misses a target". Section 6 checks one example mix (D6's W1).

## 2. What the brief asks, and the rules used

- **B1:** per dataset, Hub ID or URL, stored size, token count, licence, access type, fallback; each marked "in the 38" or "new". Supply check per part, every gap marked. Compare with TSAI's list after ours is done.
- **D1:** unique tokens needed per part for a 20T Stage 1, where the gaps are, and a fix with its cost for each gap (more repeats, another source, a smaller share).
- **Repeats.** The brief: "up to 3 repeats per source in pre-training, up to 4 epochs per dataset". Tables give 4 reads (1 read + 3 repeats) and 3 reads (the reading TSAI gave G6 on 28 Nov, quoted in #1038 and used by Data B in #1037).
- **TSAI on D1 (29 Nov):** no fixed mix (D6 finds it); D1 measures supply. Indic is fixed at **8% of every batch**, translated sangraha-s packs inside the 8%; give unique tokens per Indic language.
- **Licence (lab rule 1, TSAI 28 Nov):** NC, ND and unstated licences are allowed; the licence and its source are recorded for every row, and the generator for model-made text.

## 3. Supply per part

| Part | Supply (B) | Rows counted | Max share, 4 reads | 3 reads | Cleaned, 4 reads | 3 reads | Of it in the 33 staged packs (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 84.3 | 6 | 1.69% | 1.26% | 1.65% | 1.24% | 84.3 |
| synthetic code | 0 | 0 | 0% | 0% | 0% | 0% | 0 |
| code-adjacent | 11.0 | 3 | 0.22% | 0.16% | 0.21% | 0.16% | 11.0 |
| math | 219.4 | 2 | 4.39% | 3.29% | 4.30% | 3.22% | 209.4 |
| English real | 3,664.0 | 1 | 73.28% | 54.96% | 71.77% | 53.83% | 1,543.0 |
| English synthetic | 1,900.0 (paper) | 1 | 38.00% | 28.50% | 37.22% | 27.91% | 0 |
| science | 1,206.9 | 1 | 24.14% | 18.10% | 23.64% | 17.73% | 1,206.9 |
| Indic | 144.1 | 22 | 2.88% | 2.16% | 2.82% | 2.12% | 108.4 |

- **Overlaps counted once.** dclm, fineweb-edu and Nemotron-CC real are all Common Crawl, so only dclm is counted (`counted` / `count_reason` columns).
- **Cleaned** = raw x 0.9794, the sample-v0 document drop rates (cleaning 1.97%, #244; dedup 1,345 of 1,414,996). This assumes dropped documents are of average length.
- **Staged.** Corpus-v1 staged 33 of the 38 packs (`jobs/2026-11-19-first-training/staged_packs_33.json`). Not staged: en-dclm, en-nemotroncc, en-nemotroncc-synth, math-finemath, ind-hi-hplt. So the English that is staged today is fineweb-edu (1,543B), not dclm.

## 4. Indic

### 4a. Unique tokens per language

| Language | Native | Translated (sangraha-s) | Total | Packs |
|---|---:|---:|---:|---|
| Hindi | 71.2 | 5.7 | 76.9 | fw2, sangraha-v, sangraha-s, indiccorp, hplt |
| Bengali | 20.4 | 0 | 20.4 | fw2, sangraha-v |
| Tamil | 9.0 | 5.6 | 14.6 | fw2, sangraha-v, sangraha-s |
| Telugu | 6.1 | 5.9 | 12.1 | fw2, sangraha-v, sangraha-s |
| Kannada | 3.6 | 5.8 | 9.4 | fw2, sangraha-v, sangraha-s |
| Marathi | 6.1 | 0 | 6.1 | fw2, sangraha-v |
| Malayalam | 2.4 | 0 | 2.4 | fw2 |
| Gujarati | 1.6 | 0 | 1.6 | fw2 |
| Odia | 0.6 | 0 | 0.6 | fw2 |
| Sanskrit | 0.1 | 0 | 0.1 | fw2 |
| **All** | **121.0** | **23.1** | **144.1** | 22 packs |

**8% check.** 8% of 20T = 1,600B tokens.

| Supply counted | Unique tokens | Short at 4 reads (needs 400B) | Short at 3 reads (needs 533.3B) |
|---|---:|---:|---:|
| All 22 Indic packs | 144.1B | **255.9B** | **389.3B** |
| Staged packs only (no ind-hi-hplt, which corpus-v1 does not stage) | 108.4B | 291.6B | 425.0B |

- Today's supply fills **2.9%** of 20T at 4 reads (2.2% at 3). Filling 8% from it would read each Indic token about **11 times**.
- **Same numbers as Data B (#1037).** Data B's `supply_v1.py` reads this folder's `dataset_list.csv` and gets 389.3B (all 38) and 425.0B (staged) at 3 reads, and 255.9B at 4 reads.

### 4b. Each language against its share of the 8%

The split is Data B's final `indic_share_v2.csv` (#1094, made on the corpus-v1 shards). It replaces the interim split of #1038. Need = share x 20T / reads.

"New" = Indic sources outside the 38 (section 5). All of them may overlap web text already counted, so they are potential supply, and the "with all new" gaps are lower bounds.

| Language | Share of every batch | Unique needed, 4 reads | 3 reads | Supply (38) | Reads needed now | + new (may overlap) | Gap now, 4 reads | with all new, 4 reads | Gap now, 3 reads | with all new, 3 reads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 1.24% | 62.2 | 82.9 | 76.9 | 3.2 | 12.8 | 0 | 0 | 6.0 | 0 |
| Gujarati | 0.83% | 41.6 | 55.4 | 1.6 | 106 | 8.1 | 40.0 | 31.9 | 53.9 | 45.8 |
| Bengali | 0.77% | 38.3 | 51.0 | 20.4 | 7.5 | 29.3 | 17.9 | 0 | 30.6 | 1.3 |
| Malayalam | 0.76% | 38.2 | 50.9 | 2.4 | 64 | 11.9 | 35.8 | 23.9 | 48.5 | 36.6 |
| Marathi | 0.76% | 38.1 | 50.8 | 6.1 | 25.0 | 7.1 | 32.0 | 24.9 | 44.7 | 37.6 |
| Odia | 0.76% | 37.9 | 50.5 | 0.6 | 254 | 2.0 | 37.3 | 35.3 | 49.9 | 47.9 |
| Kannada | 0.74% | 36.9 | 49.2 | 9.4 | 15.7 | 5.4 | 27.5 | 22.1 | 39.8 | 34.4 |
| Telugu | 0.73% | 36.5 | 48.6 | 12.1 | 12.1 | 7.6 | 24.4 | 16.8 | 36.5 | 28.9 |
| Tamil | 0.73% | 36.3 | 48.4 | 14.6 | 10.0 | 11.9 | 21.7 | 9.8 | 33.8 | 21.9 |
| Sanskrit | 0.68% | 34.2 | 45.6 | 0.1 | 2,308 | 2.5 | 34.1 | 31.6 | 45.5 | 43.0 |
| **All** | **8.00%** | **400.0** | **533.3** | **144.1** | **11.1** | **98.6** | **270.7** | **196.3** | **389.3** | **297.5** |

- **Only Hindi meets its share at 4 reads** (3.2 reads, counting ind-hi-hplt). **No language meets it at 3 reads.**
- **Even with every new source, 8 languages stay short at 4 reads:** Odia 35B, Gujarati 32B, Sanskrit 32B, Marathi 25B, Malayalam 24B, Kannada 22B, Telugu 17B, Tamil 10B. At 3 reads Bengali joins them.
- The per-language gaps add up to more than the 255.9B total gap. The split gives each small language far more than its share of supply, and Hindi's surplus cannot fill another language.
- **Onboarding the new Indic sources is Data B's task, not B2's.** Data B's task 4 (#1037, `supply/new_sources_v1.md`) covers new Indic and code-adjacent sources, and finds none yet in corpus v1. The 32 Indic rows in `new_sources_preliminary.csv` are the candidates for that task.

## 5. Gaps and fixes, with their cost

### Fix 1: another source

New sources are in `new_sources_preliminary.csv` (81 rows, all marked "new"). Each row is in one of three groups:
- **Sure:** adds supply not already counted.
- **May overlap:** shares text with a row already counted, in the 38 or in another candidate, so it is potential supply and an upper bound. This covers commitpack and starcoderdata commits (the same GitHub commits), PubMed and peS2o (the same papers), sangraha and fineweb-2 (web text), and the Common Crawl web sets.
- **Held:** a post-training set that TSAI reserves (Team 10's licence table). It is kept out of pre-training supply.

Shares are given as 4 reads / 3 reads.

| Part | Now | + sure | + may overlap | Held | Max share with sure | with sure + may overlap | Main sources | Rows with no count yet |
|---|---:|---:|---:|---:|---:|---:|---|---|
| code | 84.3 | 121.0 | 0 | 0 | 4.1% / 3.1% | 4.1% / 3.1% | starcoderdata other languages 86.0, compiler IR 34.1 | the-stack-v2-dedup, stack-edu (content on Software Heritage) |
| synthetic code | 0 | 36.8 | 0 | 8.9 | 0.7% / 0.6% | 0.7% / 0.6% | OpenCodeReasoning-2 31.3, opc-annealing synthetic 5.5; held: OpenCodeInstruct 4.9, OpenThoughts3 code part 4.0 | Nemotron-Pretraining-Code-v1, Nemotron-Pretraining-SFT-v1 code part (waiting for NVIDIA; not checked, section 11) |
| code-adjacent | 11.0 | 20.4 | 1,017.8 | 4.0 | 0.6% / 0.5% | 21.0% / 15.7% | sure: starcoderdata issues 15.6, Jupyter 3.4; may overlap: commitpack 941.9 net of commitpackft, opc-fineweb-code 61.1, starcoderdata commits 14.8; held: the two Nemotron tool-call sets | - |
| math | 219.4 | 34.5 | 144.6 | 40.2 | 5.1% / 3.8% | 8.0% / 6.0% | sure: finemath-3plus 22.4 net of 4plus, algebraic-stack 7.1, SFT-Math-v4 5.0; may overlap: Nemotron-CC-Math-v1 124.2, infiwebmath 20.4; held: OpenMathReasoning 29.3, OpenThoughts3 math part 10.9 | Nemotron-Pretraining-SFT-v1 math part (waiting for NVIDIA; not checked, section 11) |
| English real | 3,664.0 | 6.8 | 17,361.4 | 0 | 73.4% / 55.1% | (fineweb, Common Crawl) | PG-19 2.4, wikipedia 4.4; fineweb may overlap dclm | dolma, Nemotron-CC-v2 real part (waiting for NVIDIA; section 11) |
| English synthetic | 1,900.0 | 54.8 | 0 | 0 | 39.1% / 29.3% | 39.1% / 29.3% | cosmopedia-v2 29.4, cosmopedia 25.4 | Nemotron-CC-v2 synthetic part, Nemotron-Pretraining-SFT-v1 general part (waiting for NVIDIA; section 11) |
| science | 1,206.9 | 83.4 | 37.3 | 0.8 | 25.8% / 19.4% | 26.6% / 19.9% | sure: peS2o v2 62.3, arXiv 21.1; may overlap: PubMed 37.3 | - |
| Indic | 144.1 | 0 | 98.6 | 0 | 2.9% / 2.2% | 4.9% / 3.6% | all may overlap: sangraha verified gu/ml/or/sa and unverified, IndicCorpV2 9 languages, HPLT 3.0 9 languages | sangraha unverified sa (empty) |

**Lane changes in this list:**
- **opc-fineweb-code-corpus moves to code-adjacent.** It holds web pages about code, not source files, which is also how B2's catalog (#974) classes it.
- **OpenThoughts3-1.2M is split by its `domain` column:** math 69.3%, code 25.4%, science 5.3% of its stored bytes (all 120 files read, column only). Each part goes to its own part of the list. All three are held, because TSAI reserves the set.

**Cost of this fix:**
- **Onboarding:** each source needs clean rules, a pack_table row and parquet conversion. commitpack alone is 3.8 TB stored. Non-Indic sources go to B2 (#974); Indic sources go to Data B's task 4 (#1037).
- **Overlap:** "may overlap" rows count only after dedup against the counted rows. Code-adjacent reaches 21% only if most of commitpack survives that dedup.
- **Licence:** every row is allowed under lab rule 1, its licence recorded. The 3 NVIDIA licences are read from their cards (section 11).
- **Post-training sets** (`pretraining_use` column):
  - **Held, because TSAI reserves them:** OpenCodeInstruct, OpenThoughts3, OpenMathReasoning and the two Nemotron tool-call sets. They are not counted above.
  - **Counted, but Team 10 also uses them:** OpenCodeReasoning-2, Nemotron-SFT-Math-v4 and xlam, which Team 10 allows. The same text would be in both stages, which is TSAI's call.

### Fix 2: more repeats

Value of a token read k times, from the data-constrained scaling fit (arXiv 2305.16264, R* = 15.4):

| Reads | 1 | 2 | 3 | 4 | 6 | 8 | 11 | 16 | 25 | 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Value per token read | 100% | 98% | 96% | 93% | 88% | 83% | 76% | 66% | 53% | 32% |

- **Cost:** the rule stops at 3 reads (TSAI to G6) or 4 (the brief's 4 epochs). Past that the rule breaks, and each extra read is worth less.
  - Indic at its 8% needs about 11 reads, at 76% value per token.
  - Code at W1's share would need about 69 reads, where a token is worth little.

### Fix 3: a smaller share

- A short part can take at most its max share: the table above, at 4 reads / 3 reads. The freed share goes to English real or science, which have room.
- **Cost:** less of that part in the model. Only an experiment can price it (D6).
- For Indic the 8% is fixed by TSAI, so this is TSAI's call. Today's supply carries 2.9% at 4 reads, 2.2% at 3.

### Fix 1b for Indic: translation (estimate, not measured)

| Reads | Per-language gap left after every new Indic source | FLOPs | reference GPU-hours (989 TFLOPS dense bf16) (30% to 10% utilisation) |
|---:|---:|---:|---:|
| 4 | 196.3B | 8.6e20 | 809 to 2,426 |
| 3 | 297.5B | 1.3e21 | 1,225 to 3,676 |

- **Why the per-language sum:** it is used instead of the 8% total because each language has to be filled in its own language. Hindi's surplus does not help Odia.
- **Method:** IndicTrans2 en-indic 1B, about 2 x 1.1B parameters x (source + target tokens, taken as equal). English source text is plentiful.
- **Limit:** translated text counts inside the 8% (TSAI). How much of a language's share may be translated is not decided (Data B's proposal: at most 9%). Under such a cap, translation cannot close the gap.

## 6. Example: D6's proxy mix W1 against supply

W1 is the mix D6's 16 proxy runs prefer (#1046). D6 says it is not a production mix; it is used here only as a test case. "All new" = sure + may overlap; held sets are left out.

| Lane | W1 share | Supply now | with all new | Reads now | Reads with all new | Still needed now, 4 reads | 3 reads | Still needed with all new, 4 reads | 3 reads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| english | 33.5% | 5,564 | 22,987 | 1.2 | 0.3 | 0 | 0 | 0 | 0 |
| code | 29.2% | 84.3 | 242.1 | 69.3 | 24.1 | 1,376 | 1,862 | 1,218 | 1,705 |
| code-adjacent | 10.0% | 11.0 | 1,049.1 | 182.4 | 1.9 | 489 | 656 | 0 | 0 |
| math | 14.8% | 219.4 | 398.5 | 13.5 | 7.4 | 521 | 767 | 341 | 588 |
| science | 4.5% | 1,206.9 | 1,327.6 | 0.7 | 0.7 | 0 | 0 | 0 | 0 |
| indic | 8.0% | 144.1 | 242.7 | 11.1 | 6.6 | 256 | 389 | 157 | 291 |

- **With every new source**, code-adjacent fits W1 at 4 and at 3 reads, if commitpack survives dedup.
- **Still short with every new source:** code (1.2T at 4 reads, 1.7T at 3), math (0.34T / 0.59T) and Indic (0.16T / 0.29T).
- **Code is the hard gap:** no open source found here closes it. The Stack v2 is the largest candidate, and its size is not on the Hub.

## 6b. Ranked candidates for B2

`b2_candidates.csv` ranks the non-Indic new sources that add supply to a short part (code, synthetic code, code-adjacent, math):
- **Order:** sure rows first, then rows that may overlap, largest net new tokens first.
- **Left out:** held post-training sets.
- **`in_b2_pin`:** marks rows already in the 35-row list B2 is pinned to (#959 at `43854e40`).

| Rank | Part | Dataset | Net new (B) | Adds | Access | In B2's pin |
|---:|---|---|---:|---|---|---|
| 1 | code | starcoderdata other languages | 86.0 | sure | gated-auto | yes |
| 2 | code | starcoder2data-extras compiler IR | 34.1 | sure | open | yes |
| 3 | synthetic code | OpenCodeReasoning-2 | 31.3 | sure | open | **no** |
| 4 | math | finemath-3plus (net of 4plus) | 22.4 | sure | open | yes |
| 5 | code-adjacent | starcoderdata GitHub issues | 15.6 | sure | gated-auto | yes |
| 6 | math | proof-pile-2 algebraic-stack | 7.1 | sure | open | yes |
| 7 | synthetic code | opc-annealing-corpus synthetic | 5.5 | sure | open | yes |
| 8 | math | Nemotron-SFT-Math-v4 | 5.0 | sure | open | **no** |
| 9 | code-adjacent | starcoderdata Jupyter | 3.4 | sure | gated-auto | yes |
| 10 | code-adjacent | starcoder2data-extras documentation | 1.4 | sure | open | yes |
| 11 | code | opc-annealing-corpus algorithmic | 0.9 | sure | open | yes |
| 12 | code-adjacent | xlam-function-calling-60k | 0.02 | sure | gated-auto | **no** |
| 13 | code-adjacent | commitpack (full) (net of commitpackft) | 941.9 | may overlap | open | yes |
| 14 | math | Nemotron-CC-Math-v1 | 124.2 | may overlap | gated-auto | yes |
| 15 | code-adjacent | opc-fineweb-code-corpus | 61.1 | may overlap | open | yes |
| 16 | math | infiwebmath-3plus | 20.4 | may overlap | open | yes |
| 17 | code-adjacent | starcoderdata git commits | 14.8 | may overlap | gated-auto | yes |
| after access | code | the-stack-v2-dedup | - | may overlap | gated-auto | yes |
| after access | synthetic code / math | Nemotron-Pretraining-Code-v1; Nemotron-Pretraining-SFT-v1 (code and math parts) | not checked (section 11) | sure | gated-manual | Code-v1 yes; SFT-v1 no |

**Not in B2's pin yet: 5 rows from 4 datasets:** OpenCodeReasoning-2, Nemotron-SFT-Math-v4, xlam-60k, and Nemotron-Pretraining-SFT-v1 (its code row and its math row).

## 7. Check against TSAI's lists

No separate dataset list from TSAI has been posted (G1 chat and repo checked on 30 Nov). The two lists TSAI keeps are compared here.

**TSAI's pack table** (`shards/pack_table.json`, main `fa3e49d5`):
- All 38 packs are in both lists.
- The lane matches our part for 38 of 38. The licence name matches for 38 of 38; only the wording of the notes differs.
- TSAI's table has no sizes or token counts, so supply cannot be compared with it.

**TSAI's corpus-v1** (run `first-training-v1`, `shards_summary.json`; per-pack counts in `corpus_v1_tokens.csv`):
- It holds 3.65B tokens from 33 packs, built from the sample-v0 slices.

| Part | Packs in corpus-v1 | corpus-v1 tokens | Full source of the same packs | corpus-v1 / full source | In the 38 but not in corpus-v1 |
|---|---:|---:|---:|---:|---|
| code | 6 | 2.16 | 84.3 | 2.56% | - |
| code-adjacent | 3 | 0.35 | 11.0 | 3.16% | - |
| math | 1 | 0.06 | 209.4 | 0.03% | math-finemath |
| English real | 1 | 0.29 | 1,543.0 | 0.02% | en-dclm, en-nemotroncc |
| English synthetic | 0 | 0 | 0 | - | en-nemotroncc-synth |
| science | 1 | 0.08 | 1,206.9 | 0.01% | - |
| Indic | 21 | 0.72 | 108.4 | 0.66% | ind-hi-hplt |

**Findings:**
- **Packs:** our list and TSAI's agree on every pack, lane and licence.
- **Corpus-v1 is small:** it uses 3% or less of what its sources hold, so it says nothing about supply.
- **Code is the tightest staged part:** corpus-v1 already takes 2.6% of the code that exists.

## 8. How the numbers are made (nothing downloaded)

1. **Size.** `hub_meta.py` sums the file sizes in each row's folders from Hub metadata, at a pinned revision. HPLT is not on the Hub, so its size comes from HTTP HEAD of the files in its `.map` list.
2. **Text share.** `text_bytes.py` reads the Parquet footers of 3 files per row (first, middle, last). The share is the uncompressed size of the text column ÷ file size. For jsonl, .txt and HPLT files, `jsonl_sample.py` reads the first 4 MB of 3 files in memory.
3. **Tokens.** Text bytes ÷ p1536 bytes per token for that pack, from G3's measurement (`teams/03-tokenizer/results/fertility_domains.json`). New rows use their part's mean rate; new Indic rows use their language's pack rate (`rate_pack`).
4. **Descriptive columns.** `extra_meta.py` adds file count, format, revision date, estimated documents, tokens per document, and the max share of 20T at 4 and 3 reads. Documents are estimated from rows per byte in the same 3 files.
5. **Totals and checks.** `supply.py` marks overlaps, totals per part, and runs the Indic checks, the fix tables, and both TSAI comparisons.

**Checks against the cards:**

| Dataset | Ours (p1536) | Card |
|---|---:|---:|
| finemath-4plus | 10.0B | 9.6B |
| dclm | 3.66T | 4T |
| fineweb-edu | 1.54T | 1.3T (GPT-2) |
| Nemotron-CC-Math-v1 (3 + 4plus) | 124.2B | 133B |
| fineweb-2 hin_Deva | 130 GB text | 121 GB UTF-8 |

## 9. Limits

- **Sampling:** footers use 3 files per row; jsonl rows use the first 4 MB of 3 files. Uneven datasets can be off by a few %.
- **`docs_est`** for jsonl rows counts lines in a 4 MB sample, so it is rough. peS2o gives 62M against 39M on its card. commitpack records hold whole old and new files, so it shows about 60k tokens per record.
- **SFT-style sets** have no single text column, so every string column counts. That includes short metadata such as ids and judgements, so these are upper bounds.
- **Indic sources can overlap** (fineweb-2, HPLT, sangraha and IndicCorp all hold web text), so 144.1B is an upper bound.
- **Cleaned figures** apply a document drop rate to tokens.
- **Nemotron-CC v1** comes from its paper, not the Hub.
- **PG-19** is an estimate from its card's size.
- **Translation cost** is a FLOP estimate, not a measured run.
- **Overlap between candidates is flagged, not measured.** "May overlap" rows are an upper bound until full-source dedup is run. That dedup is a follow-up, as agreed in the lead review (1 Dec).
- **OpenThoughts3's split** across math, code and science uses stored bytes per domain as the token share.
- **The split of the 8%** is Data B's final file from #1094, which is still an open PR; `supply.py --indic-split` reruns the check on any newer version.
- **North-East Indian languages** (Assamese, Meitei, Bodo, Kokborok, Mizo, Khasi, Garo and others) are listed in `new_sources_ne_india.csv` (83 rows, from fork PR #1) but are not in these numbers: none is in #1094's split of the 8%, and G3 has no bytes-per-token rate for them. Its notes file lists the evaluation sets to exclude from training.

## 10. Still open

- **Gated rows** (Nemotron-Pretraining-Code-v1, Nemotron-CC-v2, Nemotron-Pretraining-SFT-v1) have no p1536 count yet: the NVIDIA owner must approve access. Section 11 gives the card's numbers, which we could not check.
- **xlam-function-calling-60k** is measured (30 Nov, after its terms were accepted): 0.022B tokens, 60,000 rows.
- **Picking the fix is not D1's job.** D1 gives the options and their cost. B2 onboards the sources chosen, D6 sets the shares, and TSAI decides the Indic cap and translation.

## 11. NVIDIA gated sets: the card's numbers (not checked)

> [!WARNING]
> **Not checked by us: NVIDIA's numbers, not ours.** NVIDIA has not yet approved our access to the data files of these three gated datasets, so we could not open, sample or measure them. Every token count in this block is copied from NVIDIA's own dataset card and is counted with **NVIDIA's tokenizer, not our p1536 tokenizer**. They are placeholders only: **none of them is in any supply total, share, gap or ranking in this PR**. They will be replaced by measured p1536 counts once access is granted.

| Gated dataset | Card tokens (NVIDIA tokenizer) | What it is (card) | Licence (card) |
|---|---:|---|---|
| `nvidia/Nemotron-Pretraining-Code-v1` | 174.9B | Synthetic code from Mixtral-8x22B-v0.1 | NVIDIA Open Data License Agreement |
| `nvidia/Nemotron-CC-v2` | 5,868.2B | English Common Crawl plus LLM rephrasings of it | NVIDIA Data Agreement for Model Training |
| `nvidia/Nemotron-Pretraining-SFT-v1` | 336.6B | SFT-style code, math and general data from DeepSeek and Qwen models | NVIDIA Open Data License Agreement |

**Breakdown, quoted from the cards** (each card shows one token table for NVIDIA's whole pre-training release; these are its lines for each dataset):
- **Nemotron-Pretraining-Code-v1:** "Synthetic Code | 174.9". The card also offers metadata to rebuild a 747.4B-token GitHub code set; that code is not in the repo, so it is not counted anywhere.
- **Nemotron-CC-v2** (5,868.2B, our sum):
  - real web text: "English Common Crawl | 3359.8" (part: English real)
  - synthetic, 2,508.4B: "English Synthetic CC | 1257.3" + "Diverse QA | 692.9" + "Translated Diverse QA | 558.2" (part: English synthetic). The translated part is not English: the card says it was "translated into 15 languages".
- **Nemotron-Pretraining-SFT-v1** (336.6B, our sum):
  - "Code SFT | 58.5" (part: synthetic code)
  - "Math SFT | 190.6" (part: math)
  - "General SFT | 87.5" (part: English synthetic; the other two cards split this line as "MMLU SFT | 81.6" + "General SFT | 5.7")
- **Licence note:** all three cards add that a model trained on the data and then distributed "may be subject to redistribution and use requirements" in the Qwen and DeepSeek licence agreements. Team 10 to confirm.
- In `new_sources_preliminary.csv` these datasets keep one row per part (6 rows), because supply is counted per part. The card numbers sit in `tokens_card` with the quote in `notes`; `tokens_p1536_B` stays empty.
