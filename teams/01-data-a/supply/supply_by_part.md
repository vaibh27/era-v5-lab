## Inputs (sha256 of the files this output was made from)

| Input | File | sha256 |
|---|---|---|
| dataset list | `dataset_list.csv` | `f07e101da34152c17e6c548ffd8e43b04d4d7bf051b2d1d8f439b269811023d5` |
| new sources | `new_sources_preliminary.csv` | `effbcf6f8442b2ac10efd1eaca41d6a3e938e442299b1851ce6c9b5451f6863f` |
| Indic split | `indic_share_v2.csv` | `1e1ecc1637a75a8191dc8a1817af0b8f717c0a5db8b59d3b188e0bf3477fa504` |
| TSAI pack table | `pack_table.json` | `586828dd4d8b88ae8fcc8affa086ce10f2d8423a1a9e5188889170b265f00e3d` |
| staged packs | `staged_packs_33.json` | `dac5478676b45ad736c9230415ccdd62e02428eb22e45ab71b3e211e4f7f159f` |
| corpus-v1 tokens | `corpus_v1_tokens.csv` | `be84b5abff6d9d1573262349d5f23a0ea3db879f9e072ef7f9c5a9f598b8af02` |
| p1536 rates (used by the token scripts) | `fertility_domains.json` | `e4e8dce09121fa7c6511e3f6ce313bef7879dc0df40efcd3883846d10d92adcb` |

Cleaned = raw x 0.9794 (sample-v0: cleaning dropped 1.97% of docs, dedup 1,345 of 1,414,996).
Staged = rows whose pack is in the 33 packs staged for the corpus-v1 job; English there is fineweb-edu only.

| Part | Measured p1536 (B) | Card-only, other tokenizer (B) | Counted rows | Rows with no number | Raw max share of 20T, 4 passes | 3 passes | Cleaned, 4 passes | 3 passes | Staged packs only (B) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| code | 84.3 | 0.0 | 6 | - | 1.69% | 1.26% | 1.65% | 1.24% | 84.3 |
| synthetic code | 0.0 | 0.0 | 0 | - | 0.00% | 0.00% | 0.00% | 0.00% | 0.0 |
| code-adjacent | 11.0 | 0.0 | 3 | - | 0.22% | 0.16% | 0.21% | 0.16% | 11.0 |
| math | 219.4 | 0.0 | 2 | - | 4.39% | 3.29% | 4.30% | 3.22% | 209.4 |
| English real | 3,664.0 | 0.0 | 1 | - | 73.28% | 54.96% | 71.77% | 53.83% | 1,543.0 |
| English synthetic | 0.0 | 1,900.0 | 1 | - | 38.00% | 28.50% | 37.22% | 27.91% | 0.0 |
| science | 1,206.9 | 0.0 | 1 | - | 24.14% | 18.10% | 23.64% | 17.73% | 1,206.9 |
| Indic | 144.1 | 0.0 | 22 | - | 2.88% | 2.16% | 2.82% | 2.12% | 108.4 |

## Indic: unique tokens per language (p1536, B)

| Language | Native | Translated (sangraha-s) | Total | Packs | Share of Indic supply | Total x 4 passes |
|---|---:|---:|---:|---|---:|---:|
| Hindi (hi) | 71.2 | 5.7 | 76.9 | fw2, sangraha-v, sangraha-s, indiccorp, hplt | 53.4% | 307.6 |
| Bengali (bn) | 20.4 | 0.0 | 20.4 | fw2, sangraha-v | 14.2% | 81.7 |
| Tamil (ta) | 9.0 | 5.6 | 14.6 | fw2, sangraha-v, sangraha-s | 10.1% | 58.2 |
| Telugu (te) | 6.1 | 5.9 | 12.1 | fw2, sangraha-v, sangraha-s | 8.4% | 48.3 |
| Kannada (kn) | 3.6 | 5.8 | 9.4 | fw2, sangraha-v, sangraha-s | 6.5% | 37.6 |
| Marathi (mr) | 6.1 | 0.0 | 6.1 | fw2, sangraha-v | 4.2% | 24.4 |
| Malayalam (ml) | 2.4 | 0.0 | 2.4 | fw2 | 1.6% | 9.5 |
| Gujarati (gu) | 1.6 | 0.0 | 1.6 | fw2 | 1.1% | 6.3 |
| Odia (or) | 0.6 | 0.0 | 0.6 | fw2 | 0.4% | 2.4 |
| Sanskrit (sa) | 0.1 | 0.0 | 0.1 | fw2 | 0.0% | 0.2 |
| **All Indic** | **121.0** | **23.1** | **144.1** | 22 packs | 100% | **576.3** |

8% check: the share needs 1,600B tokens of the 20T. Supply is 144.1B unique (16% translated).
- At 4 passes it fills 2.88% of 20T (cleaned: 2.82%); 3 passes: 2.16%.
- To fill 8% from this supply, each Indic token is read 11.1 times on average (rule: at most 4).
- Gap at 4 passes: 8% needs 400B unique tokens (1,600B / 4); supply is 144.1B, so 255.9B short.
- Gap at 3 reads (TSAI to G6, 28 Nov): 8% needs 533.3B unique; supply is 144.1B, so 389.3B short.
- Staged packs only (no ind-hi-hplt, 108.4B): 291.6B short at 4 reads, 425.0B short at 3 reads.

## Indic: each language against its share of the 8% (Data B's indic_share_v2.csv)

Need = share of every batch x 20T / reads. New = Indic sources outside the 38 in `new_sources_preliminary.csv` ("yes" rows, then "partly" rows that may overlap web text already counted, so the "with all new" gaps are lower bounds).

| Language | Share of every batch | Unique needed, 4 reads (B) | 3 reads (B) | Supply in the 38 (B) | of it staged (B) | Reads needed now | + new, yes (B) | + new, partly (B) | Gap now, 4 reads (B) | with all new, 4 reads (B) | Gap now, 3 reads (B) | with all new, 3 reads (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi (hi) | 1.24% | 62.2 | 82.9 | 76.9 | 41.2 | 3.2 | 0.0 | 12.8 | 0.0 | 0.0 | 6.0 | 0.0 |
| Gujarati (gu) | 0.83% | 41.6 | 55.4 | 1.6 | 1.6 | 106.4 | 0.0 | 8.1 | 40.0 | 31.9 | 53.9 | 45.8 |
| Bengali (bn) | 0.77% | 38.3 | 51.0 | 20.4 | 20.4 | 7.5 | 0.0 | 29.3 | 17.9 | 0.0 | 30.6 | 1.3 |
| Malayalam (ml) | 0.76% | 38.2 | 50.9 | 2.4 | 2.4 | 64.3 | 0.0 | 11.9 | 35.8 | 23.9 | 48.5 | 36.6 |
| Marathi (mr) | 0.76% | 38.1 | 50.8 | 6.1 | 6.1 | 25.0 | 0.0 | 7.1 | 32.0 | 24.9 | 44.7 | 37.6 |
| Odia (or) | 0.76% | 37.9 | 50.5 | 0.6 | 0.6 | 254.0 | 0.0 | 2.0 | 37.3 | 35.3 | 49.9 | 47.9 |
| Kannada (kn) | 0.74% | 36.9 | 49.2 | 9.4 | 9.4 | 15.7 | 0.0 | 5.4 | 27.5 | 22.1 | 39.8 | 34.4 |
| Telugu (te) | 0.73% | 36.5 | 48.6 | 12.1 | 12.1 | 12.1 | 0.0 | 7.6 | 24.4 | 16.8 | 36.5 | 28.9 |
| Tamil (ta) | 0.73% | 36.3 | 48.4 | 14.6 | 14.6 | 10.0 | 0.0 | 11.9 | 21.7 | 9.8 | 33.8 | 21.9 |
| Sanskrit (sa) | 0.68% | 34.2 | 45.6 | 0.1 | 0.1 | 2,307.9 | 0.0 | 2.5 | 34.1 | 31.6 | 45.5 | 43.0 |
| **All** | **8.00%** | **400.0** | **533.3** | **144.1** | **108.4** | **11.1** | **0.0** | **98.6** | **270.7** | **196.3** | **389.3** | **297.5** |

- Languages that meet their share at 4 reads now: Hindi; at 3 reads: none.
- The gap per language adds up to more than the 8% gap above, because the split gives small languages more than their share of supply (0.3-point floor) and Hindi's surplus cannot fill another language.

## Fix 1: another source (new sources outside the 38, from new_sources_preliminary.csv)

"yes" = adds supply not already counted; "partly" = may overlap text already counted, so it is an upper bound; "held" = a post-training set TSAI reserves (Team 10's licence table), kept out of pre-training supply. Rows that overlap a counted row (adds_new_supply = no) are left out. Supersets lose the in-38 subset they contain. Shares are given as 4 reads / 3 reads.

| Part | Unique now (B) | Max share now | + new, yes (B) | + new, partly (B) | Held: TSAI reserves (B) | Max share with yes | with yes + partly | New rows with no count yet |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| code | 84.3 | 1.69% / 1.26% | 121.0 | 0.0 | 0.0 | 4.11% / 3.08% | 4.11% / 3.08% | the-stack-v2-dedup; stack-edu |
| synthetic code | 0.0 | 0.00% / 0.00% | 36.8 | 0.0 | 8.9 | 0.74% / 0.55% | 0.74% / 0.55% | Nemotron-Pretraining-Code-v1 synthetic; Nemotron-Pretraining-SFT-v1 code |
| code-adjacent | 11.0 | 0.22% / 0.16% | 20.4 | 1,017.8 | 4.0 | 0.63% / 0.47% | 20.98% / 15.74% | - |
| math | 219.4 | 4.39% / 3.29% | 34.5 | 144.6 | 40.2 | 5.08% / 3.81% | 7.97% / 5.98% | Nemotron-Pretraining-SFT-v1 math |
| English real | 3,664.0 | 73.28% / 54.96% | 6.8 | 17,361.4 | 0.0 | 73.42% / 55.06% | 420.64% / 315.48% | dolma; Nemotron-CC-v2 real |
| English synthetic | 1,900.0 | 38.00% / 28.50% | 54.8 | 0.0 | 0.0 | 39.10% / 29.32% | 39.10% / 29.32% | Nemotron-CC-v2 synthetic; Nemotron-Pretraining-SFT-v1 general |
| science | 1,206.9 | 24.14% / 18.10% | 83.4 | 37.3 | 0.8 | 25.81% / 19.35% | 26.55% / 19.91% | - |
| Indic | 144.1 | 2.88% / 2.16% | 0.0 | 98.6 | 0.0 | 2.88% / 2.16% | 4.85% / 3.64% | sangraha unverified sa |

## Fix 2: more repeats (value of a token read k times)

From the data-constrained scaling fit (arXiv 2305.16264, R* = 15.4): k reads of U unique tokens are worth U x (1 + R* (1 - e^(-(k-1)/R*))) fresh tokens. The lab rule stops at 3 reads (TSAI to G6) or 4 (the brief's 4 epochs).

| Reads k | Worth of the k x U tokens read, in fresh tokens | Value per token read |
|---:|---:|---:|
| 1 | 1.00 x U | 100% |
| 2 | 1.97 x U | 98% |
| 3 | 2.88 x U | 96% |
| 4 | 3.73 x U | 93% |
| 6 | 5.27 x U | 88% |
| 8 | 6.63 x U | 83% |
| 11 | 8.36 x U | 76% |
| 16 | 10.59 x U | 66% |
| 25 | 13.16 x U | 53% |
| 50 | 15.76 x U | 32% |

## Fix 3: a smaller share

A part gets at most unique tokens x reads / 20T (the max shares above, 4 reads / 3 reads). Lowering a short part's share to that cap keeps the rule; the freed share goes to English real or science, which have room. The cost is less of that part in the model, which only an experiment can price (D6).

## Example: D6's predicted proxy mix W1 (#1046) against supply

W1 is the mix D6's 16 proxy runs prefer; D6 says it is not a production mix. Lanes: code = code + synthetic code, english = English real + synthetic. Reads = share x 20T / supply. All new = yes + partly (held sets left out).

| Lane | W1 share | Supply now (B) | with all new (B) | Reads now | Reads with all new | Still needed now, 4 reads (B) | 3 reads (B) | Still needed with all new, 4 reads (B) | 3 reads (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| english | 33.5% | 5,564.0 | 22,987.0 | 1.2 | 0.3 | 0 | 0 | 0 | 0 |
| code | 29.2% | 84.3 | 242.1 | 69.3 | 24.1 | 1,376 | 1,862 | 1,218 | 1,705 |
| code-adjacent | 10.0% | 11.0 | 1,049.1 | 182.4 | 1.9 | 489 | 656 | 0 | 0 |
| math | 14.8% | 219.4 | 398.5 | 13.5 | 7.4 | 521 | 767 | 341 | 588 |
| science | 4.5% | 1,206.9 | 1,327.6 | 0.7 | 0.7 | 0 | 0 | 0 | 0 |
| indic | 8.0% | 144.1 | 242.7 | 11.1 | 6.6 | 256 | 389 | 157 | 291 |

## Fix 1b for Indic: translation (estimate, not measured)

- At 4 reads: the per-language gaps left after every new Indic source add up to 196.3B tokens. Translating that much English with IndicTrans2 en-indic 1B is about 8.6e+20 FLOPs: 809 to 2,426 reference GPU-hours (989 TFLOPS dense bf16) at 30% to 10% utilisation.
- At 3 reads: the per-language gaps left after every new Indic source add up to 297.5B tokens. Translating that much English with IndicTrans2 en-indic 1B is about 1.3e+21 FLOPs: 1,225 to 3,676 reference GPU-hours (989 TFLOPS dense bf16) at 30% to 10% utilisation.
- Method: 2 x 1.1B parameters x (source + target tokens, taken as equal). English source text is not short (English real can fill 73% of 20T at 4 reads).
- The per-language sum is used, not the 8% total, because each language must be filled in its own language.
- Translated text counts inside the 8% (TSAI); how much of a language's share may be translated is not decided (Data B's proposal: at most 9% of it). Under such a cap translation cannot close the gap.

## Ranked candidates for B2 (#974): non-Indic sources that add supply to a short part (b2_candidates.csv)

Sure ("yes") rows first, then "partly"; largest net new tokens first. Held post-training sets are left out. `in_b2_pin` = already in B2's pinned 35-row list (#959 at 43854e40).

| Rank | Part | Dataset | Net new (B) | Adds | Access | In B2's pin |
|---:|---|---|---:|---|---|---|
| 1 | code | starcoderdata other languages | 86.000 | yes | gated-auto | yes |
| 2 | code | starcoder2data-extras compiler IR | 34.100 | yes | open | yes |
| 3 | synthetic code | OpenCodeReasoning-2 | 31.300 | yes | open | no |
| 4 | math | finemath-3plus | 22.400 | yes | open | yes |
| 5 | code-adjacent | starcoderdata GitHub issues | 15.600 | yes | gated-auto | yes |
| 6 | math | proof-pile-2 algebraic-stack | 7.100 | yes | open | yes |
| 7 | synthetic code | opc-annealing-corpus synthetic | 5.500 | yes | open | yes |
| 8 | math | Nemotron-SFT-Math-v4 | 5.000 | yes | open | no |
| 9 | code-adjacent | starcoderdata Jupyter | 3.400 | yes | gated-auto | yes |
| 10 | code-adjacent | starcoder2data-extras documentation | 1.400 | yes | open | yes |
| 11 | code | opc-annealing-corpus algorithmic | 0.900 | yes | open | yes |
| 12 | code-adjacent | xlam-function-calling-60k | 0.022 | yes | gated-auto | no |
| 13 | code-adjacent | commitpack (full) | 941.854 | partly | open | yes |
| 14 | math | Nemotron-CC-Math-v1 | 124.200 | partly | gated-auto | yes |
| 15 | code-adjacent | opc-fineweb-code-corpus | 61.100 | partly | open | yes |
| 16 | math | infiwebmath-3plus | 20.400 | partly | open | yes |
| 17 | code-adjacent | starcoderdata git commits | 14.800 | partly | gated-auto | yes |
| after access | code | the-stack-v2-dedup | - | partly | gated-auto | yes |
| after access | synthetic code | Nemotron-Pretraining-Code-v1 synthetic | - | yes | gated-manual | yes |
| after access | synthetic code | Nemotron-Pretraining-SFT-v1 code | - | yes | gated-manual | no |
| after access | math | Nemotron-Pretraining-SFT-v1 math | - | yes | gated-manual | no |

## Check against TSAI's pack table (shards/pack_table.json)

- Packs: 38 in TSAI's table, 38 in dataset_list.csv; missing from ours: none; not in TSAI's: none.
- Lane: 38 of 38 match our part.
- Licence (name before any note in brackets): 38 of 38 match.
- TSAI's table has no Hub IDs, sizes or token counts, so supply cannot be compared with it.

## Check against TSAI's corpus-v1 (run first-training-v1, shards_summary.json; corpus_v1_tokens.csv)

corpus-v1 holds 3.65B p1536 tokens from 33 packs (train + validation shards). It is built from the sample-v0 slices of the staged packs, so it is a small part of what the same sources hold.

| Part | Packs in corpus-v1 | corpus-v1 tokens (B) | Full-source tokens of the same packs (B) | corpus-v1 / full source | Packs in the 38 but not in corpus-v1 |
|---|---:|---:|---:|---:|---|
| code | 6 | 2.16 | 84.3 | 2.56% | - |
| synthetic code | 0 | 0.00 | 0.0 | 0.00% | - |
| code-adjacent | 3 | 0.35 | 11.0 | 3.16% | - |
| math | 1 | 0.06 | 209.4 | 0.03% | math-finemath |
| English real | 1 | 0.29 | 1,543.0 | 0.02% | en-dclm, en-nemotroncc |
| English synthetic | 0 | 0.00 | 0.0 | 0.00% | en-nemotroncc-synth |
| science | 1 | 0.08 | 1,206.9 | 0.01% | - |
| Indic | 21 | 0.72 | 108.4 | 0.66% | ind-hi-hplt |
