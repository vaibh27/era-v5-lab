# Indic quality score, v1 (Lab 5, lead 5)

Sourav Dhar, Team 2 (Data B), rotation. Proposal scored on sample v0. Not a pipeline stage.

## 1. What and why

TSAI's brief (28 Nov): "5. Indic quality. Build a quality score for Indic text (language-ID confidence, script purity, perplexity under a small model, boilerplate share) and show what it removes per language."

This file does that on the 22 Indic packs of Cap1 (10 languages, 345,890 documents, 186,807,125 p1536 tokens). Each document gets four signals. A document is kept if every signal that can be measured for it passes. There is no weighted sum. The tables show what is removed per language and per pack. The harm test then checks the removals against the diagnosis gold sets.

Only counts and IDs are in this file and in the CSVs. There is no document text and no Indic-script character.

## 2. The four signals

Notation. A document d has pack language L. `NFC(text)` is used for counting only. NFKC is never used. ZWJ and ZWNJ are kept. The tokenizer is p1536 (sample v0, BPE 131,072). Its normaliser is NFC plus 15 Replace rules (nukta letters to precomposed code points, Malayalam chillu), not plain NFC.

**1. Language ID (lid).** Inputs are the #1061 `<pack>_lang.csv` files, from two models: IndicLID (`lid_lang`, share `vote_share`) and GlotLID v4 (`lid2_lang`, share `lid2_share`). A share is the letter-weighted paragraph vote share of the top language. Call the top languages l1, l2 and the shares s1, s2.
- Judged: the verdict is not `short`, `other_script` or `short_disagree`, and neither l1 nor l2 starts with `other:`.
- Fail: judged, and l1 = l2, and l1 is not L, and s1 >= 0.6 and s2 >= 0.6.
- A model whose top language is L never fails the document, whatever its share. If l1 and l2 differ the document is `lid_split`: counted, reported, not removed.
- `lid_conf` = min over the voting models of (s if the model's top language is L, else 1 - s). It is a reported score only.
- A judged document with no GlotLID result is an error and the run stops. It never passes quietly.

**2. Script purity (script).** p = letters of the pack's own script / all letters. Letters are Unicode L* and M*. Digits, punctuation, dandas, spaces, symbols and ZWJ/ZWNJ are in neither count. Latin letters count against p. Ranges are the same as #1061 `SCRIPT_RANGES`, and a test checks p = #1061 `script_share` to 1e-4.
- Fail: all letters >= 20 and p < 0.5.
- Latin share from 0.25 to 0.5 is reported, not removed.

**3. Perplexity (ppl).** A token-bigram model with interpolated Kneser-Ney smoothing, discount D = 0.75, pure numpy. One model per language and fold, trained on our own Part_1.
- fold = int(sha256(doc_id)[:16], 16) % 2. A document is scored by the model of the other fold. Heldout and diagnosis documents are never trained on.
- Reference set (what the models train on): Part_1 documents of the fold with both models' top language = L, p >= 0.9, bp < 0.5, and at least 20 tokens.
- BOS id 131072. Bigram key = prev * 131073 + cur. P_cont(w) = (N1+(. w) + 1) / (B + V). P(w | v) = max(c(v,w) - D, 0) / c(v) + D * N1+(v .) / c(v) * P_cont(w). If c(v) = 0 the value is P_cont(w).
- ln ppl = -(1/n) * sum of ln P(t_i | t_(i-1)), taken only over positions that count as own-script. A position counts if its token holds a letter (L or M) of the pack's own script, or ends in a byte fragment of a character in the script's Unicode block (a character cut by the BPE). The cut-character rule lets some cut native digits and dandas count, because they sit in the same block. This changes 63 te-sangraha-v and 12 hi-sangraha-v documents by a few positions each, and no fail decision changes. The context is whatever the previous token is. n is the number of counted positions. If n < 20 the document is not judged for ppl.
- z = (ln ppl - median_L) / (1.4826 * MAD_L), over the cross-fit scores of L's Part_1 documents (at least 20 needed). Fail: z > 4.

Why only own-script positions: with all positions, ppl mostly measured the Latin share (in the bn-fw2 smoke run, at the line used then, z > 3, 58 of 60 documents with Latin share 0.25 to 0.5 were removed; at z > 4 it would be 50 of 60). Training still counts every position of the reference documents.

**4. Boilerplate (bp).** A line key is the blake2b-8 hash of the line with whitespace collapsed, every Unicode Nd digit written as "0", and Latin letters lower-cased. Only lines with at least one letter count. df(key) = number of distinct Part_1 document texts of the same pack that contain the line. A line is boilerplate if it is in at least 3 other documents (df - 1 >= 3 for Part_1; df >= 3 for Heldout and diagnosis documents). bp = boilerplate line characters / all counted line characters. Fail: bp >= 0.5. Exact duplicate texts count once.

**Combine.** keep = every measurable signal passes. The CSV also gives `only_<signal>`: documents removed by that signal alone.

## 3. Thresholds and where they come from

| Line | Value | Source |
|---|---|---|
| lid share | 0.6 for both models | #1061 `min_vote_share` |
| lid rule | both models, same other language | TSAI, 30 Nov (G2): the low-resource labels from one model alone are not evidence |
| script | p < 0.5, at least 20 letters | #1061 `min_letters` 20; the 0.5 line is ours (a majority of letters outside the script) |
| Latin report band | 0.25 to 0.5 | #1061 `latin_heavy_share` 0.25; reported only |
| ppl discount | D = 0.75 | the usual Kneser-Ney value, not tuned |
| ppl min tokens | 20 | same count as the #1061 `min_letters` |
| ppl z | z > 4 | our own reading, see below |
| reference purity, bp | p >= 0.9, bp < 0.5 | fixed before the run |
| bp | line in >= 3 other documents, bp >= 0.5 | fixed before the run; a probe found the signal weak on a 1% sample |

The line z > 4 was chosen from the bn-fw2 Part_1 smoke read. That is training data, not an eval set. At z > 3 the documents just above the line were ordinary Bengali (a poem, a news story, sports). In the smoke run z > 3, 4, 5 removed 93, 53 and 42 of 11,317 bn-fw2 documents. The config (`indic_quality_config.json`) was committed before the full run, in commit 82154ce5, and has not changed since. Its sha256 is `152e9cd961c7e34f688e87df4ab6f338280da8351af797b53a095fd1aa305bfd`. Section 5 shows the removals at z > 3, 4 and 5.

No gold set was used to fit any line. The gold sets are used only afterwards, as the harm test. A FAIL there is reported and not tuned away.

## 4. Results (sample v0, Part_1 plus Heldout)

345,890 documents scored, 3,145 removed (0.91% of documents, 1.46% of p1536 tokens). The columns lid, script, ppl and bp count the documents that fail that signal. A document can fail more than one signal, so they add up to more than the removed count.

### 4.1 By language

| lang | docs | removed docs | removed % | tokens removed % | lid | script | ppl | bp | top signal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hi | 158,362 | 1,309 | 0.83 | 1.93 | 6 | 143 | 1,039 | 162 | ppl |
| mr | 23,854 | 196 | 0.82 | 1.05 | 1 | 21 | 108 | 70 | ppl |
| sa | 5,963 | 75 | 1.26 | 0.57 | 0 | 18 | 25 | 32 | bp |
| bn | 21,747 | 119 | 0.55 | 0.96 | 0 | 47 | 57 | 21 | ppl |
| gu | 23,357 | 223 | 0.95 | 1.41 | 0 | 126 | 45 | 62 | script |
| kn | 21,800 | 288 | 1.32 | 1.79 | 0 | 80 | 105 | 109 | bp |
| ml | 19,161 | 122 | 0.64 | 0.96 | 0 | 66 | 20 | 40 | script |
| or | 34,012 | 219 | 0.64 | 0.92 | 0 | 91 | 83 | 52 | script |
| ta | 18,057 | 241 | 1.33 | 1.59 | 0 | 52 | 137 | 60 | ppl |
| te | 19,577 | 353 | 1.80 | 2.25 | 0 | 37 | 269 | 50 | ppl |
| all | 345,890 | 3,145 | 0.91 | 1.46 | 7 | 681 | 1,888 | 658 | ppl |

"Top signal" is the signal that removes the most documents in that language. Counting by tokens instead of documents changes the top signal for sa (bp by documents, ppl by tokens), bn (ppl by documents, script by tokens), kn (bp by documents, ppl by tokens), or (script by documents, ppl by tokens).

Source: `indic_quality_by_lang.csv` (rows for Part_1, Heldout and all). Documents removed by one signal alone, and what is kept but reported:

| lang | only lid | only script | only ppl | only bp | lid split (kept) | lid not judged | ppl not judged | Latin 0.25 to 0.5 (kept) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hi | 0 | 127 | 1,012 | 129 | 88 | 4,929 | 24,725 | 973 |
| mr | 0 | 18 | 104 | 70 | 17 | 22 | 4 | 218 |
| sa | 0 | 18 | 25 | 32 | 0 | 18 | 0 | 334 |
| bn | 0 | 41 | 56 | 16 | 5 | 49 | 2 | 198 |
| gu | 0 | 116 | 40 | 57 | 0 | 126 | 0 | 224 |
| kn | 0 | 74 | 104 | 104 | 1 | 178 | 249 | 177 |
| ml | 0 | 62 | 18 | 38 | 0 | 66 | 0 | 261 |
| or | 0 | 84 | 79 | 49 | 0 | 91 | 0 | 360 |
| ta | 0 | 45 | 134 | 54 | 0 | 92 | 188 | 130 |
| te | 0 | 34 | 269 | 47 | 0 | 58 | 116 | 213 |
| all | 0 | 619 | 1,841 | 596 | 111 | 5,629 | 25,284 | 3,088 |

### 4.2 By pack

The full per-pack table, with tokens per signal and the Part_1 and Heldout rows, is `indic_quality_by_pack.csv`. The rows below are Part_1 plus Heldout.

| pack | docs | removed docs | removed % | tokens removed % | lid | script | ppl | bp | ppl not judged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ind-hi-fw2 | 14,393 | 131 | 0.91 | 1.59 | 0 | 80 | 35 | 26 | 0 |
| ind-hi-hplt | 8,840 | 53 | 0.60 | 0.72 | 0 | 19 | 24 | 11 | 0 |
| ind-hi-indiccorp | 111,930 | 421 | 0.38 | 0.34 | 0 | 12 | 404 | 5 | 24,087 |
| ind-hi-sangraha-s | 8,368 | 100 | 1.20 | 0.16 | 0 | 10 | 13 | 77 | 636 |
| ind-hi-sangraha-v | 14,831 | 604 | 4.07 | 6.83 | 6 | 22 | 563 | 43 | 2 |
| ind-mr-fw2 | 11,555 | 51 | 0.44 | 0.35 | 0 | 13 | 24 | 14 | 0 |
| ind-mr-sangraha-v | 12,299 | 145 | 1.18 | 1.74 | 1 | 8 | 84 | 56 | 4 |
| ind-sa-fw2 | 5,963 | 75 | 1.26 | 0.57 | 0 | 18 | 25 | 32 | 0 |
| ind-bn-fw2 | 11,317 | 47 | 0.42 | 0.58 | 0 | 38 | 8 | 2 | 0 |
| ind-bn-sangraha-v | 10,430 | 72 | 0.69 | 1.32 | 0 | 9 | 49 | 19 | 2 |
| ind-gu-fw2 | 23,357 | 223 | 0.95 | 1.41 | 0 | 126 | 45 | 62 | 0 |
| ind-kn-fw2 | 7,916 | 54 | 0.68 | 1.03 | 0 | 32 | 7 | 20 | 0 |
| ind-kn-sangraha-s | 5,244 | 25 | 0.48 | 0.15 | 0 | 3 | 1 | 21 | 209 |
| ind-kn-sangraha-v | 8,640 | 209 | 2.42 | 4.23 | 0 | 45 | 97 | 68 | 40 |
| ind-ml-fw2 | 19,161 | 122 | 0.64 | 0.96 | 0 | 66 | 20 | 40 | 0 |
| ind-or-fw2 | 34,012 | 219 | 0.64 | 0.92 | 0 | 91 | 83 | 52 | 0 |
| ind-ta-fw2 | 6,824 | 36 | 0.53 | 0.86 | 0 | 27 | 7 | 2 | 0 |
| ind-ta-sangraha-s | 4,372 | 43 | 0.98 | 0.11 | 0 | 5 | 0 | 38 | 186 |
| ind-ta-sangraha-v | 6,861 | 162 | 2.36 | 3.85 | 0 | 20 | 130 | 20 | 2 |
| ind-te-fw2 | 6,056 | 49 | 0.81 | 1.29 | 0 | 29 | 16 | 5 | 0 |
| ind-te-sangraha-s | 4,829 | 33 | 0.68 | 0.07 | 0 | 0 | 2 | 31 | 114 |
| ind-te-sangraha-v | 8,692 | 271 | 3.12 | 5.40 | 0 | 8 | 251 | 14 | 2 |

The removed document IDs are in `indic_quality_removed_ids.csv` (3,145 rows: pack, part, doc_id, n_tokens, lid_conf, lid_lang, lid2_lang, p, z_ppl, bp, failed). The file is under 5 MB, so it is not split by language.

### 4.3 Sensitivity to the z line

Removed documents (and share of documents and tokens) with the ppl line at z > 3, 4 and 5. The other three signals do not change. From `indic_quality_z_sensitivity.csv`.

| lang | z > 3 | z > 4 (used) | z > 5 |
|---|---:|---:|---:|
| hi | 2,926 (1.85% docs, 3.62% tokens) | 1,309 (0.83% docs, 1.93% tokens) | 728 (0.46% docs, 1.25% tokens) |
| mr | 397 (1.66% docs, 2.70% tokens) | 196 (0.82% docs, 1.05% tokens) | 126 (0.53% docs, 0.46% tokens) |
| sa | 125 (2.10% docs, 2.00% tokens) | 75 (1.26% docs, 0.57% tokens) | 56 (0.94% docs, 0.49% tokens) |
| bn | 231 (1.06% docs, 1.92% tokens) | 119 (0.55% docs, 0.96% tokens) | 78 (0.36% docs, 0.69% tokens) |
| gu | 396 (1.70% docs, 2.42% tokens) | 223 (0.95% docs, 1.41% tokens) | 198 (0.85% docs, 1.35% tokens) |
| kn | 534 (2.45% docs, 3.84% tokens) | 288 (1.32% docs, 1.79% tokens) | 211 (0.97% docs, 1.10% tokens) |
| ml | 234 (1.22% docs, 2.31% tokens) | 122 (0.64% docs, 0.96% tokens) | 107 (0.56% docs, 0.85% tokens) |
| or | 471 (1.38% docs, 2.58% tokens) | 219 (0.64% docs, 0.92% tokens) | 165 (0.49% docs, 0.63% tokens) |
| ta | 520 (2.88% docs, 4.03% tokens) | 241 (1.33% docs, 1.59% tokens) | 122 (0.68% docs, 0.45% tokens) |
| te | 835 (4.27% docs, 6.25% tokens) | 353 (1.80% docs, 2.25% tokens) | 161 (0.82% docs, 0.95% tokens) |
| all | 6,669 (1.93% docs, 3.25% tokens) | 3,145 (0.91% docs, 1.46% tokens) | 1,952 (0.56% docs, 0.91% tokens) |

### 4.4 Language ID by #1061 verdict

Removals by the lid signal, grouped by the #1061 verdict class of the document. From `indic_quality_lid_by_verdict.csv` (per language and part there).

| #1061 verdict | docs | judged by lid | removed by lid | tokens removed by lid | lid split (kept) |
|---|---:|---:|---:|---:|---:|
| agree | 340,614 | 340,163 | 0 | 0 | 32 |
| uncertain | 114 | 95 | 6 | 5,006 | 77 |
| mislabelled | 3 | 3 | 1 | 409 | 2 |
| short_disagree | 1,224 | 0 | 0 | 0 | 0 |
| short | 3,318 | 0 | 0 | 0 | 0 |
| other_script | 617 | 0 | 0 | 0 | 0 |

The 0 removals among the "agree" documents follow by construction. "agree" means IndicLID names L, and a model that names L never fails a document, or IndicLID says `other:`, and then the document is not judged. All 7 lid removals (6 hi, 1 mr, all in sangraha-v packs) are documents that both models call Sanskrit (sa).

By language, the lid removals are:

| lang | #1061 verdict | docs | removed by lid |
|---|---:|---:|---:|
| hi | mislabelled | 1 | 1 |
| hi | uncertain | 94 | 5 |
| mr | uncertain | 15 | 1 |

### 4.5 Harm test on the diagnosis packs

The diagnosis packs have 500 documents each. The gold set of a pack is the documents two readers both called clean. A pack passes if the score removes at most 1% of its gold documents or 1 document, whichever is more (the `harm_test_indic.py` rule). Result: 19 PASS, 0 FAIL, 3 with no gold set (`ind-ml-fw2`, `ind-or-fw2`, `ind-ta-sangraha-s`). Those packs are reported as "no gold set": each has one reader only (`teams/02-data-b/gold/gold_coverage.csv`), so no document has two clean votes.

| diagnosis pack | docs scored | removed | gold docs | gold removed | allowed | result |
|---|---:|---:|---:|---:|---:|---:|
| ind-hi-fw2 | 500 | 5 | 185 | 0 | 1.85 | PASS |
| ind-hi-hplt | 500 | 2 | 37 | 0 | 1 | PASS |
| ind-hi-indiccorp | 500 | 1 | 425 | 0 | 4.25 | PASS |
| ind-hi-sangraha-s | 500 | 1 | 24 | 0 | 1 | PASS |
| ind-hi-sangraha-v | 500 | 18 | 219 | 2 | 2.19 | PASS |
| ind-mr-fw2 | 500 | 1 | 158 | 0 | 1.58 | PASS |
| ind-mr-sangraha-v | 500 | 6 | 99 | 1 | 1 | PASS |
| ind-sa-fw2 | 500 | 7 | 71 | 0 | 1 | PASS |
| ind-bn-fw2 | 500 | 1 | 227 | 0 | 2.27 | PASS |
| ind-bn-sangraha-v | 500 | 2 | 145 | 0 | 1.45 | PASS |
| ind-gu-fw2 | 500 | 3 | 80 | 0 | 1 | PASS |
| ind-kn-fw2 | 500 | 3 | 115 | 1 | 1.15 | PASS |
| ind-kn-sangraha-s | 500 | 0 | 22 | 0 | 1 | PASS |
| ind-kn-sangraha-v | 500 | 10 | 99 | 0 | 1 | PASS |
| ind-ml-fw2 | 500 | 5 | 0 | 0 | - | no gold set |
| ind-or-fw2 | 500 | 2 | 0 | 0 | - | no gold set |
| ind-ta-fw2 | 500 | 2 | 218 | 0 | 2.18 | PASS |
| ind-ta-sangraha-s | 500 | 0 | 0 | 0 | - | no gold set |
| ind-ta-sangraha-v | 500 | 15 | 141 | 1 | 1.41 | PASS |
| ind-te-fw2 | 500 | 7 | 17 | 0 | 1 | PASS |
| ind-te-sangraha-s | 500 | 1 | 24 | 0 | 1 | PASS |
| ind-te-sangraha-v | 500 | 22 | 80 | 0 | 1 | PASS |

Gold documents removed: `ind-hi-sangraha-v` 2 (ppl 2); `ind-mr-sangraha-v` 1 (ppl 1); `ind-kn-fw2` 1 (ppl 1); `ind-ta-sangraha-v` 1 (ppl 1). `indic_quality_harm.csv` also has, per pack, how many of the removed documents the readers had labelled and the counts of their verdicts and disease codes. The counts are over reader labels, so a document read by two readers counts twice.

## 5. The bn read

Status: to be filled by Sourav's read. This section stays a placeholder until the read is done.

20 removed bn Part_1 documents were to be read (seed 1234, at most 5 per signal). The sheet has 15 rows, because fewer than 5 exist for one signal. The signals and what exists:

| signal | bn Part_1 docs failing it | in the read sheet |
|---|---:|---:|
| lid | 0 | 0 |
| script | 47 | 5 |
| ppl | 57 | 5 |
| bp | 21 | 5 |

The signal with no row is `lid`: no bn Part_1 document is removed by lid at this setting (see 4.4). The sheet is `indic_quality_bn_read.csv` (doc_id, signal, removal_right, disease_code, reader). The answer cells are empty. The excerpts are in a scratch folder outside the repo.

Result of the read: (to be added: how many removals were right, and the top disease codes of the wrong ones)

## 6. Relation to #1061 and to Data A

- #1061 (Keshava, draft, head `c4989164ed3fce6467c390ac21980d58b46f5fda`) gives the language-ID columns of this score. Its `purity` step on the same CSVs gives 336,886 clean documents of 345,890. This score reuses its CSVs and its constants. It adds the rule that both models must name the same other language, a script rule on all letters, a perplexity signal and a boilerplate signal.
- Data A's Clean (`spec_v1_1/clean.py`) fixes lines with pattern rules, one per disease code, scoped to packs. It has no perplexity, no language ID, no repeated-line count across documents and no script-share rule. This score works on whole documents and removes or keeps them.
- #1061 merged on 30 Nov as 257bf7a0 (PR head 9cff4e5f). Our language-ID CSVs came from the earlier head c4989164. Since then `lang_id.py` and `lang_label_config.json` are identical (empty `git diff c4989164 upstream/main` on both). `lang_label_check.py` only adds one purity output, `lang_label_both_say_other_ids.csv` (5 hunks, 10 changed lines, all in the `purity` step, its docstring and one column list). So the per-document `run` output is the same as on main.
- This is a proposal scored on sample v0. It is not a pipeline stage and nothing in the pipeline calls it. On corpus v1 the same commands can be rerun.

## 7. Limits

- Sample v0 only. The numbers are on the 1% sample, not on corpus v1. Rerun the commands in section 9 on corpus v1 when its Indic text is available.
- hi pack mix. `ind-hi-indiccorp` is 111,930 of the 158,362 hi documents (70.7%), so the hi bigram model and its z statistics mostly describe indiccorp.
- Short documents. In `ind-hi-indiccorp`, 24,087 of 111,930 documents (21.52%) have fewer than 20 own-script tokens, so ppl is not judged for them. Across all packs 25,284 documents are not judged for ppl. Packs at 1% or more:

| pack | docs | ppl not judged (under 20 own-script tokens) | % |
|---|---:|---:|---:|
| ind-hi-indiccorp | 111,930 | 24,087 | 21.52 |
| ind-hi-sangraha-s | 8,368 | 636 | 7.60 |
| ind-ta-sangraha-s | 4,372 | 186 | 4.25 |
| ind-kn-sangraha-s | 5,244 | 209 | 3.99 |
| ind-te-sangraha-s | 4,829 | 114 | 2.36 |

- Boilerplate is weak on a 1% sample. A line must be in at least 3 other documents of the pack, and a 1% sample has few repeats. bp removes 658 documents in all (0.19%), from 0.00% (`ind-hi-indiccorp`) to 0.92% (`ind-hi-sangraha-s`) of a pack. On the full corpus it is expected to find more.
- Language ID is a vote of two models, not a probability. A same-language near-neighbour pair (for example hi and mr) can share an error; the rule removes a document only when both models name the same other language.
- Translationese (D5) is not measured. A fluent machine-translated document can pass all four signals. Bad machine translation (D4) is only caught if it breaks the script or the bigram model.
- The perplexity model is trained on the same sample it scores (cross-fit by fold, so no document is scored by a model that saw it). A document that has near copies in the other fold scores well.
- The harm test has no gold set for `ml`, `or` and `ta-sangraha-s`. For them the score has no harm result.
- Reader labels are the readers' own and are not tuned against.

## 8. Licences

- IndicLID (AI4Bharat, FTN model, release v1.0): MIT. File `indiclid-ftn.zip`, 168,597,243 bytes, sha256 `ececf5889f8098f69153c0b6e36fc44cbdf679dc601ea469cce2ce2e843452e7`.
- GlotLID v4 (cis-lmu/glotlid, revision e9592e0a9bc3b6f2a946de94faaa188d1dd6f522): Apache-2.0 plus notices (Hugging Face tag `other`, LICENSE titled 'Apache License 2.0 plus notices'). File `model.bin`, 782,808,607 bytes, sha256 `3b26297652e105cb63acde0fbf5aa228161528b519331e58a7c94ea9fe58474c`.
- No LLM labels are used anywhere. Every label is a language code from IndicLID or GlotLID, or a count from our own rules.
- Packs, from `teams/01-data-a/shards/pack_table.json`:

| licence (pack_table.json) | packs |
|---|---|
| ODC-By v1.0 (commercial use permitted with attribution) | `ind-hi-fw2`, `ind-mr-fw2`, `ind-sa-fw2`, `ind-bn-fw2`, `ind-gu-fw2`, `ind-kn-fw2`, `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`, `ind-te-fw2` |
| CC0-1.0 (packaging) / Web terms | `ind-hi-hplt` |
| CC-BY-4.0 (commercial use permitted with attribution) | `ind-hi-indiccorp`, `ind-hi-sangraha-s`, `ind-hi-sangraha-v`, `ind-mr-sangraha-v`, `ind-bn-sangraha-v`, `ind-kn-sangraha-s`, `ind-kn-sangraha-v`, `ind-ta-sangraha-s`, `ind-ta-sangraha-v`, `ind-te-sangraha-s`, `ind-te-sangraha-v` |

## 9. Commands

`PY` is `.venv/bin/python` with `PYTHONDONTWRITEBYTECODE=1`. Paths: `CAP1` = `era-v5-data/packs38/Cap1-packs`, `W` = `era-v5-data/g2-lead5`. All commands run from `teams/02-data-b/quality`. Each was run under `/usr/bin/time -l` on the Mac (32 GB). Peak RSS is the maximum resident set size.

| step | what | wall time | peak RSS |
|---|---|---:|---:|
| `run` | run (stage 1 and fold models, all 22 packs) | 105.7 s | 1.85 GiB |
| `apply` | apply (22 diagnosis packs, 500 docs each) | 14.2 s | 1.12 GiB |
| `table` | table | 2.2 s | 0.54 GiB |
| `harm` | harm | 0.1 s | 0.04 GiB |
| `sample` | sample --lang bn | 0.3 s | 0.21 GiB |

```
# tests (104 tests, both runners)
$PY -m unittest test_indic_quality
$PY -m pytest test_indic_quality.py -p no:cacheprovider

# 1. all 22 packs, 4 processes
$PY indic_quality.py run --cap1-dir $CAP1 --lid-dir $W/lid_cap1 --work-dir $W/full --procs 4

# 2. the diagnosis packs, $W/diag_in/<pack>/Part_1/part-00000.parquet
$PY indic_quality.py apply --work-dir $W/full --parquet-dir $W/diag_in --set-name diag --lid-dir $W/lid_diag

# 3. the repo CSVs
$PY indic_quality.py table --work-dir $W/full --out-dir .

# 4. harm (gold from ../gold, reader labels from ../../../diagnosis/submissions)
$PY indic_quality.py harm --work-dir $W/full --out-dir .

# 5. the sheet for the bn read (excerpts go to $W/full/read_bn only)
$PY indic_quality.py sample --work-dir $W/full --cap1-dir $CAP1 --out-dir . --lang bn
```

The language-ID CSVs (`$W/lid_cap1`, `$W/lid_diag`) come from `lang_label_check.py` of #1061 at head `c4989164ed3fce6467c390ac21980d58b46f5fda`: `run` with IndicLID and GlotLID, 4 processes. They are not in the repo.

## 10. Hashes

| What | sha256 |
|---|---|
| `indic_quality_config.json` (commit 82154ce5) | `152e9cd961c7e34f688e87df4ab6f338280da8351af797b53a095fd1aa305bfd` |
| tokenizer p1536 (sample v0) `tokenizer.json` | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` |
| #1061 head | `c4989164ed3fce6467c390ac21980d58b46f5fda` |
| `SHA256SUMS` of the Cap1 language-ID CSVs (`lid_cap1`, 22 files) | `54cf5bd0be497e6b79cebb59dd9e8baded972c9f7c515909ca9ec433418c6221` |
| `SHA256SUMS` of the diagnosis language-ID CSVs (`lid_diag`, 22 files) | `f0a442af4927e5d328aa6d26a451a2a8786b1353b82979eb205ffc560fe900b9` |
| `SHA256SUMS` of the per-document score files (`full`, 44 `<pack>_quality.csv` and `<pack>_diag_quality.csv`, 10 `<lang>_stats.json`) | `f805378bf447facbd5c8c5cc002c41270b02681e4320e6524e4643a76c6b1c62` |
| IndicLID-FTN zip | `ececf5889f8098f69153c0b6e36fc44cbdf679dc601ea469cce2ce2e843452e7` |
| GlotLID v4 `model.bin` | `3b26297652e105cb63acde0fbf5aa228161528b519331e58a7c94ea9fe58474c` |

The per-document score files hold doc_id and numbers only. They stay in scratch (they are large); the hashes make a rerun checkable.
