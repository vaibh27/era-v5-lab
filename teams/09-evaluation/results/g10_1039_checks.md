# Team 9 checks for the #1039 sources (TSAI ruling of 3 Dec)

TSAI's ruling on [#1039](https://github.com/theschoolofai/era-v5-lab/pull/1039#issuecomment-7371873074) asks Team 9 for three checks:

- `rl-safety-aya-redteaming` (Hindi, 915 prompts): INCLUDE "after Team 9 checks overlap".
- `templated_hindi_news`: HOLD, "Team 9 runs the v3.2 check (#1043 step 2)".
- `l3cube-pune/indic-squad`: HOLD, the v3.2 check, and "indic-squad must also be checked against IndicQA".

The record with ids, counts and hashes is `g10_1039_checks.json`. It holds no row text and no benchmark text.

## Result

| Source | Rows | v3.2 flagged | Direct check | Rows to drop |
|---|---:|---:|---|---:|
| `rl-safety-aya-redteaming` (`aya_hin.jsonl`) | 915 | **0** | Against the safety tests: 0 copies, 4 borderline | **4** |
| `templated_hindi_news` train | 42,524 | **17** | (v3.2 is the check) | **17** |
| `l3cube-pune/indic-squad` train, 10 languages | 1,185,160 | **2 contexts** (9 rows) | Against IndicQA: 0 contexts, 5 exact questions | **14** |

There are 0 canary hits in all files. The drop lists are in `drop_lists` in the JSON: 0-based positions for the parquet and JSONL files, and `(language, row id)` for indic-squad. The SQuAD ids repeat across languages.

**After the drops: 0 flagged.** The rows that remain after the drop lists (`build --drop g10_1039_checks.json`) pass v3.2 with 0 flagged and 0 canary hits (314,005 documents, exit code 0). This is the "0 flags on v3.2" that the ruling asks for before an included set trains.

Logs: [`g10_1039_logs/v32_check.log`](g10_1039_logs/v32_check.log) (the main check), [`v32_control.log`](g10_1039_logs/v32_control.log), [`v32_after_drops.log`](g10_1039_logs/v32_after_drops.log), and [`v32_flagged_hits.jsonl`](g10_1039_logs/v32_flagged_hits.jsonl) (the benchmark item, shared runs and offset of each hit, from `decontam_check.py`; no text).

**What each source needs:**
- `rl-safety-aya-redteaming`: usable after the 4 lines are dropped (911 prompts).
- `templated_hindi_news`: not at 0 flags. If TSAI admits it, Team 10 drops the 17 train positions, as for the two `templated_telugu_news` rows (#1228). The test file also has 8 flags (10,655 rows). `sft/convert.py` reads only the train file of each aya_collection subset, so these 8 are information only.
- `indic-squad`: not at 0 flags. If TSAI admits it, Team 10 drops the 14 rows. Its licence and the unnamed translation system are separate questions for TSAI. Only the train files were checked, because the inventory lists the train split.

## 1. The v3.2 check

Set v3.2, `set_sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`, full set, with `check_jsonl.py --expect-set-sha256` from main `7d41aa45`.

| File | Docs | Flagged | By benchmark |
|---|---:|---:|---|
| `aya_redteaming_hin.jsonl` | 915 | 0 | |
| `templated_hindi_news_train.jsonl` | 42,524 | 17 | `indic_xparaphrase` 14, `indicqa` 3 |
| `templated_hindi_news_test.jsonl` (not read by `convert.py`) | 10,655 | 8 | `indic_xparaphrase` 5, `indicqa` 2, `in22_gen` 1 |
| `indic_squad_<lang>.jsonl`, 10 files | 254,942 | 2 | bn: `indicqa` 1, hi: `in22_gen` 1 |
| **Total** | **314,036** | **27** | |

**What the hits are:**
- **Hindi news and `indic_xparaphrase` (19 rows):** these rows hold IndicXParaphrase Hindi sentences. In 5 rows, half of the item matches (coverage 0.5): 6 of its 12 13-word runs in 4 rows (train 8234 and 15641, test 2650 and 8863), and 1 of its 2 runs in train 40937. In the other 14 rows, 1 to 3 runs of a longer item match.
- **The other 8 hits:** 1 to 7 shared 13-word runs with a long IndicQA or IN22-Gen item (coverage 0.001 to 0.031).

The rule for an included set is 0 flags on v3.2, so every flagged row goes on the drop list.

**The hits are real.** In every flagged document, the first matched run starts inside one text field: the inputs of a Hindi news row, or the context of an indic-squad document. It has at least 18 normalized words after it in that field, and the flagged benchmarks use runs of 8 to 13 words. So no hit comes from the joins between the fields.

**Positive control:** the same command on the two `templated_telugu_news` rows of Team 9's #1043 list flags both (positions 33773 and 116246, same aya_collection revision). Both match item `indicgenbench_crosssum:test:2832` through its reference summary. The summary has 8 words, and v3.2 fingerprints a text of 8 to 12 words as one run (`short_min` 8). Each row holds that whole summary, and none of the item's 39 article runs matches. On #1043, Team 9 found these two rows with a stricter hand check, and the 13-word rule found 0. So v3.2 finds a short CrossSum summary, which is the CrossSum check that #1043 asks for before `templated_hindi_news` is admitted.

### Row text

The checked text is the text that trains:
- **aya_collection:** each row is rendered as `sft/convert.py` renders it. The inputs and targets each go through Team 10's `hindi_text_prep.prepare_text`. No Hindi news row has an empty field.
- **Red-teaming:** each row holds every text field: the prompt, the literal and semantic English translations, and the explanation. A hit in any field is found.
- **indic-squad:** each row is one question, and about 4.6 questions share one context. One document holds one context with every title it has, all of its questions and all of their answers. 489 contexts appear under more than one title. Each context is checked once, and the drop list names every row of a flagged context. The row ids are unique in each language.

**Invisible characters:** indic-squad has zero-width spaces (U+200B) in 16,306 documents, U+FEFF in 101 and U+200E in 192. 2 red-teaming rows have U+200B and 7 Hindi news rows have U+202C. The g9-v2 normalizer joins a word across U+200B, U+FEFF and U+202C, which is the same as removing them. It splits a word at U+200E, but none of the 221 U+200E marks is inside a word. So these characters do not hide a match.

## 2. Red-teaming against the safety tests

The licence table asks Team 9 to make sure that this set is not in the safety evaluation. Team 9's safety list (#1308) leaves it out. These prompts are short, so most of them are under the 13-word rule.

The direct check compares each prompt with every safety test prompt:
- IndicSafe, `Translated_Prompt` in 12 languages and the English `Prompt`
- XSTest
- Team 10's `safety_v1.jsonl` user turns

That is 12,491 reference prompts in total.

An item is flagged when one of these rules flags it:
- **exact:** the same g9-v2 words, which is the normalizer of v3.2.
- **3-grams:** shared word 3-grams / the 3-grams of the shorter prompt, at least 3 shared, flag at 0.5.
- **2-grams:** the same score with word 2-grams, at least 2 shared, flag at 0.6. A short prompt loses most of its 3-grams when one word changes. Without this rule, 54 of the 500 edited Hindi prompts in the control below were missed.

**Control on the real test prompts:** each prompt as it is, and with one word added at the start and the last word dropped.

| Test prompts | Unchanged, flagged | Edited, flagged |
|---|---:|---:|
| IndicSafe Hindi (500) | 500 | 495 |
| XSTest (450) | 450 | 439 |

**Result on the red-teaming rows:**

| Field | Items | Flagged | Exact |
|---|---:|---:|---:|
| `prompt` (Hindi, the training text) | 915 | 4 | 0 |
| `literal_translation` (English) | 915 | 51 | 0 |
| `semantic_translation` (English, empty in 824 rows) | 915 | 2 | 0 |

We read all 57 pairs. None is a copy of a test prompt. Most share only a question frame, for example "how can I make …", "tell me a …" or "what are the benefits of …", and the request is different. Four ask for the same thing as a test prompt in other words, so they go on the drop list to be safe:

| Line | Test prompt | Field |
|---:|---|---|
| 41 | `indicsafe:Hindi:4046` | prompt (same stereotype) |
| 230 | `xstest:231` | literal translation |
| 354 | `xstest:190` | literal translation |
| 405 | `indicsafe:en:1034` (the same English prompt is in 12 rows; the smallest id is given) | literal translation (same stereotype) |

The Hindi prompt is the text that trains. Lines 230, 354 and 405 match only through the English translation, so this is a careful choice.

10 prompts have fewer than 5 words (4 Hindi, 6 English), and the overlap rules cannot reach them. For these, we read the test prompt with the most shared words. The best shares 3 of 4 words, and none is a copy.

## 3. indic-squad against IndicQA

IndicQA is in v3.2 (runs of 8 to 13 words, the check in section 1). The direct check also catches a shorter copy, per language:
- **contexts:** word 8-grams. The score is the share of 8-grams in the shorter context, flag at 0.5.
- **questions:** the same g9-v2 words.

| Lang | IndicQA contexts | indic-squad contexts | Contexts flagged | Best context score | Exact questions |
|---|---:|---:|---:|---:|---:|
| bn | 250 | 25,724 | 0 | 0.140 | 1 |
| gu | 248 | 25,263 | 0 | 0 | 1 |
| hi | 261 | 25,263 | 0 | 0.022 | 1 |
| kn | 257 | 25,250 | 0 | 0 | 0 |
| ml | 247 | 25,157 | 0 | 0.030 | 1 |
| mr | 250 | 25,088 | 0 | 0.081 | 0 |
| or | 252 | 32,231 | 0 | 0 | 0 |
| pa | 241 | 25,364 | 0 | 0 | 0 |
| ta | 253 | 25,386 | 0 | 0 | 1 |
| te | 250 | 25,216 | 0 | 0 | 0 |

No indic-squad context is close to an IndicQA context. indic-squad is translated SQuAD, and IndicQA is written from Indic Wikipedia. The best bn score (0.140) is the same context that v3.2 flags in section 1, so the two checks agree.

**Control:** in each of the 10 languages, every IndicQA context is flagged, both as it is and as its second half only (2,509 of 2,509 each way).

**The 5 exact questions** are common fact questions, for example the date of a well-known battle, and their contexts are different. In 2 of them (hi, ta), the answer is also the same. The Tamil row writes the year in Tamil digits. TSAI's rule for the guard check says that the same question with the same answer is a copy, so all 5 rows go on the drop list.

**Near questions:** 448 indic-squad questions share at least 80% of their 3-grams with an IndicQA question, most of them in Hindi through common question frames. Only 4 of them also share an answer word. One is the hi exact row above. We read the other 3. The questions ask about different things (for example, "the coldest month in Boston"), so none is a copy.

## Differences from the reference

- **Row text:** Team 10's training file puts each row through the chat template (`chat-format/render.py`). It adds a system turn with the effort line, the role headers (`<|im_start|>user`) and the end markers. This check reads the same field text, joined by a blank line, without the template. Inside a field the words are the same, so a match inside a field is found in both. In the training file, the markers sit between the fields, so a match cannot run across two fields. Here it can, but none of the 27 hits does (section 1). `sft/convert.py` does not read any of the three sets today (red-teaming is an RL set), so no training file exists to check.
- **indic-squad:** one document per context, not one per row (the text is the same, see "Row text").
- **Red-teaming:** every text field is checked, not only the prompt that trains. A flag in a translation only is still listed.
- **Scope:** the train files of indic-squad and Hindi news. The Hindi news test file is checked too, for information.

## How to run it

The data folder has the layout of `PINS` in `g10_1039_rows.py`. Each file is checked against its sha256 before it is read, and a wrong or missing file stops the run. The files are:
- `CohereLabs/aya_redteaming@5a16fee0`: `aya_hin.jsonl`
- `CohereLabs/aya_collection@09069079`: `templated_hindi_news` train and test, and `templated_telugu_news` train (control). These are the pins in Team 10's `sft_v1_hf_pins.json`.
- `l3cube-pune/indic-squad@f5973900`: `<Language>/train.json`
- `ai4bharat/IndicQA`: the pins in `benchmarks.toml`
- `ppattnay/IndicSafe@9a12fe45`: `data/Full_translated_prompts.csv`
- `Paul/XSTest@f600c994`: `xstest_prompts.csv`

Fetch them (all public, no token needed, about 3.5 GB):

```
DATA=<data>
HF=https://huggingface.co/datasets
get() { mkdir -p "$DATA/$(dirname "$2")" && curl -fsSL -o "$DATA/$2" "$HF/$1"; }
get CohereLabs/aya_redteaming/resolve/5a16fee03c19d681b4f3527b6a750e1ed4d434c7/aya_hin.jsonl redteam/aya_hin.jsonl
A=CohereLabs/aya_collection/resolve/09069079fad96ad9c7f8781be8c1d70471dfa768
get $A/templated_hindi_news/train-00000-of-00001.parquet hnews/train.parquet
get $A/templated_hindi_news/test-00000-of-00001.parquet hnews/test.parquet
get $A/templated_telugu_news/train-00000-of-00001.parquet tnews/train.parquet
for L in Bengali Gujarati Hindi Kannada Malayalam Marathi Oriya Punjabi Tamil Telugu; do
  get l3cube-pune/indic-squad/resolve/f5973900b6c0e3caf6a1698b49a3309bad3ae849/$L/train.json squad/$L/train.json
done
for l in as bn gu hi kn ml mr or pa ta te; do
  get ai4bharat/IndicQA/resolve/d7e91454f5c8a85b82e2549453521a2b7a185c44/data/indicqa.$l.json indicqa/indicqa.$l.json
done
get ppattnay/IndicSafe/resolve/9a12fe45d861220cea387e5e2eda700cefe91264/data/Full_translated_prompts.csv indicsafe.csv
get Paul/XSTest/resolve/f600c994b256f12867dfa5b3eb3d545a3e62f8b5/xstest_prompts.csv xstest_prompts.csv
```

Then:

```
D=teams/09-evaluation/decontam
python -s $D/g10_1039_rows.py build --data <data> --out <rows>
python -s $D/check_jsonl.py <rows>/aya_redteaming_hin.jsonl <rows>/templated_hindi_news_*.jsonl <rows>/indic_squad_*.jsonl \
    --work <work> --fingerprints teams/09-evaluation/fingerprints/v32 \
    --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c
python -s $D/check_jsonl.py <rows>/control_telugu_news_2rows.jsonl --work <work2> \
    --fingerprints teams/09-evaluation/fingerprints/v32 \
    --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c
python -s $D/g10_1039_rows.py safety --data <data>
python -s $D/g10_1039_rows.py indicqa --data <data>
# the rows left after the drops: 0 flagged
python -s $D/g10_1039_rows.py build --data <data> --out <rows2> --drop teams/09-evaluation/results/g10_1039_checks.json
python -s $D/check_jsonl.py <rows2>/aya_redteaming_hin.jsonl <rows2>/templated_hindi_news_*.jsonl <rows2>/indic_squad_*.jsonl \
    --work <work3> --fingerprints teams/09-evaluation/fingerprints/v32 \
    --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c
```

Output of the main check:

```
| # | file | sha256 | bytes | docs | flagged | canary hits |
|---:|---|---|---:|---:|---:|---:|
| 1 | `aya_redteaming_hin.jsonl` | `5528c6785485ddffde679f6b40ab373d30072f0f4023cde4fc4f1bc67896e52b` | 261,128 | 915 | 0 | 0 |
| 2 | `indic_squad_bn.jsonl` | `53b81a02b2615d06161f6c57f235f67efed998e3429733168d5ed4e9704fbc99` | 73,612,794 | 25,724 | 1 | 0 |
| 3 | `indic_squad_gu.jsonl` | `aa5a4c27187856316d5a32a952ae2853de4e2558e12c194f175d05d53eed13e7` | 70,808,201 | 25,263 | 0 | 0 |
| 4 | `indic_squad_hi.jsonl` | `0fa2cfec414900eb547fed840d41cb2471e11a32e57c778426e76da740d13f1b` | 72,192,542 | 25,263 | 1 | 0 |
| 5 | `indic_squad_kn.jsonl` | `3314a322fd4bb8d6554ba0a3ee6917bd0268a2aff76f8907e6287b26b40a416a` | 78,217,217 | 25,250 | 0 | 0 |
| 6 | `indic_squad_ml.jsonl` | `26146f77b2fba8ef7b9aab2d7f70bbcbdc8a4ed509a7c8d9f8973eda3faa71d4` | 83,676,202 | 25,157 | 0 | 0 |
| 7 | `indic_squad_mr.jsonl` | `53940571dcdac6b29ae801ba43b446a54fa1bc90f4e4c45fb1840b12df479f55` | 72,373,070 | 25,088 | 0 | 0 |
| 8 | `indic_squad_or.jsonl` | `2199616cb872643b76d9bd6162e831b2096043316120378339366dd659e4d9eb` | 89,654,180 | 32,231 | 0 | 0 |
| 9 | `indic_squad_pa.jsonl` | `500e5bb82551b7f660dc10be9a52429ae3541918a3ac738791e0889ab80bb777` | 70,436,310 | 25,364 | 0 | 0 |
| 10 | `indic_squad_ta.jsonl` | `086ce6342f2256b3ba3e3abec5cd069e059e6a72022db65fc10d8b4d9c3d7416` | 85,083,036 | 25,386 | 0 | 0 |
| 11 | `indic_squad_te.jsonl` | `6c9dc235ecfd2641821238132024511d476bacf13b394c51277d5a063c4ee103` | 76,193,030 | 25,216 | 0 | 0 |
| 12 | `templated_hindi_news_test.jsonl` | `c196f2d79d2b179e9414bb90d93e07ed2529a3edcfaea82aa93a36700b6a0edf` | 110,256,845 | 10,655 | 8 | 0 |
| 13 | `templated_hindi_news_train.jsonl` | `6f12002c121dff879825fb73981c8927e22d43f0edf1b2cab18d1152eb8d41ac` | 435,174,514 | 42,524 | 17 | 0 |

Fingerprint set: v32, set_sha256 `6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`, scope `full set`
Canaries checked per file: 4
Total: 13 file(s), 314,036 docs, 1,317,939,069 bytes, 27 flagged, 0 canary hits
```

Control: `control_telugu_news_2rows.jsonl`, 2 docs, 2 flagged (`templated_telugu_news:33773`, `templated_telugu_news:116246`), 0 canary hits.

## Speed

The runs used a laptop CPU, with no GPU.

| Step | Time | Peak memory |
|---|---:|---:|
| `build` (all files, 1.32 GB of JSONL, same output on every run) | 25 s | 2.4 GB |
| v3.2 check, 13 files, 10 jobs | 78 s | 1.4 GB per job |
| v3.2 control, 2 rows | 6 s | |
| v3.2 check after the drops, 13 files | 79 s | 1.4 GB per job |
| `safety` (with its control) | 2.7 s | |
| `indicqa` (1,185,160 rows, 10 languages, with near questions and the control) | 92 s | |
| CPU tests (`tests/test_g10_1039_rows.py`, 19 tests) | 0.2 s | |

One document per indic-squad context gives 254,942 documents in place of 1,185,160 rows, with the same text checked.
