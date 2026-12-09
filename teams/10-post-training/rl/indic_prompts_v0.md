# Indic prompts with checkable answers, v0

Week 3 and 4, member E (gmrammohan15). Status on 28 Nov: the families and the generator are ready, and all 6 person-written templates (4 Hindi, 2 Tamil) are signed off by Team 2 readers on `#781` and set to `eligibility: train` (`riteshverma` for Hindi, `truesrini` for Tamil; section 5).

## 0. Lab 5 Inventory Summary (Sources, Size, Checker, and What Is Missing)

Synced with Team 2 [PR #938](https://github.com/theschoolofai/era-v5-lab/pull/938) (`hi`), `#970`/`#1004` (`bn`), and [PR #1039](https://github.com/theschoolofai/era-v5-lab/pull/1039) (`te, ta, kn, mr, gu, ml, or, pa, + as`) as of 29 Nov 2026 (`main` `4464cddb`):

| Category | Sources | Size (Current) | Checker (`rl/reward.py`) | Eligibility & Decontam | What Is Missing (Depends on Team 2 / Native Authors / TSAI) |
|---|---|---|---|---|---|
| **Hindi human templates (`hi`, Deva)** | Person-written (`rl/indic/templates/indic_templates.yaml`: `hi_f1_left`, `hi_f1_change`, `hi_f6_minutes`, `hi_f3_weekday`); open PR `#932` adds `hi_f2_words_to_digits` (`train` pending reader OK) + `hi_f4_compare_choice` (`eval`); Team 2 `#938` inventories `github.com/hellomasaya/hawp` (`2,336` human Hindi arithmetic items; Team 9 `#909` cleared `0/2,336` on v2/v3; also `lighteval/HAWP` eval set — never report a HAWP score if trained on) | 4 `train` templates (`800+` checked items @ 200/template; scales via `generate.py`) + 2 open `#932` templates | `indic/<task_id>` (`rl/indic/indic_verifier.py`) | `train` (`team2_reviewer: riteshverma`, `#781`); `0` flagged / `0` canary | Reader OK for `#932` (`F2`), TSAI ruling on `hellomasaya/hawp` (`#938`/`#909`), and family `F5` (short passage span) |
| **Tamil human templates (`ta`, Taml)** | Person-written (`rl/indic/templates/indic_templates.yaml`: `ta_appalam_sub`, `ta_pen_mult`, F1 only); `#1039` flags `snegha24/Tamil_tnpscExam` (516 exam MCQs, `INCLUDE`-style — out of v0 & likely benchmark) | 2 `train` templates (`400+` checked items @ 200/template) | `indic/<task_id>` (`rl/indic/indic_verifier.py`) | `train` (`team2_reviewer: truesrini`, `#781`); `0` flagged / `0` canary | Families `F3` (calendar), `F4`, `F5`, `F6` (time/units); Team 9 check on `Tamil_tnpscExam` vs `INCLUDE` |
| **Telugu (`te`, Telu)** | Seed `te_passage_who` (`eval` only); mechanics of `te_f1_change` and `te_f6_minutes` ready; Team 2 (`#1039`) confirms `te` F1 & F6 are in writing (`MGSM`/`global-MGSM`/`INCLUDE` are benchmarks) | **0 `train` templates** (2 in writing) | `indic/<task_id>` | Pending author + second Team 2 reader | Land `te` F1 & F6 human templates + second-reader OK (`readers.md` has 2 Telugu readers); then F3 & F5 |
| **Marathi (`mr`, Deva)** | Person-written by Team 10, signed off (`rl/indic/templates/indic_templates.yaml`: 37 `mr_*` templates across `F1`–`F9`, `author: thinktinkergreen`; 185 review items in `rl/indic/review/mr_review_v1.md`, excluded from training); `#1039` notes `marathi_reasoning_benchmark`, `indic-gsm8k`, `sarvamai/gsm8k-indic` are benchmarks or model-translated | **37 templates** (27 `train`; 10 benchmark slots `eval`; `6,666` checked Marathi items of `8,266` total from `generate.py --per-template 200 --seed 1234 --allow-fewer` in `#1250` / fork `#242`, §6 *Second Marathi read*, replacing `6,648`/`8,248` from `#1170`) | `indic/<task_id>` (`rl/indic/indic_verifier.py`) | 27 `train`; 10 benchmark slots `eval` (`team2_reviewer: patilvijay23`, `vijay`, native Marathi reader, any-team sign-off per TSAI; [T10 G10-6: Record native Marathi reader sign-off (patilvijay23) per TSAI ruling #1380 (comment)](https://github.com/theschoolofai/era-v5-lab/pull/1380#issuecomment-7410116488)): second read on #226 (2 Dec, 174 OK, 11 FIX, fixes applied in fork #242 / #1250), after the first read by `avnishbm` (155 OK, 25 FIX, 5 UNSURE, all addressed); `0` flagged (v3/v3.1/v3.2) / `0` canary | Done for L-3 (27 `train`, 10 benchmark slots `eval`) |
| **Malayalam (`ml`, Mlym)** | Person-written (`rl/indic/templates/drafts/ml_templates_draft.yaml`: 6 `ml_*` templates, `author: umeshnmenon`, landed in `#1452`); `#1039` flags `Malayalam_KPSC_MCQ_Datasets` (371 MCQs `INCLUDE`-style, excluded) | **6 `eval` templates** | `indic/<task_id>` (`rl/indic/indic_verifier.py`) | `eval` (`team2_reviewer: umeshnmenon`, `#1380`-style native-reader sign-off, handle-only per TSAI; `saitej123/era-v5-lab#257` / `theschoolofai/era-v5-review-team-10#5`) | `eligibility: eval` kept until this PR merges |
| **Kannada, Gujarati, Odia, Punjabi (`kn, gu, or, pa`)** | Team 2 `#1039` audited these languages: **0** human non-benchmark verifiable math/code sets exist (`kannada-math-qa`, `odia_reasoning_benchmark`, `indic-gsm8k`, `sarvamai/gsm8k-indic`, `odia-gsm8k` are benchmarks or model-translated); Kannada has 5 person-written `eval` templates in `rl/indic/templates/drafts/kn_templates_draft.yaml` (`team2_reviewer: keshavamurali`) | **5 `kn` `eval` templates**; **0** for `gu, or, pa` | Same `rl/indic/indic_verifier.py` (supports all 10 scripts + digits) | `kn` signed (`keshavamurali`); `gu, or, pa` pending authoring + native-reader sign-off | **Gap:** human-written templates + native-reader `OK` for `gu, or, pa` (`teams/02-data-b/readers.md` lacks a 2nd reader for `or` and both readers for `gu`/`pa`) |
| **Bengali (`bn`, Beng) & Assamese (`as`, Beng, outside 10-lang target)** | Bengali inventory in `#970`/`#1004`; `#1039` flags `sankhyahrick/AssameseQA` (train 1,892: ~half author-written F5-like span QA, ~half `IndicQA` benchmark) | `0` `train` templates | `indic/<task_id>` | Pending Bengali templates & Team 9/TSAI rulings | Bengali F1/F4/F6 templates (`readers.md` has 2 `bn` readers); Team 9 check on splitting `AssameseQA` author-written rows from `IndicQA` + TSAI scope ruling for `as` |
| **Seed tasks (`hi, ta, bn, te`)** | Model-assisted fixtures (`rl/indic/tasks/`, 6 JSON tasks) | 6 tasks | `indic/<task_id>` (`12/12` pass/fail verified) | `eval` only (TSAI 3 Nov human-only training rule); `0` flagged | Cannot enter RL training |

## 1. What this is

RL needs prompts whose answers a program can check. For Indic languages, this file lists:
- the prompt families we use;
- how each family's answer is checked;
- who writes the prompts and who confirms them;
- what is ready and what is still open.

Every prompt is scored by `rl/indic/indic_verifier.py`, registered as `indic/<task_id>` in `rl/reward.py`. The model replies in the language and gives its final answer in one `<answer>...</answer>`. The verifier normalises that answer and checks it exactly.

Normalisation follows the G10 text rule: strip U+200B and U+FEFF, keep ZWJ and ZWNJ, NFC and not NFKC, and strip end marks such as `।`. An integer answer is written in ASCII digits or the task's own script's digits, with no leading zero: on a Hindi task `४०` equals `40`, while `৪০` (Bengali digits) and `040` score 0. A text answer must be in the task's script. Details are in `rl/indic/README.md`.

## 2. Who writes the prompts (TSAI data rule, 3 Nov)

RL training text is written by people, never by a model. So there are two kinds of Indic prompts:

| Kind | Written by | Use | Where |
|---|---|---|---|
| Seed tasks (6) | Claude (AI assistant) for gmrammohan15, and each `task.json` says so | testing the verifier, and evaluation | `rl/indic/tasks/`, `"eligibility": "eval"` |
| Templates | a person on the team, checked by a Team 2 reader of that language | training, after the check | `rl/indic/templates/indic_templates.yaml` |

`rl/indic/generate.py` turns one template into many prompts. It draws the values, computes the answer from the template's expression, and keeps an item only if:
- its answer scores 1;
- each listed wrong answer scores 0;
- its prompt does not give the answer away.

The lint blocks the two ways round the rule:
- A template or task marked `train` fails if its `source` names a model.
- It also fails if it has no `team2_reviewer` other than the author.

## 3. Families

Each family has one answer that the verifier can check exactly. "Templates" counts the person-written templates in `indic_templates.yaml`; each stays `eval` until its Team 2 sign-off.

| # | Family | `answer_type` | How the answer is checked | Languages to start | Seed task (eval) | Templates |
|---|---|---|---|---|---|---|
| F1 | Arithmetic word problems (one, two, or three steps, everyday objects, rupees and paise, percentage, profit/loss, simple interest, speed-distance) | integer | the value; ASCII or the task's own digits | hi, ta, te, bn, kn, mr | `hi_mango_count`, `ta_class_present` | 4 `train` (`hi_f1_left`, `hi_f1_change`, `ta_appalam_sub`, `ta_pen_mult`) + 9 `mr` `eval` (`mr_f1_*`, `mr_math_*`) |
| F2 | Number written in words to digits, with lakh and crore (`तीन लाख पाँच हज़ार बयालीस`) | integer | the value; Indian or Western grouping | hi, bn, mr | `hi_number_words` | 1 `hi` (`hi_f2_words_to_digits`) + 3 `mr` `eval` (`mr_f2_*`) |
| F3 | Calendar & closed-list turns: weekday or month a number of days/months from a given one, or compass turns | text | the word in a closed list (7 weekdays, 12 months, 4 directions), in the task's script | hi, ta, te, mr | `hi_weekday_after` | 1 `train` (`hi_f3_weekday`) + 5 `mr` `eval` (`mr_f3_*`) |
| F4 | Numbers written in Indic digits: compare, order, add (`৪৮৯` against `৫০২`) | integer or choice | the value, or the option label | bn, hi, ta, mr | `bn_largest_choice` | 1 `hi` `eval` (`hi_f4_compare_choice`) + 3 `mr` `eval` (`mr_f4_*`) |
| F5 | A name, number or place from a short passage written by the template author | text (`answer_in_prompt`) | the span, with listed variants such as case endings (`సీత`, `సీతతో`) | te, hi, kn, mr | `te_passage_who` | 3 `mr` `eval` (`mr_f5_*`) |
| F6 | Time and units: hours and minutes, metres and centimetres, kg and grams, rupees and paise | integer | the value in the asked unit | hi, ta, mr | none yet | 1 `train` (`hi_f6_minutes`) + 4 `mr` `eval` (`mr_f6_*`) |
| F7 | Grammar and morphology: 3-way gender (`लिंग`), plural (`वचन`), tense (`काळ`), voice (`प्रयोग`), agreement | choice or text | option label or exact inflected word in the task's script | mr | none yet | 5 `mr` `eval` (`mr_gram_*`) |
| F8 | Multi-constraint logic and kinship: blood relations (`रक्ताचे नाते`), 4-person ranking, 2-step directions | text | exact relation, name, or direction in the task's script | mr | none yet | 3 `mr` `eval` (`mr_logic_*`) |
| F9 | Idioms, proverbs (`म्हणी`), and high-register antonyms/synonyms (`विरुद्धार्थी`/`समानार्थी`) | choice | option label (`अ`, `ब`, `क`, `ड`) | mr | none yet | 2 `mr` `eval` (`mr_lang_*`) |

Kept out of v0, because one exact answer is not possible or not safe:

| Out | Why |
|---|---|
| Translation, summaries, free answers | many right answers. They need a judge model, not an exact check (Session 18: use a test where one exists, a judge only where none does) |
| Number to words (digits to `पैंतालीस`) | spellings vary (chandrabindu or anusvara, `हज़ार` or `हजार`). It can come back when Team 2 lists the accepted spellings for each number word |
| Transliteration between scripts | several valid spellings for one name |
| Akshara or letter counts | readers disagree on what one akshara is. The code task `rl/tasks/indic_cluster_count` already covers a fixed rule |
| Facts and general knowledge | answers change over time, and such questions are close to benchmark items |

## 4. Answer format and the checks, per family

- Every prompt ends with the instruction, in the language, to put the final answer in `<answer>...</answer>`. It shows the format with a word, never with a number or the answer (`<answer>संख्या</answer>`, `<answer>எண்</answer>`).
- F1, F2, F4 and F6: the template gives one or two wrong answers from common slips (adding instead of subtracting, one step missed, the lakh place shifted). The generator keeps a draw only if every wrong answer differs from the right one, and drops a draw that writes the answer in the prompt.
- F3 and F5: `also_accept` lists the other right forms (for example a case ending). A text answer in another script scores 0: `Shanivar` on a Devanagari task.
- Difficulty: F1 and F6 vary the number of steps and the size of the numbers. The RL filter (`rl-data/filter.py`) then keeps only the items the starting model sometimes solves, as for the code tasks.

## 5. Status and what is open

| Item | Status |
|---|---|
| Verifier, 6 seed tasks, tests, `indic/<task_id>` in `reward.py` | done: PR #88 (correct = 1 and wrong = 0 for every task; 59 tests) |
| Generator and template lint | done: PR #89 (41 tests; about 50,000 checked items per second on one CPU core) |
| Templates written by people | **in progress**. Hindi, gmrammohan15 (24 Nov): `hi_f1_left`, `hi_f1_change`, `hi_f6_minutes`, `hi_f3_weekday`. Tamil, ranjani-cse (#149): `ta_appalam_sub`, `ta_pen_mult`. Telugu: a Telugu-speaking author is asked for 2 templates (the mechanics of `te_f1_change` and `te_f6_minutes` are ready). All pass `generate.py --check` |
| Team 2 check | **done for all 6 current templates** (theschoolofai/era-v5-lab#781). Hindi: `hi_f1_left` (26 Nov) and `hi_f1_change`, `hi_f6_minutes`, `hi_f3_weekday` (27 Nov) all OK'd by `riteshverma` and set to `eligibility: train`. Tamil: `ta_appalam_sub` and `ta_pen_mult` OK'd by `truesrini` on #781 (26 Nov) and set to `eligibility: train`. Batch 1 (the 4 Hindi templates, 5 items each) went to Data B through the G10 lead; shankarpandala assigned native readers. Request to Team 2 (Data B) readers, by language, from `teams/02-data-b/readers.md`: Hindi mittalutkarsh; Tamil truesrini; Telugu shankarpandala; Bengali aneeshads; Kannada keshavamurali. Each reader checks the wording of the seed task in their language and of each template, and five generated items. When they agree, their handle goes in `team2_reviewer` and the link to their reply goes here |
| Decontamination of the training prompts | runs on each template's generated file before it is used (section 6) |

Team 2 replies (handle, language, what was checked, link):

- riteshverma, Hindi, 26 Nov ([#781 comment](https://github.com/theschoolofai/era-v5-lab/issues/781#issuecomment-7198426174)) and 27 Nov (#781): read the 4 Hindi templates as of saitej123/era-v5-lab#158 and their 20 items; every answer and planted wrong answer right. `OK hi_f1_left` (26 Nov), then checked saitej123/era-v5-lab#175 and replied `OK hi_f1_change`, `OK hi_f6_minutes`, `OK hi_f3_weekday` (27 Nov). All 4 Hindi templates are now `eligibility: train` with `team2_reviewer: riteshverma`. mittalutkarsh (in `readers.md`) left Data B and rjvim did not reply, so shankarpandala asked riteshverma.
- truesrini, Tamil, 26 Nov (#781): `OK ta_appalam_sub`, `OK ta_pen_mult`; both set to `eligibility: train` with `team2_reviewer: truesrini`. Also OKed `ta_f1_change`, `ta_f6_minutes`, `ta_f6_centimetres` in `rl/indic/templates/drafts/ta_templates_draft.yaml` (`eligibility: eval`).
- keshavamurali, Kannada (`#1306` and `theschoolofai/era-v5-review-team-10#5`): `OK kn_f1_change`, `kn_f6_minutes`, `kn_f4_compare_choice`, `kn_f4_add` (`#1306`) and `OK kn_f5_passage_who` (`review-team-10#5`); all 5 in `kn_templates_draft.yaml` have `team2_reviewer: keshavamurali` (`eligibility: eval`).
- ANkumar-ai (first read, 15/15 OK) and oddjoker91 (second read, 15/15 OK), Telugu (`theschoolofai/era-v5-review-team-10#5`): `te_f4_compare_choice`, `te_f4_add`, `te_f5_passage_who` in `te_templates_v2_draft.yaml` (`team2_reviewer: ANkumar-ai`, `eligibility: eval`).
- mittalutkarsh, Hindi (`theschoolofai/era-v5-review-team-10#5`): 5/5 OK on `hi_f4_compare_choice` (`team2_reviewer: mittalutkarsh`, `eligibility: eval`).
- umeshnmenon, Malayalam (`#1380`-style native-reader sign-off, `saitej123/era-v5-lab#257` / `theschoolofai/era-v5-review-team-10#5`, handle-only per TSAI): `ml_templates_draft.yaml` (`team2_reviewer: umeshnmenon`, `eligibility: eval`).

## 6. Decontamination

- **Seed tasks (15 Nov).** The 6 prompts and their answers (12 documents) were checked with `teams/09-evaluation/decontam/decontam_check.py` (fingerprints v2, full set, `set_sha256` `2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`) and `canary_scan.py`, on lab main `17fa3c69`. The result was 0 flagged and 0 canary hits.
- **Generated items.** The generator's output file works with the Team 9 tools as written. Run `decontam_check.py <items.jsonl> --id-field id --text-field prompt` with the full set, and `canary_scan.py` with the same fields. A trial on 600 items from the test fixture templates (not training templates) gave 0 flagged and 0 canary hits. Every template's output is checked the same way before training, and the counts and the input sha256 are added here. No prompt text goes into the repository, only ids, counts and hashes.
- **Hindi templates, batch 1 (24 Nov).** 200 items from each of `hi_f1_left`, `hi_f1_change`, `hi_f6_minutes` and `hi_f3_weekday` (`--per-template 200 --seed 1234`, 800 items, input sha256 `b1540f8bc3e0d2ed98b6621505b8091b412ddccb5d23172e950e2d9592444510`), checked with `decontam_check.py` and `canary_scan.py` as on lab main `5b07c354` (fingerprints v2, full set, the same `set_sha256`): 0 flagged, 0 canary hits (4 canaries).
- **Hindi wording fixes (24 Nov, after the first read in theschoolofai/era-v5-lab#781).** All six templates, 200 items each (`--per-template 200 --seed 1234`, 1,200 items, input sha256 `2174a8cdafb34f24050fb4ffe63564954dfcc1cf831dc9ffbd68375898d03cfd`), the same tools as on lab main `31c98e35`: 0 flagged, 0 canary hits (4 canaries).
- **Hindi reader fixes (27 Nov, riteshverma's sentences on #781).** All six templates, 200 items each (`--per-template 200 --seed 1234`, 1,200 items, 200 of them `train`, input sha256 `6e5b5d27ff311c40ff51b5a744a8509764beec5d8dc1a954b9ea3d216ddd9fd1`), the same tools as on lab main `8fd731c2`: 0 flagged, 0 canary hits (4 canaries).
- **Full `indic_templates.yaml` with 37 Marathi (`mr_*`) `eval` templates (30 Nov – 1 Dec).** 45 templates total (41 combinatorial @ 200 items + 4 finite-bank @ 12 items, `seed 1234`, 8,248 items total including 6,648 Marathi items, input sha256 `661b625fa5a176e94e279d60690c67114635fbf5b5ea29f5cc47aa90ef901ea0`), checked with `decontam_check.py` (fingerprints **v3**, full set, `set_sha256` `db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`; previously also 0 flagged on v2 `2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`) and `canary_scan.py` (4 canaries): **0 flagged, 0 canary hits**. The 185 Marathi review items (`--seed 1234`, 5 per template) are committed in `rl/indic/review/mr_review_v1.md` and excluded from the training pool (drop those exact 185 items; a different seed is not enough).
- **Marathi template fixes (2 Dec 2026, after the Team 2 read of the 185 review items and the review on #1170).** Answer keys of `mr_logic_direction_2step` (right then left ends at the starting direction) and `mr_gram_vachan_plural` (`मुलगा` is keyed `मुलगे`); accepted forms in `mr_f5_passage_place` (bare place names) and `mr_f3_month_marathi` (`आश्विन`); the wrong answers of `mr_f3_direction_turn` (all turn counts now generate); and the first reader's spelling, verb-ending and `पेक्षा` corrections in six templates (and `भाजी आणली` in `mr_f5_passage_who`) (the list is at the top of `rl/indic/review/mr_review_v1.md`). `generate.py --per-template 200 --seed 1234 --allow-fewer` (with the `generate.py` of saitej123#228: the 185 review prompts are not generated, and four templates keep fewer than 200 items: `mr_gram_linga_3way` 13, `mr_gram_vachan_plural` 7, `mr_lang_idioms_mhani` 19, `mr_lang_antonym_synonym` 27) writes 8,266 items (6,666 Marathi, 1,400 `train`), input sha256 `ffb2fa76467246c91c09dc1dce75e3c0e091c4863411ef44995c1d45f13da438`. `decontam_check.py` and `canary_scan.py` (4 canaries) on fingerprints v3 (`db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`), v3.1 (`454e129ced40957cb5d33cf12279e708c8d64e47d84d333d820b80667de10166`) and v3.2 (`6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`): **0 flagged, 0 canary hits** on each. The regenerated `mr_review_v1.md` is again `generate(5, 1234)` of each Marathi template. The item file of #1170 (8,248 items) is replaced by this one.
- **Marathi writer fixes (2 Dec 2026, fork #239).** `mr_f2_shambhar_and_half` uses the locative (`दीडशेमध्ये`, `सव्वा हजारांत`, `अडीच लाखांत`), and `mr_f5_passage_neg_order` joins `ने` to the names and uses `खेळ खेळले`. The same command (`generate.py --per-template 200 --seed 1234 --allow-fewer`) writes 8,266 items again (6,666 Marathi, 1,400 `train`, the same four short templates), input sha256 `589890e4537cfbc8e04b95cbf48b1d4ad3e4017173070da09e483f7de11d88b5`. `decontam_check.py` on the prompts, and again with the accepted answers appended, plus `canary_scan.py`, on fingerprints v3 (`db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`), v3.1 (`454e129ced40957cb5d33cf12279e708c8d64e47d84d333d820b80667de10166`) and v3.2 (`6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`): **0 flagged and 0 canary hits** on each. This item file replaces the `ffb2fa76…` one above.
- **Second Marathi read (2 Dec 2026, fork #242).** Numeral spellings (61 to 68 `-सष्ट`; 77, 87 `सत्त्या-`), `(अधिक मास वगळून)` in `mr_f3_month_marathi`, no `शेकडा` in `mr_math_profit_loss`, and `मुलगाँ` as the wrong plural of `मुलगा`. The same command writes 8,266 items again (6,666 Marathi, 1,400 `train`), input sha256 `dbcea85d4b98e2bc69508fb74effba9c086bbb9fda24a2e012f52c84e6d1ec4c`. `decontam_check.py` on the prompts and with the accepted answers appended, and `canary_scan.py`, on v3, v3.1 and v3.2 (set hashes above): **0 flagged and 0 canary hits** on each. This item file replaces the `589890e4…` one.

## 7. Questions for TSAI and the lead

1. **Is a person-written template whose values are drawn by a program allowed as training text?** The easy rung (`rl-data/easy_rung.py`) asked the same question for code.
   - *TSAI ruling (21 Nov 2026):* **Proceed** with programmatic value fills on human-written templates (same pattern as the rest of the lab's data rule), **conditional on Team 2's reader sign-off actually completing before admission**. AI-written seed tasks remain `eligibility: eval` only.
2. **Should the Indic share of RL data v1 be fixed per language, or follow the native Indic share in `teams/02-data-b/native_indic_share_v1.md`?**
   - *Team 10 lead recommendation (20 Nov 2026, `saitej123`):* **Follow Team 2's `native_indic_share_v1.md` proportions** with a small per-language floor so every covered language has verifiable RL signal. Awaits TSAI confirmation at Gate 3.
3. **Current template status (27 Nov 2026):** `rl/indic/templates/indic_templates.yaml` holds 6 person-written templates (4 Hindi, 2 Tamil). All 6 are Team 2 signed off on `#781` and set to `eligibility: train` (`riteshverma` for the 4 Hindi templates; `truesrini` for the 2 Tamil templates), with `0 flagged, 0 canary hits` across `1,200` generated items. Per TSAI's 3 Nov data rule, training templates are not model-generated and only signed-off templates enter RL training.
