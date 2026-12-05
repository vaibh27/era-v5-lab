# H3 design v1: How translations are found

**Status:** dedup v1.1, revised after the review on #44 (Data A reviewers), the encoder checks of 15–16 Nov
and TSAI's ruling on #625 (19 Nov), confirmed as applied on #626 (21 Nov; see "Decisions"). E5c has run and the
harm check with planted cases has passed (23 Nov; see "Validation"). Proposed to TSAI (23 Nov): rule 0 removal
(`h3.remove: true`) for Hindi ↔ English; Sanskrit ↔ English and Sanskrit ↔ Hindi report-only until E5d sets their
thresholds; Odia ↔ English report-only until it has gold. H3 stays report-only until TSAI rules.
**Scope:** H3 of `diagnosis/DISEASES.md`, section H: "the same content in another source or language", for example a
translation of a document seen in English. `dedup_design_v1.md` covers H1 and H2 and leaves translations out of v1
(TSAI, 5 Nov). This file is the method for that half. Later H3 questions (H3-g to H3-m) are in
`dedup_design_v2_proposal.md`, item 7.

## Summary

| Topic | Decision | Status |
|---|---|---|
| What H3 covers | The same content in two languages. Same-language copies from another source stay with H1/H2 | Proposed |
| Score | Sentence coverage: aligned sentences / sentences of the shorter document | Thresholds set per language pair by E5 |
| Method | Candidates from a multilingual encoder (LaBSE) and URL keys; confirmed by sentence alignment | Encoder checked on FLORES (Hindi, Odia pass; Sanskrit weak); LaBSE pinned at revision `836121a` (TSAI, #625, 20 Nov) |
| Survivors | H3 never chooses a survivor. Only a direct held-out ↔ train edge removes, and only that train document (rule 0) | Agreed on #44 (H3-a); direct edges only: TSAI, #625, 19 Nov (#663) |
| Removal | Report-only (`remove: false`) until E5c and the harm check pass clean, then `remove: true` | Ruled by TSAI (#625, 19 Nov). Both passed (23 Nov). Proposed: on for Hindi ↔ English only, awaiting TSAI (see "Decisions") |
| Where it runs | `overlap.py` and `h3.py` read the same cleaned parts independently; one `dedup.py` run reads both match files | Agreed on #44 (H3-b) |
| Hand-off | `h3_matches.csv` keyed by document; one `remove_list.csv` in today's five columns | Agreed on #44 (H3-c) |
| Parallel packs | No H3 edge inside a pack that is parallel by design (Pralekha, BPCC human parts) | Agreed on #44 (H3-d) |
| Scope | Indic ↔ English and Sanskrit ↔ Hindi, prose packs only | Confirmed by TSAI (#625, 19 Nov) |
| Speed | Batched on the GPU; no Python loop per document, sentence or pair (TSAI rule, 14 Nov) | See "Speed" |

## The H3 score

H1 compares SHA-256 hashes and H2 compares word 5-grams, so neither can match two languages: a translation shares no
hash and almost no 5-grams. H3 compares meaning, sentence by sentence:

| | Compared | Score | Rule |
|---|---|---|---|
| H1 | H1 key | SHA-256 | equal |
| H2 | word or token 5-grams | Jaccard: shared / all shingles | ≥ 0.80 (prose) |
| H3 | sentences, as vectors of a multilingual encoder | coverage: aligned sentences / sentences of the shorter document | ≥ 0.6 (provisional) |

Two sentences **align** when each is the other's best match among the two documents' sentences (mutual best, so one to
one) and their cosine is at least the language pair's sentence threshold (0.7 provisional). A page on the same topic
scores high as a whole document, but its sentences do not align one to one; this is why coverage is counted on
sentences, not on whole documents.

## Methods considered

| Method | How | Strength | Weakness | Use |
|---|---|---|---|---|
| URL key | The same site and path with only a language marker changed (`hi.`, `/hi/`, `?lang=hi`) | Exact, nearly free | Finds only multilingual sites | Candidates |
| Language-neutral anchors | Numbers (any script's digits), Latin-script names | Cheap | Weak alone | Hand-review aid |
| Document embedding | One multilingual vector per document; cosine | Fast candidate search | Same-topic pages score high | Candidates |
| Sentence alignment | Sentence vectors, mutual best match, coverage | Separates translations from same-topic pages | Needs the encoder on every candidate sentence | Decision |
| Translate, then compare | Machine translation (IndicTrans2, NLLB), then Jaccard or embeddings | Familiar score | Costly; machine output rarely reaches 0.80 Jaccard against a human translation | Second opinion on a sample |
| Transliterate, then H2 | One script, then Jaccard | Reuses H2 | Same language in another script only (D2), not translations | Not H3 |

## Encoder

LaBSE (`sentence-transformers/LaBSE`, Apache-2.0), built for finding translation pairs. Checked on FLORES-200 devtest
(1,012 sentences in English, Hindi, Sanskrit and Odia; an evaluation set, never used as training data) with H3's
settings: mutual best match, coverage 0.6, sentence threshold swept from 0.5 to 0.9 (`h3_labse_check_results_v1.md`).

| Language pair | Found (P@1) | Translated blocks qualifying at 0.7 | At 0.5 |
|---|---|---|---|
| Hindi ↔ English | 1.0 | 100% (other blocks: 0%) | — |
| Odia ↔ English | 1.0 | 100% (other blocks: 0%) | — |
| Sanskrit ↔ English | 0.95–0.98 | 29% | 96% |
| Sanskrit ↔ Hindi | 0.95–0.98 | 19% | 89% |

Sanskrit is found but with low cosines (median 0.69). At 0.5, 3 of the 7 matches on real `ind-sa-fw2` pages are not
translations. So the sentence threshold is set **per language pair**: 0.55 for Sanskrit pairs in E5c, provisional.

BGE-M3 (`BAAI/bge-m3`, MIT), checked with the same script (`h3_bge_m3_check_results_v1.md`), qualifies 82%
(Sanskrit–English) and 95% (Sanskrit–Hindi) of translated blocks at 0.7, and 6 of its 8 matches on the real pages are
translations. Its cosines also run about 0.15 higher for unrelated text, and it was about 8× slower on a CPU. TSAI asked
for both encoders' numbers on real pairs before choosing (#625, 19 Nov): the BGE-M3 job on E5c's Sanskrit pairs is #666.
On the sample (25 Nov, "Validation", E5a′ on the sample), BGE-M3 at 0.7 qualified 2 pairs (both sa–hi) to LaBSE's 4
Sanskrit pairs at 0.55 in E5c, and listed only 2 sa–en pairs at coverage 0.3 or more.

**Pinned weights.** Jobs stage `sentence-transformers/LaBSE` at revision `836121a0533e5664b21c7aacc5d22951f2b8b25b`
(TSAI, #625, 20 Nov). `h3_summary.json` then records `model.safetensors`
`77d8e1f2dbab6eb5d3c261ce9d3dbf1e3c69e02938c95f934f94f42c22dfa31f`, `2_Dense/model.safetensors`
`f866c945fa2147ce4940c8ead0b4b20af4217e0f4664bd35f41c2a0967c4fe77` and `config.json`
`b6bd83d561db8d2ccb7f44dafcd945e39bea16dc2819072ffb10adb45608b029`. A copy written by `SentenceTransformer.save()`, as
in the 17 Nov local run (`deaceb20…`), has other file hashes but the same weights: its 199 tensors equal the revision's,
and only the constant `embeddings.position_ids` is left out.

## Pipeline

```mermaid
flowchart TD
    C["Cleaned parts: train/ and heldout/ (TSAI, spec v1)"]
    C --> O["overlap.py: H1 SHA-256, H2 Jaccard"]
    C --> H["h3.py: read, encode, URL, retrieve, verify"]
    O --> OM["overlap_matches.csv, overlap_docs.parquet"]
    H --> HM["h3_matches.csv, keyed by document"]
    OM --> D["dedup.py: H1/H2 groups and their survivors (rules 0-4)"]
    D --> J["h3_join: H3 edges between groups, rule 0 only"]
    HM --> J
    J --> R["remove_list.csv (5 columns), dedup_groups.csv, dedup_log.jsonl, h3_pairs.csv"]
    R --> A["apply_dedup.py: TSAI filters the cleaned parts"]
    A --> F["F2: G9's fingerprints"]
    F --> S["survivor_loss.py, then shards"]
```

`h3.py` reads every document of its packs, including those that H1/H2 will remove: excluding them would need a second
`dedup.py` run, and H1/H2 removed 0.095% of the sample on 5 Nov.

### `h3.py` stages

| Stage | What it does | Settings (provisional) |
|---|---|---|
| read | Selects parts by their `pack_id` column; sentences end at `.`, `!`, `?`, `।`, `॥` or a line break; sentences under 20 characters are dropped; short documents are skipped | `min_chars` 200, `min_sentences` 3, `max_sentences` 16 |
| encode | One vector per document, from its first sentences; cached per part | `head_sentences` 4, `max_seq_length` 128 |
| url | One language marker removed from the URL; exact join; home pages excluded | `url_group_max` 20 |
| retrieve | Per language pair, each document's nearest documents in the other language, by exact cosine in blocked matrix products; a candidate must be in both documents' lists | `top_k` 3, `doc_floor` 0.5 |
| verify | URL pairs first, then by cosine: length ratio, sentence vectors, mutual best sentence matches, coverage | `max_length_ratio` 4; sentence threshold and coverage per language pair; `max_verify` |

### `h3.py` outputs

IDs, scores and counts only; no document text.

| File | Contents |
|---|---|
| `h3_matches.csv` | One row per pair at or above the coverage threshold, exactly these columns: `pack_id_a, split_a, part_a, row_in_part_a, doc_id_a, pack_id_b, split_b, part_b, row_in_part_b, doc_id_b, lang_a, lang_b, coverage` |
| `h3_candidates.csv` | Every verified pair at or above `report_floor`, and every URL pair: cosine, length ratio, sentences, aligned sentences, coverage |
| `h3_docs.parquet` | Every compared document: `pack_id, lang, split, part, row_in_part, doc_id, chars, sentences` |
| `h3_by_pack.csv`, `h3_histogram.csv` | Per pack pair: retrieved, URL, verified and qualifying pairs; histograms of cosine and coverage |
| `h3_summary.json` | Counts, stage times and rates, an estimate for all documents, the encoder weights' SHA-256, package versions, each output's SHA-256 |

The document key is the one `overlap.py` and the remove list use: `part` is the path relative to the split folder,
with `/` (`ind-hi-fw2/part-00000.parquet`), and `row_in_part` is the 0-based row in file order. `dedup.py` looks every
H3 document up in `overlap_docs.parquet` and stops if its `doc_id` differs, which catches an H3 run on other cleaned
parts than the overlap run.

## In `dedup.py`: how an H3 edge is decided

H1/H2 groups and their survivors are decided first (`source_priority_v1.md`, rules 0–4). An H3 match is then an edge
between two sides: the H1/H2 group of each document, or the document alone. Rules 1–4 never see H3 edges; rule 3 ("the
longer copy") does not compare across scripts. Only direct edges remove (TSAI, #625, 19 Nov): a held-out ↔ train match
removes only that train document, if H1/H2 kept it; the other copies in its H1/H2 group stay.

```mermaid
flowchart TD
    E["H3 edge: document a, document b"] --> P{"Same parallel pack?"}
    P -- yes --> PP["parallel_pack: skipped"]
    P -- no --> G{"Same H1/H2 group?"}
    G -- yes --> SG["same_group: no change"]
    G -- no --> HH{"Which of a and b is held-out?"}
    HH -- both --> RHH["reported_heldout_heldout"]
    HH -- neither --> IN{"Does the H1/H2 group of a or b hold a held-out copy?"}
    IN -- yes --> RI["reported_indirect: a chain (held-out = copy ~ translation), reported, never removed"]
    IN -- no --> RTT["reported_train_train"]
    HH -- one --> K{"Did H1/H2 keep the train document?"}
    K -- "no, H1/H2 removed it" --> AR["already_removed: nothing more is removed"]
    K -- yes --> RM{"h3.remove"}
    RM -- "false (default)" --> WR["would_remove: reported"]
    RM -- true --> RD["removed: only that train document (rule H3, priority_rule 0). The other copies in its H1/H2 group stay"]
```

| Output | H3's part |
|---|---|
| `remove_list.csv` | Unchanged five columns. Only `removed` edges add rows; a held-out document is never listed |
| `dedup_log.jsonl` | Each H3 removal: `rule` H3, `stage` cross_language, `priority_rule` 0, the held-out document it translates as the kept copy |
| `dedup_groups.csv` | H1/H2 groups only. A train survivor removed by H3 is written as `removed`, so the group ends with no survivor; `survivor_loss.py` counts it as `without_survivor`, as it does a rule-1 group |
| `h3_pairs.csv` | One row per H3 edge: both documents, `lang_a`, `lang_b`, `coverage`, each side's `group_id`, and the outcome |

Without an `h3` section in `dedup.json`, `dedup.py`'s outputs are unchanged.

## Which copy survives

| Case | Rule |
|---|---|
| A train document and a held-out document in two languages | Rule 0: the held-out copy survives; with `h3.remove: true` the train copy is removed. Without this, the model trains on held-out content in another language |
| Two held-out documents | Reported, not removed |
| Two train documents | Reported, not removed |
| Two documents of one parallel pack | Skipped |

## Speed (TSAI rule, 14 Nov)

The job runs on 1 GPU. Code for a TSAI run uses batched operations, no Python loops over tokens, documents or pairs,
and no avoidable host-device syncs; its PR gives the wall time of a run, the exact command and the last lines of its
output.

| Part | Implementation |
|---|---|
| Read | pyarrow compute on whole columns: regex split, `utf8_length`, list offsets for the head, `binary_join` |
| Encode | Batched, on texts sorted by length; vectors kept on the device; fp16 on CUDA |
| Retrieve | torch `matmul` and `topk` on the GPU, in blocks of rows |
| Verify | Padded `[pairs, 16, d]` tensors: one batched product and a masked argmax per chunk |
| Hand-review signals | Numbers and Latin-script names, in a separate review script, not in the job |
| Checks | `set_sync_debug_mode("warn")` with no warnings inside the loop; a timed run on full packs |

Cache: document vectors are saved per part, so a rerun with other thresholds encodes nothing again. Time limit:
`max_minutes` stops the run, and an incomplete run writes only its summary. The model is loaded only from a local
folder with the Hugging Face libraries offline (`JOB_REQUEST.md` rule 1); the summary records the weights' SHA-256.

## Validation

| # | Check | What it shows | Status |
|---|---|---|---|
| E5a | **Known pairs, fake encoder:** a translation is caught; a same-topic page, a page sharing only names or numbers, and a same-URL page with other content are kept; train ↔ held-out keeps the held-out copy | The rules behave as specified | 71 tests (`tests/test_h3.py`, `test_h3_signals.py`, `test_h3_align.py`) |
| E5a′ | **Known pairs, real encoder:** FLORES-200 translations as positives; 433 same-page pairs from `ind-sa-fw2` (a Sanskrit story with an embedded English or Hindi post on the same event) as same-topic negatives | The encoder and thresholds per language pair | Measured with LaBSE and BGE-M3 ("Encoder") |
| E5b | **Timed run** on full packs (`ind-sa-fw2`, `ind-hi-fw2`, `en-fineweb-edu`) | Stage times, the estimate for the sample, first counts; the share of URL-found pairs that retrieval also finds (recall of head-only retrieval) | Timed: all 91,559 documents of the three packs in 205.7 s on CUDA (fp16), 0 qualifying at 0.7, as the H3 stage of TSAI's 38-pack rehearsal (`jobs/logs/2026-11-19-first-training-rehearsal-38packs/`). It found no URL pairs, so the URL share is not measured |
| E5c | **Measurement job** on the cleaned sample, report-only | H3 counts per language pair; cosine and coverage histograms | Done, report-only (TSAI's report, 23 Nov), as approved (#625, 20 Nov): 10 packs, sa–en, sa–hi, hi–en and or–en, sentence threshold 0.7 and 0.55 for Sanskrit. 417,176 documents; 76,522 pairs retrieved (sa–en 3,063, sa–hi 3,667, hi–en 47,933, or–en 21,859), 26,114 rejected on length ratio, the other 50,408 all verified (`max_verify` 60,000). 5 qualifying pairs (sa–en 1, sa–hi 3, hi–en 1, or–en 0), none with a held-out document, so rule 0 would remove nothing on the sample: `ind-hi-sangraha-v` × `ind-sa-fw2` 0.867, `en-fineweb-edu` × `ind-sa-fw2` 0.688, `en-fineweb-edu` × `ind-hi-sangraha-s` 0.667, `ind-hi-indiccorp` × `ind-sa-fw2` 0.667, `ind-hi-fw2` × `ind-sa-fw2` 0.667. The output files are still to be returned to `jobs/results/2026-11-18-h3-e5c/` |
| E5a′ on the sample | **BGE-M3 on E5c's Sanskrit pairs** (#666), report-only | Both encoders' pairs on the same documents, for E5d and the Sanskrit encoder | Done, 25 Nov, on a cloud GPU (CUDA, fp16): #666's config and pinned code, with `max_verify` 60,000 as in E5c's full rerun, on the #244 cleaning of sample v0 rebuilt from the raw sample (row counts equal to TSAI's #244 output in every part). 311,914 documents compared (sa 5,693, hi 88,746, en 217,475); 10,930 pairs retrieved (sa–en 5,095, sa–hi 5,835), 7,201 verified, none left over `max_verify`. 2 qualifying pairs, both sa–hi, none with a held-out document; 36 listed at coverage 0.3 or more (sa–hi 34, sa–en 2, at most 0.375). 26.8 minutes; torch 2.14.1 and Python 3.13 (Colab's), not the request's 2.13.0 and 3.12 (`jobs/logs/2026-11-25-h3-e5c-bge-m3-colab/`) |
| E5d | **Threshold sweep and hand review:** bilingual readers label pairs on both sides of each threshold, blind | The thresholds per language pair | Scored 29 Nov, and rescored 30 Nov under the rules frozen that day ("E5d decision rules"; `jobs/logs/2026-11-30-h3-e5d-scores.txt`), then again with rule 8 checked in code (`jobs/logs/2026-11-30-h3-e5d-scores-blind.txt`): hi–en's kappa on the candidates is undefined with its one blind reader, and no outcome moves. Three sheets from E5c and #666 (sa–en 32 items, sa–hi 46, hi–en 27; short where the runs list fewer pairs), each read by two readers (blind, except hi–en reader 2; see below): every qualifying pair, then pairs from coverage 0.45–0.6 and 0.30–0.45, with known-answer controls on the Sanskrit sheets (`README_h3.md`, "E5d reader sheets"). BGE-M3 lists only 2 sa–en pairs at coverage 0.3 or more, so the sa–en sheet is drawn almost wholly from LaBSE's pairs. No sheet has 5 agreed translations at or above any cut, so E5d sets no cut: sa–en and sa–hi stay report-only, LaBSE stays, and hi–en keeps the removal TSAI turned on. Three items that qualify at E5c's settings are called not translations by both readers: hi-en-007 (coverage 0.667), the only hi–en one, next to the removal TSAI turned on (#860), and two sa–hi. hi–en reader 2, an H3 owner who could get to the key, cannot rule out having seen it before answering, so is not blind on hi–en (rule 8, 30 Nov): only reader 1's answers there are blind, and no outcome depends on it. No or–en sheet: G2 has no Odia reader, and Odia ↔ English stays report-only. The readers' labels are the result |
| Harm | No gold document removed | No harm to reviewed clean documents | Pass, with removal tested (23 Nov; `jobs/logs/2026-11-23-h3-harm-cases.txt`, `README_h3.md`, "Harm check with planted cases"): the diagnosis packs with known pairs planted, at E5c's thresholds, every candidate verified, `h3.remove: true`, each language held out in turn. 0 of 1,308 gold documents and no held-out document removed; every qualifying held-out ↔ train pair removed and no other; train ↔ train pairs reported, never removed. Planted FLORES+ pairs removed: hi–en 3 of 3, sa–en 2 of 3, sa–hi 1 of 3; real Sanskrit web translations: 2 of 6. The run of 19 Nov (`jobs/logs/2026-11-19-h3-harm-diag-local.txt`) passed with no pair qualifying, so it tested nothing. Odia has no gold, so or–en is not tested; the sample has no gold, so E5c cannot test it |

### E5d decision rules

**Status:** proposed 25 Nov, revised 29 Nov after the answers were read (each revision is marked "29 Nov"), and
changed on 30 Nov at TSAI's review of #1027 (marked "30 Nov"): rule 3 decides on the candidates' kappa. **Frozen on
30 Nov.** Rules 3 and 8 were then changed at TSAI's review of #1090 (30 Nov), which asked for it: a reader who was not
blind is left out of the kappa, and the scorer checks this on every run. These rules apply to every sheet read
from now on; a
change needs TSAI's approval before the next sheet is sent, and never applies to answers already in. TSAI decides
E5d's outcome at the gate after Gate 4. None of the changes alters the outcome of 29 Nov.
`h3_e5d_labels.py` applies rules 1 to 7 and checks who read blind under rule 8 (`README_h3.md`, "Scoring the readers'
answers").

Below, a pair is a language pair and an item is a pair of documents on a sheet (29 Nov).

1. **Label per item.** An item is a translation only when both readers say yes, and not a translation when both say
   no. A yes/no disagreement, or any "unsure", leaves the item out of the sweep; those items are counted and reported.
2. **Reader check** (Sanskrit sheets; hi–en has no controls). It uses the controls with a known answer: sa–en has 7
   (5 translations, 2 not), sa–hi has 2 (1 and 1) (29 Nov). A reader passes with at most 1 wrong answer on them and
   at least one known translation answered yes (29 Nov: the known-translation condition); "unsure" is not wrong.
   The unread controls (sa–en 8, sa–hi 9) are low-score pairs assumed not to be translations: a "yes" on one counts
   as wrong only if a Sanskrit reader confirms it (29 Nov). A known-answer control that every reader contradicts is
   contested, and is dropped from the check if its label turns out wrong (29 Nov). The check is made both ways, with
   and without these controls: a reader who passes one way but not the other is pending, and only then are they read
   again (29 Nov). If a reader fails, the backup reads that sheet; with no backup, the pair stays report-only.
3. **Agreement.** Per cent agreement and Cohen's kappa per sheet, three ways: all items over yes, no and unsure; all
   items, on those both readers answered yes or no; and the candidates only (29 Nov). The candidates' kappa decides
   (30 Nov; on 29 Nov, all items'): below 0.6, or undefined because every candidate has one answer, the sheet sets no
   threshold and its pair stays report-only. The other two are reported. Only blind readers are counted (rule 8): a
   reader who was not blind is left out, so with fewer than two blind readers the kappa is undefined (30 Nov, TSAI's
   review of #1090). With one or two agreed translations on a
   sheet, kappa is unstable, and the report says so (29 Nov).
4. **Coverage cut per pair.** The cut is swept over the candidates' coverage values on the sheet, from 0.30 to 1.0.
   The cut chosen is the lowest with no "no" item and at least 5 "yes" items at or above it. If no cut meets that, the
   pair stays report-only, as "too few translations to set a cut" (29 Nov). The sentence thresholds stay as in E5c
   (0.7, and 0.55 for Sanskrit); E5d sets only the coverage cut.
5. **Sanskrit encoder.** Rule 4 runs separately on the items drawn for LaBSE and for BGE-M3, each on its own
   coverage. The encoder kept is the one with more "yes" items above its cut; on a tie, LaBSE, which is pinned and in
   the pipeline. If neither sets a cut, LaBSE stays and the pair stays report-only (29 Nov).
6. **Reporting.** For each pair: the cut, the yes and no counts above and below it, and agreement; and the E5c pairs
   estimated above the cut, weighted by E5c's counts per coverage band, since the sheets are sampled by band. E5d says
   nothing about translations below 0.30, which are not sampled.
7. **Outcome.** A pair that passes rules 2 to 4 is proposed for removal at its cut, after the harm check is rerun at
   that cut and TSAI rules. hi–en: TSAI turned its removal on at E5c's settings (27 Nov; #860); E5d reports for
   hi–en and does not change that setting, and an item that qualifies at E5c's settings but both readers called not a
   translation goes to TSAI (29 Nov). Every other pair stays report-only, with the reason. or–en stays report-only
   (no sheet, no gold; #626).
8. **Handling.** A sheet's answers are read only after all its readers have sent theirs. The key (encoder, scores,
   known answers) stays with the H3 owners. A reader who has seen a sheet's key is not blind on that sheet, and the
   report says so (29 Nov). `h3_e5d_labels.py` checks this on every run: `--readers` records, for every reader role,
   whether the reader was blind and why, and a reader who was not blind is left out of the kappa (rule 3), or counted
   only with `--count-non-blind`, which the log reports (30 Nov, TSAI's review of #1090). Notes are read for the
   report and never change an answer; an answer that looks doubtful
   goes back to its reader (29 Nov: this replaces "notes are reviewed by hand; a loose or partial translation is a
   yes"). The readers' guide defines yes: most sentences of the shorter text have a sentence with the same meaning in
   the other one, and a loose translation, or one text being longer, is still yes. A partial translation is a yes only
   when it meets that test; the guide asks for it in the note (29 Nov).

## Risks

1. **Removing scarce Indic text.** A translation is new text in another language. *Mitigation:* rule 0 only;
   everything else is reported.
2. **Same-topic pages as false matches.** *Mitigation:* sentence coverage decides; E5a and E5a′ test it.
3. **Sanskrit.** Low cosines with LaBSE (median 0.69). *Mitigation:* a threshold per language pair, a margin score or
   another encoder; Sanskrit pairs reported separately.
4. **Sentence splitting.** Pages without clear sentence marks give long "sentences". *Mitigation:* `max_sentences`
   and the length checks; per-pack sentence counts in `h3_docs.parquet`.
5. **Cost.** Retrieval grows with the product of the two languages' documents. *Mitigation:* language-pair scope,
   blocked GPU products, `max_verify`, the time limit and the estimate before the job.

## Decisions

TSAI ruled on the open decisions on #625 (19 Nov):

| # | Question | Ruling | Status |
|---|---|---|---|
| 1 | Report-only, or may train copies of held-out documents be removed (rule 0)? (H3-f) | Removal on for v1, `h3.remove: true`, once E5c and the harm check pass clean (no gold document removed). A train copy of a held-out document is eval contamination, as for H1/H2/F2. Report-only until then | E5c has run and the harm check has passed (23 Nov, "Validation"). Proposed (23 Nov), for TSAI's ruling: on for Hindi ↔ English; Sanskrit ↔ English and Sanskrit ↔ Hindi report-only until E5d sets their thresholds, since Sanskrit translations are lost both at retrieval and at the 0.55 cut (harm check: 1 or 2 of 3 planted pairs removed per pair, and 2 of 6 real web translations); Odia ↔ English report-only until it has gold. `h3.remove` is one switch for all language pairs today, so this needs a per-pair setting in `h3_join.py` and the `h3` section of `dedup.json`. Turning removal on is its own PR: that setting, `pipeline/stage_args.py`, `run_pipeline.py`'s report-only check and the first-training job request, whose H3 stage reads `ind-sa-fw2`, `ind-hi-fw2` and `en-fineweb-edu` (`jobs/2026-11-19-first-training/h3.json`) |
| 2 | Language pairs in v1.1; Data A ↔ Data B pairs | Indic ↔ English and Sanskrit ↔ Hindi, prose packs only. Data A ↔ Data B stays out of v1 (5 Nov), deferred to `dedup_design_v2_proposal.md` item 7 | Decided |
| 3 | The Sanskrit encoder or threshold | Run E5a′ with a second encoder, then E5d's blind sweep, and bring TSAI the numbers | BGE-M3 on E5c's Sanskrit pairs: #666, approved 20 Nov; run 25 Nov ("Validation", E5a′ on the sample): 2 qualifying pairs (sa–hi) to LaBSE's 4. The sheets from E5c and #666 were built on 27 Nov (`README_h3.md`, "The sheets from E5c and #666") and scored on 29 Nov and rescored on 30 Nov: neither encoder sets a cut on either Sanskrit sheet, so LaBSE stays ("E5d decision rules", rule 5, frozen 30 Nov) |
| 4 | Packs with several languages (Pralekha) need each row's language, not one language per pack | Not needed in v1.1; design it before such packs join | Deferred |
| 5 | Chains: a held-out document ↔ a train translation ↔ a train translation in a third language | Only direct edges remove; no transitive removal | Done (#663) |
| 6 | Licence of the encoder weights for use in the data pipeline | G10 signs off; not a blocker for E5c | Signed off by G10: LaBSE (Apache-2.0), BGE-M3 (MIT), #634 |

How the ruling is applied: our reading of the four questions asked on #625 (19 Nov), **confirmed by TSAI** in its
review of #626 (21 Nov):

| Question | Applied as | From |
|---|---|---|
| What is a direct edge? | H3 itself matches a held-out document with a train document. A match with a train copy (an H1/H2 duplicate) of a held-out document is a chain: reported (`reported_indirect`), never removed | Point 5: "only direct edges remove … keep it conservative"; #663 |
| Which harm check must pass? | An H3 harm test on the diagnosis packs, with the gold on main and `h3.remove: true`: no gold document removed. The sample has no gold, so E5c reports it as not testable. The 19 Nov run passed with 0 H3 removals ("Validation", Harm); a pass with no H3 removal tests nothing, so it is run again with E5c's thresholds before removal turns on: the run of 23 Nov passed, with removal tested in every language pair ("Validation", Harm) | Point 1: "no gold document removed" |
| Odia ↔ English, which has no gold set | Stays report-only when removal turns on, until a harm check with Odia gold passes | Point 1: removal only after the harm check passes |
| Which candidates does E5d label? | Sanskrit pairs (sa–en, sa–hi): the candidates of both LaBSE and BGE-M3, so the encoder can be chosen from the labels. Hindi and Odia pairs: LaBSE's | Point 3: second encoder, then E5d, "bring me the numbers"; #666, approved for the two undecided Sanskrit pairs |

## Decision log

| Date | Decision | Agreed by | Where |
|---|---|---|---|
| 5 Nov 2026 | H3: translations out of scope for v1; H1/H2 cover same-language copies from another source; `DB-H3-001` stays | TSAI | PR #255, TSAI comment of 5 Nov, point 1 |
| 5 Nov 2026 | Rule 0: a held-out copy always survives; held-out ↔ held-out duplicates are reported, not removed | TSAI | PR #255, point 4 |
| 14 Nov 2026 | First draft: sentence coverage, LaBSE, URL keys, E5a–E5d | H3 owner | #44, commit `d236be9` |
| 15 Nov 2026 | H3 never chooses a survivor; only rule 0 removes (H3-a). `h3.py` reads all documents and one `dedup.py` run reads both match files (H3-b). `h3_matches.csv` keyed by document (H3-c). No H3 edge inside a parallel pack (H3-d) | Data A reviewers; H3 owner | #44 review |
| 15 Nov 2026 | Report-only until TSAI rules (H3-f); thresholds per language pair after the FLORES check | Data A reviewer; H3 owner | #44; `h3_labse_check_results_v1.md` |
| 19 Nov 2026 | Rule 0 removal on for v1 once E5c and the harm check pass clean (H3-f). Scope: Indic ↔ English and Sanskrit ↔ Hindi, prose packs. Only direct edges remove. Sanskrit: a second encoder, then E5d. Packs with several languages deferred | TSAI | #625, TSAI comment of 19 Nov |
| 19 Nov 2026 | `dedup.py`: only a direct held-out ↔ train edge removes; `already_removed` and `reported_indirect` outcomes | Data A reviewer; H3 owner | #663; flowchart in "In `dedup.py`" |
| 20 Nov 2026 | E5c (#625) and the BGE-M3 job on E5c's Sanskrit pairs (#666) approved, report-only | TSAI | #625, #666, reviews of 20 Nov |
| 20 Nov 2026 | LaBSE pinned at revision `836121a`; jobs stage the revision, not a `.save()` copy | TSAI | #625, review of 20 Nov |
| 20 Nov 2026 | LaBSE (Apache-2.0) and BGE-M3 (MIT) allowed as models of the data pipeline | G10 | #634 |
| 21 Nov 2026 | Proposed, awaiting TSAI (#625): the ruling applied: a chain through an H1/H2 copy is reported, never removed; the H3 harm test on the diagnosis packs is the harm check, run again with E5c's thresholds; Odia ↔ English stays report-only until a harm check with Odia gold; E5d labels both encoders' Sanskrit candidates | H3 owner; Data A reviewer | "Decisions" |
| 21 Nov 2026 | The ruling applied, as proposed above: confirmed | TSAI | #626, review of 21 Nov |
| 23 Nov 2026 | E5c done, report-only: 5 qualifying pairs, none with a held-out document; every candidate verified | TSAI | #625; TSAI's report of 23 Nov |
| 23 Nov 2026 | Harm check with planted cases at E5c's thresholds: pass, with removal tested in sa–en, sa–hi and hi–en | H3 owner | `jobs/logs/2026-11-23-h3-harm-cases.txt` |
| 23 Nov 2026 | Proposed, awaiting TSAI: `h3.remove: true` for Hindi ↔ English; Sanskrit ↔ English and Sanskrit ↔ Hindi report-only until E5d; Odia ↔ English report-only | H3 owner | Reply to TSAI's E5c report, 23 Nov; "Decisions" |
| 24 Nov 2026 | E5d: three sheets of 50 pairs (sa–en, sa–hi, hi–en), two readers each, every qualifying pair included; no or–en sheet | Lead (layout); G2 readers | `README_h3.md`, "E5d reader sheets"; #729 |
| 25 Nov 2026 | #666 run on a cloud GPU, `max_verify` 60,000: 2 qualifying pairs (sa–hi), none with a held-out document; report-only | H3 owner | `jobs/logs/2026-11-25-h3-e5c-bge-m3-colab/`; #666 |
| 25 Nov 2026 | Proposed, awaiting TSAI: E5d's decision rules | H3 owner | G1, 25 Nov; "E5d decision rules" |
| 29 Nov 2026 | E5d's decision rules revised after the answers were read (each revision marked), awaiting TSAI. E5d scored under them: no cut on any sheet; sa–en and sa–hi stay report-only and LaBSE stays; hi–en keeps its removal | H3 owner | "E5d decision rules"; `jobs/logs/2026-11-29-h3-e5d-scores.txt` |
| 30 Nov 2026 | At TSAI's review of #1027: rule 3 decides on the candidates' kappa, and the rules are frozen. Rescored: no outcome changes; sa–en now also fails rule 3 | H3 owner, TSAI | "E5d decision rules"; `jobs/logs/2026-11-30-h3-e5d-scores.txt` |
