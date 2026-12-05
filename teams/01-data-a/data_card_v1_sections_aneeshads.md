# Corpus-v1 data card: sections from aneeshads (AD)

**Status:** text for [`data_card_v1.md`](data_card_v1.md) (#975). It answers the card's two "Pending - AD" items and adds the outcomes of AD's PRs since 28 November 2026 to the card sections they bear on. The sections follow the card's order. This file changes nothing on main.

**Evidence cutoff:** 3 December 2026, 09:30 IST (UTC+05:30).

**Repository baseline:** `02cc27c7c42c8ccd9735eee9823097059b789ff6` (main).

The corpus-v1 figures are from TSAI's returned files in [`jobs/results/2026-11-19-first-training/`](jobs/results/2026-11-19-first-training/) (#1106). Nothing was rerun for this text.

## Changes to the card's current text

| Section | Current text | Change |
|---|---|---|
| Cleaner | "One disclosed side effect is an email beside a ligature…" | Three side effects are on record ([#979](https://github.com/theschoolofai/era-v5-lab/pull/979)); see the replacement text below. |
| Cleaner | the [harm report](spec_v1_1/results/cleaner/harm_tests.md) link | That report's current section is for the previous cleaner, `d275556e`. `b9e78f73`'s gold harm is in [`README_clean.md`](spec_v1_1/README_clean.md) and [`harm.txt`](jobs/logs/2026-11-28-clean-fix-1pct/harm.txt), with the same result. |
| Cleaner | "the cleaner guide lists packs with no cleaning rules" | Name the six packs and give their corpus-v1 share (below). |
| Cleaner | "Pending - AD" | Replaced by the text below. |
| Deduplication and H3 | "Sanskrit and Odia pairs remain report-only" | Sanskrit pairs are report-only. Odia ↔ English did not run in corpus-v1: the job's [`h3.json`](jobs/2026-11-19-first-training/h3.json) compares en-fineweb-edu, ind-hi-fw2 and ind-sa-fw2 only. |
| Deduplication and H3 | "E5d's Sanskrit reader/threshold decision remains pending" | E5d is decided ([#1027](https://github.com/theschoolofai/era-v5-lab/pull/1027)); see below. |
| Deduplication and H3 | "Pending - AD" (H3) | Replaced by the text below. |
| Completion table | the "Cleaner and H3" row | See "Completion evidence and review" below. |

## Source scope, composition and provenance

Add after "B2 source-onboarding proposals do not add sources to this selection without a separate scope ruling":

AD's B2 reviews have closed as follows:
- **Per-pack review of all 167 candidate packs:** [patilvijay23/era-v5-lab#94](https://github.com/patilvijay23/era-v5-lab/pull/94), closed 2 Dec.
- **Fresh review of the 26 changed experimental profiles and the Nemotron messages adapter at `218737cf`:** [patilvijay23/era-v5-lab#95](https://github.com/patilvijay23/era-v5-lab/pull/95), merged 3 Dec.
  - The votes are 7 proceed to integration candidate, 19 changes needed and 1 blocked.
  - Gold/harm was not performed.
- **PRD-3 items 1 and 2 (metadata, licences, generator terms and attribution):** [patilvijay23/era-v5-lab#98](https://github.com/patilvijay23/era-v5-lab/pull/98) is open.

None of these adds a source to corpus-v1.

## Processing and split policy

Add:

The [passes design](pipeline/passes_design_v1.md), section 6 ([#1083](https://github.com/theschoolofai/era-v5-lab/pull/1083)), times corpus-v1's stages from the returned files. They sum to 24,525.6 s (6.8 h), without the restarts between attempts.
- **Shards:** 12,798.5 s (52.2%). `run_shards.py` ran without `--workers`, so it wrote one part at a time. Cut C7, `--workers N` ([#823](https://github.com/theschoolofai/era-v5-lab/pull/823)), is built but was not used.
- **MinHash overlap** (16 workers): 5,651.4 s (23.0%).
- **F2** (16 workers): 3,890.6 s (15.9%).
- **Clean** (4 workers): 1,122.0 s (4.6%).

Corpus-v1's clean settings ([`run_clean.json`](jobs/results/2026-11-19-first-training/run_clean.json)) do not set `text_hash`, so its cleaned parts have no text-hash column. [#898](https://github.com/theschoolofai/era-v5-lab/pull/898) adds that option, off by default.

## Cleaner, privacy and quality limitations

Replacement text for this section:

The approved [spec v1.2 cleaner](spec_v1_1/README_clean.md) (#948's cleaner plus the shared-F1 e-mail change of #1154, adopted by TSAI on 3 Dec 2026) is pinned in [pipeline/clean.json](pipeline/clean.json) to SHA256:

`d2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0`.

The corpus-v1 production run used the previous pin, #948's `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10`. The two differ only in the shared F1's e-mail rule on the math and science packs (and the `CLEANER_VERSION` line).

It contains 245 scoped rules plus shared F1. [#948](https://github.com/theschoolofai/era-v5-lab/pull/948) made two changes, following the findings of [#912](https://github.com/theschoolofai/era-v5-lab/pull/912) and #911:
- it deferred the math NFKC-folding rule `DA-A5-002`, because the lab rule is NFC only;
- it corrected `DA-B4-001` to preserve LaTeX bracket groups.

On all 1,444,766 documents of sample-v0, 409 documents differ from the previous cleaner, all in math. [#979](https://github.com/theschoolofai/era-v5-lab/pull/979) records three side effects:
- `DA-C7-002` no longer drops 2 documents;
- shared F1 no longer replaces 1 e-mail address next to a ligature;
- `DA-A8-001` no longer changes 1 document.

TSAI accepted the first two under the NFC-only rule. Dedup's separately normalized matching key does not rewrite stored text.

**Corpus-v1 cleaning** ([`clean_job_summary.json`](jobs/results/2026-11-19-first-training/clean_job_summary.json)):
- 66 of 66 parts, 0 errors.
- 4,208,430 documents in and 4,102,241 out.
- Keep 2,803,064, fix 1,299,177 (30.9%), drop 106,189 (2.5%).
- The summary also gives each part's counts per rule.

| Pack | Status | In | Keep | Fix | Drop | Errors |
|---|---|---:|---:|---:|---:|---:|
| cadj-commits | shared F1 (e-mail) only | 302,316 | 281,821 | 20,495 | 0 | 0 |
| cadj-notebooks | passthrough | 62,928 | 62,928 | 0 | 0 | 0 |
| cadj-stackexchange | passthrough | 167,220 | 167,220 | 0 | 0 | 0 |
| code-cpp | cleaned | 224,632 | 69,510 | 151,301 | 3,821 | 0 |
| code-go | cleaned | 336,556 | 129,639 | 180,784 | 26,133 | 0 |
| code-java | cleaned | 344,240 | 101,340 | 240,805 | 2,095 | 0 |
| code-js-ts | cleaned | 492,688 | 209,139 | 256,710 | 26,839 | 0 |
| code-python | cleaned | 302,644 | 124,566 | 169,436 | 8,642 | 0 |
| code-rust | cleaned | 242,952 | 106,449 | 128,217 | 8,286 | 0 |
| en-fineweb-edu | cleaned | 290,660 | 282,555 | 5,875 | 2,230 | 0 |
| ind-bn-fw2 | cleaned | 45,268 | 37,687 | 6,273 | 1,308 | 0 |
| ind-bn-sangraha-v | cleaned | 41,720 | 36,626 | 4,260 | 834 | 0 |
| ind-gu-fw2 | cleaned | 93,428 | 74,757 | 17,507 | 1,164 | 0 |
| ind-hi-fw2 | cleaned | 57,572 | 51,436 | 4,086 | 2,050 | 0 |
| ind-hi-indiccorp | cleaned | 447,720 | 439,318 | 3,790 | 4,612 | 0 |
| ind-hi-sangraha-s | cleaned | 33,472 | 24,630 | 6,051 | 2,791 | 0 |
| ind-hi-sangraha-v | cleaned | 59,324 | 54,715 | 3,790 | 819 | 0 |
| ind-kn-fw2 | cleaned | 31,664 | 30,649 | 636 | 379 | 0 |
| ind-kn-sangraha-s | cleaned | 20,976 | 15,138 | 5,819 | 19 | 0 |
| ind-kn-sangraha-v | cleaned | 34,560 | 27,582 | 6,187 | 791 | 0 |
| ind-ml-fw2 | passthrough | 76,644 | 76,644 | 0 | 0 | 0 |
| ind-mr-fw2 | cleaned | 46,220 | 38,693 | 7,033 | 494 | 0 |
| ind-mr-sangraha-v | cleaned | 49,196 | 22,895 | 26,288 | 13 | 0 |
| ind-or-fw2 | passthrough | 136,048 | 136,048 | 0 | 0 | 0 |
| ind-sa-fw2 | cleaned | 21,686 | 11,131 | 9,901 | 654 | 0 |
| ind-ta-fw2 | passthrough | 27,296 | 27,296 | 0 | 0 | 0 |
| ind-ta-sangraha-s | passthrough | 17,488 | 17,488 | 0 | 0 | 0 |
| ind-ta-sangraha-v | cleaned | 27,444 | 21,933 | 5,511 | 0 | 0 |
| ind-te-fw2 | cleaned | 24,224 | 19,429 | 3,637 | 1,158 | 0 |
| ind-te-sangraha-s | cleaned | 19,316 | 17,134 | 513 | 1,669 | 0 |
| ind-te-sangraha-v | cleaned | 34,768 | 15,790 | 18,926 | 52 | 0 |
| math-megamath | cleaned | 71,264 | 52,025 | 10,675 | 8,564 | 0 |
| sci-finepdfs | cleaned | 24,296 | 18,853 | 4,671 | 772 | 0 |

**Coverage is incomplete.**
- Six packs pass through with no rule and no F1: cadj-notebooks, cadj-stackexchange, ind-ml-fw2, ind-or-fw2, ind-ta-fw2 and ind-ta-sangraha-s. They hold 487,624 of corpus-v1's 4,208,430 input documents (11.6%).
- `cadj-commits` receives shared F1 for e-mail only, so its phone numbers, addresses and LinkedIn profiles are left as they are.

**Gold harm for `b9e78f73`.** The run is on the 38 sample packs, not on corpus-v1: 33 testable packs and 4,768 gold documents.
- 28 of the 32 supported packs pass. en-nemotroncc, math-finemath, sci-finepdfs and ind-te-sangraha-v fail, with the same affected IDs as `d275556e`.
  - sci-finepdfs and ind-te-sangraha-v are in corpus-v1.
- Five corpus-v1 packs have no gold and are not testable: cadj-notebooks, cadj-stackexchange, ind-ml-fw2, ind-or-fw2 and ind-ta-sangraha-s. All five are passthrough packs.
- ind-ta-fw2 passes its gold because it is passthrough. That is not evidence of cleaning.

**The shard writer's secret check.** [`shard_writer.py`](shards/shard_writer.py) leaves out a document that holds a secret or an e-mail address. It uses pr-guard's patterns, and allows only GitHub noreply, example.com and example.org addresses.
- In corpus-v1 it left out 6,005 cleaned documents ([`reconcile_summary.json`](jobs/results/2026-11-19-first-training/reconcile_summary.json)):
  - cadj-commits 3,809 (1.4% of its documents at the writer);
  - math-megamath 1,266 (2.0%);
  - en-fineweb-edu 443 (0.15%);
  - 18 other packs, at most 94 each.
- These are documents the cleaner kept with an address or a secret still in them. They are counted and left out, not masked.
- For the six passthrough packs, this check is the only privacy filter.

**Open findings, not in `b9e78f73`.** `specv1_1.md` and `clean.py` are frozen: TSAI unfroze the cleaner once, for #1154 (spec v1.2, 3 Dec 2026), so each other finding waits for TSAI's ruling on a new spec version or an unfreeze.
- **Ligature-spelled addresses** ([#1049](https://github.com/theschoolofai/era-v5-lab/pull/1049), open): masks them without folding text, which covers the second side effect.
  - Its whole-pipeline 1% rerun ([patilvijay23/era-v5-lab#97](https://github.com/patilvijay23/era-v5-lab/pull/97), merged): 54 of 54 checks.
  - All cleaned, deduped and final parts and all 48 shards are byte-identical to `b9e78f73`'s run. The two documents the candidate changes are not in the slice.
- **Organisation-context e-mails** ([#1154](https://github.com/theschoolofai/era-v5-lab/pull/1154), adopted by TSAI on 3 Dec 2026 as spec v1.2, option B, pending merge): masks an address next to an organisation word on the prose path (math and science). Today the writer leaves those documents out whole.
- **NFC:** only `DA-A5-001`, `DB-A5-009` and `DB-A5-006` apply NFC.
  - In corpus-v1's validation shards, 598 of 4,341 ind-hi-indiccorp documents have stored bytes that differ from their normalized bytes ([`lab5_evidence.md`](lab5_evidence.md), from #1051).
  - The scope and owner of a fix need a ruling.
- **Second pass** ([#1157](https://github.com/theschoolofai/era-v5-lab/pull/1157), Data B): a second pass changes 2 ind-mr-sangraha-v documents (`DB-C2-010`, `DB-C1-012`). The pipeline cleans once.
- **Week 3 audits** ([#845](https://github.com/theschoolofai/era-v5-lab/pull/845) and patilvijay23/era-v5-lab#86):
  - five preservation amendments are in the cleaner, inside existing rules: `DA-A6-001`, `DA-C2-004`, `DA-C2-003`, `DA-C3-003` and `DA-F1-005`;
  - the other cards are deferred, including the broader phone and contact policy.

The cleaner is not evidence that all personal data or secrets have been removed.

## Deduplication and H3

Add after the H1/H2 paragraphs (KS's items are unchanged):

**Exact copies** (D2 and B3: [#898](https://github.com/theschoolofai/era-v5-lab/pull/898), [#1083](https://github.com/theschoolofai/era-v5-lab/pull/1083)):
- On corpus-v1, 7,552 H1 groups hold 19,637 of the 4,102,241 cleaned documents, so 12,085 (0.29%) are extra exact copies.
- Dedup removed 11,221 by H1. cadj-commits lost 9,329 of them (83%); the other 32 packs lost 1,892 of 3,799,925 (0.05%).
- #898's exact-hash first pass (`text_hash`, `dedup/hash_overlap.py`, hash-only provenance) would take about 0.3% of the documents out of MinHash signing. It is optional and was not used in corpus-v1.

**MinHash memory:**
- **Corpus-v1:** at 16 workers, overlap peaked at 11,518.5 MiB in the main process and 4,373.1 MiB in the largest worker. Against the 64 GiB job envelope, the worst case is 79.6 GiB at 16 workers and 62.5 GiB at 12, so 12 workers fit.
- **Full supply:** the main process grows with the number of documents, so no worker count fits ([`minhash_full_supply_v1.md`](pipeline/minhash_full_supply_v1.md), [#1143](https://github.com/theschoolofai/era-v5-lab/pull/1143)).
- **Proposed design, not implemented:**
  - band shape 21×6 or 25×5;
  - groups instead of every pair;
  - bucket keys spilled to disk or split by key range;
  - a compact document table;
  - dedup within partitions only for the small groups.

Replace the H3 paragraph's last three sentences and the H3 "Pending - AD" line with:

**Corpus-v1 H3.** Sources: [`h3_summary.json`](jobs/results/2026-11-19-first-training/h3_summary.json), [`h3_by_pack.csv`](jobs/results/2026-11-19-first-training/h3_by_pack.csv) and [`dedup_summary.json`](jobs/results/2026-11-19-first-training/dedup_summary.json).
- Input: the cleaned parts of en-fineweb-edu, ind-hi-fw2 and ind-sa-fw2, both splits.
- Documents encoded: 364,368 (en 288,414, hi 55,003, sa 20,951).
- Settings: sentence threshold 0.7 for all three pairs, coverage 0.6. E5c's provisional Sanskrit 0.55 was not used.
- Run: 649.5 s, peak RSS 4,611.9 MB.

| Packs | Retrieved | Verified | Listed | Qualifying |
|---|---:|---:|---:|---:|
| en-fineweb-edu × ind-hi-fw2 | 33,444 | 7,376 | 12 | 4 |
| en-fineweb-edu × ind-sa-fw2 | 7,987 | 848 | 0 | 0 |
| ind-hi-fw2 × ind-sa-fw2 | 6,905 | 1,776 | 7 | 1 |
| Total | 48,336 | 10,000 | 19 | 5 |

**Removals.**
- The removal setting is `{hi-en: true}`: only direct hi–en held-out → train edges remove.
- All 5 qualifying pairs are train–train, so they were reported, and H3 removed 0 documents.
- `h3_matches.csv` sha256 `336004b0…`.

**Model.**
- LaBSE, sentence-transformers 6.3.0, CUDA fp16.
- `model.safetensors` sha256 `77d8e1f2…` and config sha256 `b6bd83d5…`, both the same as E5c's run.
- [`h3_design_v1.md`](dedup/h3_design_v1.md) pins revision `836121a0533e5664b21c7aacc5d22951f2b8b25b` for jobs. Neither run's summary records the revision string.

**Harm check.** The planted-case check at E5c's thresholds passed, with removal tested on sa–en, sa–hi and hi–en ([`2026-11-23-h3-harm-cases.txt`](jobs/logs/2026-11-23-h3-harm-cases.txt)).

**E5d** ([#1027](https://github.com/theschoolofai/era-v5-lab/pull/1027), [#1090](https://github.com/theschoolofai/era-v5-lab/pull/1090), [#1101](https://github.com/theschoolofai/era-v5-lab/pull/1101); rules frozen on 30 Nov):
- No sheet sets a cut.
- sa–en and sa–hi stay report-only, and LaBSE stays the encoder.
- hi–en keeps the removal TSAI turned on ([#860](https://github.com/theschoolofai/era-v5-lab/pull/860)).
- hi–en's reader 2 was not blind, so its candidates' kappa is undefined. No outcome moves.
- The logs are [`2026-11-30-h3-e5d-scores.txt`](jobs/logs/2026-11-30-h3-e5d-scores.txt) and [`2026-11-30-h3-e5d-scores-blind.txt`](jobs/logs/2026-11-30-h3-e5d-scores-blind.txt).

**FLORES.**
- FLORES+ devtest was used as H3 test data, and its use is recorded in the access list ([#1044](https://github.com/theschoolofai/era-v5-lab/pull/1044)). Access ended on 30 Nov, and the files are deleted ([#1096](https://github.com/theschoolofai/era-v5-lab/pull/1096)).
- The H3 FLORES check allows only the three FLORES-source pages TSAI ruled on. Those pages are on the corpus-v2 skip list ([#1058](https://github.com/theschoolofai/era-v5-lab/pull/1058)). By TSAI's decision of 1 Dec, the dedup removal stage is to apply that list; this is not implemented yet.
- None of them, and no other FLORES-200 item, is in corpus-v1's English train shards: 284,506 documents, 0 flagged ([`2026-11-30-corpus-v1-flores-check.txt`](jobs/logs/2026-11-30-corpus-v1-flores-check.txt)).

**Limits.**
- **`max_verify` 10,000:** 25,884 of the 35,884 candidates that passed the length check (72%) were not verified, while E5c verified every candidate. So 5 qualifying pairs is a lower bound. If a held-out → train hi–en translation is among the unverified candidates, it was not removed.
- **Packs not compared:** ind-hi-indiccorp, ind-hi-sangraha-v, ind-hi-sangraha-s and ind-or-fw2. E5c compared 10 packs, including or–en.
- **No URL candidates:** the staged parts have no `url` column, so H3 found no URL groups.
- **Sanskrit:** LaBSE is weak on Sanskrit (the FLORES check in `h3_design_v1.md`).

**For corpus-v2 (not implemented):**
- set `max_verify` so that every candidate is verified;
- decide which Hindi packs, and whether or–en, H3 compares.

## F2, tokenization and delivery

Add (the SD/SS/VP items are unchanged):

**F2 fingerprints v3.**
- **Harm validation** ([#1136](https://github.com/theschoolofai/era-v5-lab/pull/1136), [`v3_validation.md`](results/spec_v1/f2/v3_validation.md)): v3 (`db85c9a0…`) passes 31 of 31 supported packs on 4,137 gold documents. F2 alone drops 2 gold documents with v3 and 1 with v2.
- **Pipeline option** ([#1229](https://github.com/theschoolofai/era-v5-lab/pull/1229)): `pipeline/run_f2_v3.py` runs F2 with v3.
  - On the 1% slice, v2 drops 14 documents and v3 drops 17.
  - On all of sample-v0, v2 drops 2,128 and v3 drops 2,533. v3 drops every document v2 drops.
- v3 is not adopted. Corpus-v1's F2 ran `spec_v1/run_f2.py`, which pins v2. Which set corpus-v2 uses is TSAI's decision.

**A small sample with p1536** ([#1226](https://github.com/theschoolofai/era-v5-lab/pull/1226), `dataset_version` `sample-1pct`):
- The input is the 1% slice of sample-v0 (14,450 documents) through corpus-v1's stages.
- Output:
  - train: 48 shards, 13,913 documents, 11,546,617 tokens;
  - validation: 38 shards, 144 documents, 119,607 tokens.
- Checks: 112 of 112 pass, and `verify_shards.py` finds 0 problems.
- Leaks: 0 against the validation shards and 0 against `heldout_v1.jsonl`.
- It is the candidate for the public small sample. Its name and publication are pending (VP, TSAI). It is not corpus-v1.

## Completion evidence and review

Replace the "Cleaner and H3" row:

| Required evidence | Owner | Completion condition |
|---|---|---|
| Cleaner and H3 | AD | Supplied 3 Dec: corpus-v1 per-pack clean counts, gold harm for `b9e78f73`, writer left-outs, H3 counts, removals, model hashes, harm check and E5d. Open: the H3 `max_verify` gap, and the cleaner findings that wait on TSAI's ruling |

## PRs since 28 November 2026 (aneeshads)

Dates are IST.

| PR | State | Card section | Outcome |
|---|---|---|---|
| [#898](https://github.com/theschoolofai/era-v5-lab/pull/898) | merged 29 Nov, `cbe92d8f` | Processing; Dedup | `text_hash` option, exact-hash pass, hash-only provenance, passes design |
| [#912](https://github.com/theschoolofai/era-v5-lab/pull/912) | merged 29 Nov, `cbdff259` | Cleaner | NFKC finding in `DA-A5-002`, fixed by #948 |
| [#948](https://github.com/theschoolofai/era-v5-lab/pull/948) | merged 29 Nov, `46ef97fb` | Cleaner | Pin `b9e78f73`: `DA-A5-002` deferred, `DA-B4-001` fixed |
| [sourav-dhar/era-v5-lab#1](https://github.com/sourav-dhar/era-v5-lab/pull/1) | merged 29 Nov, `4f4e37c9` | Not in this card | D9 RL code-pool row (post-training) |
| [#979](https://github.com/theschoolofai/era-v5-lab/pull/979) | merged 29 Nov, `a296076f` | Cleaner | Three side effects on record |
| [#993](https://github.com/theschoolofai/era-v5-lab/pull/993) | merged 30 Nov, `a7ae5539` | Not in this card | G11 site text |
| [#1027](https://github.com/theschoolofai/era-v5-lab/pull/1027) | merged 30 Nov, `a45978a6` | Dedup and H3 | E5d scored: no cut |
| [#1044](https://github.com/theschoolofai/era-v5-lab/pull/1044) | merged 30 Nov, `e6b567d4` | Dedup and H3 | FLORES+ access row, H3 FLORES check |
| [#1058](https://github.com/theschoolofai/era-v5-lab/pull/1058) | merged 1 Dec, `61f40f17` | Dedup and H3 | Corpus-v2 skip list; corpus-v1 has none of the pages |
| [#1083](https://github.com/theschoolofai/era-v5-lab/pull/1083) | merged 30 Nov, `b1e4771a` | Processing; Dedup | Corpus-v1 stage times, exact copies, MinHash RAM, C7 |
| [#1090](https://github.com/theschoolofai/era-v5-lab/pull/1090) | merged 30 Nov, `a485a151` | Dedup and H3 | hi–en reader 2 not blind; no outcome moves |
| [#1096](https://github.com/theschoolofai/era-v5-lab/pull/1096) | merged 30 Nov, `559b922a` | Dedup and H3 | FLORES allow-list; FLORES+ access ended |
| [#1101](https://github.com/theschoolofai/era-v5-lab/pull/1101) | merged 30 Nov, `e2e2391a` | Dedup and H3 | E5d rule 8 in code |
| [#1120](https://github.com/theschoolofai/era-v5-lab/pull/1120) | merged 1 Dec, `76ae64cc` | Not in this card | G11 decision log |
| [#1136](https://github.com/theschoolofai/era-v5-lab/pull/1136) | merged 1 Dec, `174e4716` | F2 | v3 harm validation: 31 of 31 pass |
| [#1143](https://github.com/theschoolofai/era-v5-lab/pull/1143) | merged 2 Dec, `5424f032` | Dedup | MinHash at full supply: design proposal |
| [patilvijay23/era-v5-lab#94](https://github.com/patilvijay23/era-v5-lab/pull/94) | closed 2 Dec | Source scope | B2 per-pack review, 167 packs |
| [#1226](https://github.com/theschoolofai/era-v5-lab/pull/1226) | merged 2 Dec, `7b4745cf` | Delivery | `sample-1pct` with p1536, leak checks 0 |
| [#1229](https://github.com/theschoolofai/era-v5-lab/pull/1229) | merged 2 Dec, `381c1ec8` | F2 | v3 as a pipeline option |
| [patilvijay23/era-v5-lab#97](https://github.com/patilvijay23/era-v5-lab/pull/97) | merged 2 Dec, `69715cb3` | Cleaner | #1049's 1% rerun: data byte-identical |
| [patilvijay23/era-v5-lab#95](https://github.com/patilvijay23/era-v5-lab/pull/95) | merged 3 Dec, `04ab0056` | Source scope | B2 fresh review: 7 proceed, 19 changes, 1 blocked |
| [patilvijay23/era-v5-lab#98](https://github.com/patilvijay23/era-v5-lab/pull/98) | open | Source scope | PRD-3 items 1 and 2 |

## Not covered

- Every number is copied from TSAI's returned files, the logs on main and the PRs above. Nothing was rerun.
- The text of the 5 H3 pairs was not read.
