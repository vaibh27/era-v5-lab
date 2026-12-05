# D5 v1: does data quality beat data volume? (quality classifiers, proxy runs)

> **Setup.** 92M dense proxy (d512, 8 layers, tied embeddings; 24.9M without the embedding), 100M tokens per run,
> seeds 1234, 1235 and 1236, Team 5's Muon/AdamW and WSD schedule, on D6's train shards (`d6-sample33-noh3`: 1,012,619
> documents, 887,558,196 tokens, 33 packs) with D6's baseline mix B0, trainer at #1046 `5746c990`. The same setup as D6, so
> every arm compares with D6's B0 runs paired by seed (TSAI, 30 Nov: 92M and 100M tokens accepted for D5 and D6; not the brief's 49M / 500M).

**Answer:** dropping each scored pack's lowest-scoring 20% of tokens gives a small, consistent gain: the 5-lane objective is
0.0065 bits per byte (0.5%) below B0, lower in all three seeds, mostly on code and math. It does not pass D6's decision rule,
because B0's own seed range is 0.0090. Down-weighting the same documents to 0.5 shows no measurable effect (section 6).

## 1. The question

If the lowest-quality documents of each pack are removed, or seen less often, does a small model trained on the same
number of tokens do better than the baseline? Two arms against D6's B0, three seeds each:

| Arm | Bottom-tier documents | Everything else | Weight file |
|---|---|---|---|
| B0 (D6's runs) | 1 | 1 | none |
| **drop** | 0: never served | 1 | `d5_drop_b20.csv` (`e92365b1…`) |
| **down-weight** | 0.5: kept with probability 0.5 in each epoch of its pack | 1 | `d5_down_b20_w050.csv` (`9b84a558…`) |

Lane shares are B0's in every arm (english .50, code .22, code-adjacent .05, math .08, science .07, Indic .08); only
which documents fill a lane changes. The trainer reads the files with `--doc-weights` (`mix/proxy/mixture.py`,
`load_doc_weights`), and its arm names are `B0+d5_drop_b20-e92365b1` and `B0+d5_down_b20_w050-9b84a558`. The files are
in `jobs/logs/2026-12-01-d5-quality/weights/` (2.2 and 2.4 MB of doc_ids and weights, no text).

## 2. Scoring

`score_quality.py` scored every train document of the 11 packs that have an open classifier for their kind of text, on
a 16 GB cloud GPU (float16), 30 Nov: 633,582 documents in 6,876 s. One regression score per document; `int_score` =
round(clamp(score, 0, 5)), as the model cards do. Text past the classifier's `max_length` is cut at the head.

| Classifier (model, commit) | max_length | Packs | Documents | Seconds |
|---|---|---|---|---|
| FineWeb-Edu (`HuggingFaceFW/fineweb-edu-classifier`, `284663cb`) | 512 | en-fineweb-edu, sci-finepdfs, cadj-stackexchange | 119,340 | 797 |
| FineMath (`HuggingFaceTB/finemath-classifier`, `bd0b0e33`) | 512 | math-megamath | 17,647 | 59 |
| Stack-Edu Python (`2b36efbd`) | 1024 | code-python, cadj-notebooks | 90,506 | 1,138 |
| Stack-Edu C++ / Java / Go / Rust / JavaScript (`f94a8ede`, `697da127`, `e89e98e5`, `81156a2b`, `e332bcaa`) | 1024 | code-cpp, code-java, code-go, code-rust, code-js-ts | 406,089 | 4,703 |

**Licences.** FineWeb-Edu's model card states apache-2.0 and FineMath's states MIT. The six Stack-Edu classifier cards
state no licence (checked 1 Dec 2026), so `quality_classifiers.json` says so rather than apache-2.0, which the run's copy
of the table had (corrected after review; the models, commits and scores are unchanged). The classifiers are only run to
score documents: no model weights are copied into the corpus or the repository. Whether that use needs a licence decision
is for TSAI.

The other 22 packs of D6's shards have no matching classifier (Indic, cadj-commits) and keep weight 1 in every arm.
The scores were taken on sample v0's train parts before cleaning, dedup and the validation split, and join to the shards
by doc_id: every one of the 610,829 D6 train documents of the 11 packs has a score (22,753 scored documents are not in
D6's train shards and are left out).

## 3. Score distribution (D6 train documents, share of each pack's tokens)

| Pack | Lane | Tokens | int 0 | int 1 | int 2 | int 3 | int 4 | int 5 |
|---|---|---|---|---|---|---|---|---|
| en-fineweb-edu | english | 70.7M | 0.0% | 0.0% | 0.2% | 86.6% | 13.2% | 0.1% |
| sci-finepdfs | science | 39.3M | 2.2% | 61.7% | 29.9% | 5.5% | 0.7% | 0.0% |
| math-megamath | math | 20.8M | 4.1% | 16.4% | 34.4% | 27.3% | 15.4% | 2.4% |
| cadj-stackexchange | code-adjacent | 36.3M | 0.1% | 50.6% | 42.8% | 6.3% | 0.2% | 0.0% |
| cadj-notebooks | code-adjacent | 37.1M | 0.0% | 0.0% | 7.7% | 72.9% | 19.2% | 0.3% |
| code-cpp | code | 90.6M | 0.0% | 6.0% | 78.3% | 15.5% | 0.3% | 0.0% |
| code-go | code | 77.0M | 0.0% | 1.7% | 73.0% | 25.0% | 0.2% | 0.0% |
| code-java | code | 75.9M | 0.0% | 10.5% | 72.7% | 15.5% | 1.2% | 0.0% |
| code-js-ts | code | 78.9M | 0.0% | 6.4% | 78.0% | 15.3% | 0.2% | 0.0% |
| code-python | code | 82.1M | 0.0% | 2.4% | 60.2% | 34.9% | 2.4% | 0.1% |
| code-rust | code | 80.5M | 0.0% | 1.7% | 57.2% | 40.2% | 0.8% | 0.0% |

The same classifier puts packs in very different places: en-fineweb-edu was already selected with this classifier
(FineWeb-Edu keeps int_score ≥ 3), while PDFs and Q&A sit low on a scale trained on web pages.

## 4. The bottom tier: 20% of each scored pack's tokens

**Why not the classifiers' own cut (int_score ≥ 3).** It would remove 94% of science and 0.2% of English: a broken test
for one lane and no test for the other. It would also break the run: a drop arm cannot remove more of a lane than B0
leaves spare, or the lane repeats documents within the 100M tokens.

| Lane | Staged tokens | B0 takes | Most a drop can remove | 20% tier removes | Left |
|---|---|---|---|---|---|
| english | 70.7M | 50.0M | 29.3% | 20.0% | 56.6M |
| code | 485.0M | 22.0M | 95.5% | 20.0% | 388.0M |
| code-adjacent | 106.7M | 5.0M | 95.3% | 13.8% (commits not scored) | 92.0M |
| math | 20.8M | 8.0M | 61.5% | 20.0% | 16.6M |
| science | 39.3M | 7.0M | 82.2% | 21.0% | 31.0M |

**The rule** (`quality_tiers.py`). In each scored pack, among D6's train documents, rank by the continuous score, lowest
first (ties by doc_id); the tier takes documents while the tokens ranked before them are under 20% of the pack's tokens.
The same share in every pack keeps the six code packs' shares of the code lane as in B0 (the trainer's pack shares follow
the tokens left), so the code arm changes quality, not the code mix. In code-adjacent, cadj-commits is not scored, so its
share of the lane grows from 31% to 36%.

| Pack | Tier documents | Share of documents | Share of tokens | Score cut | Tier tokens by int_score |
|---|---|---|---|---|---|
| en-fineweb-edu | 14,606 | 20.5% | 20.0% | 2.64 | 99% at 3, 1% at 2 |
| sci-finepdfs | 1,498 | 25.7% | 21.0% | 0.87 | 89% at 1, 11% at 0 |
| math-megamath | 1,588 | 10.7% | 20.0% | 1.49 | 79% at 1, 21% at 0 |
| cadj-stackexchange | 8,336 | 20.3% | 20.0% | 1.15 | 99% at 1 |
| cadj-notebooks | 2,794 | 18.0% | 20.0% | 2.74 | 62% at 3, 38% at 2 |
| code-cpp | 6,649 | 12.2% | 20.0% | 1.78 | 70% at 2, 30% at 1 |
| code-go | 14,440 | 18.8% | 20.0% | 1.99 | 91% at 2, 9% at 1 |
| code-java | 8,925 | 10.5% | 20.0% | 1.69 | 53% at 1, 47% at 2 |
| code-js-ts | 29,595 | 25.5% | 20.0% | 1.81 | 68% at 2, 32% at 1 |
| code-python | 13,427 | 18.6% | 20.0% | 1.99 | 88% at 2, 12% at 1 |
| code-rust | 12,359 | 21.3% | 20.0% | 2.07 | 91% at 2, 9% at 1 |
| **all 11** | **114,217** | **18.7%** | **138.3M tokens** | | |

sci-finepdfs reaches 21.0% because the document that crosses 20% is a long PDF. Score cut is the highest score in the tier.

## 5. What to keep in mind when reading the results

- **English tests a narrow band.** en-fineweb-edu's tier is 99% int_score 3: documents FineWeb-Edu itself kept. A
  difference there is about the low end of an already-filtered pack, not about removing junk.
- **The tier is relative.** 20% of a pack is dropped whatever its scores; in notebooks the tier is mostly int_score 3.
- **Classifiers are not trained on everything here.** FineWeb-Edu was trained on web pages, not PDFs or Q&A; Stack-Edu
  scores notebooks with its Python model. Scores of those packs rank documents within the pack; they are not absolute.
- **float16 scores** can differ from float32 in the third decimal, which moves a few documents across the 20% line.
- **Three seeds.** D6's paired seed differences set how small an effect can be told from noise; the analysis reports
  intervals, not a single number.
- **Same evaluation as D6.** heldout_v1 bits per byte per slice and lane, and the validation shards, through D6's
  `analyze.py`, paired by seed against B0.

## 6. Results

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps ×
16 × 1,024), seeds 1234, 1235 and 1236, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient
clip 1.0; D6's shards and trainer (#1046 `5746c990`), cloud GPU. Every run read its weight file with 0 unmatched doc_ids and
no lane repeated a document.*

**Drop: a small, consistent gain that does not pass the rule. Down-weight: no measurable effect.**

The 5-lane objective is the mean bits per byte over english, code, math and science on held-out text and code-adjacent on the
validation shards, paired by seed against B0:

| Arm | seed 1234 | seed 1235 | seed 1236 | mean | relative |
|---|---|---|---|---|---|
| drop (bottom 20%) | -0.0028 | -0.0120 | -0.0046 | **-0.0065** | -0.51% |
| down-weight (bottom 20% at 0.5) | +0.0025 | -0.0134 | -0.0010 | -0.0039 | -0.31% |

B0's own objective ranges 0.0090 over the three seeds (1.2743 to 1.2833), so neither mean passes D6's rule. Seed 1235 carries
most of each gain: without it, drop is -0.0037 and down-weight +0.0008. About 60% of seed 1235's gain is held-out math, where
B0's seed-1235 run is unusually high (1.5565 against 1.5277 and 1.5227).

By lane, a delta counts (**bold**, \*) only if it is larger than the larger seed range of the arm and B0 and its 95% interval
excludes 0 (D6's rule). Drop passes on held-out code (-0.0145) and validation math (-0.0099); down-weight passes nowhere.

**Held-out text (H1, `heldout_v1`): delta vs B0 in bits per byte [95% document-bootstrap interval]; threshold = the larger seed range**

| Lane | B0 (mean of 3) | drop | down-weight | threshold (drop / down) |
|---|---|---|---|---|
| english | 1.4576 | +0.0025 [+0.0002, +0.0048] | +0.0011 [-0.0007, +0.0030] | 0.0065 / 0.0061 |
| code | 1.1317 | **-0.0145 [-0.0175, -0.0115]** * | -0.0102 [-0.0128, -0.0078] | 0.0103 / 0.0163 |
| math | 1.5356 | -0.0122 [-0.0172, -0.0076] | -0.0036 [-0.0087, +0.0011] | 0.0338 / 0.0338 |
| science | 1.2275 | -0.0015 [-0.0034, +0.0005] | -0.0024 [-0.0041, -0.0006] | 0.0063 / 0.0059 |
| indic | 1.0658 | -0.0012 [-0.0039, +0.0020] | -0.0071 [-0.0089, -0.0056] | 0.0299 / 0.0218 |
| pooled (all) | 1.1388 | -0.0026 [-0.0047, -0.0002] | -0.0062 [-0.0077, -0.0050] | 0.0229 / 0.0165 |

**Validation shards (H2): delta vs B0 in bits per byte [95% document-bootstrap interval]; threshold = the larger seed range**

| Lane | B0 (mean of 3) | drop | down-weight | threshold (drop / down) |
|---|---|---|---|---|
| english | 1.2994 | -0.0024 [-0.0032, -0.0016] | -0.0017 [-0.0023, -0.0012] | 0.0050 / 0.0042 |
| code | 0.9666 | -0.0091 [-0.0109, -0.0065] | -0.0073 [-0.0079, -0.0066] | 0.0094 / 0.0147 |
| code-adjacent | 1.0389 | -0.0067 [-0.0078, -0.0056] | -0.0045 [-0.0052, -0.0039] | 0.0080 / 0.0141 |
| math | 1.4445 | **-0.0099 [-0.0133, -0.0064]** * | -0.0077 [-0.0096, -0.0060] | 0.0058 / 0.0093 |
| science | 1.3660 | +0.0094 [+0.0038, +0.0144] | +0.0038 [+0.0006, +0.0064] | 0.0114 / 0.0101 |
| indic | 0.8483 | -0.0046 [-0.0052, -0.0041] | -0.0042 [-0.0049, -0.0038] | 0.0265 / 0.0321 |
| pooled (all) | 0.9800 | -0.0065 [-0.0074, -0.0053] | -0.0054 [-0.0058, -0.0050] | 0.0126 / 0.0178 |

**Reading it.**
- **Drop helps code and math most,** the lanes where the bottom tier was mostly int_score 1-2 (sections 3 and 4). English,
  whose tier was 99% int_score 3, shows nothing (+0.0025 held-out, -0.0024 validation, neither passes).
- **Science gets slightly worse on validation (+0.0094 for drop, not passing).** Its tier was 25.7% of its documents, the
  largest share of documents of any pack, because PDFs are long.
- **The code-adjacent gain is mostly the unscored pack.** On validation, cadj-commits improves by 0.0130 for drop
  (notebooks 0.0021, StackExchange 0.0043). Thinning the two scored packs raised commits' share of the lane from 31% to 36%,
  the shift section 4 expected, so that part is a mix effect, not a quality effect.
- **Only bits per byte were measured,** no task set; a quality filter's gains often show more on tasks than on perplexity.

**Conclusion for the production corpus.** At this proxy size, removing the bottom 20% by classifier score is safe (no lane gets
measurably worse) and is the better of the two arms, but its gain cannot be told from seed noise under D6's rule. More seeds
would not lower a range-based bar, so the runs stop here. If the full corpus is filtered, drop (not down-weight) is the arm to
use, starting with code and math, and the result should be re-checked on a task benchmark at a larger scale.

Run files and analysis: `d5_runs_v2.tar.gz` (sha256 `6245aae03d9df01a5a15eaee8730e3536b94b111431efc49c01e209e66b096ae`) on
D6's `d6-v1` release; the summary table is in `jobs/logs/2026-12-01-d5-quality/proxy_runs/analysis_summary.csv`.

## 7. Reproduce

```bash
# 1. scores (Kaggle, GPU; the notebook quality/d5_score_kaggle.ipynb runs this)
python -I teams/01-data-a/quality/score_quality.py --packs <sample-v0 packs> --out out/d5_scores --device cuda \
    --batch-size 64 --only en-fineweb-edu sci-finepdfs cadj-stackexchange math-megamath code-python code-cpp \
    code-java code-go code-rust code-js-ts cadj-notebooks
# 2. tiers and weight files (CPU, seconds)
python -I teams/01-data-a/quality/quality_tiers.py --scores out/d5_scores/scores \
    --train-ids d6_train_doc_ids.parquet --share 0.20 --downweight 0.5 --out out/d5_tiers
# 3. proxy runs (D6's trainer, mix/proxy/README.md)
modal run --detach modal_app.py::main --arms B0 --doc-weights d5_drop_b20.csv
modal run --detach modal_app.py::main --arms B0 --doc-weights d5_down_b20_w050.csv
```

The weight files are also on the release `d5-weights-v1` of the owner's fork, where D6's trainer downloaded them.
`d6_train_doc_ids.parquet` is D6's list of train documents (`pack_id, shard_id, doc_id, n_tokens`; release `d6-v1` of
D6's branch, sha256 `327f733b…`). Evidence: `jobs/logs/2026-12-01-d5-quality/`.
