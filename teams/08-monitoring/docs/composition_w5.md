# Per-batch composition, data position and the native Indic share alarm (Week 5)

> **Finding: dry run 2 had no Indic text at all.** Its record (#869) says it trained on *"one English web shard of 25M
> tokens, not the sample-v0 mix"*, so its native Indic share was 0% in every batch. Dry run 2 is not a test of the 8%
> Indic rule, and the `indic_share` alarm pages on its replay at step 50, the first step with a full window
> ([`alarms/replay_dryrun2_indic_share.log`](../alarms/replay_dryrun2_indic_share.log)). A run meant to follow the mix
> would have paged there.

Capstone Lab 5, Team 08 tasks:

1. Log per-batch composition (Indic share, lane shares) and the data position next to loss.
2. Alarm if native Indic share leaves 8% plus or minus a tolerance we propose.

Evidence: the dry run 2 replay log above, the synthetic false-alarm replay
[`alarms/indic_share_false_alarm.log`](../alarms/indic_share_false_alarm.log) (section 3), private Grafana panels 35 to 37,
and the tests listed at the end. Follow-up to the TSAI review of #925: sections 2 and 3, and the finding above.

## 1. What is logged (`metrics_logger/composition.py`)

| Metric | Meaning |
|---|---|
| `indic_share` | Native-script Indic share of the batch's **tokens**. Team 02's rule ([`indic_share_v1.md`](../../02-data-b/mix/indic_share_v1.md)): native Indic is a fixed 8% of every batch. Translated packs (`ind-<lang>-sangraha-s`, #212) and romanised (Latin-script) Indic are not native. |
| `lane_share_tokens`, `lane_share_bytes`, `lane_share_words` | {lane: share} of the batch by tokens, UTF-8 bytes and words; each adds up to 1. Words only when every document gives a word count. |
| `data_tokens_seen`, `data_bytes_seen`, `data_words_seen`, `data_docs_seen` | Running totals of what the run has trained on: the data position. |
| `data_epoch` | `data_tokens_seen` / corpus tokens, when the caller gives the corpus size. |

A document's lane comes from Team 01's pack table when the caller passes it (`domain`, `script` from
`pack_table.json`; Latin-script Indic is `indic_romanised`), else from the pack id: `en-*` english, `code-*` code,
`math-*` math, `sci-*` science, `ind-<lang>-*` indic. `ind-<lang>-sangraha-s` or a document marked translated is
`indic_translated`; anything else is `other`. An explicit `lane` wins.

## 2. Trainer contract: the keys the trainer must write

The panels and the alarm read these keys from the trainer's `metrics.jsonl`. **No trainer writes them yet** (Team 05's
`train_week2.py` has no pack or source per training row; `sources_path` is only for the held-out slices), so until it does,
panels 35 to 37 stay empty for a live run and `indic_share` never fires.

**Who adds them:** Team 05, which owns `teams/05-architecture/harness/train_week2.py`. Owner to be confirmed in the
Team 05 channel (Team 08 asked on 29 Nov). Team 08 owns `composition.py` and will review the PR.

One row per optimizer step, in the same row as `loss_ntp`:

| Key | Type | Required | How to get it |
|---|---|---|---|
| `indic_share` | float in [0, 1] | **yes** (the alarm) | native Indic tokens / all tokens of the step's batch |
| `lane_share_tokens` | {lane: float}, sums to 1 | **yes** (panel 36) | tokens per lane / all tokens |
| `data_tokens_seen` | float, running total | **yes** (panel 37) | sum of the batch's token positions so far; restore it from the checkpoint |
| `lane_share_bytes` | {lane: float} | recommended | from `docs.parquet` `n_bytes` of each document piece |
| `data_bytes_seen` | float, running total | recommended | sum of the batch's bytes so far |
| `lane_share_words`, `data_words_seen`, `data_docs_seen`, `data_epoch` | | optional | |

What the trainer needs to compute them, all from Team 01's shard format
([`shard_format_v1.md`](../../01-data-a/shards/shard_format_v1.md)): **one pack per shard**, so the shard a sequence's
tokens came from gives its pack; the pack's `domain` and `script` from `pack_table.json`; the piece's token count. Then:

```python
from composition import DataPosition, batch_composition, composition_metrics   # teams/08-monitoring/metrics_logger
position = DataPosition(corpus_tokens=CORPUS_TOKENS)       # save position.state_dict() with each checkpoint, load it on resume
# one entry per document piece in the step's batch (all micro-batches; sum the counts over data-parallel ranks first)
docs = [{"pack": "ind-hi-fw2", "domain": "indic", "script": "Deva", "tokens": 812, "bytes": 2203}, ...]
comp = batch_composition(docs)
row.update(composition_metrics(comp)); row.update(position.update(comp))    # into the same metrics.jsonl row as loss_ntp
```

Count the whole optimizer step's batch, over micro-batches and data-parallel ranks. One rank's micro-batch has fewer
documents, so its share wobbles more than the alarm's tolerance assumes (section 3). `MetricsWriter` already accepts
these names; the ClickHouse loader stores the dicts as `lane_share_tokens.<lane>` rows.

## 3. The alarm: `indic_share` (`alarms/alarms.py` rule 8)

**Rule.** Page once when the mean `indic_share` of the last **50** logged batches leaves **8% ± 1 point** (7% to 9%),
and re-arm when the mean is back inside. Rows without `indic_share` are ignored, so a run that does not log composition
never fires it. Its rolling window and latch are saved in `AlarmMonitor.state_dict()`, so a restored run continues it.

```bash
python -I teams/08-monitoring/alarms/alarms.py --jsonl metrics.jsonl                    # defaults: 0.08, 0.01, 50
python -I teams/08-monitoring/alarms/alarms.py --jsonl metrics.jsonl --indic-tolerance 0.03 --indic-window 100   # fallback
```

**Why a rolling mean.** A batch is made of whole documents (or pieces). At 16,384 positions per step (dry run 2:
8 x 2,048), 8% is about 1,311 tokens, so one document can move a single batch's share by several points unless the
loader corrects for it.

**The defaults are set for Team 06's loader.** Team 06's `dataio.mixture.MixtureLoader` holds native Indic as an
always-on share in every batch. Its proofs (`teams/06-performance/jobs/2026-11-29-loader-proofs.md`) measured the worst
batch **0.057 points** off 8% on real shards with equal weights (0.070 with skewed weights; mean error 0.00001 points) and
**0.156 points** on synthetic shards (`docs/g6_w5_review_evidence/proofs.json`); Team 06's own limit is 0.25 points.

**Measured false-alarm rate** ([`alarms/indic_share_false_alarm.py`](../alarms/indic_share_false_alarm.py), full table in
[`indic_share_false_alarm.log`](../alarms/indic_share_false_alarm.log)). The real `AlarmMonitor` over 200,000 clean
synthetic batches per mode, and 15 fault trials per cell. Three ways a loader can build batches, each averaging 8%:
`team6` (Team 06's loader, modelled conservatively as every batch within ±0.16 points, the worst in its proofs),
`packed` (a loader that holds 8% per batch with whole documents only, no correction: per-batch spread 2.7 points) and
`sampled` (each piece Indic with a fixed probability: spread 7.2 points). Indic document lengths come from Team 02's
native tokens / Team 01's rehearsal document counts.

| Window, tolerance | False pages per 100k batches: team6 / packed / sampled | Batches to page with Team 06's loader: Indic lost / halved (4%) / drifted to 6% / doubled (16%) |
|---|---:|---|
| **50, ±1 point (default)** | **0** / 220 / 3,743 | **7 / 13 / 25 / 7** |
| 100, ±1 point | 0 / 4.5 / 1,591 | 13 / 25 / 51 / 13 |
| 50, ±3 points | 0 / 0 / 73 | 19 / 38 / **never** / 19 |
| 100, ±3 points (fallback) | 0 / 0 / 0 | 38 / 76 / **never** / 38 |

**Why 50 batches, ±1 point.** With Team 06's loader it has **no false page in 200,000 clean batches** (below 1.5 per
100,000 with 95% confidence, the rule of three), which is what makes `page` affordable, and it pages a lost Indic lane
within 7 batches and a drift to 6% within 25. A wider band would miss that drift: at ±3 points, Indic at 6% or 10% stays
inside 5% to 11% and never pages. At dry run 2's about 2 s per step, 7 batches is about 15 seconds.

**When to use the fallback.** The defaults hold only while the main run uses Team 06's loader (Team 05 to confirm). A
loader that does not hold the share per batch (`packed` or `sampled` above) pages falsely at 50 / ±1 point: 220 and
3,743 times per 100,000 batches. For such a loader use **100 batches, ±3 points** (`--indic-window 100
--indic-tolerance 0.03`): 0 false pages in either mode, at the cost of missing drifts inside 5% to 11%.

**Severity `page`.** A true page means the mix is wrong and every step on it wastes compute; it is not fixed by waiting.
The measured false-page rate above is what makes `page` affordable. Recompute the table with the script once a run logs
real per-batch shares (replace the synthetic shares with that run's `indic_share` column, or Team 06's composition log).

## 4. Dry run 2: replay

dryrun2-1234 (#869) did not log composition, so [`metrics_logger/dryrun2_composition.py`](../metrics_logger/dryrun2_composition.py)
adds it from the record (100% english, 0% native Indic) with the data position (running sums of
`train/input_positions` and `train/utf8_bytes`) to the run's own `metrics.jsonl`; the run's fields are unchanged.

Replay ([`alarms/replay_dryrun2_indic_share.log`](../alarms/replay_dryrun2_indic_share.log), input sha256 `2b764501…`):

| Step | Rule | Severity | Detail |
|---:|---|---|---|
| 50 | `indic_share` | page | native Indic share 0.00% over the last 50 batches is outside 8% +/- 1 points |
| 226 | `throughput_drop` | warn | tokens_per_second 38.8% below baseline for 100 steps (also fires without composition) |
| 1184 | `spike_score` | page | gradient_norm 8.1 sigma above the trailing mean (also fires without composition) |

`indic_share` fires **once**, at step 50, and stays latched: the share never returns to the band.

Data position at the last step (1,221): 20,004,864 tokens and 39,818,093 bytes seen, 0.80 of the 25M-token shard
(`data_epoch`). Training bits per byte at that step: 1.667 (`train/ce_loss × train/scored_tokens / (train/utf8_bytes × ln 2)`).

## 5. Panels (`grafana/private_v1.json`, row "Data composition and position")

| Panel | Shows | Dry run 2 (checked on ClickHouse) |
|---|---|---|
| 35 Native Indic share per batch | per-batch `indic_share` and its 50-batch mean, the alarm's band 7% to 9% in green | 1,221 points, 0% throughout |
| 36 Lane shares per batch, by tokens | one line per lane | english 100% |
| 37 Data position next to the loss | training bits per byte (left) and `data_tokens_seen` (right) | 16,384 → 20,004,864 tokens; bits per byte 3.17 → 1.667 |

Each legend shows the current, min, max and mean value (as on the V4 dashboard).

## 6. What this does not cover

- **Real per-batch composition**, until the trainer writes the keys in section 2.
- **Words** for dry run 2: the record has no text, so `lane_share_words` and `data_words_seen` are left out, not guessed.
- **Data position inside a shard** (shard id, row): the record has no per-step shard or row; the position is in
  tokens and bytes.
- **Real document lengths**: section 3's lengths are means estimated from Team 02 and Team 01 counts, with an assumed
  lognormal spread.

## 7. Reproduce

```bash
docker start era-v5-clickhouse        # clickhouse/README.md section 1
python -I teams/08-monitoring/metrics_logger/dryrun2_composition.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --out ./out/dryrun2-1234/metrics.jsonl
python -I teams/08-monitoring/alarms/alarms.py --jsonl ./out/dryrun2-1234/metrics.jsonl
python -I teams/08-monitoring/alarms/indic_share_false_alarm.py          # section 3's table, about 20 s
python -I teams/08-monitoring/clickhouse/load_jsonl.py --run-id dryrun2-1234 ./out/dryrun2-1234/metrics.jsonl   # then panels 35-37
PYTHONPATH=teams/08-monitoring pytest teams/08-monitoring/metrics_logger/test_composition.py \
  teams/08-monitoring/alarms/tests/test_indic_share.py teams/08-monitoring/alarms/tests/test_indic_share_false_alarm.py \
  teams/08-monitoring/grafana/test_private_composition_panels.py -q
```
