# Peer table: our checkpoint next to open models of similar active size (G9 lead addition 7)

**Status: v1, 1 Dec 2026. Four open models scored on Kaggle (2 x T4); the three published settings we could match all land within 2 points (section 9). Our checkpoint's row (dry run 2, step 1,221) was added on 3 Dec from #1280's scores (section 9).**

The brief (Capstone Lab 5, Team 9, lead addition 7): "Build a table that compares our checkpoints with open models of
similar active parameters (for example Qwen3-30B-A3B, Kolibri, SmolLM3, Sarvam) on the same harness, the same prompts
and the same scoring, with their published numbers beside yours. Honest comparison only: same settings, same number of
shots."

## 1. What "same harness" means here

Every row is scored on the tasks Team 9 reports for a checkpoint, with the items, prompts, shots, seeds and metrics of
`harness_lab/eval_lab_v1.yaml`, by the same code path: `lm_eval_lab.evaluate_group()` and `records_for()`. Only the
part that turns a request into a log-probability changes with the model:

| Rows | Backend | Why |
|---|---|---|
| Our checkpoint | `run_lab_ckpt.py --scorer lm_eval_lab:team5` (Team 9's own scorer, as the watcher runs it) | the Team 5 model class |
| Models that fit a T4 in fp32 | lm-eval's own HF model class (`HFLM`), fp32, context capped at 8,192 tokens like the llama.cpp runs | the reference backend; the scorer above follows it |
| Models that do not fit (30B total), and SmolLM3's Tier A/B (section 9) | Team 12's in-process llama.cpp class (`teams/12-quantization/eval_mini/llamacpp_lm.py`) on a GGUF file, n_ctx 8,192 | the only way a 30B model runs on Kaggle's 2 x T4 (30 GB) |

The scores go out as eval-mini v1 records (`results/eval_mini_v1_schema.md`), checked with `check(doc, 0)`, so they sit
next to the existing public-model rows of `results/eval_mini_v1.json`.

## 2. Tasks (Tier A + Tier B of eval_lab_v1)

| Tier | Task | Shots | Items | Metric | Fingerprinted (F2) |
|---|---|---:|---:|---|---|
| A | MMLU, first 10 per subject | 0 | 570 | acc | yes |
| A | MILU Hindi, Telugu, Tamil, Bengali (spec items) | 5 | 100 each | acc | yes |
| B | ARC-Challenge, first 500 | 0 | 500 | acc_norm | no (diagnostic) |
| B | HellaSwag, first 400 | 0 | 400 | acc_norm | no (diagnostic) |
| B | MMLU-Pro (spec items) | 5 | 300 | acc | no (diagnostic) |
| B | Belebele Hindi, Telugu, Tamil (spec items) | 5 | 100 each | acc | no (diagnostic) |

2,470 items in all. When lead addition 8 (the benchmark list, Rahul and Mahesh) adds tasks, the table adds them.
With 100 items a task's standard error is 5.0 points at 50% accuracy (1.6 points for the 970 pooled Tier A items),
so a few points on one 100-item task are noise; the pooled Tier A score is the steadier number.

## 3. Rows

| Model | Revision | Licence | Total / active parameters | Stage | How it is run |
|---|---|---|---|---|---|
| **Ours: dry run 2, step 1,221** (`dryrun2-1234`) | final_model_sha256 `8d1600b2…` (#869) | lab | 176,398,881 / 44,278,305 (computed from #869 `manifest.json` with Team 5's model class; active = all but 14 of 16 routed experts per layer) | 1,221 steps, 20,004,864 token positions of one English web shard, 8,365,665 of them real tokens (#869 `metrics.jsonl`) | Team 9 scorer (`run_lab_ckpt.py --team5-run`), CPU, fp32: #1280's record files (section 9) |
| Qwen3-30B-A3B-Base | `1b75feb79f60` | Apache-2.0 | 30.5B / 3.3B (card) | base | Q6_K GGUF made at llama.cpp b11669, output layer Q8_0 as Team 12's flow. The safetensors come from QwenLM's own Kaggle model (`qwen-lm/qwen-3/transformers/30b-a3b-base/1`), all 16 files' sha256 equal to the Hub's at this revision; converted to Q8_0, then `llama-quantize --allow-requantize` to Q6_K, because Kaggle's disk does not hold a bf16 copy next to the weights |
| Sarvam-30B | `2784c524a2f2` | Apache-2.0 | 32.2B / 2.4B non-embedding (card) | post-trained (reasoning); no base released | Sarvam's own Q4_K_M GGUF (`sarvamai/sarvam-30b-gguf` `54e15edbbcb1`, the only one they publish; the weights are fp32, 128.6 GB) |
| SmolLM3-3B-Base | `d78a42f79198` | Apache-2.0 | 3.08B dense | base | Tier A/B: llama.cpp, bf16 GGUF made at b11669 (HF fp32 failed, section 9); matched runs: HF, fp32 |
| sarvam-1 | `e9607337286d` | Sarvam non-commercial licence (card) | 2.5B dense | base | HF, fp32; also llama.cpp bf16 as a backend check (section 5) |
| Kolibri-1 (Aleph Alpha) | `59859a13334b` | Apache-2.0 | 78.1B / 3.46B (card) | post-trained (reasoning); Kolibri Base not released | **not run**: 78 GB in FP8 (card), and an estimated 47 GB at Q4_K_M (4.85 bits per weight), more than the 30 GB of 2 x T4. Published numbers only |

Labels that go into the table next to every number: the format (fp32, Q6_K, Q4_K_M), the backend, and "post-trained"
for Sarvam-30B. Team 12's wide pass measured the format cost on other models: Q6_K within 0.01 point of bf16 on MMLU
for sarvam-1 (#840), Q4_K_M 1.5 to 2.9 points below bf16 on MMLU for sarvam-1, Granite 3.0 3B and gemma-2-2b
(`teams/12-quantization/eval_wide/results/RESULTS.md`). These are other models, so the 30B rows say "not measured on
this model".

Earlier Team 9 rows on the same items (`results/eval_mini_v1.json`, bf16, Apple-silicon or laptop GPU, Oct 2026) are
shown in a second table, not rerun: Qwen2.5-0.5B, Qwen2.5-1.5B, SmolLM2-1.7B (MMLU, ARC-C, HellaSwag) and
Qwen2.5-1.5B, gemma-2-2b, Llama-3.2-3B (MILU, MMLU-Pro, Belebele).

## 4. Published numbers, with the setting the publisher states

A published number is compared with ours only where the shots, the split and the scoring match. Otherwise it is listed
as "published, different setting". None of the Tier A/B settings above matches a publisher's setting (they are
subsets, and MMLU is 0-shot), so the matched comparisons come from a few extra full-split runs:

| Model | Published | Setting stated | Source | Matched run here |
|---|---|---|---|---|
| Qwen3-30B-A3B-Base | MMLU 81.38 | 5-shot | Qwen3 Technical Report (arXiv 2505.09388 v1), Table 5; shots from section 3.3 | MMLU 5-shot, full test (14,042), Q6_K: setting matches in shots and split; the report names neither its harness nor its prompt ("the same evaluation pipeline and the widely-used evaluation settings") |
| Qwen3-30B-A3B-Base | MMLU-Pro 61.49, GSM8K 91.81, MATH 59.04, BBH 81.54, MMMLU 81.46, INCLUDE 67.00, ... | MMLU-Pro 5-shot CoT; GSM8K and MATH 4-shot CoT; BBH 3-shot CoT; MMMLU and INCLUDE 5-shot | same | published, different setting (chain-of-thought generation) |
| SmolLM3-3B-Base | ARC-CF (average) 65.61, PIQA 78.89 | lighteval, "zero-shot unless stated otherwise" | model card, "Base Pre-Trained Model" | full splits, 0-shot, log-likelihood of the answer text (lm-eval `arc_easy` + `arc_challenge`, `piqa`). Team 9's compare_v0 matched SmolLM2's card this way (ARC average within 0.2). HellaSwag is not run in full, and its published value is held here too: TSAI on #909 decides public tables (below) |
| SmolLM3-3B-Base | MMLU-CF 44.13, MMLU Pro CF 19.61, MMLU Pro MCF 32.70, GSM8K 67.63 (5-shot), MATH 46.10 (4-shot), ... | lighteval | same | published, different setting |
| sarvam-1 | MMLU 44.44, ARC-Challenge 58.50, TriviaQA 90.62, BoolQ 80.68 | "Translated Academic Benchmarks (Zero-shot)"; the card does not name the translations or languages | model card | published, different setting |
| Sarvam-30B | MMLU 85.1, MMLU Pro 80.0, MILU 76.8, ... | generation, temperature 1.0, top_p 1.0, up to 65,536 new tokens (footnote) | model card | published, different setting (post-trained, sampled reasoning) |
| Kolibri Base (not released) | MMLU 81.0, ARC 95.7, MMLU-Pro 61.1 (EN); HellaSwag held (#909) | Aleph Alpha eval-framework, sampled (temperature 0.6, top_p 0.6, max 1,024 tokens); shots not stated in the card | Kolibri-1 model card, "Pre-training" table | published, different setting; not run |

## 5. Checks before a number is used

- **Backend check.** sarvam-1 on Tier A + B with both backends (HF fp32 and llama.cpp bf16 GGUF): the gap tells how
  far the backend and bf16 together move a score, which is how the GGUF rows must be read.
- **Guard.** Team 12's `test_llamacpp_lm.py` on every GGUF before scoring; a file that fails it is reported as not
  scored, never loosened (Team 12's rule).
- **Truncation.** The llama.cpp runs count requests longer than the context per task (5-shot Indic prompts are long
  for English tokenizers); a task with any truncated request says so (none did here). The HF runs cut a longer prompt
  from the left at 8,192 tokens and do not count it.
- **Recheck.** Every number in the PR is recomputed from the record files by an independent check before it is posted.

## 6. What to expect for our checkpoint

Dry run 2 has about 44M active parameters and saw about 8.4M real tokens (20M token positions). The peers have 2.4B to
3.5B active and trillions of tokens. Our row should sit near chance (25% on every task here) and near or under the guard's pooled floor of 22.2.
That is the expected result, and the table says so. Its use now is to check the whole path (same items and scoring for
our model class and for open models) before the main run's checkpoints arrive.

## 7. Compute and firewall

- Benchmarks run only on Kaggle (2 x T4), notebooks private. The outputs are item-free by construction (`run_peer.py`
  writes only task, doc_id, filter and metric per item), and `canary_scan.py --lab-only` checks them for the lab canary
  before download. Model conversion (no benchmark items) may run on the Mac.
- Access: section 2b of `firewall/access_list.md` (#895), accepted by the Team 9 lead and TSAI on 28 Nov under four
  conditions: the Team 9 lead's confirmation on #895 before any eval download; from the first download to the end of the
  week, no Data A task that reads, builds or checks fingerprints, the F2 set or benchmark overlap (the Data A F2 work is
  finished and handed over first, and #895 says when); full MMLU, ARC, HellaSwag and PIQA only for runs that match a
  published setting; Kaggle only, items and caches deleted after the peer table merges, end date added by PR.
- HellaSwag (TSAI on #909, wikiHow DMCA): "Internal scoring is allowed. TSAI decides what appears in public tables."
  It stays in the Tier B runs. The committed record files and item rows leave it out, `build_table.py` shows
  `held (#909)` for it (also for the publishers' HellaSwag values, which are not in `published_scores.json`), and
  `--internal` on the full files shows our scores for the Team 9 lead.
- Kaggle quota (shared with Team 12's #857 reruns): 30 GPU hours to 5 Dec. Used: 8.4 hours for the runs of 30 Nov
  and 1 Dec (Kaggle's weekly counter read 7.41 h before the first run and 15.77 h after the last; Team 12 ran nothing in
  between), plus about 0.75 h for the two setup runs of 28 Nov.
- A run that needs `HF_TOKEN` (MILU is gated) is started from the Kaggle editor (Save Version, Save & Run All): a run
  started by `kaggle kernels push` never received the secret (HTTP 400 from Kaggle's secrets service, 30 Nov, Kaggle
  logs, not committed), so the CLI
  push only uploads the notebook.

## 8. Files

| File | What it does |
|---|---|
| `run_peer.py` | One model, one backend: runs `lm_eval_lab.evaluate_group()` on the eval_lab_v1 groups (or `--profile check`), writes eval-mini v1 records (checked with `check(doc, 0)`), item-free per-item rows and a state file; a rerun with the same arguments skips finished tasks |
| `build_notebook.py` | Builds the Kaggle notebook (`--session hf` or `gguf`): pinned upstream code, Team 9's pins, llama.cpp b11669 conversion, Team 12's guard test on every GGUF, `canary_scan.py --lab-only` on the outputs |
| `published_scores.json` | Section 4: every published number with its stated setting and source |
| `build_table.py` | The tables from the record files: Tier A/B (with the pooled Tier A score), matched published numbers with the difference, the rest as not compared, the backend check, Team 9's earlier rows |
| `tests/` | Made-up items only (`tests/synth/`), no benchmark items |
| `results/peer_table_v1.md` | The table (section 9 sums it up) |
| `results/runs/` | The 7 record files (eval-mini v1, `check(doc, 0)` passes) and their per-item rows (task, doc_id, filter, metric). HellaSwag's records and rows are left out (#909); the Team 9 lead has them |
| `results/canary/` | The `canary_scan.py --lab-only` summary of each Kaggle run's outputs, all 0 hits, one file per run (named by what it scored) |

```bash
python -m pytest teams/09-evaluation/peer_table/tests -q            # 16 passed, 1 skipped (the backend test)
# the backend test: one model, HF fp32 against its f32 GGUF made at llama.cpp b11669
PEER_TEST_GGUF=SmolLM2-135M-f32.gguf PEER_TEST_MODEL=HuggingFaceTB/SmolLM2-135M \
PEER_TEST_REVISION=93efa2f097d58c2a74874c7e644dbc9b0cee75a2 python -m pytest teams/09-evaluation/peer_table/tests -q -s
python teams/09-evaluation/peer_table/build_notebook.py --upstream-commit <sha> --session hf --limit 20 --out <dir>/notebook.ipynb
python teams/09-evaluation/peer_table/build_table.py --runs <folder of record files> --out <table.md>
# the committed table (run in peer_table/):
python build_table.py --runs results/runs --out results/peer_table_v1.md \
  --backend-check results/runs/sarvam-1.fp32.lab.json results/runs/sarvam-1.bf16-gguf.lab.json \
  $(for f in results/canary/*.log; do printf -- "--canary-log %s " "$f"; done)
```

Checked on the Mac (28 Nov; lm-eval 0.4.13, torch 2.14.1, transformers 5.20.2, llama-cpp-python 0.3.36):
- The tests pass on made-up items; each of 8 deliberate breaks of `run_peer.py` (restart skip, state save, run key,
  tier choice, item-free rows, doc ids, the check profile's item set, the ARC average) makes a test fail.
- Backend test on SmolLM2-135M: 32 requests, neither backend adds BOS, largest log-probability gap 0.0052 nats
  between HF fp32 (CPU) and the f32 GGUF (llama.cpp, CPU); Team 12's guard tolerance is 0.05.
- Benchmark runs: Kaggle only, after the #895 hand-over (30 Nov 12:20 IST); section 9.

## 9. Results v1 (30 Nov to 1 Dec 2026)

The table is `results/peer_table_v1.md`, built by `build_table.py` from `results/runs/`. Every run: Kaggle 2 x T4,
lm-eval 0.4.13, context 8,192 tokens, Team 9's and Team 12's code from upstream main `8440077f`, notebooks built by
`build_notebook.py`. The Tier A/B runs use eval_lab_v1's items, prompts, shots and seeds; the matched runs use the
full splits.

**Published numbers in a setting we could match** (full split, the publisher's shots):

| Model | Benchmark | Published | Ours | Diff |
|---|---|---:|---:|---:|
| Qwen3-30B-A3B-Base (Q6_K) | MMLU, 5-shot | 81.38 | 80.96 ±0.31 (14,042 items) | -0.42 |
| SmolLM3-3B-Base (fp32) | ARC average (Easy 76.94, Challenge 52.22), 0-shot | 65.61 | 64.58 ±0.85 (3,548) | -1.03 |
| SmolLM3-3B-Base (fp32) | PIQA, 0-shot | 78.89 | 78.45 ±0.96 (1,838) | -0.44 |

All three are within 2 points. SmolLM3's card does not name its metric; ours is acc_norm (with acc: 63.88 and 77.75,
also within 2 points). Qwen's report names neither its harness nor its prompt.

**Tier A pooled** (970 items; ± is the standard error, the 95% bootstrap interval is in the table): Qwen3-30B-A3B-Base
Q6_K 71.8 ±1.4, Sarvam-30B Q4_K_M 58.5 ±1.6 (post-trained), SmolLM3-3B-Base bf16 49.2 ±1.6, sarvam-1 fp32 41.4 ±1.6
(bf16 through llama.cpp 42.5 ±1.6). Chance is 25.

**Backend check** (section 4 of the table): sarvam-1 through HF fp32 and through llama.cpp bf16 on the same items
agrees on 89% to 96% of the items per task. No single task's difference is significant (exact McNemar test, p ≥ 0.21),
but over all 2,070 items llama.cpp bf16 is right on 74 items where HF fp32 is wrong and the reverse on 49: 1.2 points
higher (p = 0.03); on the 970 Tier A items 1.0 point higher (p = 0.25). So a gap of about a point between rows from
different backends is not a difference between the models.

**Changes from the plan above, and why:**
- SmolLM3-3B-Base through HF fp32 stopped twice at the same point, 47 s into the 5-shot group, with "CUDA error:
  unspecified launch failure" (30 Nov 16:50 and 21:11 IST, Kaggle logs, not committed; the second run already had the
  8,192-token cap). Its 0-shot tasks in those runs, and its matched runs (short prompts), ran on HF fp32 without a fault. Its Tier A/B row is scored through
  llama.cpp (bf16 GGUF made at b11669); no prompt needed cutting at n_ctx 8,192. The cause is not known.
- HF runs cap the context at 8,192 tokens (lm-eval cuts a longer prompt from the left), as the llama.cpp runs do.
- Qwen3-30B-A3B-Base: Kaggle's disk ran out at a bf16 conversion (61 GB of safetensors next to a 61 GB bf16 GGUF;
  Kaggle log, not committed), so
  the weights come from QwenLM's Kaggle model (sha256 checked against the Hub) and the Q6_K file is made from a Q8_0
  conversion. Team 12 measured Q6_K within 0.01 point of bf16 on MMLU for sarvam-1 (#840); the extra Q8_0 step is not
  measured here.
- The 20-item timing runs were dropped after the first try ran out of disk (Kaggle log, not committed); the full runs
  report their own times
  (section 1c of the table).

**Timing on 2 x T4 (scoring only, from each record's `run_info`):** Tier A/B without HellaSwag (2,070 items):
sarvam-1 HF fp32 46 min (the 5-shot group 39 min), sarvam-1 llama.cpp bf16 17 min, SmolLM3 llama.cpp bf16 41 min,
Qwen3-30B-A3B Q6_K 30 min (after 31 min to convert and quantize, from the Kaggle log), Sarvam-30B Q4_K_M 17 min. Matched runs: Qwen3 MMLU 5-shot full 89 min,
SmolLM3 ARC-Easy, ARC-Challenge and PIQA full 30 min.

**Known limits:** Sarvam-30B's GGUF is six files; its record's `run_info` gives the first file's size and sha256,
and its notes list the first 12 characters of all six sha256 (each checked equal to the Hub's in the run).

**Our checkpoint (added 3 Dec):** dry run 2, step 1,221 (`dryrun2-1234`, weights `8d1600b2…`). The record files
`results/runs/dryrun2-1234.fp32.tier-a.lab.json` and `.tier-b.lab.json` are #1280's `tierA.json` and `tierB.json`
(`results/dryrun2_step1221/`, scored by `raghavTayal` with `run_lab_ckpt.py --team5-run`, CPU, fp32). They are copied
unchanged, except that the two HellaSwag records are left out of Tier B, as in the other committed record files.
Tier A pooled is **25.3 ±1.4**: at chance, as section 6 expects, and above the guard's pooled floor of 22.2. #1280
committed no per-item file, so this row has no bootstrap interval. All other rows of the table are unchanged.

**Still open:** after this PR merges, the eval items and caches go and the end date goes into
`firewall/access_list.md` by PR (#895's condition).
