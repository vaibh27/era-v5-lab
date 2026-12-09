# D6 proxy run: find the data mix by experiment

Code for Team 1's D6 experiment: train the same small dense LM on several data mixes, score each on the lab's
held-out text, and say which mix is better and by how much. The Modal path has been run: the probe of 29 Nov (one GPU,
146k tokens/s compute only, the cuDNN masked-attention self-test passed) and full 100M-token runs. The tests use synthetic
shards; one 60-step smoke run on a local GPU used the real D6 shards (see "Smoke run").

**Indic ruling.** TSAI, G1, 29 Nov 14:12Z: the Indic share is 8% of every batch, with the translated `sangraha-s` packs inside
the 8%. So no mix file excludes a pack (`exclude_packs` still works, it is just not used).

## What is measured

- **Model.** 8 layers, d=512, 8 heads, SwiGLU (hidden 1,344), RoPE, RMSNorm, tied embedding, vocabulary 131,072 (read from the
  frozen p1536 `tokenizer.json`, sha256 `e6b93a93...`). 92,021,248 parameters: 67,108,864 embedding + 24,912,384 other.
- **Training.** 16 rows x 1,024 tokens = 16,384 tokens per step, bf16 autocast on cuda/mps, fp32 weights. The same number of
  steps for every arm: `tokens // 16384` (100,000,000 tokens = 6,103 steps). Team 5's optimizer and schedule, imported from
  `teams/05-architecture/harness/week2/optim.py`: Muon (lr 0.006) on every 2D matrix, AdamW (lr 0.001, betas 0.9/0.999,
  no weight decay) on the 1D gains, WSD (5% warmup, 10% linear decay to 0), gradient clip 1.0. These are the values
  `week2.config.load_runtime` gives for `configs/arms/dryrun2.yaml` (a test checks it).
- **Evaluation head.** The final logits and log-softmax of every evaluation run in fp32 (`ProxyLM.token_nll`); the training loss head is bf16 under autocast.
- **H1: heldout_v1** (Team 5, 1,059 documents, 15 slices) scored with metric_v1 (Team 9, #971): bits per byte = summed
  -log2 p of the text tokens / UTF-8 bytes of the text as stored. No EOS is scored, nothing crosses a document, a long
  document is cut into 1,024-token windows (the window after the first starts from the one previous token). Per slice, per
  lane (Indic: pooled, and `indic_mean` = unweighted mean of its 11 slices) and pooled. The totals are asserted for p1536:
  **549,042 scored tokens, 3,775,551 bytes** (checked also against all 15 slices of `tokenizer_units.json`).
  Context resets: **216 at 1,024-token windows, 66 at 2,048** (the 66 in #971 is the 2,048 number; tokens and bytes do not depend on the window).
- **H2: validation shards**: per pack and lane, bits / `n_raw_bytes` of `docs.parquet` (the stored text, not the
  normalized `n_bytes`).
- **Verdict per slice/lane/pack**: delta against the baseline arm, paired by seed; mean and half-range over seeds; a
  paired bootstrap over documents (10,000 resamples within each slice, same documents for every arm, pooled bits over pooled
  bytes). For every arm-vs-baseline comparison the bootstrap averages per-document bits over the SHARED seeds only (the set
  the delta uses), so the interval is centred on the delta. A difference counts only if |delta| > the larger seed spread
  (max - min, the rule of Team 5's `compare_arms`) AND the 95% interval excludes 0.
- **Fit.** Per target, `bpb = alpha + sum_l beta_l ln w_l` over all runs. Targets: the 15 H1 slices and the H2 code-adjacent lane
  (heldout_v1 has no code-adjacent slice, so its bpb comes from the validation shards, pooled over its packs).
- **Objective** (written into `analysis.json`): the mean over six lanes of the predicted lane bpb (english, code, math, science =
  H1 slices; indic = mean of its 11 H1 slices; code-adjacent = H2), equal weights unless `weights/caps.yaml` gives `objective`.
- **Best mix.** The main answer holds every free lane to the range of weights actually tried, `[max(0.02, lowest tried), highest
  tried]`, and to the supply caps of `weights/caps.yaml` (math <= 0.20, english <= 0.70 for 100M-token runs; the train shards hold
  math 20.8M and english 70.7M tokens). The unconstrained minimiser (floor to cap) is printed second and labelled EXTRAPOLATED.
  Indic is fixed at 0.08.

The eight mixes (Indic fixed) vary five lane weights: alpha plus five betas = 6 parameters from 8 distinct mixes, so 2 degrees of
freedom are left for lack of fit. `analysis.json` reports, per target, the lack of fit as the between-mix residual against the
within-mix seed variance: `F = (SS_lack_of_fit / df_lof) / (SS_pure_error / df_pe)`, `df_lof = distinct mixes - parameters`,
`df_pe = runs - distinct mixes`, with its p value; it is "not testable" when df_lof <= 0 (`exactly_determined_or_less` is
`distinct mixes <= parameters`) or when no mix has two seeds. With 2 seeds x 8 mixes df_pe = 8. The result also lists, for every predicted mix, the lanes that
fall outside the range of weights actually tried.

## Files

| File | What |
|---|---|
| `common.py` | frozen tokenizer check (vocab, BOS, EOS), shard-v1 discovery (`open_shard` is Team 6's), hashes, git commit |
| `mixture.py` | the sampler (below), the mix-file reader and the per-document weight file (`--doc-weights`) |
| `model.py` | the proxy LM (segment-masked attention, chunked checkpointed loss, fp32 evaluation head) and the device self-test (`python model.py --selftest --device cuda`) |
| `train_proxy.py` | one training run; logs, weights and a run manifest |
| `eval_proxy.py` | metric_v1 scoring on heldout_v1 (H1) and on validation shards (H2) |
| `analyze.py` | many runs -> tables, deltas, bootstrap, fit, predicted best mix |
| `modal_app.py` | Modal app: probe, and train + eval for a list of (arm, seed) on a GPU, with a cost guard. Run on Modal (probe 29 Nov, 100M-token runs). |
| `../weights/*.yaml` | the eight mixes: B0, Cup, Mup, Sup, Aup, Eup, Cdn, E30C42 (Indic 0.08 in each); `caps.yaml` (floor, supply caps) |
| `reuse.py` | is a finished run on the Modal Volume the run asked for? (identity of code, config, mix, doc weights, shards, token budget, eval inputs; see "Re-using a finished run") |
| `tests/` | 187 tests, no network, no Modal; three read real files and skip without them (184 pass + 3 skipped): `D6_REAL_SHARDS=<the shards folder>` for the context-length test on real document lengths, `PROXY_TOKENIZER` for the heldout_v1 totals test, `D6_REAL_RUNS=<runs dir>` (the 16 real runs, `<arm>/s<seed>/run_manifest.json` + `eval/`) for the reuse check against them |

The weights of Mup, Aup and Eup, as listed in the plan, summed to 0.999; `english` is 0.453, 0.472 and 0.651 (listed:
0.452, 0.471, 0.65) so each sums to 1.0. Cdn (english .52, code .10, code-adjacent .08, math .12, science .10) and E30C42
(english .30, code .42, code-adjacent .05, math .08, science .07) are mixed arms: they move lanes the one-lane arms never move,
which is what lets the log-weight fit separate the lanes (code-adjacent, math and science are otherwise only ever moved up one at a time).

## Commands

```
cd teams/01-data-a/mix/proxy
PY=python        # the lab's venv python (needs torch, numpy, pandas, pyarrow, pyyaml, tokenizers; analyze.py and its tests also need scipy, and the tests need pytest)
export PROXY_TOKENIZER=<path to the frozen p1536 tokenizer.json>   # or pass --tokenizer; there is no machine-specific default

# tests
PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -p no:cacheprovider tests -q

# train one run (output must be outside the repo); add --doc-weights <file> for per-document weights (see "Per-document weights")
$PY train_proxy.py --weights ../weights/B0.yaml --shards <dir with train shards> --seed 1234 \
    --tokens 100000000 --device mps --out ~/d6-runs/B0/s1234 [--eval-every 500 --heldout <heldout_v1/data>]

# score it: H1 (heldout_v1, default path in the repo) and H2 (validation shards)
$PY eval_proxy.py --checkpoint ~/d6-runs/B0/s1234/model.pt --out ~/d6-runs/B0/s1234/eval --device mps \
    --val-shards <dir with validation shards>

# analyse all runs: <runs>/<arm>/s<seed>/{run_manifest.json, eval/h1_docs.csv, eval/h2_docs.csv.gz}
$PY analyze.py --runs-dir ~/d6-runs --baseline B0 --out ~/d6-runs/analysis        # caps: ../weights/caps.yaml (--no-caps, --caps other.yaml)
```

`caps.yaml` (all keys optional): `floor: 0.02`, `fixed: {indic: 0.08}`, `caps: {math: 0.20, english: 0.70}`, `objective: {english: 1, ...}`.

Modal (needs `modal setup` first; the probe and the 100M-token runs have been run this way). `modal_app.py` reads the GPU class from the environment variable `GPU_CLASS` (no GPU name is written in the file; every `modal run` below needs it, for example `GPU_CLASS=<class> modal run ...`, and the app stops with a message if it is unset). The cost guard needs three numbers and has no built-in value for any of them (no amount is written in the file): the hourly rate of the class (`--gpu-usd-h`, or the environment variable `GPU_USD_PER_HOUR`), the limit on the estimate (`--max-usd` or `MAX_USD`) and the limit on the worst case (`--max-worst-usd` or `MAX_WORST_USD`). If one is missing the guard stops and names it. Each function has a timeout (probe 20 min, a run 75 min), no retries, 4 CPUs
and at most 4 parallel containers (1 for the probe); jobs copy the shards from the Volume to the container's local disk first.

```
# 1. upload ONLY the shards folder of the run d6-sample33-noh3 and heldout_v1 (not the whole out/ tree, not model files)
modal run modal_app.py::upload --shards-dir <d6-sample33-noh3 pipeline run>/shards \
    --heldout-dir ../../../05-architecture/heldout_v1/data --tokenizer <path to the frozen p1536 tokenizer.json>

# 2. probe: device self-test (packed 3-segment row == 3 separate segments, bf16 autocast, max diff reported; SDPA backend),
#    300 steps of B0, H1 evaluation on the full heldout_v1 (totals asserted). A fresh folder /probe/<UTC stamp>-<id>/ each time.
#    Reports tok/s (`tokens_per_s`: compute only; `wall_tokens_per_s`: over the timed steps including batch fetch and logging, which the
#    cost guard uses), peak memory, step time, eval time. Set --timeout-min for step 3 from it (the guard prints 2 x estimated minutes + 5).
modal run modal_app.py::probe

# 3. the runs: 8 arms x seeds 1234,1235 x 100,000,000 tokens (16 jobs). First, (arm, seed) jobs whose run_manifest.json and eval outputs
#    are already on the Volume are dropped (and listed). The cost guard then counts only the remaining jobs: it reads the latest probe's
#    wall-clock tok/s from the Volume (an older probe without it is used with a warning; or --tok-s) and refuses if
#    n_jobs x (tokens / tok_s / 3600 + 0.05 h) x the hourly rate (--gpu-usd-h) is above --max-usd, or if the WORST case (every job running to its
#    --timeout-min) is above --max-worst-usd (all three from the flags or from GPU_USD_PER_HOUR, MAX_USD, MAX_WORST_USD; none has a default).
#    It prints a recommended --timeout-min (2 x estimated minutes per job + 5): with the default 75 min the worst case is far above the
#    estimate, so pass the recommendation.
#    Use --detach so the runs survive a closed terminal.
modal run --detach modal_app.py::main [--tok-s 150000 --max-usd <limit> --max-worst-usd <limit> --gpu-usd-h <rate per hour> --timeout-min 75 --max-containers 4 --dry-run]

#    With per-document weights (D5): upload the file once, then name it; every job in the call uses it and its runs are filed as <arm>+<file stem>-<sha8 of the file> (`upload_doc_weights` refuses to overwrite a different file of the same name unless `--force`):
modal run modal_app.py::upload_doc_weights --file ~/d5/drop_lowest_quartile.csv
modal run --detach modal_app.py::main --arms B0 --doc-weights drop_lowest_quartile.csv [--tok-s ... --max-usd ... --timeout-min ...]

# 4. fetch ONLY eval outputs and manifests (not model.pt, 370 MB each)
modal volume get g1-d6-proxy /runs/<arm>/s<seed>/eval ./runs/<arm>/s<seed>/eval
modal volume get g1-d6-proxy /runs/<arm>/s<seed>/run_manifest.json ./runs/<arm>/s<seed>/run_manifest.json
```

A failed job does not stop the others; `main` prints `FAILED <arm> seed <seed>: <error>` per failed job and exits 1.
Re-running `main` skips finished runs: a run counts as finished when its `run_manifest.json` AND its eval summaries (`eval/h1_summary.json`, and
`eval/h2_summary.json` unless `--no-h2`) are on the Volume, and only if it is the run that was asked for (next section).

### Re-using a finished run

A run folder is reused only if its recorded identity equals the identity of the run `main` would launch. `main` checks this locally and read-only, before the cost guard and
before any container starts (it already lists the run folders; it reads the manifest, the eval summaries, the shard manifests and `heldout_v1.jsonl` from the Volume). Compared (`reuse.py`):
(1) **code**: sha256 of `train_proxy.py`, `model.py`, `mixture.py`, `eval_proxy.py`, `common.py` and of the other-team files they import (Team 5's `week2/optim.py` and `__init__.py`, Team 6's
`dataio/loader.py`, `tokenizer.py`, `__init__.py`); `modal_app.py`, `analyze.py` and `reuse.py` only orchestrate, analyse or decide, so they are recorded (`code_files_sha256`) but may differ;
(2) **configuration**: seed, token budget and the steps it gives, seq_len, rows, micro_rows, device, autocast, head_chunk, model size, tokenizer sha256, optimizer config, gradient clip, torch release;
(3) **mix and weights**: sha256 of the mix yaml, its resolved lane weights, `exclude_packs`, sha256 of the Indic split csv, and sha256 of the `--doc-weights` file (or none);
(4) **shards**: the sha256 of every train shard-v1 manifest (it carries the payload's own hash), their count and one hash of the set;
(5) **eval inputs**: sha256 of `heldout_v1.jsonl`, and the validation shard set (count and set hash), and the eval summaries must be of this manifest's model (`checkpoint_sha256` = `model_sha256`).
Anything that differs, or that the old manifest does not record, makes `main` print `REFUSED <arm> s<seed>` with each key, old and new value (hashes cut to 12 characters) and exit 1; nothing is
launched (also for the other jobs of the call), and nothing on the Volume is overwritten or deleted: use another arm or `--doc-weights` name, or move the old folder away yourself. A folder with a
manifest but no finished evaluation is checked the same way (training identity only) and then run again as before; a folder without a manifest just runs.

What the 16 original manifests do not record: the H2 validation shard list (only its count, 33), the sha256 of an Indic split csv, and `mix_name`/`doc_weights` (written since C2). A key missing in an old
manifest is a difference, except `doc_weights` and the Indic split csv when the new request has none (the old code could not take a doc-weights file, and none of the eight mixes has an Indic split:
the yaml hash is compared as well). So the H2 shard list of an old run always counts as a difference; runs made with this code record it (`val_shard_set_sha256`, `val_shard_manifests_sha256` in
`h2_summary.json`) and the Indic split sha256 (`indic_split_sha256` in the manifest). The check cannot hash `model.pt` on the Volume (370 MB each); it ties the eval summaries to the manifest's `model_sha256`.
If the Volume cannot be listed (any error other than "not found"), `main` stops: an unreadable Volume is never taken for an empty folder.
Not compared yet: `heldout_v1_sources.jsonl` (it assigns H1's slices; only `heldout_v1.jsonl` is hashed), eval settings that `modal_app.py` could pass to `eval_proxy.py` (`--max-batch-tokens`, the eval autocast; `max_docs_per_pack` is recorded), and the versions of the image's unpinned packages (numpy, pandas, pyarrow, tokenizers). `indic_split_sha256` is written after training, not when the mix is loaded; no mix sets an Indic split today.

## The sampler (`mixture.py`)

Documents are not split across lanes. Indic is exactly 8% of every batch; the other five lanes use fixed-offset pieces and
quota debt. How a batch of 16 x 1,024 target tokens is made:

1. **Pieces.** Every document (its tokens + EOS, as stored) is split into pieces at fixed offsets from its start: tokens
   [0, 1024), [1024, 2048), ... The offsets depend only on the document, never on the mix. A document's first piece is preceded
   by BOS, a later piece by the document's previous token (metric_v1's window convention). Documents of fewer than 2 tokens are skipped.
2. **Quota debt (code, code-adjacent, english, math, science).** After step t a lane's cumulative target is weight x 16,384 x t. The lane takes
   whole pieces while the tokens it has taken are below that target; the overshoot (less than one piece) carries over. Nothing is
   cut to meet a quota, so a lane's training context length does not depend on its weight. (The first version cut documents at
   the lane quota and the cut tail restarted with one token of context: mean visible context of code-adjacent was 181 tokens at
   weight 0.034 and 287 at 0.10, a confound between "more weight" and "longer context".)
3. **Indic: exact quota.** Indic keeps a per-batch quota, floor of the cumulative target: 1,310 or 1,311 of 16,384 tokens in every batch
   (TSAI's ruling: 8% of every batch). A document that does not fit is cut at the quota and its tail opens the next quota with one
   token of context. Indic's weight is 0.08 in every arm, so this affects every arm equally. The other five lanes fill the remaining 15,073 or 15,074 tokens.
4. **Pack and document.** A lane picks the pack for its next document by deficit scheduling (pack shares follow their train token
   counts; Indic: the optional split csv, `pack,weight` or Data B's `indic_share_v1.csv`, else token counts). **If an Indic split csv
   omits an Indic pack that is in the shards and not in `exclude_packs`, the sampler raises** (list it with weight 0 to leave it out).
   A pack walks its documents in a seeded permutation (without replacement); an exhausted pack starts a new epoch with a new
   permutation. The order inside a pack depends only on (seed, pack, epoch), not on the mix, so arms with the same seed see the same documents in the same order.
5. **Per-document weights (optional).** See the next section. Without `--doc-weights` none of this applies and the stream is unchanged.
6. **Batch.** The five piece-lanes give their taken-but-undelivered pieces to the batch, the lane with the largest delivery debt first, until they
   hold the batch's remaining tokens; these picks are shuffled (seeded) together with Indic's segments and cut at the batch size, so the straddling piece
   is cut (its tail goes back to its lane, the picks after it go back whole). A cut at a random position falls on a lane in
   proportion to its tokens, so it does not favour a lane. Pieces are laid end to end in rows; a piece that crosses a row boundary is cut there
   too (the part in the next row starts with one token of context, as in plain packing). No padding: every position is a target.
7. **Inputs** are the targets shifted right inside a segment; the first input is BOS for a document start or the previous token of
   the document for a continuation. Attention is causal and only inside a segment (`seg` ids), so nothing crosses a document boundary.

**What is exact.** Indic: every batch within one token, the run total exact. The five other lanes: the tokens *taken* are within one
piece (at most 1,024 tokens) above the cumulative target at every step; the tokens *delivered* to batches follow it more loosely. There is
no proven bound on the delivery deviation; what was measured on the real D6 shards in full-length runs (about 6,100 steps of 16 x 1,024 = 100M tokens, seed 1234,
all 8 mixes): the cumulative deviation reaches about 1.5 pieces (largest 1.49 pieces = about 1,527 tokens, Aup, english; the other mixes 1.33 to 1.42), and a
single batch can be off a lane's share by up to about 2.04 pieces (Eup, code; the other mixes 1.82 to 1.93). The long-run share is exact: every lane's
delivered share is within 1e-5 of its weight over a full run (largest error 7.7e-6). Only the cumulative share is exact: a small lane (0.034 x 16,384 = 557 tokens a batch)
has batch shares that wander by about a piece. Cutting at a lane-independent random position costs this: an earlier variant that cut the
piece of the lane with the largest debt kept the deviation under 0.7 pieces but gave the small lanes about 5% shorter contexts.

**Context independence, measured.** Mean visible context per target token (positions attended, itself included) per lane at
weight 0.034 / 0.05 / 0.10, B0-like mixes on the real D6 shards: code-adjacent 278 / 275 / 283 tokens. A test (`test_context_length_does_not_depend_on_the_lane_weight`)
checks < 3% between 0.034 and 0.10 with all lanes given the same document-length distribution, once with a fixed
synthetic lognormal (mu 5.99, sigma 1.25, the fit to the real pooled lengths) and once with lengths sampled from the real shards' `idx.npy` offsets (skipped if the real shards are not on the machine).

`composition.jsonl` has, per step: tokens per lane and per pack, `docs_started`, `pack_epochs` (the epoch each pack is in),
segments per lane, `lane_seg_mean_len` (mean segment length per lane after the row cuts), `lane_mean_ctx` (mean visible context per target token per lane) and
`ready_tokens` (taken, not yet delivered). `sampler_summary.json`: epochs per pack, tokens taken and delivered per lane.

## Per-document weights (`--doc-weights`, for the D5 quality classifier)

A file with one weight per document lets a data arm thin the corpus without changing the mix. For D5: score the train documents, write
`doc_id,weight` (csv, or a parquet with those two columns; extra columns are ignored), and pass it to `train_proxy.py`:

```
doc_id,weight
80546e3dbbeb43c8,0        # drop
3312178bdacbfc4c,0.5      # keep with probability 0.5 in each epoch of its pack
9361caa653fa4717,1        # keep (same as not listing the document)
```

```
$PY train_proxy.py --weights ../weights/B0.yaml --shards <train shards, with their .docs.parquet> --seed 1234 --tokens 100000000 \
    --device mps --out ~/d6-runs/B0+d5-<sha8>/s1234 --doc-weights ~/d5/drop_lowest_quartile.csv      # [--allow-unmatched-doc-ids]
```

`doc_id` is the `doc_id` column of each shard's `<shard>.docs.parquet` (row j is document j of `idx.npy`; the sampler checks the row count and
`n_tokens` against `idx.npy` and refuses a shard that does not line up). The ids are unique over the real D6 train shards (1,012,619 documents).
The train `.docs.parquet` files must be beside the shards (`modal_app.py` stages them when `--doc-weights` is given).

- **Weight 0** drops the document. **0 < w < 1** keeps it with probability w in each epoch of its pack: the decision is a seeded hash of
  (seed, doc_id, epoch) (blake2b of the id, then a splitmix64 mix with a blake2b of seed and epoch, compared with w). It depends on
  nothing else, so the two seeds apply the same rule, the same arm is reproducible, and the decision does not depend on the mix or on the
  other documents. **w = 1, or a document missing from the file, keeps it.** **w > 1 is refused** (no upweighting). A negative or non-numeric
  weight, a repeated doc_id, an empty file and a missing column are refused too.
- **The walk is the one without the file.** The pack's seeded permutation (seed, pack, epoch) is unchanged; dropped documents are skipped in
  it, so the kept documents keep their relative order. A file of all ones, or a file whose ids match nothing (at any weight, with `--allow-unmatched-doc-ids`), gives a byte-identical
  stream to no file (tests check both, and the stream recorded before this option existed).
- **Lane shares stay those of the mix file.** The lane draws from what is left. Inside a lane, pack shares follow each pack's tokens after the
  expected removals (token count minus the sum of (1 - w) x length), so one pack is not run through faster than its neighbours; Indic with a split csv keeps the csv.
- **Unmatched ids.** If more than 1% of the ids in the file match no document of the train shards in use (another split, another shard set, a
  wrong file), the run refuses and prints the count. `--allow-unmatched-doc-ids` overrides. A pack whose every document is dropped is refused (so a lane can never be left with nothing to draw from: that
  check is the pack's). A pack whose weights are so small that an epoch keeps no document goes on to the next epoch, up to 1,000 empty epochs in a row, then the run is refused naming the pack.
- **What it logs.** At the start, per lane and per pack: the number of documents dropped, fractional and kept; the tokens before the weights and the
  tokens available after them (the expected value, the sum of w x length; and what epoch 0 actually holds); and the tokens the lane is asked for
  (its share x the run's tokens). Where the tokens available are fewer than the tokens asked for, the line ends in `REPEATS`: the run will pass over
  those documents more than once. A warning says whether the file causes the repeat or it would happen without the file. Packs the file does not touch are only counted.
  The same table is in `run_manifest.json` (`doc_weights`: path, sha256, row counts, unmatched ids, report) and `sampler_summary.json`.
- **Arm name.** A run with a file is the arm `<mix>+<file stem>-<first 8 hex of the file's sha256>` in the manifest (and in the Modal run folder and its
  "already complete" check), so a changed file under the same name is another arm and its old results are never reused; `mix_name` keeps the mix.
  `analyze.py` compares such an arm with the baseline (delta paired by seed, bootstrap, verdict) but keeps it OUT of the log-weight fit, the best mix and
  the tried weight ranges: it carries its mix's lane weights, so it would otherwise count as extra seeds of that mix. The runs left out are printed and
  listed in `analysis.json` (`excluded_from_fit`); the "fit is not meaningful" warning counts distinct mixes, not arms. On Modal, `upload_doc_weights` refuses to
  overwrite a file of the same name whose content differs (rename the new file, or `--force`).
- **A D5 arm also shifts pack shares inside a lane.** Pack targets follow the tokens left after the removals, so thinning one pack lowers its share of its
  lane (halving `code-python` moved its share of the code lane from 0.169 to 0.132). A D5 delta against B0 is therefore the quality filtering plus that shift.
- **Repeats matter.** English is asked for 0.5 x 100M = 50M tokens of the 70.7M in the train shards, so a D5 arm that drops more than about
  29% of the English tokens (about 20.7M) makes the run pass over English more than once, which B0 does not. Compare against that, or lower the English weight in the arm.

Measured on the real D6 shards (a synthetic file that drops a random 30% of the 71,190 `en-fineweb-edu` documents: 21,357 dropped, 49,833 kept; the seed of that
file was not recorded, so its token counts, about 29% of the English tokens removed, are not quoted as exact): English holds 70,681,393 tokens before the file;
a 100M-token run (6,103 steps = 99,991,552 tokens) asks English for 49,995,776 tokens, which is more than is left,
so the log says `lane english would REPEAT ... about 1.0 passes (the file causes this repeat)`. A 5-step local-GPU run with this file trained normally
(loss 11.90 -> 11.13) and wrote the manifest. No file, 30 steps on the real shards: byte-identical batches to the code before this option.

## Outputs of a run

`metrics.jsonl` (step, loss, lr, tokens/s, optimizer share of step time, peak memory), `composition.jsonl`, `model.pt`,
`run_manifest.json` (git commit and dirtiness, args, `doc_weights` (path, sha256, counts, report) when `--doc-weights` is given, weights-file sha256, **sha256 of every `proxy/*.py`** and of the other-team files it imports (`teams/05-architecture/harness/week2/__init__.py` and `optim.py`, every `teams/06-performance/dataio/*.py`) (`code_files_sha256`; the code is uncommitted), sha256 of every shard manifest, tokenizer sha, torch version,
device), `sampler_summary.json`, `eval/` (`h1_docs.csv`: doc id, slice, bits, bytes, tokens, no text; `h1_summary.json`;
`h2_docs.csv.gz`; `h2_summary.json`).

## Smoke run (real D6 shards, one local GPU, torch 2.15.0)

B0, seed 1234, 60 steps (983,040 tokens) on the real shards of `d6-sample33-noh3` (all 33 packs, translated sangraha-s inside the Indic
lane), outputs in a folder outside the repo. Loss 11.90 at step 1 to 8.08 at step 60; **4,244 tokens/s** (mean of steps 21-60), 18.6 GB peak (the driver's allocation).
Lane shares of the run: english 0.5003, code 0.2196, code-adjacent 0.0498, math 0.0804, science 0.0698, indic 0.0800; Indic was 1,310 or 1,311 tokens in every batch.
Mean visible context per target token: code 304, code-adjacent 269, english 288, indic 247, math 327, science 363; mean segment length 346 (indic) to 563 (science).
Scoring that checkpoint: H1 (heldout_v1) pooled bpb 2.0290, the metric_v1 totals matched (549,042 tokens, 3,775,551 bytes); H2 on the real validation shards,
`--h2-max-docs-per-pack 20`, pooled bpb 2.1233 over 33 shards; `analyze.py` on that one run writes its tables and warns that one arm gives no delta and no meaningful fit.
A local-GPU speed says nothing about a cloud GPU: use `modal_app.py::probe`.

## Limits

- No checkpoint resume: a killed run starts again (same seed, same result).
- Peak memory on the local GPU is the driver's allocation, not an exact peak.
- `eval_proxy.py --h2-max-docs-per-pack 100` on all 33 real validation packs did not finish in 20 minutes on the local GPU (20 docs per pack: under 2 minutes); on a GPU this is not expected to matter.
- H2 bootstrap over very large validation shards is slow (`--no-h2-bootstrap`, or `--h2-max-docs-per-pack` in `eval_proxy.py`).
