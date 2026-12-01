Sourav Dhar · GitHub @sourav-dhar · Team 12 rotation (G12 lead item 8)

# Inkling 2 Mini's DSpark draft on a Mac: speed at 3 and 7 drafted tokens, and a near-tie check

**An early measurement on a public model: a proxy, not a production claim.** Our model has no DSpark drafter and no
checkpoint with an MTP head (dry run 2: `mtp: false`), so nothing here measures our model or recommends a design for it. It
is a follow-up to [`../README.md`](../README.md) (a small draft model and n-gram drafting on Llama targets) and
[`../mtp_heads/`](../mtp_heads/README.md). The loss-per-loop-pass side of the same model (Part A) is in a separate pull
request for Team 5, `teams/05-architecture/lab5/looped/inkling2_mini/`.

## In one minute

Apple M6 32 GB, llama.cpp aa631e0 `llama-server`, Metal, greedy, 20 prompts, up to 192 new tokens, one request at a time.
Three rounds with the mode order rotated (a counterbalanced rerun, 1 Dec); the setup is under every table.

- **At 3 drafted tokens (llama.cpp's default) generation is 1.25 times faster** (19.54 to 24.49 tokens per second; 95%
  interval 1.17 to 1.35; rounds 1.26, 1.23, 1.27). 50.7% of drafted tokens are accepted, and each verify step produces 2.52
  tokens.
- **At 7 drafted tokens there is no speed-up: 1.01 times** (interval 0.91 to 1.13, which includes 1; rounds 1.02, 1.04,
  0.97). Chat prompts are slower than the model alone (0.88), reasoning prompts faster (1.24). Acceptance falls to 28.3%,
  and the tokens per verify step rise only to 2.97.
- **The first run (fixed order: alone, then 3, then 7) said 1.27 and 1.05.** The rerun is 0.02 and 0.04 lower, inside the
  old intervals, so the order moved the numbers a little and did not make the result. The rerun replaces them.
- **Order check:** the first launch of a round ran 1.9% slower than its mode's mean, and that came from the DSpark launches
  (the model alone was flat across positions, 19.62, 19.53, 19.48). Each mode runs once in every position, so this
  cancels in the speed-up.
- **The text equals the model alone's on 18 of 20 prompts at 3 drafted tokens and 17 of 20 at 7, the same prompts in all
  three rounds.** The two prompts that differ at 3 drafted split at near-ties between the top two tokens (D1, below). That is
  consistent with lossless up to numerics, not proved.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/step-dark.svg">
    <img alt="One speculative step: DSpark drafts 3 tokens, the target model checks them in one forward pass, the accepted drafts are kept and the target adds its own token at the first mismatch; measured 2.52 tokens per target pass at 3 drafted" src="figures/step-light.svg" width="880">
  </picture>
</p>

One step of speculative decoding. The highlight loops over the kept tokens (it stops under reduced motion); the numbers come
from the rerun.

## A3: speed per mode, counterbalanced

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/speedup-dark.svg">
    <img alt="Speed-up against the model alone with 95% intervals: 1.25 at 3 drafted and 1.01 at 7 drafted when the order is rotated, against 1.27 and 1.05 in the fixed-order run, and the three rounds of the rerun" src="figures/speedup-light.svg" width="880">
  </picture>
</p>

The speed-up at 3 drafted survives the rotation; at 7 drafted the interval holds 1 both times.

Setup: 3 rounds, each with one `llama-server` launch per mode, the launch order rotated (round 1: alone, 3, 7; round 2: 3,
7, alone; round 3: 7, alone, 3), so each mode runs once in each position. In each launch, one untimed warm-up request (a
prompt that is not one of the 20), then the 20 prompts. The prompt order is a seeded shuffle per round (seed 20261201 plus
the round number, stored in the results file), the same for the three modes of a round. Speed is total generated tokens over
total decode time (the server's `predicted_ms`). The speed-up is a mode's speed pooled over the three rounds over the alone
speed pooled over the same rounds; the interval is a paired bootstrap that draws 20 prompts and 3 rounds with replacement
(10,000 resamples, seed 1), the same cells for every mode, so it includes run-to-run variation and not only the choice of
prompts. Measured; `results/a3_counterbalanced.json`, `results/a3_counterbalanced_stats.json`.

| mode (3 rounds) | tokens per second, pooled | speed-up [95% interval] | per round | chat | reason | wall-clock ratio | drafted / accepted | accepted per drafted | tokens per verify step | same text as alone, per round |
|---|---|---|---|---|---|---|---|---|---|---|
| model alone | 19.54 | 1 | 1 | 1 | 1 | 1 | | | 1 | 20, 20, 20 |
| DSpark, 3 drafted (default) | 24.49 | 1.25 [1.17, 1.35] | 1.26, 1.23, 1.27 | 1.15 | 1.41 | 1.23 | 11,628 / 5,895 | 50.7% | 2.52 | 18, 18, 18 |
| DSpark, 7 drafted | 19.74 | 1.01 [0.91, 1.13] | 1.02, 1.04, 0.97 | 0.88 | 1.24 | 1.01 | 22,881 / 6,480 | 28.3% | 2.97 | 17, 17, 17 |

The drafted and accepted counts are three times the first run's (3,876 / 1,965 and 7,627 / 2,160) and the text hashes are
identical to the first run's, so greedy decoding repeated exactly and only the timing varies between rounds. Tokens per
verify step is 1 plus accepted drafts per step, from the server's own `mean len` line per request. The speed-up on only the
prompts whose text equals the alone run's is 1.26 (3 drafted) and 1.04 (7 drafted).

### Does the position in the round matter?

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/position-dark.svg">
    <img alt="Each launch's speed relative to the mean of its mode, by position in the round and by round: the first launch of a round ran 1.9% slower than the mean, mostly in the DSpark launches" src="figures/position-light.svg" width="880">
  </picture>
</p>

The first launch of a round was the slowest, by about 2%, and the model alone did not show it.

Setup: the same nine launches; each launch's speed divided by the mean of its mode's three launches, then the mean over the
three modes by position (and by round). Mean speed by position 1, 2, 3: 0.981, 1.010, 1.008; 3rd over 1st 1.028 (prompt
bootstrap 1.011 to 1.044). By round: 1.009, 1.001, 0.991; round 3 over round 1 0.982 (0.972 to 0.993). The two DSpark
launches that ran first in a round were 2.0% (3 drafted) and 4.1% (7 drafted) below their own means, the alone launches
within 0.4%. Each mode and position is one launch, so position and round cannot be told apart, and the interval does not
include run-to-run noise. Absolute speeds were about 11% higher than in the first run (19.54 against 17.62 alone), so
compare the ratios across the two runs, not the tokens per second.

## D1: is the speculative text the model's own, up to numerics?

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/neartie-dark.svg">
    <img alt="The top-2 gap at the two first differing tokens, 0.0055 and 0.014 nats for chat-02 and 0.011 and 0.0039 for chat-07, against the distribution of the gap over all 3,276 positions of the model alone: median 5.4, first percentile 0.048" src="figures/neartie-light.svg" width="880">
  </picture>
</p>

Where DSpark's text differs from the model alone's, the top two tokens were nearly tied in both paths.

Setup: the same 20 prompts, request and server flags as the first A3 run, plus `logprobs: true, top_logprobs: 2` (the top-2
log-probabilities, which are log-softmax of the target's logits, so a log-probability gap equals a logit gap); three
separate launches: the model alone twice and DSpark at 3 drafted, one run each (on battery power, 63%, which greedy
decoding does not depend on). Raw ids and text stay on the machine; `results/d1_dspark_divergence.json` has numbers and
hashes only. D1 predates the rerun and was not repeated.

- **The model alone is exactly repeatable:** two alone runs have identical token ids on 20 of 20 prompts and bit-for-bit equal
  top-2 log-probabilities at every position. The three alone launches of the rerun also reproduce the same text.
- **DSpark at 3 drafted differs on 2 of 20 prompts** (`chat-02`, `chat-07`, against both alone runs):

| prompt | first differing token (0-based, reasoning included) | gap in the alone run | gap in DSpark's verification | positions with a smaller gap, of 3,276 alone / 3,284 DSpark |
|---|---|---|---|---|
| chat-02 | 154 | 0.0055 nats | 0.014 nats | 3 / 12 |
| chat-07 | 130 | 0.011 nats | 0.0039 nats | 9 / 1 |

  In each path the token it chose was its own top-1 and the other path's token was its top-2. Over all positions of the alone
  run the gap has median 5.4 nats, 10th percentile 0.51, 1st percentile 0.048; 2.2% of positions are below 0.1 nats.
- **The two paths do not compute identical numbers:** on the shared prefix, the chosen token's log-probability differs by up
  to 0.048 nats on these two prompts (0.13 over all 20), more than the split gaps. That fits a numerical difference between a
  one-token step and a batched verify step flipping a near-tie; I did not test that cause directly. Unsloth's page for the
  draft says greedy output with a drafter is not guaranteed bit-identical for this reason.
- **By design it should be lossless:** reading the llama.cpp source at aa631e0 (not tested here), at temperature 0 a drafted
  token is accepted only if it equals the target's greedy token (`common/sampling.cpp`, around lines 698 to 730), and the
  recurrent state is rolled back through `n_rs_seq` snapshots (`common/common.h`, around lines 418 to 429).
- **Limits:** D1 checked the 3-drafted mode only; the third difference at 7 drafted, `chat-03`, was not examined; after a
  split the texts diverge, so nothing is said about later tokens. "Consistent with lossless up to numerics" is the claim,
  not "lossless".

## Setup

- **Target:** `Inkling-2-Mini-IQ4_NL.gguf` (`ggml-org/Inkling-2-Mini-GGUF` @ `0bdc5806`, sha256 `cbdf3fa9...`), a looped
  mixture-of-experts model: 24 layers, layers 6 to 17 run 3 times per token. **Draft:** `dspark-Inkling-2-Mini-Q8_0.gguf`
  (`unsloth/Inkling-2-Mini-GGUF` @ `8078d149`, 503,889,952 bytes, sha256 `3da00cf7...`): architecture `dflash`, 3 layers,
  block size 8, no confidence head (`results/meta_dspark.json`). Both sha256 are in `results/files.json`.
- **Server:** llama.cpp aa631e031e8043809cc9e79ad0a1488dcd80c4db (https://github.com/ggml-org/llama.cpp, clean tree, Metal),
  `llama-server -m <target> --offline -ngl 99 -c 4096 -fa on --jinja --parallel 1 --no-warmup -t 8`, and for the draft modes
  `-md <draft> --spec-type draft-dspark`, with `--spec-draft-n-max 7` for the 7 mode and no such flag for the default mode
  (3 in this build; Unsloth's page, https://huggingface.co/unsloth/Inkling-2-Mini-GGUF at `8078d149`, says the value is
  clamped to 7). `--offline` was passed so no sidecar could be downloaded.
- **Prompts (20):** the first 10 `chat` and first 10 `reason` rows of `serving/prompts_v1.jsonl` (sha256 `1a7ab0dd...`),
  English only, through `/v1/chat/completions` with the model's own chat template. The `effort` field of those rows is for
  another model's template and was not passed, so Inkling's template runs at its default thinking effort and most of the 192
  tokens are reasoning; tokens are counted from `usage.completion_tokens`. Temperature 0, seed 1, prompt cache off.
- **Machine:** Apple M6, 32 GB, on AC power for the rerun (47% before, 64% after, charging), `caffeinate -i -s`, no other
  heavy Metal job (the rerun took 28 minutes, 1 Dec 01:36 to 02:04 IST). The first run was on 30 Nov, also on AC.

## Limits

- Our own model: nothing of ours was measured; what a draft would cost or gain there is unknown.
- 3 is not shown to be the best drafted length (2, 4, 5 and 6 were not run; Unsloth's page says its own app uses 2 for this
  model, which I did not test).
- One machine, 20 English prompts (mostly chain of thought, at most 192 tokens), temperature 0, batch 1, one quant of the
  target (IQ4_NL), 4,096 tokens of context. The draft's memory was not measured.
- Three rounds is a small sample of run-to-run variation; each mode-position pair is a single launch.
- D1 covers the 3-drafted mode and was not repeated after the rerun; the cause of the text differences is not tested.

## The DSpark file: where it comes from, and licences

The draft is not Team 12's and not ours. Unsloth's `dspark/README.md` in `unsloth/Inkling-2-Mini-GGUF` says the drafters
are "converted from Inkling 2 Mini's own 3-layer block drafter (`mtp.safetensors`, block size 8)", i.e. the drafter in the
original Thinking Machines checkpoint, converted to GGUF by Unsloth. The string `Src_B35740` in the file's `general.name`
is a name inside the file, not an author. Licences: `thinkingmachines/Inkling-2-Mini` is Apache-2.0; the Unsloth repository
is tagged `apache-2.0`; the ggml-org page of the target declares no licence of its own. The prompts are Team 12's own
`prompts_v1.jsonl`. The model files are not in this folder and nothing is redistributed.

## Files and rerun

| file | what |
|:--|:--|
| [`run_a3_counterbalanced.py`](run_a3_counterbalanced.py) | the counterbalanced A3: 9 launches (3 rounds, rotated order), a warm-up and 20 prompts each; numbers and hashes only |
| [`a3_counterbalanced_stats.py`](a3_counterbalanced_stats.py) | speed-ups, the paired bootstrap over prompts and rounds, per-round values, the position and round effects, acceptance, same-text counts |
| [`figures/make_figures.py`](figures/make_figures.py) | the four figures (light and dark SVG) and `figures/values.json`, from the results files; uses the house `svgkit.py` |
| [`run_a3.py`](run_a3.py), [`a3_stats.py`](a3_stats.py) | the first, fixed-order A3 and its statistics |
| [`run_d1_chat.py`](run_d1_chat.py), [`analyze_d1.py`](analyze_d1.py) | D1: raw capture (local, never committed) and its numbers |
| [`dump_gguf_meta.py`](dump_gguf_meta.py) | GGUF header keys as JSON (used for `results/meta_dspark.json`) |
| [`test_inkling_dspark.py`](test_inkling_dspark.py), [`test_counterbalanced.py`](test_counterbalanced.py), [`test_figures.py`](test_figures.py) | CPU tests: both statistics scripts reproduce the committed numbers (floats compared with a tolerance), the design is a Latin square, synthetic launches give known speed-ups and position effects, the figures parse, rebuild byte for byte and carry the numbers of the results |
| `results/a3_counterbalanced.json`, `a3_counterbalanced_stats.json` | the rerun: per launch and prompt, speed, drafted and accepted tokens, `mean len`, wall time, `text_sha256`; and its statistics |
| `results/a3_dspark_fixed_order.json`, `a3_stats.json` | the first run (alone, 3, 7 in that order, one launch each) and its statistics |
| `results/d1_dspark_divergence.json`, `files.json`, `meta_dspark.json`, `environment.json` | D1 numbers; pinned files; the draft's GGUF keys; machine and build |

<details>
<summary><b>Rerun</b> (from the repository root; <code>$B</code> = llama.cpp aa631e0's <code>build/bin</code>)</summary>
<br>

```
D=teams/12-quantization/serving/speculative/inkling_dspark
caffeinate -i -s python $D/run_a3_counterbalanced.py --llama $B --model <Inkling-2-Mini-IQ4_NL.gguf> \
    --draft <dspark-Inkling-2-Mini-Q8_0.gguf> --out /tmp/a3_counterbalanced.json --logdir /tmp/a3cb_logs   # about 30 min of Metal
python $D/a3_counterbalanced_stats.py --a3 /tmp/a3_counterbalanced.json --fixed $D/results/a3_dspark_fixed_order.json \
    --out /tmp/a3_counterbalanced_stats.json
python $D/figures/make_figures.py            # needs fonttools==4.68.0 and brotli==1.2.1 for byte-identical SVGs
python -m pytest $D -q
```

The first run: `run_a3.py` (same flags, `--out`, `--logdir`) then `a3_stats.py --a3 ... --logs ... --out ...`; D1:
`run_d1_chat.py` then `analyze_d1.py`. A new run will differ in the speeds (and may differ in which prompts split); the
committed results are the 30 Nov and 1 Dec runs. Speed runs need a quiet machine.
</details>
