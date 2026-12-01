# Speculative decoding on a laptop (G12 lead item 8, with Team 6)

Lead item 8: *a draft head or small draft model for faster generation*. Team 6's lead item 7 asks for the same with a
multi-token-prediction (MTP) head. Dry run 2 was trained without one (`teams/05-architecture/configs/arms/t2.yaml`:
`mtp: false`), so this folder measures what a laptop gets today from the two kinds of speculation llama.cpp b11669 can
run without changing the model: a **small draft model** of the same family, and **n-gram drafting** from the text
already in the context. The memory part of lead item 8 (8k, 32k and 128k context) is in
[`../kv_cache/llamacpp/`](../kv_cache/llamacpp/README.md).

A draft that ships with a public model, Inkling 2 Mini's DSpark block drafter (1.25× at 3 drafted tokens, no speed-up at 7: 1.01×,
counterbalanced rerun; proxy results), is measured in [`inkling_dspark/`](inkling_dspark/README.md).

**In one minute** (Apple M6 32 GB, llama.cpp b11669 llama-server, Metal, greedy, 30 prompts)

- **On Llama-3.1-8B at Q8_0, a 1B draft makes generation 2.3 times faster.** It generates 18.2 tokens per second alone
  and 42.6 with Llama-3.2-1B-Instruct at Q4_0 drafting 8 tokens at a time (59% of drafted tokens accepted): 2.78× on code
  edits, 2.75× on reasoning answers, 1.68× on chat. Counting prompt time too, it is 17.7 against 39.3 tokens per second
  (2.22×).
- **The gain shrinks as the target gets cheaper.** On the same 8B at Q4_K_M (27.7 tokens per second alone) the best
  draft gives 1.22×, and on Llama-3.2-3B at Q8_0 (42.0 alone) 1.43×. On chat prompts a draft can make it slower (0.76 to
  0.87× with 8-token drafts, 0.53× with 16). Drafting 16 tokens at a time is slower than the 3B alone (0.82×); 4 beats 8 there (1.20× against 1.14×).
  Checking 9 tokens at once costs 1.8 single-token steps on the 8B Q4_K_M, against 1.2 on the 8B Q8_0 and the 3B
  (section 3), which fits the smaller gain there.
- **Which draft is best depends on the target.** The Q4_0 draft beats the Q8_0 draft on the 8B Q8_0 (2.34× against
  2.03×) and on the 3B (1.43× against 1.14×), but not on the 8B Q4_K_M (1.09× against 1.22×), although its acceptance is
  similar everywhere (58 to 59% against 63%). A draft step takes 6.0 ms (Q4_0) or 9.3 ms (Q8_0), against 33.2 ms for
  one token of the 8B Q4_K_M (section 3), so the faster draft step does not explain it; the cause is still not shown.
- **A draft costs 1.1 GiB (Q4_0) or 1.6 GiB (Q8_0) at 8k context**, the same on every target (its weights, its own
  cache and compute buffers), so the 8B at Q8_0 with the Q4_0 draft needs 10.2 GiB in all, and the 8B at Q4_K_M with it
  6.8 GiB.
- **N-gram drafting needs no second model and helps where the answer copies the prompt.** `ngram-simple` gives 1.67×
  on code edits on the 3B and changes nothing on chat or reasoning (0.99 to 1.00×); `ngram-mod` gives 1.34 to 1.37× on
  code edits.
- **Speculative decoding changed the greedy output on some prompts, and the target alone varies between days.** It
  should return the target's own greedy text. A second base run on 29 Nov gives the same text as the 28 Nov one on
  25 (3B), 27 (8B Q8_0) and 27 (8B Q4_K_M) of 30 prompts, and on the 3B and the 8B Q8_0 the 28 Nov modes match the 28
  Nov base better (section 3). But some mismatches are systematic: on the 8B Q4_K_M both drafts give the same other text on 5 prompts, 4 of them
  prompts where the two base runs agree, and on the 3B three modes (the Q8_0 draft at 4 and 16, and the draft-free
  `ngram-mod`) give the same other text on one code edit where both base runs agree. So speculative decoding does
  change the greedy output there: on 4 of 30 prompts on the 8B Q4_K_M (5 counting `chat-08`, where the target alone
  also varies) and 1 of 30 on the 3B. I think the multi-token verification step flips
  near-tied tokens; the cause is not checked (only hashes of the outputs are kept).

## Setup

- llama.cpp b11669 (commit 620d222) `llama-server`, Metal, Apple M6 32 GB; one request at a time (`-np 1`), greedy
  (temperature 0, seed 0), up to 192 generated tokens, prompt cache off, flash attention on, 8,192-token context.
- Targets: Llama-3.2-3B-Instruct (`unsloth/Llama-3.2-3B-Instruct` @ 006f5dcd) and Llama-3.1-8B-Instruct
  (`unsloth/Llama-3.1-8B-Instruct` @ 4699cc75); draft: Llama-3.2-1B-Instruct (`unsloth/Llama-3.2-1B-Instruct` @
  5a8abab4), all the same tokenizer. The revisions are those in each download's Hugging Face metadata; converted with
  b11669's `convert_hf_to_gguf.py` and quantized with b11669's `llama-quantize` (sha256 of every GGUF in the results).
- Prompts (30): the first 10 chat and 10 reason rows of Team 12's `serving/prompts_v1.jsonl`, and 10 code-edit rows
  ("add a docstring to every function, return the whole code"; 760 to 2,097 characters of code) whose code is from the
  train split of the cleaned
  tokenizer sample v0 (`spec_bench.py make-prompts --per-category 10`, sha256 88dc8c33...). The code text stays on the
  machine; the results hold numbers only.
- Speed: the server reports `predicted_per_second` per prompt (generation only; it times the tokens after the first);
  per mode and category, total tokens / the sum of tokens / `predicted_per_second`. `wall_s` (with prompt time) is
  also recorded.
  Acceptance is `draft_n_accepted / draft_n`. Greedy speculative decoding should return the target's own text, so every
  mode's output is compared with the baseline's, prompt by prompt.

## 1 · Speed per target and mode

Tokens per second over all generated tokens (speed-up against the target alone in brackets), by prompt category;
acceptance is draft tokens accepted over draft tokens proposed.

**3B** (llama-3.2-3b-instruct-Q8_0.gguf), 30 prompts, up to 192 tokens each:

| mode | all prompts | chat | code_edit | reason | acceptance | same text as alone |
|:--|--:|--:|--:|--:|--:|--:|
| base | 42.0 | 42.2 | 41.8 | 42.5 |  |  |
| draft llama-3.2-1b-instruct-Q4_0 n8 | 60.2 (1.43×) | 45.3 (1.07×) | 69.3 (1.66×) | 71.4 (1.68×) | 58% | 30/30 |
| draft llama-3.2-1b-instruct-Q8_0 n16 | 34.6 (0.82×) | 22.3 (0.53×) | 46.3 (1.11×) | 41.8 (0.98×) | 45% | 29/30 |
| draft llama-3.2-1b-instruct-Q8_0 n4 | 50.6 (1.20×) | 42.9 (1.02×) | 55.2 (1.32×) | 53.2 (1.25×) | 77% | 29/30 |
| draft llama-3.2-1b-instruct-Q8_0 n8 | 48.0 (1.14×) | 36.6 (0.87×) | 56.1 (1.34×) | 53.3 (1.25×) | 63% | 30/30 |
| ngram:ngram-mod | 48.7 (1.16×) | 41.9 (0.99×) | 57.4 (1.37×) | 42.1 (0.99×) | 53% | 29/30 |
| ngram:ngram-simple | 53.0 (1.26×) | 42.1 (1.00×) | 70.0 (1.67×) | 42.3 (0.99×) | 62% | 30/30 |

**8B Q8_0** (llama-3.1-8b-instruct-Q8_0.gguf), 30 prompts, up to 192 tokens each:

| mode | all prompts | chat | code_edit | reason | acceptance | same text as alone |
|:--|--:|--:|--:|--:|--:|--:|
| base | 18.2 | 18.4 | 18.0 | 18.4 |  |  |
| draft llama-3.2-1b-instruct-Q4_0 n8 | 42.6 (2.34×) | 31.0 (1.68×) | 50.0 (2.78×) | 50.7 (2.75×) | 59% | 30/30 |
| draft llama-3.2-1b-instruct-Q8_0 n8 | 37.0 (2.03×) | 27.4 (1.49×) | 43.3 (2.41×) | 42.8 (2.32×) | 63% | 30/30 |
| ngram:ngram-mod | 20.4 (1.12×) | 17.6 (0.96×) | 24.1 (1.34×) | 18.0 (0.98×) | 48% | 30/30 |

**8B Q4_K_M** (llama-3.1-8b-instruct-Q4_K_M.gguf), 30 prompts, up to 192 tokens each:

| mode | all prompts | chat | code_edit | reason | acceptance | same text as alone |
|:--|--:|--:|--:|--:|--:|--:|
| base | 27.7 | 29.6 | 26.3 | 29.1 |  |  |
| draft llama-3.2-1b-instruct-Q4_0 n8 | 30.1 (1.09×) | 22.5 (0.76×) | 34.3 (1.31×) | 38.2 (1.31×) | 58% | 24/30 |
| draft llama-3.2-1b-instruct-Q8_0 n8 | 33.8 (1.22×) | 25.5 (0.86×) | 38.5 (1.47×) | 42.3 (1.45×) | 63% | 24/30 |

## 2 · Memory

llama.cpp's buffers at 8,192-token context, MiB (weights are memory-mapped from the GGUF; KV and compute are allocated):

| target | mode | weights (GGUF sizes) | KV cache | compute | total | added by the draft |
|:--|:--|--:|--:|--:|--:|--:|
| 3b | base | 3,263 | 896 | 116 | 4,276 |  |
| 3b | draft llama-3.2-1b-instruct-Q8_0 n8 | 4,523 | 1,152 | 212 | 5,888 | 1,612 |
| 3b | draft llama-3.2-1b-instruct-Q4_0 n8 | 3,999 | 1,152 | 212 | 5,363 | 1,087 |
| 8b-Q8_0 | base | 8,145 | 1,024 | 164 | 9,333 |  |
| 8b-Q8_0 | draft llama-3.2-1b-instruct-Q8_0 n8 | 9,405 | 1,280 | 260 | 10,945 | 1,612 |
| 8b-Q8_0 | draft llama-3.2-1b-instruct-Q4_0 n8 | 8,880 | 1,280 | 260 | 10,420 | 1,087 |
| 8b-Q4_K_M | base | 4,693 | 1,024 | 164 | 5,881 |  |
| 8b-Q4_K_M | draft llama-3.2-1b-instruct-Q8_0 n8 | 5,953 | 1,280 | 260 | 7,493 | 1,612 |
| 8b-Q4_K_M | draft llama-3.2-1b-instruct-Q4_0 n8 | 5,428 | 1,280 | 260 | 6,968 | 1,087 |

- Weights are each GGUF's size: llama.cpp maps them from the file, and maps a tied embedding twice (`CPU_Mapped` for the
  lookup, and again inside the Metal range for the output), so summing its model buffers would count it twice. KV and
  compute are llama.cpp's own report at `-lv 4` (`spec_bench.py memory`).
- A draft adds the same memory to every target: 1,087 MiB for the 1B at Q4_0 and 1,612 MiB at Q8_0, its weights plus its
  own 8,192-token cache (256 MiB) and compute buffers (96 MiB).
- The 16 GB rows of #904's table measure what fits a 16 GB Mac; at 6.8 GiB the 8B Q4_K_M with the Q4_0 draft is a
  candidate to try there.

## 3 · A second base run, and the time of each step (29 Nov)

From the review of #934: each target's base run repeated once on the same machine, files and prompts
(`results/spec_*_base_repeat.json`), and one `llama-bench` run of each draft and target
(`results/llama_bench_*.json`; b11669, Metal, 5 repetitions).

| target | alone, 28 Nov (tok/s) | alone, 29 Nov (tok/s) | same text, run 1 against run 2 | every other mode: same text as either base run |
|:--|--:|--:|--:|:--|
| 3b (Q8_0) | 42.0 | 41.0 | 25/30 | 29 or 30 of 30 |
| 8b-Q8_0 | 18.2 | 18.0 | 27/30 | 30 of 30 |
| 8b-Q4_K_M | 27.7 | 29.0 | 27/30 | 25 of 30 |

| model | one token at batch 1 | 9 tokens at once (one draft of 8 checked) |
|:--|--:|--:|
| Llama-3.2-1B-Instruct Q8_0 (draft) | 9.3 ms (107.6 ± 0.9 tok/s) | |
| Llama-3.2-1B-Instruct Q4_0 (draft) | 6.0 ms (167.5 ± 1.6 tok/s) | |
| Llama-3.2-3B-Instruct Q8_0 | 23.4 ms | 29.1 ms (1.24 tokens' time) |
| Llama-3.1-8B-Instruct Q8_0 | 54.2 ms | 66.3 ms (1.22) |
| Llama-3.1-8B-Instruct Q4_K_M | 33.2 ms | 60.0 ms (1.81) |

`llama-bench` runs at an empty context with its own flash-attention default, the drafts as a 64-token average and the
targets as one token; the server ran with `-fa on` at 50 to 757 tokens of context (prompts of 42 to 565 tokens
plus up to 192 generated). So read these as step
costs at short context, not as the exact costs inside section 1's runs. The counts in this section were computed from
the results files by hand (no committed script).

- **The target alone varies between days:** 3 to 5 of 30 greedy outputs differ between the 28 and 29 Nov base runs
  (same build, model, prompts and settings; separate server launches). The 28 Nov modes match the 28 Nov base better
  than the 29 Nov one (3B: 29 or 30 against 24 or 25; 8B Q8_0: 30 against 27; 8B Q4_K_M: 24 against 24), so on the
  first two this looks like a session effect rather than noise within a session.
- **The mismatches that remain are systematic:** on the 8B Q4_K_M, 5 prompts differ from both base runs, with the
  same text under both drafts, and on 4 of them the two base runs agree; on the 3B, `code-edit-02` differs from both
  (the same text in the Q8_0 draft at 4 and 16 and in `ngram-mod`; the same text in both base runs); on the 8B Q8_0,
  none. So speculative decoding changes the greedy output on 4 of 30 prompts on the 8B Q4_K_M (5 counting `chat-08`, where
  the base runs differ) and 1 of 30 on the 3B.
- **Speed moves by up to 5% between the two days** (27.7 against 29.0 tok/s on the 8B Q4_K_M), so read differences of
  that size in section 1 as noise.
- **A draft step costs 11 to 40% of a target token:** the Q4_0 draft 6.0 ms against 54.2, 33.2 and 23.4 ms (0.11, 0.18,
  0.26 of a token), the Q8_0 draft 9.3 ms (0.17, 0.28, 0.40). Checking a draft costs 1.22 to 1.24 tokens' time on the
  3B and the 8B Q8_0, but 1.81 on the 8B Q4_K_M. Both fit the gains of section 1 shrinking from the 8B
  Q8_0 to the 8B Q4_K_M and the 3B. Neither explains why the Q4_0 draft, whose step is faster, loses to the Q8_0 draft
  on the 8B Q4_K_M; that stays open.

## What an MTP test on our model would need

Team 6's lead item 7 asks for speculative decoding with a multi-token-prediction head. For our model that needs:

1. **A checkpoint trained with `mtp: true`.** Dry run 2 has none (`teams/05-architecture/configs/arms/t2.yaml` and the
   run record in #869: `mtp: false`). This is for Team 5's own head; heads added after training, as in
   [`mtp_heads/`](mtp_heads/README.md), do not need it.
2. **A runtime that can use the head.** Team 5's MTP head is one extra `Linear(n_embd, vocab)` on the last hidden state,
   trained on token t+2 (`harness/week2/model.py`, `mtp_head`). llama.cpp b11669's `--spec-type draft-mtp` reads DeepSeek-style
   "nextn" layers (a whole extra transformer block), and neither of our export routes has them: `src/models/ernie4-5-moe.cpp`
   and the Granite MoE graph (`src/models/granite-moe.cpp`, and `granite.cpp`, which it builds on) have no nextn
   code; 28 other model files do. So a t+2 head would need a
   small runtime change, or a first test in PyTorch: how often the head's t+2 guess equals the model's own next-but-one
   greedy token, which bounds the speed-up before any runtime work. That first test, on a public 1B model with heads
   added after training (proxy results, not a production claim), is in [`mtp_heads/`](mtp_heads/README.md). At one
   shared, untuned learning rate, a head of Team 5's design had 23.4% of its drafts accepted and made decoding slower
   (0.86× with its matrix in fp32; about 0.98× estimated in bf16, not run); a DeepSeek-style module had 39.7 to 41.0%
   accepted and made it 1.06 to 1.08× faster, and the same module without the next token 28.0% (0.97×).
3. Until then, a small draft model of the same tokenizer (section 1) or n-gram drafting are what a laptop can use with
   stock llama.cpp. For our model a draft would need the same p1536 tokenizer, so it would be a smaller model of our own.

## Not measured

- Our own model: there is no draft model with our tokenizer, and no MTP head (above).
- Sampling at temperature above 0, batches above 1, and long prompts (the code edits are 760 to 2,097 characters of
  code).
- Why speculative decoding changes some outputs, and why the target alone varies between days (only hashes of the
  outputs are kept).
- The 16 GB and 64 GB Macs: these are one 32 GB machine's numbers.

## Files and rerun

| file | what |
|:--|:--|
| [`spec_bench.py`](spec_bench.py) | `make-prompts`, `run` (one llama-server per target and mode), `memory` (llama.cpp's buffer report per target and mode) and `report` |
| [`test_spec_bench.py`](test_spec_bench.py) | server arguments per mode, the summary arithmetic, the report table, the buffer parser (CPU) |
| `results/spec_*.json` | numbers only. `runs` holds one object per prompt and mode: `{target, mode, id, category, predicted_n, predicted_per_second, prompt_n, prompt_per_second, draft_n, draft_n_accepted, wall_s, text_sha256, finish}` (tokens generated, generation tok/s, prompt tokens and tok/s, drafted and accepted tokens, wall time, the sha256 of the output text, why it stopped; the Q4_0-draft rows of `spec_8b_q4km.json` and all repeat rows also carry `predicted_ms`); `summary` the per-mode totals, `files` each GGUF's sha256, `argv` the command, and `machine`, `llama_cpp`, `n_predict`, `prompts`, `n_prompts` the setup. `spec_*_base_repeat.json`: the second base runs (section 3) |
| `results/spec_memory.json` | llama.cpp's buffers per target and mode (section 2) |
| `results/llama_bench_*.json` | `llama-bench -o json` output of the drafts and targets (section 3) |

<details>
<summary><b>Rerun</b></summary>
<br>

With `B` = llama.cpp b11669's `bin` folder (`llama-server`), the models from the `unsloth` mirrors at the revisions in
the results files, converted with b11669's `convert_hf_to_gguf.py` and quantized with b11669's `llama-quantize`
(sha256 of every GGUF in the results files), and `D8` / `D4` = the 1B draft at Q8_0 / Q4_0:

```
python spec_bench.py make-prompts --base ../prompts_v1.jsonl --data <tokenizer_sample_v0_clean> --code 20 \
    --per-category 10 --out prompts.jsonl                      # sha256 88dc8c33... for the set used here
python spec_bench.py run --bin $B --target 3b=<3B Q8_0> --prompts prompts.jsonl --n-predict 192 --out results/spec_3b.json \
    --modes base draft:$D8:8 draft:$D8:4 draft:$D8:16 draft:$D4:8 ngram:ngram-mod ngram:ngram-simple
python spec_bench.py run --bin $B --target 8b-Q8_0=<8B Q8_0> --prompts prompts.jsonl --n-predict 192 \
    --modes base draft:$D8:8 draft:$D4:8 ngram:ngram-mod --out results/spec_8b_q8.json
python spec_bench.py run --bin $B --target 8b-Q4_K_M=<8B Q4_K_M> --prompts prompts.jsonl --n-predict 192 \
    --modes base draft:$D8:8 draft:$D4:8 --out results/spec_8b_q4km.json
python spec_bench.py memory --bin $B --target 3b=<3B Q8_0> 8b-Q8_0=<8B Q8_0> 8b-Q4_K_M=<8B Q4_K_M> \
    --modes base draft:$D8:8 draft:$D4:8 --out results/spec_memory.json
python spec_bench.py run --bin $B --target 3b=<3B Q8_0> --prompts prompts.jsonl --n-predict 192 --modes base \
    --out results/spec_3b_base_repeat.json                    # and the same for the two 8B files (section 3)
llama-bench -m $D8 -m $D4 -p 0 -n 64 -r 5 -ngl 99 -o json > results/llama_bench_drafts.json
llama-bench -m <3B Q8_0> -m <8B Q8_0> -m <8B Q4_K_M> -p 9 -n 1 -r 5 -ngl 99 -o json > results/llama_bench_targets.json
python spec_bench.py report results/spec_*.json
python -m pytest test_spec_bench.py -q
```

Speed runs need a quiet machine.
</details>
