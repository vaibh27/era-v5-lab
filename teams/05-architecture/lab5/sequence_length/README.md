# Sequence length and a review of pre-training speed-ups (Lab 5, Team 5)

**Brief item (Team 5, Tasks):** "Write a sequence-length strategy: the length at each stage of training, the batch size at each, and what changes when the length changes (memory, loader, evaluation). Also review published methods that speed up pre-training (for example Token Superposition Training, arXiv 2605.06546). Say which one you would test first, what it costs, and what it needs from the loader."
**Owner:** @deepjyotisaha, Team 5. **PR:** #891. **Builds on:** @revantg's #825 (`docs/long_context_plan.md`), @tanmays369's design A1 (#906), Team 7's memory budget (#944), Data A's token supply (#959), Team 6's loader (#991), packed rows (#890); [credits](#credits-the-work-this-plan-builds-on).

> **Status, 30 Nov.** **Proposed, to be tested: train the main run at 4,096 from the start.** Measured on Kaggle T4s (fp32, early screens): the rate at 2,048, and the memory limit of a 4,096 row on a 15 GB GPU (below). **Run A** (T4's 82M model, 2,048 against 4,096, 500 steps): **4,096 fits, trains no worse and scores no worse** at the same window. **The third arm** (#825's plan, 2,048 then 4,096, Colab) scores the same as both. **Cost on one GPU:** about 17% fewer tokens per second at 4,096 for this small model, inside the estimate for its size (+16% to +28%); the main-run estimate is +7% to +14% (below). The team-GPU speed check is **not requested** (TSAI does not fund GPU runs for these questions; 05 Architecture, 30 Nov); no TST run before Wed (below). This README is the canonical file; there is no copy in `docs/`.

---

## The plan in one screen

| Question | Answer | Where |
|---|---|---|
| Length during pre-training | **4,096 from the start** (proposed), one length stage, then the long-context stage (design task 5b). Fallback: 2,048 then 4,096 (80/20, @revantg's method) | [Length plan](#the-length-plan-4096-from-the-start) |
| Why not 2,048 first, as #825 recommends | #825 chose 2,048 because, without packing, 4,096 cost 1.81&times; the positions and 3.62&times; the attention. **Packing (#890) removed that padding**, and for the main-run design (A1, #906) a token at 4,096 costs only **+7% to +14%** more compute (estimate). Qwen3, DeepSeek-V3 and OLMo 2 train at 4K for nearly all of pre-training | [Why](#why-4096-from-the-start) |
| Batch at each length | The batch size (tokens per step) is the recipe's (#893, still open for the main run); rows per step = batch tokens &divide; 4,096 | [What 4,096 needs](#what-4096-needs) |
| Batch at each stage | **The same tokens per step at every length**: half the rows at twice the length. The value is the recipe's (#893) | [Length plan](#the-length-plan-4096-from-the-start) |
| What changes at 4,096 | SDPA with the document mask; one loader stage; **memory per pass doubles** (one row per pass: measured, a 4,096 row of dry run 2's model does not fit a 15 GB T4 in fp32; the KAS v2 head alone needs 2 GiB per row; fine on 80 GB); **evaluation**: the held-out window follows the training length, so report bits per byte at both 2,048 and 4,096 | [What 4,096 needs](#what-4096-needs) |
| The check | Measured on Kaggle T4s: 2,048 at 1,163 to 1,279 real tokens per second (dry run 2's model); 4,096 did not fit. **Run A, on T4's 82M model:** 4,096 fits; held-out bpb at the same 2,048 window 2.238 against 2.270 for 2,048 (no worse); the third arm (2,048 then 4,096) 2.260, the same within noise; on one GPU, 4,096 runs about 17% slower for this small model (inside its estimate, +16% to +28%). The team-GPU check is described, not requested | [The check](#the-check) |
| Speed-up method to test first | **TST in the paper's form** (bag of 4, plain average, first 30% of steps, 4&times; the tokens per step there), for the main run only if it is limited by compute, not data; output-only TST as the fallback | [Speed-ups](#speed-ups-tst-first) |
| What TST needs | A trainer change (packed rows with TST, refused today); 4&times; the data per step in its phase | [What TST needs](#what-tst-costs-and-needs) |
| Our own TST test | **Not run before Wed**: our trainer's TST is TSAI's recipe (the same data per step); the paper's form needs a trainer change first. TST stays a costed proposal | [No TST run](#no-tst-run-before-wed) |

**Asked of TSAI on #891:** review the plan; test 4,096 from the start on TSAI's proxy runs, to TSAI's protocol ([the proposed test](#the-proposed-test-to-tsais-protocol)); and say whether it can be the main run's length if it holds. @revantg is asked to agree, since it changes #825's start.

---

## Words used here

| Word | Meaning |
|---|---|
| **Sequence length (L), window** | The number of token positions in one training row; `seq_len` / `model.block_size` |
| **Context length** | How many earlier tokens a token can use: at most L, and with packing only those of its own document piece |
| **Row, batch, step** | A row holds L positions; a batch is the rows of one step; a step is one update. Positions per step = rows &times; L |
| **Packing** | Several document pieces end to end in one row, positions restarting per piece, attention masked between pieces (#890) |
| **Stage 1** | Data A's name for the main pre-training run, 20T tokens planned (#959) |

## How the pieces fit

```mermaid
flowchart TB
    A["Data A (Team 1): shards of whole documents, not cut to any length"] --> L
    B["Data B (Team 2): Indic packs, the 8% split"] --> L
    T["Tokenizer p1536 (Team 3); byte table (Team 4)"] --> L
    L["Loader (Team 6, #991): mixes, cuts pieces of at most L, packs rows of L<br/>stages: [{from_batch, seq_len, rows}]<br/><b>T2 sets L = 4,096 and the rows</b>"] --> R
    R["Trainer (Team 5, #890, #1006): positions per piece, document mask, SDPA<br/><b>T2: TST review</b>"] --> C
    C["Checkpoints (Team 7): the loader's position too"] --> E
    E["Evaluation (G5 held-out, Team 9)"] --> X
    X["Stage C: long context (design task 5b)"]
```

---

## The length plan: 4,096 from the start

| Stage | L | Rows per step | Share of Stage 1 | Owner |
|---|---|---|---|---|
| **One stage** | **4,096** | batch tokens &divide; 4,096 (the batch is the recipe's, #893) | all of it | T2 (proposed) |
| C: long context | longer | | the end | design task 5b |
| *Fallback A* | *2,048, then 4,096* | *batch &divide; 2,048, then half* | *80%, then 20% (with the decay)* | *T2, if the check fails* |

Loader configuration (Team 6's `stages`): `[{from_batch: 0, seq_len: 4096, rows: N}]`, one entry. The fallback adds a second entry at 80% of the run.

### Why 4,096 from the start

**What #825 decided, and what has changed since:**

| #825's reason for starting at 2,048 (25 Nov) | Now |
|---|---|
| One document per row: 35% of positions are real text at 2,048, 19% at 4,096; 4,096 costs 1.81&times; the positions and 3.62&times; the attention pairs | **Packing:** 99.5% fill at 2,048, 99.8% at 4,096 (#890); about 1.01B positions per pass at either length (`seq_numbers.py`). #825 noted packing "could change the result materially" |
| The production size and layout were open | Design A1 (#906) gives a shape; Team 7's budget (#944) has 4k fitting with ZeRO-3 and recompute |
| #825 called 4K from the start "a credible alternative" | This plan takes it up |
| Week 3: extra context gave no gain on a small pretrained model (1.696 against 1.695) | Unchanged; weak evidence either way (a borrowed model, inference only, three documents) |

**The cost per token** (estimate, `python teams/05-architecture/lab5/sequence_length/seq_numbers.py`): training compute per token is about 6 &times; active parameters (the same at any length) plus attention, 3 &times; layers &times; 4 &times; L &times; attention width (half if the kernel skips the masked half).

| Model | At 2,048 | At 4,096 | A token at 4,096 |
|---|---|---|---|
| Design A1: 2.55B active, 32 layers, width 3,072 (#906) | 16.5 to 17.7 GFLOP | 17.7 to 20.1 GFLOP | **+7.3% to +13.6%** |
| A #1048-like shape: about 6.5B active, 24 layers, width 4,096 (TSAI picks the size; not used in any config) | | | +3.0% to +5.9% |
| Dry run 2's model: 44.2M active, 8 layers, width 512 | | | +16.0% to +27.5% |

Attention is a small share of a large mixture-of-experts model's compute, so the cost of 4,096 is small for A1, and smaller still for a larger shape. **Memory per pass does grow**: the trainer takes one row per pass (`micro_batch_size: 1`), so a 4,096 row holds twice the positions of a 2,048 row at once, in the activations and in the head's scores (measured below).

**What other models do** (read in their papers):

| Model | Main pre-training length | Later long stage | Source |
|---|---|---|---|
| Qwen3 | 4,096, "over 30 trillion tokens", then "about 5T" more | 32,768 on "hundreds of billions of tokens" | arXiv 2505.09388, &sect;3.2 |
| DeepSeek-V3 | "maximum sequence length to 4K during pre-training", 14.8T tokens | 32K, then 128K, 1,000 steps each | arXiv 2412.19437, &sect;4.2, &sect;4.3 |
| OLMo 2 (7B to 32B) | 4,096 (Table 3) | none in the part read | arXiv 2501.00656, &sect;2.3 |
| Llama 3 405B | 4,096 for the first 252M tokens, then 8K for the 15.6T | 128K in six stages, "approximately 800B" tokens | arXiv 2407.21783, &sect;3.4.1, &sect;3.4.2 |

None switches from a short length to 4K partway through pre-training.

**The six options considered** (extra GPU time against all-2,048, from the estimate for A1):

| Option | Plan | Extra time | Verdict |
|---|---|---|---|
| A | 2,048 then 4,096, 80/20 by @revantg's method | +1.5% to 2.7% | **The fallback** |
| B | 2,048 then 4,096, split from measurement only | after measuring | A blank in the plan until measured |
| C | 2,048 then 4,096, a fixed split | +0.7% to 4.1% | No source for the split |
| **D** | **4,096 throughout** | **+7% to 14%** | **Proposed** |
| E | 2,048 throughout | 0% | 28.4% of the text never trained with its full context |
| F | A short start at 2,048, then 4,096 | +6.5% to 14% | A switch to build for little saving |

**Text that gains from 4,096** (`seq_numbers.py`, #825's table over the 41 sample-v0 shards): 28.4% of content tokens lie past the first 2,048 tokens of their document and 16.8% past 4,096; science 80.8% and 71.1%; Indic 18.0% and 10.8%.

### What 4,096 needs

| Item | What | Owner |
|---|---|---|
| Attention | SDPA with the document mask (#890: 1.29&times; eager's speed, 29% less memory, T4) | Trainer, Team 5 |
| Memory | Fits for a model of A1's size with ZeRO-3 and full recompute: 44 GB per GPU at 4k, 50 GB at 8k, for 25B with Muon (#944, estimate). **Measured on a T4:** memory per pass doubles at 4,096 (one row per pass); dry run 2's model does not fit a 15 GB GPU in fp32 at 4,096, T4's 82M model (6 experts) does (run A); the KAS v2 head alone needs 2 GiB of scores per 4,096 row (`run.head_chunk` scores it in pieces, at about 10 to 19% speed) | Team 7 |
| Loader | One stage, `seq_len: 4096`; its position is saved in the checkpoint (#1006) | Team 6 |
| Batch | Tokens per step from the recipe; rows = tokens &divide; 4,096, set as `rows` in the loader's stage (#991's `stages`; Team 6's placeholder is `seq_len: 4096, rows: 32`) and `run.batch_size` in the trainer (no single tokens-per-step setting). the T4 recipe's early screen ([#893](https://github.com/theschoolofai/era-v5-lab/pull/893), 30 Nov): at equal tokens and today's learning rates, more rows per step trained worse (3 rows: held-out 2.13; 8 rows: 2.29; 16 rows: 2.36; corrected 30 Nov to #893's own 3-row control), so keep today's batch until a larger one is tested with a higher rate | T4, TSAI |
| Evaluation | The evaluator's limit is 4,096 tokens. **The held-out window follows the training length** (windows of `block_size`), so a model trained at 4,096 is scored with more context and a lower number without being better: report held-out bits per byte at **both 2,048 and 4,096**, and compare with dry run 2, a baseline or a gate only at the same window (Team 9's scorer and #951's gates). Only 15 held-out documents reach 4,096, none in English, code or science: long held-out examples, and a long-context test, are for Team 9 and design task 5b | G5, Team 9 |

### The check

**Measured on Kaggle T4s, 30 Nov** (fp32, two GPUs side by side, two rounds with the GPUs swapped; dry run 2's model, packed rows, 4 &times; 2,048 against 2 &times; 4,096, 200 steps; `jobs/evidence/2026-11-30-seq-length-speed/kaggle-30nov/`, test log section 2):

| Attempt | 2,048: real tokens per second (round 1 / round 2) | 4,096 |
|---|---|---|
| 1 (1b62d5f4) | 1,279 / 1,163 | **out of memory at step 1**: the KAS v2 head scores all 131,072 units at every position, 2 GiB per 4,096-position row in fp32, with 13.9 of 14.6 GB already in use |
| 2 (85d9b5bd, `run.head_chunk: 1024` in both arms) | 1,034 / 1,050 | **out of memory at step 1** again, in the rest of the model: 13.9 GB in use before the head's next 512 MiB piece |

What this shows:
- **A 4,096 row of dry run 2's model does not fit a 15 GB GPU in fp32**, even with the head scored in pieces. The trainer takes one row per pass, and its MoE runs every expert on every token (the execution fast path), so activations grow with the row length and the number of experts. On the team GPU (80 GB) and in bf16 this is not a limit; it is a point for Team 7's memory budget at 4,096.
- **Scoring the head in pieces costs time**: about 10 to 19% at 2,048 here (each piece is recomputed in the backward pass). `run.head_chunk` is off by default; any comparison sets it the same in both arms.
- The 2,048 rate differs by about 10% between the two GPUs of one machine, which is why every comparison runs both lengths in both positions or side by side.

**Run A, Kaggle T4s, 30 Nov** (85d9b5bd; T4's 82M model, 6 routed experts instead of 16; packed rows; 4 &times; 2,048 on GPU 0 against 2 &times; 4,096 on GPU 1, the same tokens per step; 500 steps, seed 1234, fp32, `run.head_chunk: 1024` in both; `jobs/evidence/2026-11-30-seq-length-speed/kaggle-30nov/runA/`, test log section 3):

| Trained at | Held-out bpb, scored at 2,048 | Held-out bpb, scored at 4,096 | Train loss, steps 451 to 500 | Real tokens per second (median) |
|---|---|---|---|---|
| 2,048 | **2.270** | | 6.081 | 1,477 |
| 4,096 | **2.238** | 2.237 | 6.163 | 1,402 |

- **4,096 fits** on a 15 GB GPU at this size: dry run 2's model ran out of memory, T4's model (fewer experts, less activation memory) does not.
- **No sign that 4,096 trains worse.** Scored at the same 2,048 window, the 4,096 model is 0.03 bpb lower; its training loss over the last 50 steps is 0.08 higher. Both gaps are within one run's noise (the held-out score moves by 0.15 to 0.34 between evaluations in our runs) and smaller than **the seed spread T4 measured on this model: 0.06** (#893's control, 2.128 at seed 1234 against 2.068 at seed 1235), so the reading is "no worse", not "better".
- **The window barely matters on this held-out set** (2.238 at 2,048, 2.237 at 4,096): few held-out documents are longer than 2,048. The rule stays: report both windows.
- **Speed:** 1,402 against 1,477 real tokens per second here, but the two arms ran on different GPUs of one machine, which differed by 1.5% to 10% in the speed check. The third arm (below) measures both lengths **on one GPU**, and is the speed figure to use.

**The third arm: #825's plan, 2,048 then 4,096 (Colab T4, 30 Nov)** (65411178; the same model, data, seed, steps and schedule as run A; 4 &times; 2,048 for steps 1 to 400, then 2 &times; 4,096 for steps 401 to 500, #825's 80/20; the switch is a resume at the new length through `t2_switch_launch.py`, which starts a new data pass at 4,096 and skips Team 7's two length-bound restore checks once, each logged; `jobs/evidence/2026-11-30-seq-length-speed/colab-switch/`, test log section 4):

| Plan | Held-out bpb, scored at 2,048 | Held-out bpb, scored at 4,096 | Held-out bpb at step 250 |
|---|---|---|---|
| 2,048 only (run A) | 2.270 | | 2.349 |
| **4,096 from the start** (run A) | **2.238** | 2.237 | 2.398 |
| 2,048, then 4,096 (third arm) | 2.260 | 2.260 | 2.339 |

- **All three end within 0.03 bpb of each other**, half the seed spread T4 measured on this model (0.06, #893), and inside one run's noise (0.15 to 0.34 between evaluations). Starting at 4,096 is **no worse than #825's plan**; neither is shown better. That is the reading the proposal needs: the single stage costs nothing in quality and avoids a loader and checkpoint switch.
- **The first 400 steps reproduce run A's 2,048 arm** (training loss 6.243 against 6.241 over steps 351 to 400, on another GPU type), so the setup matches.
- **The switch itself:** training loss rises for about 20 steps after step 400 (6.23 over steps 406 to 425, against 6.19 for the 2,048-only arm), then falls back level. No lasting cost.
- **Speed on one GPU:** 1,271 real tokens per second at 2,048 (steps 21 to 400), 1,060 at 4,096 (steps 406 to 500): **about 17% slower at 4,096**, inside the estimate for this model's size (+16.0% to +27.5%: a small model spends a larger share on attention). Run A's 5% compared two different GPUs and is withdrawn. The main-run estimate (design A1, +7.3% to +13.6%) is unchanged: it is an estimate, to be checked on the team GPU or in the main run's first steps.

**The team-GPU check** (`jobs/2026-11-30-seq-length-speed.md`) is kept as the written plan of a bf16 measurement on dry run 2's model, and marked **not requested**: TSAI does not fund GPU runs for these questions (05 Architecture, 30 Nov) and tests what matters on its own proxy runs.

### The proposed test to TSAI's protocol

For TSAI's proxy runs, not a job file. Each arm makes one change from the control (TSAI's rule), at the same tokens per step:

| Arm | Length | Why |
|---|---|---|
| 1. Control | 2,048 throughout (4 rows) | Today's length |
| 2. **Proposed** | **4,096 from the start** (2 rows) | This plan |
| 3. #825's plan | 2,048 for the first 80%, then 4,096 (Team 6's `stages`) | **Recommended:** the only arm that compares the proposal with the plan it would replace. Early screen: [the third arm](#the-check), the same as 4,096 from the start within noise |

**Setup:** a model of 49M to 100M parameters (T4's 82M model), 100M real tokens, seeds 1234 and 1235 (#825 proposes a third, 1236, for the retention guard). About 12 GPU hours per run on the team GPU: 6 runs for 3 arms and 2 seeds.

**Batch at 4,096 comes in steps of 4,096 tokens:** rows are whole, so tokens per step must be a multiple of 4,096. T4's proxy batch (3 rows of 2,048, about 6,130 tokens) has no 4,096 equivalent (1.5 rows); run A therefore compared 4 &times; 2,048 with 2 &times; 4,096 (8,192 positions). The proxy test uses such a pair; the main run, at dozens of rows, is not affected.

**One order for TSAI's proxy runs, so they share arms (with #893):** run this length test first; then run T4's follow-ups (the clip threshold, and the main-run batch with retuned learning rates) at the length that wins. This test's "4,096 from the start" arm (or its 2,048 control, if 2,048 wins) is then also the control for T4's follow-ups, which saves one arm per seed.

**Measures and what each decides:**

| Measure | How | Decides |
|---|---|---|
| Held-out bits per byte | At **both** windows, 2,048 and 4,096, on the same bytes; whole file, English, code, Indic (equal weight) and per language | **No worse** (#825's retention guard: each group's increase no larger than the larger within-arm seed spread) |
| **Distant-fact accuracy** | `distant_fact.py` (below), each model at its supported window, the same items for every arm | **Better**: can the model use a fact more than 2,048 tokens back? |
| Real tokens per second, peak memory | From the runs' metrics | The cost at proxy size |

**Decision rule (#825, step 5):** 4,096 from the start is supported if (a) it is no worse on held-out text, and (b) on far facts it beats the control with the paired 95% lower bound above zero, while both arms solve near facts well above chance. Against arm 3, the question is only whether starting at 4,096 is at least as good as switching late; if it is, the single stage is simpler and avoids a loader and checkpoint switch.

**What this test answers, and what it does not:**

| Question | Answered by this test? | If not, what is needed |
|---|---|---|
| Is 4,096 from the start no worse? | Yes: two seeds give a seed spread to compare against | |
| Is it better at using long context? | **Only if the models solve near facts.** A 49M to 100M model after 100M tokens may not; then far facts say nothing (#825: check the short version first) | If near facts fail: decide on "no worse and cheap", and test distant facts in the main run's checkpoints and its long-context stage (design task 5b) |
| From the start, or switch late? | Yes, with arm 3 | |
| Does it hold at the main-run size? | Partly: still a proxy | A judgment from the proxy, then the main run's own held-out and distant-fact checks |
| What does 4,096 cost on the main run? | **No**: proxy models on any GPU are far from A1's shape | The bf16 check on the team GPU (`jobs/2026-11-30-seq-length-speed.md`, not requested), or the step time of the main run's first steps, against the estimate (+7% to +14% for A1) |
| Long-context quality beyond 4,096 | No | Design task 5b (Stage C) |

### If TSAI accepts 4,096 from the start: the handoff

| Who | What changes | Where |
|---|---|---|
| TSAI, @shivman | Set `data.seq_len: 4096` in the main config (it stays empty until then) | `configs/config_v1.yaml` |
| Team 6 (@vaibh27) | One loader stage at 4,096: `stages: [{from_batch: 0, seq_len: 4096, rows: tokens per step ÷ 4,096}]`. The placeholder (`4096 × 32`) already has the length | #991's loader config |
| Team 7 (@sureshmantha) | Memory at 4,096: a row needs twice the memory per pass. The KAS v2 head needs 2 GiB of scores per 4,096 row in fp32; `run.head_chunk` scores it in pieces. The loader's position is in the checkpoint (#1006) | #944's budget |
| Team 9 (@rahulni, @Sagar063); gates (@asraj) | Score held-out bpb at **both** 2,048 and 4,096, and compare runs, baselines and gates only at the same window. Only 15 held-out documents reach 4,096, none in English, code or science, so long held-out examples are needed. The distant-fact scorer (`distant_fact.py`) is available for "better" | Team 9's scorer, #1051; #951's gates |
| #825 (@revantg) | The recommendation changes from "2,048, then 4,096" to "4,096 from the start". The distant-fact test built here is your step 4 | `docs/long_context_plan.md` |
| T4 recipe ([#893](https://github.com/theschoolofai/era-v5-lab/pull/893)) | The batch is set in tokens per step; at 4,096, rows = tokens ÷ 4,096 | #893 |
| Data A (@TEJASKUMAR-REDDY-J) | Nothing for 4,096. Only if TST goes ahead (#1089): about 1.9× the data in its phase | #959 |

If TSAI keeps 2,048, the same rows apply with 2,048, and nothing else changes.

### The distant-fact scorer

`distant_fact.py` builds #825's step-4 test and scores any trainer checkpoint with it (built 30 Nov; `tests/test_distant_fact.py`).

- **An item** is one long text: held-out filler (never trained on), a fact ("Note: the locker code for Asha is 4817."), more filler, then a question that ends where the code should follow ("... the locker code for Asha is"). The model scores 10 candidate codes; it is right when the true code gets the highest log-probability. Chance is 10%.
- **Distance bins** from the fact to the question: **near** 64 to 256 tokens (the short version every model must solve first), **mid** 1,024 to 1,536 (inside 2,048), **far** 2,560 to 3,584 (beyond 2,048, inside 4,096). The longest item is 3,748 tokens with the p1536 tokenizer.
- **Control:** the same text with the fact replaced by filler of the same length ("removed"): accuracy should stay at chance; above chance means the model guesses from something else.
- **Languages:** English and Hindi (#825: English and native-script Indic), 100 items per language, bin and condition by default (1,200 items), drawn with a fixed seed so every arm is scored on the same items.
- **Each model at its supported window:** the text is cut from the left to the window. A 2,048 model cannot see a far fact; the scorer reports how many facts were visible.
- **Comparison:** `compare` gives each group's paired difference with a 95% bootstrap interval, the rule above.
- **Checked:** unit tests (items, fact position and distance, the control, what each window keeps, batched scores equal one row at a time, the comparison); end to end on CPU with the p1536 tokenizer and a small checkpoint. Not yet run on a trained model: our 500-step runs are too short to expect near facts solved.

```
python teams/05-architecture/lab5/sequence_length/distant_fact.py score <run dir> 4096 <tokenizer.json> teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz teams/05-architecture/heldout_v1/data/heldout_v1.jsonl teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl --device cuda --out arm2.json
python teams/05-architecture/lab5/sequence_length/distant_fact.py compare arm1.json arm2.json
```
---

## Speed-ups: TST first

### Token Superposition Training (TST)

Peng, Gigant, Quesnelle (Nous Research), "Efficient Pre-Training with Token Superposition", arXiv 2605.06546 v2, 19 May 2026 (read from the PDF: method, Table 1, limits).

- **What it does.** For the first fraction r of the steps, every s neighbouring tokens are averaged into one input (a "bag"), and each position predicts the whole next bag with one head: the loss is the average of the s normal cross-entropy losses. Then normal training, with the same model. Each TST step reads s&times; the tokens for the same compute (the data window is s&times; longer).
- **Reported results (Table 1, one run each):**

| Model | Comparison | Baseline | TST |
|---|---|---|---|
| 270M dense, 20,000 steps | equal compute | loss 3.212 | **3.142** (s = 6, 30% of steps) |
| 3B dense | equal compute (247 GPU-hours) | 2.808 | **2.676** |
| 3B dense | equal loss | 443 GPU-hours | **247** (about 1.8&times; less) |
| 3B dense | equal data (105B tokens) | **2.640** (622 h) | 2.676 (247 h) |
| 10B MoE, 1B active | equal loss | 2.252 on 1.05T tokens, 12,311 h | 2.236 on 2T tokens, 4,768 h ("up to 2.5&times;") |

- **Robust settings:** s from 4 to 8, r from 0.2 to 0.4; a plain average works better at s = 4, a power-law weighting from s = 8.
- **The paper's own limit:** "TST effectively trades more data consumption for better loss at a given computational cost." The output-only variant beat the baseline without more data.

**Our trainer's TST differs** (`harness/week2/tst.py`, TSAI's recipe, off in dry run 2): it bags the same window (the same data per step, less compute) and uses power weights at s = 6. TSAI's result with it: dense only, one seed, +0.004 bits per byte at equal compute, no gain on KE2 ("unconfirmed on KE2"). So the paper's form has not been tested on our model.

### Two other methods

| | Sequence-length warm-up | Dataset decomposition |
|---|---|---|
| Source | Li, Zhang, He, NeurIPS 2022, arXiv 2108.06084 | Pouransari et al., NeurIPS 2024, arXiv 2405.13226 |
| What | Short windows growing to full length over the first steps | Documents cut into length buckets; short to long over training |
| Gain reported | GPT-2 117M and 1.5B: stable at 8&times; the batch and 4&times; the learning rate; up to 2.2&times; fewer tokens and 3.7&times; less time | Up to 6&times; faster to the baseline's best accuracy |
| For us | Small: with 4,096 from the start and a small attention share, there is little to save | Most of its gain is attention at 8k; packing already removes the padding |

### Recommendation

**Test TST in the paper's form first**: s = 4, plain average, the first 30% of steps, 4&times; the tokens per step there (equal compute per step). It has the largest reported gain, including on an MoE like ours, and our trainer already has most of the code. **Use it in the main run only if Stage 1 is limited by compute, not data:** Data A's #959 finds code, math and Indic short for a 20T Stage 1 at 4 reads, and TST in this form reads about 1.9&times; the tokens (0.3 &times; 4 + 0.7). **If data is the limit:** output-only TST, which needs no extra data.

### What TST costs and needs

- **From the trainer:** packed rows with TST. #890 refuses `run.pack` with `run.tst` today, because a bag can span two documents. Fix (Team 6's loader doc, section 8, option 1): a bag counts only if its inputs and targets share one document; about one bag lost per document boundary; the data is unchanged. Team 5's change, agreed with Team 6.
- **From the loader:** 4&times; the tokens per step in the TST phase: a first loader stage at 4 &times; L, or 4&times; the rows (Team 6's `stages` takes either).
- **From the data:** about 1.9&times; the tokens for the same steps.

### No TST run before Wed

The plan was a Kaggle run of T4's control against TST in the paper's form. Our trainer's TST (`harness/week2/tst.py`) is TSAI's recipe: it bags the same window (the same data per step, less compute, power weights at s = 6), and TSAI found no gain with it on KE2. The paper's form needs a trainer change first: packed rows with TST (refused today) and 4&times; the tokens per step in its phase. So TST stays a costed proposal (above); testing it is for TSAI's proxy runs, with the change listed in [What TST costs and needs](#what-tst-costs-and-needs).

**A small test of the paper's form, in a separate PR: #1089 (draft; code from Tue 1 Dec, the screen Wed 2 Dec).** Control against TST as the paper runs it: bags of 4, plain average, the first 30% of steps at 4&times; the tokens per step (the same compute per step), on T4's 82M model with unpacked rows in both arms (packing with TST is a main-run fix, not needed for a fair small test). Trainer changes it needs: a plain-average option, and 4&times; the rows while TST is on. An early screen, like the others. If it shows a gain, the next steps are:

1. **TSAI's protocol test:** control against the paper's TST at equal compute on a 49M to 100M model, 100M tokens, 2 seeds, also recording the tokens each arm uses (about 1.9&times; with TST).
2. **The data check:** TST trades data for compute. Use it only if Stage 1 has the tokens to spare (Data A, #959); if tokens are scarce, the paper's output-only form needs no extra data.
3. **The main-run setup:** packed rows with TST (Team 5's trainer, Team 6's option 1); a first loader stage at 4&times; the tokens per step (Team 6); resuming inside the TST phase (Team 7); expert balance during the TST phase (T3's settings).
4. **Evaluation:** training loss during the TST phase is not comparable; the gates (#951) and held-out checks apply after it ends; expect a short loss jump at the switch.
5. **Settings and decision:** bags of 4, plain average, the first 30% of steps; TSAI decides; then the main-run config.

---

## Credits: the work this plan builds on

| PR | Author | What this plan uses |
|---|---|---|
| #825 | @revantg (Team 5) | The context-length recommendation (2,048, then 4,096; 8,192 held), the document-length table over the 41 shards that every measured number here comes from, `context_length_profile.py`, and the method for deciding 4,096 (measure R2 and R4 on the intended hardware; the split formula; the distant-fact test). This plan takes up #825's own alternative, 4K from the start |
| #906 | @tanmays369 (Team 5) | Design A1 (29.7B total, 2.55B active, 32 layers, width 3,072, GQA 24/4, head dim 128): the shape behind the cost estimate for the main run |
| #944 | @sureshmantha (Team 7) | The memory budget at 4k and 8k (44 GB and 50 GB per GPU for 25B with Muon, ZeRO-3 and recompute) and the one-process trainer's limit (about 6B parameters) |
| #959 | @TEJASKUMAR-REDDY-J (Data A, Team 1) | The 20T Stage 1 budget and the unique-token supply (code, math and Indic short at 4 reads), which sets when TST's extra data use matters |
| #991 | @vaibh27 (Team 6) | The mixture loader's length stages (`stages: [{from_batch, seq_len, rows}]`) and its loader doc, section 8: what TST needs from the loader, and the two fixes for packed rows with TST |
| #869 | TSAI | Dry run 2's record: the model, recipe and step times the speed check builds on; TSAI's TST recipe and evidence in `harness/week2/tst.py` |

Papers: Peng, Gigant and Quesnelle (TST, arXiv 2605.06546); Li, Zhang and He (sequence-length warm-up, arXiv 2108.06084); Pouransari et al. (dataset decomposition, arXiv 2405.13226); the Qwen3, DeepSeek-V3, OLMo 2 and Llama 3 reports (cited where used).

## Open with other teams

| Item | With | State |
|---|---|---|
| 4,096 from the start changes #825's 2,048 start | @revantg, TSAI | Asked on #891 |
| Data A's shard format gives "8k now, 16k later" as its example length | Data A | Asked: a plan or an example? The shards work at any length |
| Packed rows with TST (the fix above) | Team 6 | Agree option 1 if TST goes ahead |
| Long held-out examples (only 15 documents reach 4,096) | Team 9 | Named |
| The main-run batch size | T4 (#893), TSAI | Open; this plan takes it as an input |

## TSAI's review (28 Nov) and what changed

| Point | Done |
|---|---|
| A command behind every quoted number | `seq_numbers.py` recomputes each from `results/context_length/document_lengths.csv` (#825's table); `tests/test_seq_length_numbers.py` checks them, and the cost estimates |
| Which file is canonical | This README |
| TST is a switch, off in dry run 2 | `harness/week2/tst.py` (`active(step, total, run)`); the trainer calls it once per step; `configs/arms/dryrun2.yaml` line 23, `tst: false`; `tests/test_week2_tst.py` and `tests/test_week2_dryrun2_arm.py::test_tst_never_active` |
| Measured numbers apart from estimates | Below |

| Number | Value | Measured or estimate |
|---|---|---|
| Padded positions per pass, one document per row | 2.86B at 2,048; 5.18B at 4,096 | Measured (#825's table) |
| Packed positions per pass | about 1.01B at either length; fill 99.5% / 99.8% (#890) | Measured |
| Text past 2,048 / 4,096 | 28.4% / 16.8% | Measured |
| A token at 4,096 against 2,048, A1 | +7.3% to +13.6% | **Estimate** (`seq_numbers.py`); checked by the job request |
| Memory at 4k for a 25B model | 44 GB per GPU (ZeRO-3, recompute) | Estimate (#944) |
| TST's gains | the paper's Table 1 | Reported by the paper, one run each |

## Reproduce

```
python teams/05-architecture/lab5/sequence_length/seq_numbers.py
python -m pytest -q teams/05-architecture/tests/test_seq_length_numbers.py
python teams/05-architecture/lab5/sequence_length/speed_check.py <2,048 run>/metrics.jsonl <4,096 run>/metrics.jsonl
python -m pytest -q teams/05-architecture/tests/test_distant_fact.py
```

## What this cannot tell

- Whether 4,096 trains a **better** model: the plan argues the cost is small and follows published practice; #825's distant-fact test (its step 4, now built: `distant_fact.py`) is the way to show the gain, in the proposed test above, if the proxy models solve near facts.
- The main-run model's real speed: A1 cannot run in today's trainer; the T4 runs measure small models in fp32, and the estimate carries them to A1. The team GPU in bf16 is not measured.
- **Held-out bits per byte depends on the window.** The trainer cuts held-out text into windows of its own training length, so a model trained at 4,096 is scored with more context; comparisons (with dry run 2, a baseline, a gate) must score at the same window. Team 9's scorer and @asraj's gates (#951) must follow.
- TST at the main-run size, and whether Stage 1 is limited by compute or by data.

## Plan and dates

Team 5's own target dates.

| Step | What | By |
|---|---|---|
| 1 | Plan, decisions (this PR) | Sun 29 Nov, done |
| 2 | Kaggle speed check (2,048 measured; 4,096 out of memory); `run.head_chunk` (85d9b5bd) | Mon 30 Nov, done |
| 3 | Run A: 2,048 against 4,096 on T4's 82M model (4,096 fits, no worse) | Mon 30 Nov, done |
| 3b | The third arm, 2,048 then 4,096 (the same within noise; on one GPU, 4,096 about 17% slower) | Mon 30 Nov, done |
| 4 | Results added here; #891 ready for review | Tue 1 Dec |
| 5 | The proposed protocol test | TSAI, if TSAI takes it |
