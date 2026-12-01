# Training recipe (lead addition 10) and two go/no-go gates (lead addition 12)

**Owner:** @deepjyotisaha (Team 5). **PR:** #893. **Builds on:** the week-4 recipe (#713), dry run 2 (#869), packed rows (#890).
**Status (30 Nov).** The two recipe tests ran as **early screens** on Kaggle and Colab T4s (fp32, about 7.4M real tokens per run, one seed per screen), below TSAI's protocol (49M to 100M parameters, 100M to 500M tokens, at least 2 seeds). Every recipe change here is **proposed, to be tested** on TSAI's proxy runs. The team-GPU job request (`jobs/2026-11-29-recipe-tests.md`) is **not requested**: TSAI does not fund these runs (05 Architecture, 30 Nov). Results: section 4. #890 is merged.

**In one paragraph.** The main run needs one training recipe in which every number has a source. This note takes dry run 2's recipe setting by setting, reads dry run 2's own record, and proposes to keep most settings. Two were tested as early screens, on dry run 2's model with 6 routed experts (82.0M parameters), 3 packed rows of 2,048 per step, 1,221 steps:

- **Batch size:** at equal tokens and today's learning rates, 3 rows per step trained better than 8 or 16. **Keep today's batch**; try a larger one only together with a higher learning rate.
- **z-loss (1e-4):** it lowers the output scale on both seeds, but **does not help held-out text** (0.065 better on seed 1234, 0.080 worse on seed 1235), and its late gradient spikes are about twice the control's. **Not proposed**; the switch stays for the main run, with mean z logged, in case the output scale grows at size.

Two findings came with them:

- **At 3 packed rows, clipping at 1.0 is on for every step**; the gradient norm stays around 2. Proposed: set the clip threshold from the main run's own gradient norms.
- **Checkpoint averaging adds little** (at most 0.010 bits per byte): not proposed.

The tests rank options at this size; they do not show how the recipe behaves at the main-run size. **The main-run batch size stays open** (section 12).

Contents: 1. What it delivers · 2. Starting point · 3. The recipe, setting by setting · 4. The two tests (early screens) · 5. What changed on 29 Nov to make the tests runnable · 6. Checks before the request · 7. Proposals for TSAI's feedback · 8. Gates · 9. TSAI's review and what changed · 10. What it cannot tell · 11. Plan · 12. Follow-ups after the six runs

## 1. What it delivers

1. **Recipe.** The learning-rate schedule, the batch size, how the learning rate is reset after each growth stage, guards against loss spikes (z-loss, QK-norm, gradient clipping) and checkpoint averaging, each with its current value, dry run 2's evidence and its source.
2. **Two tests:** z-loss, and the batch size with packed rows, run as early screens (section 4).
3. **The two gate values for the main run:** the router-evenness line and the tokens-per-second floor, for @asraj's gate sheet and checker (#951, merged: `lab5/go_no_go/gates_v1.yaml`, `check_gates.py`), which already run every gate on a run's `metrics.jsonl` (section 8).

Who does what (#893, 28 Nov): the learning-rate reset after growth is @udisinghania's (#897); the gate sheet and checker are @asraj's (#951); the recipe, the two tests and the two threshold values are this note's.

## 2. Starting point

- #713 set the WSD schedule (5% warm-up, flat, 10% linear decay to zero) and added head SGD and TST as switches, off by default.
- TSAI's Lab 5 optimizer rule: Muon on every 2D matrix, including the embedding projection, the head matrices and the router; AdamW only on 1D parameters; no weight decay on Muon. The recipe follows it: the trainer records the grouping `all_2d_muon_0d_1d_adamw` (81.85M parameters on Muon, 0.14M on AdamW in the test model).
- Dry run 2 (#869, `results/dryrun2-1234`): 222 of 1,221 steps were clipped (18.2%): all 61 warm-up steps, 93 of steps 62 to 200, and 68 after. The largest gradient norm before clipping was 26.9, at step 1; after step 200 the median is below 1 and the largest 1.7 (`run_report.py`). 8.4M real tokens in 1,221 steps, about 6,880 per step, in rows that were 41.8% real tokens.

## 3. The recipe, setting by setting

Current state: dry run 2's recipe (`configs/arms/dryrun2.yaml`, which inherits `exp2_muon.yaml` and `t2.yaml`). Evidence: dry run 2's `metrics.jsonl`, read on 29 Nov.

| Setting | Current state | Dry run 2's evidence | Proposal | Source |
|---|---|---|---|---|
| Peak learning rates | Muon 0.006, AdamW 0.001 | Trained to the end without diverging; not tuned at the lab's batch size | **Keep.** The batch choice keeps the real tokens per step these rates were given for | TSAI, 22 Nov: "a starting point, not a tuned answer"; `dryrun2.yaml` (#713) |
| Schedule (WSD) | 5% warm-up (steps 1 to 61), flat, 10% linear decay to 0 (steps 1,100 to 1,221) | The decay took training loss from 5.49 to 5.40, about the flat phase's own pace; the last ~50 steps added nothing (5.403, then 5.404). Held-out bits per byte is too noisy to tell schedules apart (2.16 at step 0, up to 2.44, 2.06 at the end) | **Keep.** The decay length and a floor are questions for TSAI | #713: `warmup_frac: 0.05`, `decay_frac: 0.1`, `final_lr_frac: 0.0`; 5% from TSAI's "roughly 4-5%" (Team 5 decision B8) |
| Optimizer internals | AdamW 0.9 / 0.999, eps 1e-8; Muon momentum 0.95, Nesterov, 5 Newton–Schulz steps | The gradient norm settles by itself (median 22.5 at steps 1 to 5, below 1 after step 200) | **Keep** | AdamW: harness `runtime.yaml`, the Adam and AdamW defaults. Muon: Team 6 `models/optim.py` (0968eb8), as in Muon's write-up (Jordan, 2024) |
| Weight decay | None on Muon; AdamW 0.0 | Cannot show anything: each token is seen once in 8.4M tokens | **Keep;** asked TSAI whether it holds at the main-run length | TSAI, 21 Nov (no weight decay on Muon); `t2.yaml`; why we ask again: Liu et al. (2025) |
| Head SGD-momentum | Off | Not used | **Keep off** | TSAI, 21 and 22 Nov: optional, unconfirmed at scale |
| Gradient clip | Norm 1.0 | Dry run 2 (8 padded rows, 16 experts): clipping mostly early, median norm about 0.8 after step 200. **The screens (3 packed rows, 6 experts): every step clipped**, median norm about 2.1 in the last quarter (section 4); T2's run A (#891) too | **Proposed, to be tested:** keep a clip, but set its threshold from the gradient norms seen in the main run's own first steps (for example a small multiple of their median), not a fixed 1.0. Which difference (rows, packing, experts) raises the norm is not isolated | `t2.yaml`: `run.grad_clip: 1.0` |
| Batch size, tests | 8 padded rows of 2,048 (about 6,880 real tokens per step) | With packed rows (99.5% fill) the same 8 rows would carry about 16,300 real tokens, 2.4 times as many | **3 packed rows** (about 6,130 real tokens per step). **Screened:** at equal tokens it beat 8 and 16 rows (section 4) | `t2.yaml`: `batch_size: 8`; #890: 99.5% packed fill on the 41 shards; #869: 41.8% fill |
| Batch size, main run | Not set | None at the main-run size: the tests run at 82M parameters and about 6,110 real tokens per step | **Open.** The screen shows that more tokens per step do worse **at today's learning rates**, at this size and this early. So: do not raise the batch without raising the rate; a critical-batch sweep with retuned rates (section 12) would measure the best value; TSAI's recipe value or a batch warm-up are the alternatives. It is set as tokens per step: `rows` in the loader's stage and `run.batch_size` in the trainer; at 4,096 (#891's proposal), rows = tokens per step &divide; 4,096, so tokens per step come in steps of 4,096 (the proxy's 3 &times; 2,048 has no 4,096 equivalent; 2 &times; 4,096 is the nearest, as #891's run A used) | Reference: the TST paper (arXiv 2605.06546) trained at 2M tokens per step for 270M to 3B models and 8M for a 10B MoE |
| z-loss | None | No direct evidence (z was not logged); early clipping is mostly the random start | **Screened, 2 seeds: not proposed.** It lowers mean z by about 2 on both seeds, but held-out is better on one seed and worse on the other (-0.065, +0.080), training loss is about 0.01 higher, and late gradient spikes are about twice as large (section 4). Keep the switch and log mean z in the main run | PaLM (Chowdhery et al., 2022) |
| Checkpoint averaging | None: only the final weights are kept | Held-out bits per byte moves by up to 0.3 between nearby evaluations, the kind of wobble averaging smooths | **Scored, not proposed:** averaging over the decay gains at most 0.010; the late flat phase is clearly worse (section 4) | LAWA (Kaddour, 2022); Sanyal et al. (2023); Hägele et al. (2024) |
| QK-norm | None | No attention problem seen (attention scores were not logged) | **Proposal, not screened** (section 7): the switch and arms are in this PR; its screen did not run | Wortsman et al. (2023); OLMo 2 |
| Reset after growth | Not defined | — | **@udisinghania's rule** | #897 |

## 4. The two tests: early screens (30 Nov)

**Why screens, not the team GPU.** The job request (`jobs/2026-11-29-recipe-tests.md`, kept as the written plan) is **not requested**. TSAI, 05 Architecture, 30 Nov: "TSAI does not fund about 48 GPU hours for these six arms. Your 7.5M-token results stay as early screens. Label them that way in #893 (one seed, about 7.5M real tokens, below the 100M to 500M protocol), and keep "proposed, to be tested" on every recipe change."

**Setup, every screen:** dry run 2's T2 shape with 6 routed experts (82.0M total, 44.2M per token, inside TSAI's 49M to 100M), packed rows (#890) with SDPA and the document mask, dry run 2's recipe (Muon 0.006, AdamW 0.001, WSD 5% / flat / 10% decay, clip 1.0), fp32 on T4s, the same training file and order. Evidence: `jobs/evidence/2026-11-30-recipe-screens/`, with a `RESULT.md` in each folder.

| Screen | Where | Arms | Seed |
|---|---|---|---|
| Session 1 | Kaggle, two T4s side by side | control, z-loss (both with weight snapshots for averaging) | 1234 |
| Session 2 | Colab, one T4 | 8 rows (458 steps), 16 rows (229 steps): the same tokens as the control | 1234 |
| Session 3 | Kaggle, two T4s side by side | control, z-loss | **1235** |

### Batch size at equal tokens (sessions 1 and 2)

| Rows per step | Steps | Training loss, 6.5 to 7.3M tokens | Held-out bpb at the end | Clipped steps |
|---|---|---|---|---|
| **3 (control)** | 1,221 | **5.66** | **2.128** | 1,221 of 1,221 |
| 8 | 458 | 5.82 | 2.295 | 446 of 458 |
| 16 | 229 | 6.14 | 2.356 | 224 of 229 |

- **At equal tokens and today's learning rates, fewer rows per step trained better:** 0.16 and 0.49 nats lower training loss, 0.17 and 0.23 lower held-out bits per byte.
- **No speed gain from more rows here:** each step runs one row at a time.
- **The learning rate was not raised for the larger batches,** so this reads "keep the batch at today's recipe", not "a larger batch can never win".
- Corrected 30 Nov: an interim version used #892's A0 run as the control, but A0 trains 8 unpacked rows.

### z-loss 1e-4 (session 1, seed 1234; session 3, seed 1235)

| Arm | Seed | Training loss, last 50 steps | Held-out bpb at 300 / 600 / 900 / 1,200 / 1,221 | Mean z, last 50 steps | Clipped steps |
|---|---|---|---|---|---|
| Control | 1234 | 5.561 | 2.387 / 2.341 / 2.299 / 2.127 / **2.128** | 18.4 | 1,221 of 1,221 |
| z-loss | 1234 | 5.573 | 2.366 / 2.320 / 2.199 / 2.063 / **2.063** | 16.4 | 1,221 of 1,221 |
| Control | 1235 | 5.544 | 2.410 / 2.355 / 2.242 / 2.071 / **2.068** | 18.2 | 1,221 of 1,221 |
| z-loss | 1235 | 5.552 | 2.414 / 2.340 / 2.271 / 2.150 / **2.149** | 16.2 | 1,221 of 1,221 |

- **z-loss lowers the output scale on both seeds** (mean z 16.4 against 18.4; 16.2 against 18.2), as it is meant to.
- **It does not help held-out text:** 0.065 better at seed 1234, **0.080 worse at seed 1235**. The gaps are the size of the control's own seed spread (2.128 against 2.068).
- **Training loss is a little higher with it** on both seeds (by about 0.01), and **its largest late gradient norms are about twice the control's** (32.1 against 14.7; 28.2 against 12.8).
- **Read:** not proposed. The switch stays, with mean z logged in the main run, in case the output scale grows at size, where PaLM used it.
- **It does not change clipping:** both arms clip on every step.

### Checkpoint averaging (session 1's snapshots)

| Arm | Final weights (step 1,221) | Average over the decay (1,101 to 1,221) | Average over the late flat phase (1,001 to 1,081) |
|---|---|---|---|
| Control | 2.127 | 2.117 | 2.207 |
| z-loss | 2.063 | 2.065 | 2.135 |

Averaging over the decay gains at most 0.010; the flat phase, not yet decayed, is clearly worse. **Not proposed** on this evidence.

### Clipping, spikes and evaluation wobble across runs

`recipe_evidence.py` and `recipe_evidence.md` read the same measures from dry run 2 and #892's runs (8 unpadded rows): clipping mostly early, loss spikes at the same steps in every arm (the data, not instability), held-out bits per byte moving by 0.15 to 0.34 between evaluations. **At the screens' 3 packed rows, clipping is on for every step** (median gradient norm about 2.1 in the last quarter); T2's run A (#891: 4 &times; 2,048 or 2 &times; 4,096 packed) clipped on every step too. What raises the norm (rows, packing, experts) is not isolated.

The arms (`configs/arms/recipe/`):

| Arm file | Changes from its parent | Rows per step | Real tokens per step (about) | Attention | Used for |
|---|---|---:|---:|---|---|
| `control.yaml` | From `dryrun2.yaml`: 6 routed experts; packed rows, pool 16; 3 rows; SDPA; the mean-z log on (`z_loss_weight: 0.0`, no penalty) | 3 | 6,130 | SDPA with the mask | The control for both tests |
| `z_loss.yaml` | `z_loss_weight: 1.0e-4` | 3 | 6,130 | SDPA | Test 1 |
| `batch_8rows.yaml` | `batch_size: 8` | 8 | 16,300 | SDPA | Test 2 (16 rows: `control.yaml` with `batch_size: 16`, set in the screen's notebook) |
| `qk_norm.yaml` | `qk_norm: true`; eager; `track_attn_scores: true` (screen only) | 3 | 6,130 | Eager | QK-norm screen (proposal, not run) |
| `control_scores.yaml` | `qk_norm: false`; eager; `track_attn_scores: true` (screen only) | 3 | 6,130 | Eager | The QK-norm screen's control |

## 5. What changed on 29 Nov to make the tests runnable

- **#890's packed-row code merged into this branch**, so one branch has both the T4 switches and packing. Two small conflicts, both resolved by keeping both sides:
  - `week2/config.py`: the allowed `run` keys. This PR added `z_loss_weight`; #890 added `pack` and `pack_pool`.
  - `week2/model.py`: the attention input. This PR applies QK-norm to the query and key; #890 passes per-document positions to the rotary step. Now: project, QK-norm if on, then the rotary step with the per-document positions.
- **A z-loss bug fixed.** The trainer computes the next-token loss on one of two paths. The plain path passed packed rows' document ids and positions to the model; the z-loss path (`scored_ntp_and_z`, written before packing) did not. On packed rows, a document would then have attended to the documents before it in the row, and its positions would not have restarted: the z-loss arm would have trained on a different task from the control. Now both paths pass the same segments; test `test_packed_rows_pass_their_segments`.
- **The control moved to packed rows** (3 rows, SDPA) and `batch_8rows.yaml` was added (D11).

## 6. Checks before the request

Full record: `jobs/evidence/2026-11-29-recipe-tests/test-log.md`. Laptop CPU: every GPU arm through the job's own script, with the real 82.0M model, the frozen p1536 tokenizer and the raw P32 byte table, cut to fit a CPU (a 64-token context, fp32, seed 1234).

| Arm | Positions per step | Loss, steps 1 to 4 | Mean z, step 1 | z-loss term, step 1 | Gradient norm, step 1 | Held-out bpb, step 0 / 4 |
|---|---:|---|---:|---:|---:|---|
| control | 192 (3 rows) | 10.484, 10.188, 9.455, 9.077 | 15.018 | 0 | 22.664 | 3.2117 / 2.7379 |
| z-loss | 192 | 10.484, 10.188, 9.455, 9.078 | 15.018 | 0.02255 | 22.701 | 3.2117 / 2.7377 |
| 8 rows | 512 (8 rows) | 10.534, 9.592, 9.024, 9.094 | 15.080 | 0 | 20.284 | 3.2117 / 2.6821 |

- All three arms run on packed rows, with the row counts as set.
- The z-loss term is the PaLM penalty: 1e-4 × 15.018² = 0.02255, matching the logged term to four digits. It acts through the gradient (step-1 norm 22.701 against 22.664).
- **Averaging, end to end:** snapshots of steps 4 to 8, their average (`average_weights.py`), and each scored through the trainer's step-0 evaluation (`--init-weights`). The step-8 snapshot scores 2.6218, exactly what the trained model scored at step 8. The average scores 2.6466, worse here, as expected while the loss still falls fast. The real runs take their snapshots late, where averaging is meant to help. This checks the path, not the method.
- Unit tests: `tests/test_recipe_switches.py`, 15 passed (z-loss, the config values, averaging, QK-norm). Team 5 suite: 346 passed, 12 skipped, 1 failed. The failure, `test_week2_kas_terms.py::test_confirmed_parameter_names_are_grouped_with_the_output_head`, fails the same way on main alone (d3fb672b), after main's change to Muon grouping; this PR does not touch it.

## 7. Proposals for TSAI's feedback

Two other candidates, open to TSAI's feedback (asked on #893, 29 Nov). Averaging was scored on session 1's snapshots (section 4: not proposed). QK-norm's switch and arms are in this PR; its screen did not run.

- **QK-norm** (Wortsman et al. 2023, OLMo 2): an RMS norm on each head's query and key before RoPE (`model.qk_norm`). The largest attention score per layer is logged only with **`model.track_attn_scores: true`, a screen-only switch**: it reads the score back to the host in every layer, which syncs the device each step, so it is off by default and the trainer refuses it outside smoke runs (TSAI's review, 30 Nov). It changes the model, and dry run 2 shows no attention problem, so it is lower priority. Proposed: a Colab screen of `qk_norm.yaml` against `control_scores.yaml`.
- **Checkpoint averaging** (LAWA, Kaddour 2022; Sanyal et al. 2023; Hägele et al. 2024): weight-only snapshots (`--weight-snapshots`), `average_weights.py`, and the average scored through the trainer's step-0 evaluation (`--init-weights`). Scored on session 1's snapshots: the decay average gains at most 0.010, the flat-phase average is worse. The tools stay in this PR, if TSAI wants a decay average in the main run.
- **Questions for TSAI:** is a Colab smoke screen enough for these two? Which averaging variant matters most for the main-run plan? Is 10% decay to 0 what you expect for the main run? Does "no weight decay" hold at the main-run length?

## 8. Gates

The gates are checked by @asraj's checker from #951 (merged): `lab5/go_no_go/check_gates.py` reads `lab5/go_no_go/gates_v1.yaml` and reports pass, fail or pending for each gate from a run's `metrics.jsonl`. This PR adds no checker of its own; it supplies two of the sheet's values.

| Gate in `gates_v1.yaml` | Value now in the sheet | What T4 supplies |
|---|---|---|
| `router_evenness` | Busiest expert under 5 times the even share in every layer at every recorded step; no idle expert after step 200 | **Keep the sheet's values.** #892 (T3, merged 30 Nov) supports both: A4b+A7, its passing arm, never went above 31.25% (5 &times; the even share at 16 experts; highest 30.9%) and had no idle expert after step 200. A0's early collapse (above the line before step 200) is why the line holds at every step and the idle rule starts at step 200 |
| `throughput` | Real tokens per second at least the rate that finishes the token budget in the time budget; `idle_allowance: 0.10`; the budgets stay empty until posted | The sheet now uses them (`idle_allowance: 0.24`, `packed_fill_min: 0.90`). Added from the screens: on a T4 in fp32 the 82M model ran 1,573 to 1,786 real tokens per second at 3 packed rows; at 4,096 a token costs about 17% more on one GPU for this small model (#891). The floor itself waits for the token and time budgets. **Measure the rate at the main run's length:** if 4,096 is adopted (#891), the floor and the measured rate are both at 4,096. Likewise the loss gates compare held-out bits per byte at the window their fit and baseline used (#891's evaluation rule) |

## 9. TSAI's review and what changed

TSAI reviewed the first version on 28 Nov.

| TSAI's point | What changed |
|---|---|
| Name the two tests and the machine | Section 4: z-loss and batch size, the 82.0M model, packed rows, 1,221 steps, two seeds, the team GPU in bf16; the job request |
| Keep "behaviour at the main-run size" as a limit of the evidence, not a claim | Section 10 |
| Make sure the dates do not read as dates TSAI gave | Section 11 |

"This stays a draft until the code and evidence are in": the code and the CPU evidence are in; the evidence is the early screens (section 4).

TSAI, 30 Nov (05 Architecture): no funding for the 100M-token runs; label the 7.5M-token results as early screens and keep "proposed, to be tested" on every recipe change. Done: the status line, section 4 and every proposal above.

## 10. What it cannot tell

This is a limit of the evidence, not a claim about the main run.

- **Size and length:** the tests run 1,221 steps at 82M parameters. They rank options at this size, and do not show how the recipe behaves at the main-run size or length.
- **Tokens and seeds, below TSAI's protocol:** each screen sees about 7.4M real tokens (the batch screen holds tokens equal), one seed per screen (two for z-loss). TSAI's protocol is 100M to 500M tokens and at least 2 seeds; TSAI tests what matters on its own proxy runs.
- **Length:** the screens ran at 2,048. Their findings are in tokens per step, so they carry to 4,096 (#891's proposal) at half the rows.
- **Batch size:** the screen kept TSAI's learning rates. A larger batch usually wants a higher learning rate, so 8 and 16 rows doing worse may be the rate, not the batch; and at 7.4M tokens training is early, where small batches win. The screen shows that a larger batch does not work at today's rates; it does not give the main-run batch size (section 12).
- **Clipping:** the screens show clip 1.0 always on at 3 packed rows; which difference from dry run 2 raises the gradient norm is not isolated.

## 11. Plan

These are Team 5's own target dates, not dates set by TSAI.

| Step | What | Target |
|---|---|---|
| 1 | Approach note (this PR) | Sat 28 Nov, done |
| 2 | Recipe plan for TSAI's review (#893 comment), switches and tests | Sun 29 Nov, done |
| 3 | Packed rows in, the job request and its CPU checks | Sun 29 Nov, done |
| 4 | The two tests as early screens (Kaggle, Colab); the job request not requested | Mon 30 Nov, done |
| 5 | Results, the recipe proposals and the gate values (this note); #893 ready for review | Tue 1 Dec |
| 6 | The follow-ups (section 12), for TSAI's proxy runs | With step 5 |

## 12. Follow-ups after the six runs

Proposed to TSAI with the results, for TSAI's own proxy runs (not job requests: TSAI does not fund these, 30 Nov).

**One order, with #891:** run #891's length test first; run these follow-ups at the length that wins. #891's winning arm is then also their control, which saves one arm per seed.

| Follow-up | Question | What it would run | Size | When it matters |
|---|---|---|---|---|
| **Critical-batch sweep** | What batch size should the main run use? | The test model (82M) at about 4 batch sizes (for example 3, 8, 16, 32 packed rows), each with 2 to 3 learning rates, 1 seed first; compare the compute to reach the same loss. The critical batch is where a larger batch stops cutting the steps needed | About 8 to 12 runs, about 12 to 18 GPU hours (each 82M run is about 1.5 hours: six runs, about 9) | Needed for a measured main-run batch size. Cheaper path: a one-seed screen on Kaggle or Colab first, then the best two on the team GPU with 2 seeds |
| **100M-token recipe test** | Do the kept settings hold at TSAI's protocol length (100M to 500M tokens)? | The control and the best arm at about 100M real tokens | About 48 GPU hours | If TSAI wants the protocol length before the main run |

**Reading the batch screen for the sweep:** 8 and 16 rows were clearly worse than 3 at the same learning rates, so a larger batch needs a retuned rate, and the sweep (2 to 3 rates per batch) is the way to a measured main-run batch. **Alternatives to a sweep:** TSAI sets the main-run batch size from published practice, or the main run uses a batch warm-up.
