# How the model reaches long context: approach (Lab 5, lead addition 11)

**Author:** GitHub @vpw · Team 5 (Architecture, core member). Approach note with the code, needle test and toy results in this PR.

**Brief item (Team 5, lead addition 11):** "Context. Plan how the model reaches long context (the position-free recalibration phase, a longer-sequence stage, or both). Which stage trains at which length?"

## Scope and split

- **#891 (Deepjyoti)** owns the length schedule: which stage is at 2,048 and 4,096, what changes at each switch, the packing link, and the speed-up review. This note takes #891's stages as given and does not restate them.
- **Design task 5b (Shivanshu)** owns *when* DroPE is introduced: the fraction of the token budget, the recalibration tokens, the learning rate. He said on 28 Nov that the timing is neither chosen nor measured. **This note does not choose them.** It lists what the sources say and what a test would need.
- **This note** owns the path from the training length to a longer usable context: the options, what each costs the trainer and loader, the evaluation that would tell them apart, and what is missing from the code today.
- **Instruction from the lead, 29 Nov (Shivanshu, in G5):** the DroPE fraction, recalibration tokens, sequence length and learning rate are not chosen and not measured; do not propose values; do not run the DroPE arms; 5b stays unmeasured until the 49M to 100M test exists. This note follows that. Everything below that needs a DroPE value or a DroPE run is **on hold**; the position-free switch and QK-norm are code only, and the only model run so far is the RoPE-only toy baseline at the end of this note.
- #891's 29 Nov proposal is to train at 4,096 from the start (fallback: 2,048, then 4,096); Shivanshu says it is a proposal, not a config change, and `data.seq_len` stays empty. This note does not choose between the two schedules. The needle test is written for either: its multiples are of whatever the training length is.
- #825 (`docs/long_context_plan.md`) is the base: start at 2,048, extend to 4,096 first, defer 8,192. Its Week 3 SmolLM-135M test is the only context-extension measurement in the repo.

## What it delivers (in this PR, by Wed 2 Dec 07:00 IST)

1. An options table: (a) RoPE scaling (YaRN or NTK) with no training, (b) a longer-sequence training stage, (c) DroPE recalibration, (d) a combination. For each: compute cost, code needed in the G5 trainer and loader, risk, and the evidence for it, with every number marked **measured here / cited from a source / estimated**.
2. A recommended ordering for the main run at "the production scale TSAI sets", with the condition under which each stage is skipped.
3. The long-context test, defined so a reviewer can run it: a synthetic needle test at 2x, 4x and 8x the training length, plus short-context bits per byte on the frozen held-out bytes. The frozen held-out set has only 15 documents of 4,096 tokens or more (#825), so it cannot decide this by itself.
4. A small-model test plan at 49M to 100M parameters (100M to 500M tokens, at least 2 seeds, same held-out bytes, tokens per second and peak memory reported), with the gradient-coverage check of #953 on every fast-path arm.

## What I found in the code today (measured here, `upstream/main` 493e8da3)

| Question | Answer | How to check |
|---|---|---|
| Can the G5 model run with no position signal? | Almost. `GQA.rotary` with `rotary_fraction: 0` has `rotary_dim = 0` and returns its input unchanged, so the layer is position-free. At the time of this check `week2/config.py` `validate()` rejected it ("rotary_fraction must be 0.5 or 1.0"); this PR now accepts 0, 0.5 and 1.0. | Build a `LanguageModel` with `rotary_fraction=0.0`; `rotary(x)` is the identity. On `upstream/main` 493e8da3 `validate(config)` returned that error; with this PR it does not. |
| Is the position-free model still order-aware? | Yes, through the causal mask: the last-position logits change when the earlier tokens are permuted. (Expected for a causal decoder; it is why NoPE works at all.) | Same build; compare `model(ids)[0,-1]` for a permuted prefix. |
| Does the attention have QK-norm? | Not at 493e8da3. It has since come in through #893 as `model.qk_norm` (default off); this PR does not add it. | `grep -n "qk_norm" harness/week2/model.py`. |
| Does the trainer need a position-free switch beyond that? | The documented arm `attn3_prope_half.yaml` uses `rotary_fraction: 0.5`; there is no arm with no positions and no recalibration schedule. | `ls configs/arms`. |

So the first code change a DroPE test needs is small: allow `rotary_fraction: 0` in `validate()` (done in this PR), and have optional QK-norm behind a flag that defaults to off (done by #893, not here), so dry run 2's arm and its hashes do not change. The gradient-coverage check (#953) and the existing tests cover the position-free switch, and `dryrun2.yaml` is not touched.

## What the sources say (cited, not measured here)

Provenance: the numbers below were read from the papers' HTML by a fetch tool. "Table" rows were read verbatim; rows marked *(summary)* came from a model summary of the page and must be checked against the paper before anyone relies on them.

**DroPE (Gelberg et al., arXiv 2512.12167).**
- Recipe: take a RoPE-pretrained model, remove the positional embedding, continue training for a short recalibration phase "performed at the original context length". QK-norm is used during recalibration; softmax temperature scaling is applied only at evaluation on longer inputs *(summary)*.
- Budgets *(summary)*: SmolLM-360M recalibrated with three token budgets, about 5%, 10% and 20% of its pretraining tokens; SmolLM-1.7B about 2%; Llama2-7B about 0.5%. The paper states token counts, not these fractions; the percentages are my arithmetic on them.
- When to drop *(summary, App. D.1)*: validation perplexity 23.77 if dropped at step 0 (NoPE), 22.42 at 8K, 21.73 at 14K, 21.72 for RoPE with no drop, so later is better in that from-scratch setup (about 494M parameters, 1,024-token context).
- Needle test at 2x / 4x / 8x of the training length, SmolLM, Table 10 (verbatim): RoPE-NTK 29.84 / 14.37 / 7.19; YaRN 48.25 / 25.62 / 12.18; LongRoPE2 44.20 / 26.20 / 16.45; DroPE 74.92 / 55.00 / 52.20.
- Open conflict inside the paper: the main text gives a peak learning rate of 1e-3 (summary), App. D.3 says the default is 3e-4 (verbatim), and Table 11 shows that 1e-3 without QK-norm is much worse than with it (6.334 vs 2.496 loss, verbatim). The learning rate is a decision for 5b, and this conflict is a reason to test it, not to copy it.
- Validated up to 7B on RoPE transformers *(verbatim, intro)*. No source tests it on a large sparse MoE.

**LightningLM report (arXiv 2606.07404), the course's own reference.**
- Contexts (verbatim abstract and Table 16): early stages (2B, 5B) at 4,096; the 9B and 120B stages at 8,192. A schedule of two lengths, not a smooth curriculum.
- DroPE *(summary)*: not used for 2B or 5B; switched on at 9B at step 53,708 with QK-norm, with about 2,800 steps of recalibration before the anneal; on throughout at 120B.
- Long-context reach was **not measured** in that report *(summary)*; its evaluation is held-out loss by domain. So it is evidence that the recipe trains, not that it extends context.

**This repo (#616, measured).** SmolLM-135M with no training: 4K input with original RoPE gives NLL 7.125; with static YaRN x2, 1.696; native 2K, 1.674. Three OpenWebMath documents, 512 targets each. It says YaRN removes the failure and does not show a gain from the extra prefix.

## Option table (not yet decided)

| Option | Needs from trainer/loader | Cost | Evidence today | Main risk |
|---|---|---|---|---|
| (a) YaRN or NTK scaling at inference, no training | A rotary scale factor in `GQA.rotary` | none | #616: removes the 4K failure on a 135M model; no multilingual or MoE result | short-context penalty (+0.021 NLL in #616); no gain from the prefix |
| (b) Longer-sequence training stage (4,096, later 8,192) | Re-pack at the new length (#890), same tokens per step, per-document `pos_ids` | attention cost per row; with packing the padding part disappears (#831) | schedule and costs in #825 and #891 | needs long same-document examples in the target languages; #825 finds the science tail is long, the Indic tail is not |
| (c) DroPE recalibration | position-free switch, optional QK-norm, a recalibration stage at the last training length | 0.5% to 20% of pretraining tokens in the cited runs, scale-dependent | Table 10 above, from 360M to 7B dense | not tested on MoE with KAS input; learning rate and fraction unresolved (5b) |
| (d) (b) then (c) | all of the above | sum | LightningLM does this at 9B and 120B, unevaluated at long context | cannot be separated without a test |

## Small-model test plan (49M to 100M, not run)

Arms, one change at a time, same data order, at least 2 seeds, same held-out bytes: RoPE baseline; RoPE plus YaRN at evaluation; RoPE with a 4K stage; RoPE then DroPE recalibration (QK-norm on and off); and the DroPE fraction at two values, supplied by 5b. **The two DroPE arms are on hold** (lead's instruction of 29 Nov); the RoPE baseline and YaRN-at-evaluation arms are not DroPE arms. Each arm reports bits per byte at the training length, the needle score at 2x/4x/8x, tokens per second, peak memory and the recalibration cost in tokens. Each fast-path arm also reports the gradient-coverage lists (#953). A rejected arm with numbers is a result.

## What it needs from others

Shivanshu (5b): the DroPE fraction, recalibration tokens and learning rate to test, or the statement that I may sweep two values. Deepjyoti (#891, #890): the stage table and the `pos_ids` field. Team 9: a long-context held-out set or approval of the synthetic needle. Team 6: loader limits at 8,192. Team 7: the memory budget at 4,096 and 8,192.

## What it cannot tell

Scale, depth and the data mix. A 49M to 100M dense or small-MoE test says nothing certain about a much larger model, and LightningLM's own long-context reach is unmeasured. Nothing here sets a production model size; that stays with TSAI.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This approach note, then the position-free switch and default-off QK-norm with tests. **Done Sun 29 Nov:** `rotary_fraction: 0` validates and is the identity; QK-norm was added meanwhile by #893 (same `qk_norm` flag, default off), so this branch dropped its own copy on the 2 Dec merge and keeps only the position-free switch. 4 new tests; Team 5 suite after the 2 Dec merge: 522 passed, 14 skipped, 2 failed. The two are Team 7 checkpoint-resume tests that also fail on clean `upstream/main` (98391116) in my environment (CPU, torch 2.5.1; the error says to restore on the lab's torch 2.14.1): `test_week2_kas_v2.py::ModelIntegration::test_team7_step_zero_and_committed_resume_with_real_kas_head` and the muon subtest of `test_week2_team7_checkpoints.py::Team7CheckpointTests::test_step_zero_commit_preserves_training_and_resumes`. A third test of that file (`test_precommit_recovery_preserves_initialization_and_resumes`, muon subtest) also fails on clean main there. Gradient coverage (#953 `scan`) on baseline, `rotary_fraction=0`, `qk_norm`, both: 0 uncovered of 47, 47, 51, 51 parameters on the tiny fixture. | Sun 29 Nov |
| 2 | Needle test and the cheap arms that are not DroPE (RoPE baseline, YaRN at evaluation). Done so far: needle test, toy RoPE baseline, toy position-free baseline. Not done: 49M model, YaRN arm | Mon 30 Nov (70%) |
| 3 | Options table filled with what exists; DroPE arms **only if the lead lifts the hold and gives the values** | Tue 1 Dec |
| 4 | Final note with evidence | Wed 2 Dec, 07:00 IST |

## Needle test script (Sun 29 Nov)

`needle.py` (this folder) is the synthetic needle test: a key and value hidden once at a chosen depth in filler token ids, the same key repeated at the end, scored on the value tokens (teacher-forced accuracy and NLL) at 1x, 2x, 4x and 8x the training length. It works on token ids, so it needs no tokenizer and no natural long text. Built-in controls: chance level, a no-needle copy of every episode (must fall to chance), and the 1x row (the RoPE baseline must be clearly above chance there, or a long-length zero says nothing). Command: `python teams/05-architecture/lab5/long_context/needle.py --selftest --train-len 32 --episodes 4`.

Measured so far: only the construction. `tests/test_lab5_needle.py` (7 tests) checks the layout, that the key is unique, that an oracle predictor scores 1.0 and falls to chance without the needle, and that a uniform predictor sits at chance. The tiny fixture at random init is at chance (0.111) and scores the same with and without the needle. No trained model has been scored: checkpoint loading is not wired (`--selftest` only), and the first real score needs a trained arm.

## Toy RoPE baseline, CPU (Sun 29 Nov): first measured numbers

Command (per seed; about 35 minutes with scoring to 32x, two seeds in parallel on 2 CPUs): `python teams/05-architecture/lab5/long_context/train_toy.py --seed 1234 --out results/needle_toy_rope_seed1234.json` (seeds 1234 and 1235; raw results in `results/`).

Setup: week2 model, 611,904 parameters (4 layers, width 64, 4 query and 2 key/value heads, 4 routed experts, RoPE theta 10,000, vocabulary 64), trained 1,500 steps of 32 episodes at length 64 on the needle task itself (key 3 tokens, value 2 tokens, depth uniform), AdamW at 3e-3, loss on the value tokens only. Scored by `needle.py` on fresh episodes: 40 per cell, 5 depths, chance 0.062.

| length | mult | seed 1234 acc | seed 1235 acc | no-needle acc (both seeds) |
|---|---|---|---|---|
| 64 | 1x | 1.000 | 1.000 | 0.050, 0.048 |
| 128 | 2x | 0.980 | 0.997 | 0.062, 0.055 |
| 256 | 4x | 0.955 | 0.948 | 0.048, 0.082 |
| 512 | 8x | 0.735 | 0.703 | 0.068, 0.075 |
| 1,024 | 16x | 0.253 | 0.100 | 0.060, 0.045 |
| 2,048 | 32x | 0.275 | 0.152 | 0.085, 0.057 |

Reading it: the controls pass (1x is at 1.0 and the no-needle runs are at chance), so the test can tell retrieval from guessing. The RoPE baseline holds to 4x, loses about a quarter of its accuracy at 8x, and collapses at 16x and 32x (0.10 to 0.28; chance is 0.062), with the same pattern in both seeds. The two seeds differ by 0.15 at 16x, so the exact values there are noisy. The 1x to 8x numbers are identical in a second full run, so the script is deterministic. Accuracy at 8x is lowest at the middle depths (0.60 to 0.74), but that is one pattern across five depths and 40 episodes each, not a finding.

What this does not show:
- It is a toy mechanism check, not language-model pretraining: no natural text, no tokenizer, 0.6M parameters, and the model was trained on the recall task directly. It says nothing about the 49M to 100M scale.
- RoPE did not collapse at 2x to 4x here, so any position-free arm could only show a gain from 8x upward. The 16x and 32x rows were added by a rerun with `--save`; the weights are kept out of the repo.
- Two seeds, one configuration. The 8x gap between seeds (0.735 and 0.703) is a measure of seed noise at that point.
- No QK-norm arm and no recalibration have been run, and no DroPE arm (fraction, recalibration, sequence length or learning rate) will be until the lead lifts the hold (29 Nov instruction). The lead allowed the from-scratch position-free toy below (G5, 30 Nov), as a mechanism check, not design task 5b.

## Toy position-free baseline, CPU (Mon 30 Nov): mechanism check, not design task 5b

The lead allowed this arm in G5 on 30 Nov: a toy trained from scratch with positions off, no recalibration and no chosen fraction is a mechanism check at the same 0.6M needle size. It is not design task 5b, and it is not a DroPE arm (no fraction, no recalibration, no sequence-length or learning-rate choice). `data.seq_len` stays empty.

Command (per seed; about 12 minutes of training, then scoring to 32x, two seeds in parallel): `python teams/05-architecture/lab5/long_context/train_toy.py --seed 1234 --rotary-fraction 0 --out results/needle_toy_posfree_seed1234.json` (seeds 1234 and 1235; raw results in `results/`). Everything else is identical to the RoPE baseline above: 611,904 parameters, 1,500 steps, length 64, AdamW at 3e-3, 40 episodes per cell, chance 0.062. Final training loss 0.0003 in both seeds.

| length | mult | RoPE seed 1234 | RoPE seed 1235 | position-free seed 1234 | position-free seed 1235 | position-free no-needle (both seeds) |
|---|---|---|---|---|---|---|
| 64 | 1x | 1.000 | 1.000 | 1.000 | 1.000 | 0.042, 0.060 |
| 128 | 2x | 0.980 | 0.997 | 1.000 | 1.000 | 0.068, 0.045 |
| 256 | 4x | 0.955 | 0.948 | 1.000 | 1.000 | 0.057, 0.065 |
| 512 | 8x | 0.735 | 0.703 | 1.000 | 1.000 | 0.057, 0.055 |
| 1,024 | 16x | 0.253 | 0.100 | 1.000 | 1.000 | 0.057, 0.075 |
| 2,048 | 32x | 0.275 | 0.152 | 1.000 | 1.000 | 0.048, 0.062 |

Reading it: the controls pass (the no-needle runs are at chance at every length), and the position-free toy scores 1.000 in both seeds at every length to 32x, where the RoPE toy collapses. The task is content-based (find the matching key, copy the value), so a model with no positions has nothing to extrapolate, and the RoPE failure is a position-extrapolation failure. That is the mechanism the test was built to show.

What this does not show:
- It is a toy: 0.6M parameters, trained on the recall task itself, two seeds, one configuration. It is not language-model pretraining and says nothing about 49M to 100M, about natural text, or about what a position-free model loses on ordinary language modelling (not measured here).
- A perfect score also means this test cannot rank position-free variants against each other; it only separates them from RoPE at long length.
- No recalibration was involved, so it does not test the DroPE procedure, only the position-free end state at toy scale.

## DroPE switch: position-free setting plus the recalibration config read (6 Dec)

TSAI's closure item, "DroPE: turn the plan into a tested switch", and the lead's answer in G5: a tested switch is the position-free setting plus a config-read stub with no defaults for the recalibration stage. The recalibration run itself comes later.

- **Position-free setting:** `model.rotary_fraction: 0` (this note's earlier section; default stays 1.0).
- **Recalibration config read:** `lab5/long_context/recalibration.py`, `read_recalibration(config)`. It reads a `recalibration` block with four keys, `fraction`, `tokens`, `seq_len` and `lr`, and returns them. It has no defaults and chooses no value. A missing block, a missing or `None` key, a wrong type, a value out of range (`0 < fraction <= 1`; `tokens` and `seq_len` positive integers; `lr` positive) or an unknown key is refused with the key's name. It also refuses a model that is not position-free, because recalibration follows dropping RoPE. It neither requires nor forbids `model.qk_norm` (#893's flag, default off).
- **Tests:** `tests/test_lab5_recalibration.py`, 12 tests. The values in it are fixture values for the tests only and are not a proposal. A check that the tests can fail: three planted faults (skip the missing-key check, drop the upper bound on `fraction`, accept a non-position-free model) fail 10, 1 and 3 tests.
- **Gradient coverage:** `lab5/long_context/gradient_coverage_arms.py` runs #953's `scan` on the tiny fixture for baseline, `rotary_fraction=0`, `qk_norm` and both: 0 uncovered of 47, 47, 51 and 51 parameters (`results/gradient_coverage_position_free_switch.json`). It needs #953's `grad_coverage.py` present (run from its branch or after it merges). It says nothing about loss or speed.
- **Not here:** the recalibration run, any value for the four keys (production values are TSAI's, from the briefing), a change to `data.seq_len` (stays empty), and anything at 49M to 100M.
