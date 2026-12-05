# GRPO on one GPU: full fine-tuning, LoRA and Deletion Tuning side by side (Qwen2.5-0.5B, 1 to 2 Dec 2026)

**Scope.** A public-model method study on a 0.5B dense base model, with problems from Team 1's RL math pool. It makes no claim about the
capstone model or its data. It is the GPU follow-up that `lab5_grpo_dt_vs_fft.md` §2 item 4 says its CPU stand-in
cannot give: real reward, GPU time and memory.

**Evidence level: surrogate, one seed, 40 steps.** Each arm runs at its own learning rate (§1), so this is not a matched
comparison of the methods, and it does not rank them. The numbers below are from the rerun on the pool after #914. An
earlier run on pool v1 is not reported: 2 of its 439 training and 2 of its 256 held-out problems matched MATH test items.

Every number from this run is printed by `../rl-loop/pilots/grpo_dt_compare_20261129/report.py` from
`grpo_full_lora_dt_compare_evidence/` (its output: `report_output.txt`), except the weight counts in
`forgetting_models.txt` and the bf16 shares in `lora_bf16_retention.txt`, which their scripts print; the per-slice
forgetting changes, which are in `forget_<arm>.json`; the start and wait times in §1, which follow from the configs; and
two derived statistics, the per-arm detectable changes (1.96 and 2.8 standard errors) and the binomial standard error of
DT's step-1 gap. The paper's numbers come from `dt_paper_size_threshold.md` and
`../dt/paper_size_table.py`.

## 1. What was run

Three arms, each on its own 24 GB cloud GPU (Modal), spawned together on 1 Dec 22:54 IST. Each arm waited for a GPU: the
first started at 23:12 IST, the last more than half an hour after the spawn. All three ran to completion (40 of 40 steps,
no resume). Everything not listed per arm is the same in all three.

| | all arms |
|---|---|
| model | `Qwen/Qwen2.5-0.5B` (base) at `060db6499f32`, bf16, dense |
| loop | `rl-loop/train.py`, `objective_v1`, AdamW, vLLM 0.32.0 sampler in the same process, weight sync every step |
| per step | 64 prompts x 8 samples, temperature 1.0, max 1,024 new tokens, one update, grad clip 1.0, no KL term |
| seed | 1234: every arm gets the same prompts in the same order with the same sampling seeds |
| held-out | 256 problems x 2 samples, every 10 steps |
| prompt | the problem, then the Qwen2.5-Math / SimpleRL-Zoo line `Please reason step by step, and put your final answer within \boxed{}.` (chosen by a Team 1 member, 29 Nov; `instruction_source.txt`) |

| arm | what trains | lr | where the setting comes from |
|---|---|---|---|
| full FT | all 494,032,768 weights | 5e-6 | G10's main GRPO configs (`rl-loop/config/modal_c1_grpo.yaml` to `modal_c4_*`, `modal_e2_*`). The paper's full fine-tuning sweep (Table 15: 5e-7 and 1e-6, at Llama 8B and Qwen 7B only, as recorded in `../dt/paper_size_table.py`) is not a 0.5B setting |
| LoRA | r 4, alpha 8 on q/k/v/o/gate/up/down (2,199,552 values) | 1e-4 | 10x the 1e-5 of an earlier, unreported run. **Not tuned** |
| DT | mask logits over all 104,595,456 `gate_proj` weights | 3e-4 | the paper's GRPO values (eta 1/2048, Wanda prior 3.0, lambda 1e-5, alpha 1e3 to 1e4). The paper ramps alpha over 150 steps of 2,048 rollouts (`dt_paper_size_threshold.md`), here over 40 steps of 512 |

Data: Team 1's RL math pool after #914 (`rl_math_pool_v1.parquet`, 108,638 rows, sha256 `43a7fc0e...`), its 40,801
exact-number rows, split by `build_tasks.py`: the 256 rows with the smallest sha256(doc_id) are held out. None of the
training or held-out problems is among the 608 docs Team 9's v3 check flagged (`report.py --v3-drop-list`: 0 of 437
and 0 of 256).
- The 437 training problems come from a base-model screen run before #914, on pool v1 (`56394b30...`): the base model
  tried that pool's first 4,096 training problems (in sha256(doc_id) order) 4 times each, and kept the 439 it solved 1
  to 3 times. The screen only chose problems; nothing trained in it. 33 of the 4,096 are in #914's drop list: 31 were
  not kept, and the 2 that were (`omr_rl:20669`, `omr_rl:88248`) are left out here. Each problem was kept on its own 4
  samples, so leaving those out changes nothing else. None of the 437 is in the new held-out set, which shares 254 of
  its 256 problems with the first run's; the 2 new ones were screened and not kept. The screen's own numbers in
  `screen1_screen.json` (the base solved 3.3% of tries; 27.2% of answers hit the token limit) are over all 4,096, the 33
  flagged ones included.

Licences:
- The model is apache-2.0 (Hub tag of `Qwen/Qwen2.5-0.5B`).
- The pool is CC BY 4.0, from `nvidia/Nemotron-RL-math-OpenMathReasoning` @219bf017 (AoPS forum problems, refined and
  answers extracted with Qwen2.5-32B-Instruct, Apache-2.0). Team 1's #914 reply records this and notes that the
  pool still needs its row in `licences/licence_table.md`.
- G5 held-out v1 (`teams/05-architecture/heldout_v1`, sha256 `21c6e4b2...`), used for the forgetting check: its
  sources are under ODC-By 1.0 (text) or MIT (The Vault, code). The code rows also keep their repositories'
  permissive licences (Apache-2.0, BSD, Unlicense, CC0, ISC), and the README asks users to follow the Common Crawl
  terms of use. Only bits-per-byte numbers are committed.
- Only problem ids and numbers are committed here, no problem text.

## 2. Results

**Held-out reward.** The number is the sampled mean reward: 2 samples per problem at temperature 1, averaged (not
pass@1 under greedy decoding).

| arm | step 0 | 10 | 20 | 30 | 40 | change, bootstrap 95% interval over problems |
|---|---|---|---|---|---|---|
| full FT | 2.5% | 3.9% | 7.0% | 6.2% | 7.0% | +4.5 pt (+1.8 to +7.4) |
| LoRA | 2.5% | 3.9% | 4.1% | 5.5% | 4.3% | +1.8 pt (−0.2 to +3.9) |
| DT | 2.3% | 2.5% | 3.1% | 3.7% | 3.5% | +1.2 pt (−0.8 to +3.1) |

Only full FT's change excludes zero. The test is still weak:
- Only 46 to 54 of the 256 held-out problems are solved at least once across the five checkpoints (full FT 54, LoRA
  48, DT 46).
- The standard error of a change is 1.0 to 1.5 points, by arm. A change has to exceed about 1.9 to 2.9 points (1.96
  standard errors) to be told from zero, and a true change would be caught 80% of the time only from about 2.7 to 4.1
  points.
- DT's step 0 is not quite the base model: its mask starts with 192,130 gate weights deleted (27.0% of its answers
  were cut off at 1,024 tokens, against 26.2%).

**Full FT's answers got much shorter, and some of its held-out gain may come from finishing inside the limit.** The
share of held-out answers cut off at the 1,024-token limit, and their mean length in tokens, from step 0 to step 40:

| arm | cut off | mean tokens |
|---|---|---|
| full FT | 26.2% → 0.8% | 635 → 360 |
| LoRA | 26.2% → 3.7% | 635 → 501 |
| DT | 27.0% → 24.2% | 637 → 663 |

- The checker scores a cut-off answer like any other (math-verify takes its last `\boxed{}`, or failing that its last
  expression), so a cut-off answer can still score; one cut off before it reaches an answer usually cannot. The evals record
  only the cut-off share, not which answers scored.
- If no cut-off answer scored, the score among finished answers went from 3.4% to 7.1% for full FT, to 4.5% for LoRA,
  and from 3.2% to 4.6% for DT. Finishing more often would then account for 0.9 to 1.8 of full FT's 4.5 points
  (depending on the order of the split) and about half of LoRA's 1.8. If cut-off answers scored as often as finished
  ones, it would account for none. Either way, full FT's gain is not only answers that now finish.

**On the training problems, full FT and LoRA climb steadily, and DT barely moves.** Every arm gets the same prompts at
each step. At step 1, before any update, full FT and LoRA were level at 13.5% and produced identical rollouts, as they
should from the same base. DT started at 10.2%. (Its mask starts with deletions, so its rollouts differ. With 512
samples a 3.3-point gap is about 1.7 binomial standard errors, so it may be chance; on the held-out set at step 0 the
gap is 0.2 points, 2.3% against 2.5%.)

| arm | train reward, steps 1 to 10 / 11 to 20 / 21 to 30 / 31 to 40 | 31 to 40 minus step 1 | 31 to 40 minus 1 to 10 | drift from start, step 40 |
|---|---|---|---|---|
| full FT | 18.6% / 29.1% / 34.4% / 36.2% | +22.7 pt | +17.6 pt | 0.1488 |
| LoRA | 14.7% / 21.4% / 26.1% / 29.9% | +16.4 pt | +15.2 pt | 0.0487 |
| DT | 12.3% / 15.4% / 15.1% / 15.6% | +5.5 pt | +3.3 pt | 0.0027 |

- Each step draws different problems, so a single arm's numbers mix learning with which problems came up. The
  differences between arms at the same step are the cleaner comparison.
- The gaps to LoRA by 10-step block: full FT +3.9 / +7.7 / +8.4 / +6.2 points; DT −2.4 / −6.0 / −11.0 / −14.3 points.
- How much each gap grew from steps 1 to 10 to 31 to 40, on the same prompts:
  - full FT − LoRA: +2.3 points (−0.7 to +5.2), so not a clear change;
  - DT − LoRA: −11.9 points (−13.7 to −10.3);
  - full FT − DT: +14.2 points (+10.8 to +17.8).

  These intervals bootstrap over the steps within this one run. They say nothing about run-to-run spread.
- Drift is the trainer against its own start weights (k3 on held-out completions). It grew steadily for full FT and
  LoRA. DT's reached 0.0018 by step 10 and then barely moved (0.0027 at step 40).
- The training set is 437 problems, each seen 5.9 times on average, so these gains are partly fitting those problems.
  The held-out set is the check on that, and it is a weak one (above).
- What an arm reaches depends on its lr as much as on its method. Full FT at 5e-6 and LoRA at 1e-4 were set from G10's
  configs and a quick reading of an earlier run; neither was tuned. DT uses the paper's values, which were not tuned
  for this size or length.

**LoRA and the bf16 sampler.** The vLLM sampler gets W + (alpha / r) B A cast to bf16, and W is already on the bf16 grid,
so an update far below W's rounding step rounds back to W. A Team 10 reviewer raised this on the first run.
- `train.py` now measures it at every sync (`lora_sync_retained`: the share of the update the bf16 merge keeps) and
  warns once below `lora.min_retained` (default 0.5). It does not stop the run.
- At lr 1e-4 the share rose from 23% at step 1 to 91% at step 40 (minimum 23%, at step 1). From the saved adapters
  (`lora_bf16_retention.py`, `lora_bf16_retention.txt`): at step 40, 45.9% of the merged entries differ from W in bf16
  and the merge keeps 91% of the update (88% at step 30). So at this lr the sampler holds almost all of what the
  trainer has, once the update has grown past W's rounding step.
- Full FT's trainer uses the bf16 cast of its fp32 master weights, which at step 40 keeps 79% of the change of its
  linear weights (77% over all weights).
- The LoRA sync uses #202's streaming merge (`lora_sync_guard.iter_merged_lora_weights`): the same bf16 bytes, merged
  one layer at a time, without the eager merge's fp32 copy of every merged weight (1.43 GB at 0.5B in #202's
  measurement), with the share measured in the same pass. The startup sync check uses it too. The share is right for an
  fp32 base as well; the first version rounded W to bf16 first and read far too low there.
- CPU tests drive the loop with a bf16 engine. They check that the logged share equals what the engine's weights
  hold, that the warning fires at lr 1e-7, and that the share stays above 0.9 at lr 1e-2. A separate test checks the
  fp32-base case against an independent formula.

**No forgetting by the bits-per-byte half of the lab's rule at step 40, but full FT's rise is measurable.** Bits per
byte on G5 held-out v1 (1,059 documents, 1.58M tokens), from `sft/bench/evaluate.py --metrics forget` in fp32 on CPU.
The step-40 weights were rebuilt from the saved states by `forgetting_models.py`; the reports are `forget_<arm>.json`.
Their `model` field is a neutral label, and `model_safetensors_sha256` identifies the scored folder (checked against
`forgetting_models.txt`).

| arm | bits per byte | change | English / code / Indic mean |
|---|---|---|---|
| base | 0.9154 | | |
| full FT | 0.9255 | +0.0102 (+1.11%) | +0.0047 / +0.0029 / +0.0119 |
| LoRA | 0.9168 | +0.0014 (+0.16%) | +0.0017 / +0.0019 / +0.0013 |
| DT | 0.9170 | +0.0016 (+0.17%) | +0.0008 / +0.0008 / +0.0019 |

- All three are far inside the limit of `sft/tests/forgetting.py`, a rise of 0.05 (full FT's is a fifth of it). That
  script also needs the eval-mini benchmark rows, which run only on Kaggle (eval firewall), so `report.py` applies its
  bits-per-byte rule.
- Every arm's bits per byte is higher on all 15 slices, though some changes are tiny (LoRA's Odia +0.000001; several
  LoRA and DT slices under +0.001). Full FT's rise is the largest. By group it is highest on Indic (mean +0.0119, uneven:
  Odia +0.0249 and Punjabi +0.0246, but Kannada +0.0009, the smallest slice), with the math slice about the same
  (+0.0122), then English (+0.0047) and code (+0.0029). It also changed the most weights: 99.998% of them, each by at
  most 1.78e-4 (`forgetting_models.txt`). In norm, LoRA's update on the same 168 linear layers is larger (0.997 against
  0.689, `lora_bf16_retention.txt`). LoRA's and DT's rises are about a seventh of full FT's.
- DT's mask held 192,130 deletions at step 0 and 195,195 at step 40 (net +3,065, after 45,470 flips to deleted and
  42,405 back), so the starting mask may account for much of its rise. The step-0 mask was not scored.
- Full FT is scored with its fp32 master weights and LoRA with W + 2·B·A in fp32. The policies that ran used bf16 casts
  of these (79% of full FT's linear-weight change at step 40), so the scored weights are close to, but not exactly,
  the policies that ran.
- The absolute values depend on the evaluator's settings (2048-token windows), so only the changes against the base
  mean anything here.

**Time and memory per step on one 24 GB cloud GPU (times are medians over 40 steps; peak memory is the maximum)**

| arm | step | rollout | answer check | old log-probs | update | peak torch memory | what the method stores |
|---|---|---|---|---|---|---|---|
| full FT | 105.1 s | 27.5 s | 1.3 s | 18.1 s | 57.1 s | 16.2 GB | all weights: 988 MB in bf16 |
| LoRA | 127.2 s | 33.9 s | 4.7 s | 26.2 s | 65.4 s | 8.5 GB | adapter: 4.4 MB in bf16 (8.8 MB in fp32), computed from the count |
| DT | 94.6 s | 33.3 s | 9.4 s | 14.4 s | 37.6 s | 10.3 GB | mask: 13.1 MB as a packed bitmap, 0.78 MB as int32 indices of the 195,195 deleted weights |

- **Read the times with two confounds.**
  - Full FT keeps fp32 master copies of all 494M weights, LoRA of its 2.2M adapter values, and DT none. So part of
    full FT's extra time is that setting, not the method. A full-FT timing with `fp32_master: false` would separate them.
  - Each arm ran in its own container. At step 1, full FT, LoRA and DT sampled at 10,298, 9,954 and 10,971 tok/s
    (highest over lowest 1.10), with different weights and outputs. On this GPU class, the #848 rerun saw one setting move from 4%
    to 12% slower between two runs, so cross-container differences of several percent are normal.
  - So the per-token differences below cannot be credited to DT or LoRA alone.
- **Gradient coverage** (lab rule 6, next to speed claims). The loop's `grad_nonzero_share` is the share of probed
  entries (up to 512 fixed positions per trained tensor) with a nonzero gradient:
  - full FT: 100% at every step, so no trained tensor had a missing or all-zero gradient in the probe;
  - LoRA: 50% at step 1, where every A gets no gradient because B = 0 (LoRA's start), then 100%;
  - DT: 8.81% at step 1, falling to 0.24% at step 40. The share of mask logits whose sigmoid slope is nonzero in fp32
    (`dt_live_share`) falls with it, from 5.1% at step 1 to 0.64% at step 10 and 0.18% at step 40, as alpha rises from
    1,225 to 10,000. So most of DT's steps are timed while almost none of its mask can move.
  - It is a probe of up to 512 fixed entries per tensor, not a full per-tensor list. Lab rule 6 also asks for every
    trainable tensor whose gradient is None or all zero, with the reason, and fast path on against off. That list was not
    recorded in this run (the metrics hold only the probe share), and there is no fast path: every arm runs the same
    loop, so there is no on/off pair. So the times in this section are reported as measurements, not as a speed result.
- **The method's own work.** Old log-probs and the update run only on the completions of groups with mixed rewards.
  Their size differed by arm: a median of 168.1k tokens per step for full FT, 204.6k for LoRA and 213.8k for DT.
  - Per kept token, old log-probs, update and sync together measured 444 µs for full FT, 421 µs for LoRA and 247 µs
    for DT (medians over steps; by totals the ratios to full FT are 0.99 for LoRA and 0.55 for DT).
  - Per kept token, DT's old log-probs take 36.3% less and its update 47.3% less; LoRA's old log-probs take 16.3% more
    and its update 11.8% less.
  - In raw time per step, the same three together take 31.0% less for DT and 21.4% more for LoRA, and the whole step is
    9.9% shorter for DT and 21.0% longer for LoRA. LoRA wrote 337k tokens a step against 286k for full FT, and answer
    checking took longer for it.
  - Rollout and answer-check times depend on what each policy wrote, not on the method. Answer checking runs
    single-threaded, because math-verify's timeout uses `signal.alarm`, which does not work in threads.
- **Memory.** Peak torch memory is for the whole process, and the vLLM engine runs inside it. The screen, which ran the
  same layout with no training, peaked at 7.2 GB.
  - Against full FT, LoRA uses 47.5% less peak memory and DT 36.2% less.
  - The settings were chosen so that full FT fits in 22 GB: one rollout per forward/backward pass, accumulated into one
    update per step (`micro_rows: 1`), and vLLM at 22% of the GPU. With 2 rows and 30%, full FT ran out of memory in
    step 2 (`pilot4_full_oom.json`, from the first run's pilots).
- **Storage.** For comparison, the paper's released 0.5B GRPO mask file is 0.457 MB (`dt_paper_size_threshold.md` §3).
- Weight sync took at most 0.153 s per step in every arm.

**The DT mask.**
- It started with 192,130 of 104,595,456 gate weights deleted (0.1837%) and ended with 195,195 (0.1866%). That is
  0.0395% of all weights.
- Summed over the 40 steps, 45,470 per-step flips went to deleted and 42,405 back (a weight can flip more than once),
  a net change of +3,065. 9.0% of mask logits changed.
- The mask is nearly frozen by about step 30. By 10-step block the flips are 59,771 / 19,810 / 6,639 / 1,655 (68% in
  steps 1 to 10), and by step 40 only 0.24% of the probed mask logits get a gradient. The alpha ramp the paper spreads over
  150 steps is squeezed into 40 here: by step 10 only 0.64% of mask logits have a nonzero sigmoid slope
  (`dt_live_share`), and DT's training reward was flat after step 10. A longer ramp was not tried.
- The paper's Table 7 gives 0.0393% (earliest saved) to 0.0405% (final) for its 0.5B GRPO run
  (`dt_paper_size_threshold.md` §3). Our starting share, 0.0389%, comes from eta and the prior, so a match after 40
  steps says little about what DT learns.

**Weight sync check (all pass).** Each arm changes the trainer's weights, then measures the sampler/trainer gap (k3)
before the change, without a sync, and after a sync.

| arm | before | unsynced | synced | unsynced / synced | synced / before |
|---|---|---|---|---|---|
| full FT | 0.0009 | 2.40 | 0.0007 | 3,249x | 0.8x |
| LoRA | 0.0007 | 14.5 | 0.0079 | 1,829x | 11.4x |
| DT | 0.0008 | 7.37 | 0.0038 | 1,917x | 5.0x |

- For LoRA and DT, the synced gap stays above the "before" gap. It is inside the check's tolerance (10 x before +
  0.05), but the check alone does not show a perfect sync. LoRA's check uses a deliberately large random B, so the
  bf16 rounding of W + ΔW is a likely cause. DT's 5.0x is not explained.
- In the training run, the sampler/trainer mismatch (k3, mean over steps) was 0.00051 for full FT, 0.00064 for LoRA and
  0.00068 for DT, and fell a little over the run in all three. LoRA's sits above full FT's from step 1 on, when B = 0
  and the merged weights equal the base, so that gap comes from the trainer's numerics, not from the sync.
- On CPU, `test_lora_rl.py` checks the wiring with a fake engine: the merged weights under Hugging Face names after every
  step and after a resume, and the check failing when the engine ignores a sync.

## 3. What this shows and what it does not

It shows:
- All three methods run in G10's loop on one 24 GB cloud GPU with the vLLM sampler, and the sampler gets the weights the trainer
  sends. For LoRA those are the merged weights, and at lr 1e-4 the bf16 merge keeps 91% of the update at step 40.
- On the training problems, full FT climbs most (+22.7 points from step 1 to steps 31 to 40), then LoRA (+16.4), and DT
  barely moves (+5.5).
- Full FT's held-out reward rose from 2.5% to 7.0%, a change whose interval excludes zero (+4.5, +1.8 to +7.4). LoRA's
  (+1.8) and DT's (+1.2) do not. Full FT's cut-off share fell from 26.2% to 0.8%; if cut-off answers never scored,
  finishing inside the limit would account for 0.9 to 1.8 of the 4.5 points.
- Peak memory, vLLM included, is 36% lower for DT and 48% lower for LoRA than for full FT.
- Per kept token, the measured time of the method's own work per step (old log-probs, update, sync) was 444 µs for full
  FT, 421 µs for LoRA and 247 µs for DT. That mixes the method with full FT's fp32 master copies and with differences
  between containers, and the per-tensor gradient list of Lab rule 6 was not recorded, so it is a measurement and not a
  speed claim. Gradient coverage, next to it: 100% for full FT, 50% then 100% for LoRA, and 8.8% falling to 0.24% for DT
  (§2).
- No forgetting by the bits-per-byte half of the lab's rule on G5 held-out v1 at step 40: full FT +0.0102 (+1.1%), LoRA
  +0.0014 and DT +0.0016 (+0.2%), against a limit of 0.05. All three are up on every slice, by very little for LoRA and
  DT; full FT's rise is about seven times theirs and is highest on Indic text and the math slice.

It does not show:
- Which method is better. Each arm runs at its own lr, nothing was tuned, and there is one seed.
- That a held-out gain is reasoning and not answer length. The evals record the cut-off share, not each answer, and the
  math checker records no failure reasons.
- That rank or lr is why LoRA moved the policy less than full FT: its lr differs, and its update is larger in norm
  (0.997 against 0.689 on the same layers), yet its drift is a third of full FT's.
- Anything at capstone scale. The paper's own 0.5B result puts DT 1.37 points below full FT (Table 1). This run cannot
  resolve a gap that small.
- That forgetting stays small over a longer run: full FT's rise is already measurable after 40 steps. Forgetting is
  measured at step 40 only. Of design task 2's other columns, token entropy and a split of failure reasons are still
  open.
- Anything about DT at its best: its lr, eta and alpha ramp are the paper's, at a length and size the paper did not use.

Team 10's k5 GRPO run (SmolLM2-360M on GSM8K, #195) found no measurable held-out change in 100 steps for full FT at lr
1e-6. That note was later moved out of this branch (commit `68905fde`). This run's full FT used 5e-6.

## 4. Data and kept states

The pool is the one after Team 1's #914 update, which leaves out the hits from Team 9's v3 check (#909: 608 docs, 584
MATH test and 24 MMLU-Pro test). `report.py --v3-drop-list` prints 0 flagged among the 437 training and 256 held-out
problems, given #914's `rl_math_pool_v1_v3_drop_list.json` (sha256 `d164efa2...`).
- The trained states are kept locally (not in the repo). They were scored only for bits per byte on G5 held-out v1
  (§2), not on any benchmark.

## 5. Reproduce

```bash
cd teams/10-post-training/rl-loop/pilots/grpo_dt_compare_20261129
python build_tasks.py rl_math_pool_v1.parquet DATA      # the pool after #914 (sha256 43a7fc0e...); outputs must match data_sha256.json
cp ../../../results/grpo_full_lora_dt_compare_evidence/{instruction.txt,train_ids_screened.txt} DATA/
export G10_GRPO_DATA=$PWD/DATA G10_GRPO_HOME=$PWD/local G10_GRPO_CAP_USD=7
modal run modal_app.py::weights                         # once per fresh volume: the base model into the volume
modal deploy modal_app.py
python launch.py spawn rerun1 --steps 40 --eval-every 10 --eval-k 2 --lora-lr 1e-4 --full-lr 5e-6 --budget-h 1.7
python launch.py collect rerun1                         # writes local/results/rerun1.json
mkdir -p NEW_EVIDENCE && for ARM in full lora dt; do modal volume get g10-grpo-rerun-2026-12-01 /runs/rerun1/$ARM.yaml NEW_EVIDENCE/rerun1_$ARM.yaml; done
python split_evidence.py local/results/rerun1.json NEW_EVIDENCE --ledger local/SPEND.jsonl
python report.py --evidence NEW_EVIDENCE --v3-drop-list <Team 1's rl_math_pool_v1_v3_drop_list.json>
```

`split_evidence.py` writes `rerun1_<arm>_summary.json`, `_metrics.jsonl`, `_evals.jsonl` and `_call.json` from the collected
result, and `spend.jsonl` from the ledger. `NEW_EVIDENCE` also needs the files that do not come from the run:
`heldout_ids.txt`, `train_ids_screened.txt`, `instruction.txt`, the forgetting reports and `forgetting_models.txt`, and the
first run's `screen1_screen.json`. A bare `python report.py` reads the committed folder.

`train_ids_screened.txt` comes from the first run's screen (`modal run modal_app.py::screen`, on pool v1 `56394b30...`,
4,096 problems x 4 samples) minus the 2 flagged problems.

The forgetting check needs the step-40 states from the Modal volume (`runs/rerun1/<arm>/state/`):
`python forgetting_models.py --base <Qwen2.5-0.5B folder> --run <rerun1 folder> --out <dir> --dt-deleted 195195` builds
the model folders and prints `forgetting_models.txt`. Its docstring has the `evaluate.py` command that writes each
`forget_<arm>.json`. The base report (`forget_base.json`) is the one from the first run: the base model, evaluator and
held-out file are unchanged, and `forgetting_models.txt` shows the same base checksum. The bf16 shares in
`lora_bf16_retention.txt` come from `python lora_bf16_retention.py --base <Qwen2.5-0.5B folder> --state
<rerun1>/lora/state/state.step0000{30,40}.pt --full-state <rerun1>/full/state/state.step000040.pt`.

Each arm's Modal timeout is its budget plus 15 minutes, and `launch.py` writes its spend reservation before the first
arm starts, so a later launch counts it. The arms ran with a 1.7-hour budget; all three finished their 40 steps inside
it (1.22 to 1.60 hours).

Tests, from `teams/10-post-training`:
`python -m pytest rl-loop/test_lora_rl.py rl-loop/pilots/grpo_dt_compare_20261129/test_compare.py -q` (22 passed),
and #202's `rl-loop/test_lora_sync_guard.py` (20 passed).

## 6. Cost

About $4.68 on Modal: in-container time at list price (a 24 GB GPU + 4 CPU + 16 GiB, $1.12/h).
- Full FT cost $1.53, LoRA $1.79 and DT $1.37.
- Container start-up and the weights download are not counted (`spend.jsonl`).
- Each arm waited for a GPU after the spawn (the first 18 minutes, the last more than half an hour). Waiting is not
  billed.
