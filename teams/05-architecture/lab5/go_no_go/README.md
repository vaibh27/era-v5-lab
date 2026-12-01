# Lab 5, lead addition 12: go / no-go gates for the main run

**Status:** draft. TSAI accepted the Team 9 Gate B rule on 30 Nov 2026, in the words under that gate. The other gates stay proposals. TSAI sets the gates.
**Scope:** the gate sheet and one checker. It does not change the trainer, `config_v1.yaml` or the finished dry run.
The token budget stays empty until the corpus-v1 token count is posted.
**Split with #893:** the router-evenness and tokens-per-second thresholds come from #892/#893 (router balance and
recipe owner). This folder reads them; when `run_report.py --gates` lands, the checker can call it instead.

## The gates

The brief: "Write the numbers that must hold before the main run starts: loss against the scaling-law prediction at 1B
tokens, resume test pass, router evenness, evaluation pass, tokens per second." Every threshold and its source is in
`gates_v1.yaml`.

| Gate | Passes when | Input | Source of the number | Status |
|---|---|---|---|---|
| Run health | no NaN or inf loss or gradient norm | `metrics.jsonl` | run_report.py (#829) | proposal |
| Loss vs scaling-law prediction at 1B tokens | mean held-out bpb of the evals between 0.8B and 1.2B real tokens (at least 3) is at most the prediction plus max(2 × the fit's held-out error, 2 × the sd of those evals), scored at the same eval window as the fit (#891) | `metrics.jsonl` + `fit.json` | lead addition 9 fit, `bpb = E + A/N_active^α + B/D^β` | proposal; no fit yet (#946) |
| Resume test | Team 7's kill-and-restart on the main-run config passes bit-equal with equal batch ids, on Muon | Team 7 `result.json` or `detail.json` | Team 7 restart_test / restore_test (queue rules R7, R8); #899, #945 | proposal; no main-config run yet |
| Router evenness | every layer, every recorded step: busiest expert strictly under 5 × the even share (31.25% at 16 experts; exactly 5 × fails); no zero-token expert after step 200; one expert count in every layer | `expert_load` in `metrics.jsonl` | brief design task 4 (the 5× line); #892 (the idle rule) | proposal; numbers owned by #892 |
| Evaluation pass | the step-0 checkpoint scores inside each Tier A task's chance band or one-letter range, with every item scored | `eval_mini_v1.json` | Team 9 `eval_schedule.md` 5.2 (D2) | proposal: Team 9's D2, not approved on main |
| Tokens per second | real (scored) tokens/s ≥ token budget / (time budget × (1 − 0.24)), measured on a run with packed rows | `metrics.jsonl` | brief "measure the rate before you scale" | proposal; budgets empty until posted |
| Team 9 holds (#931) | Gate A checks that Team 9's held-out bits per byte, by group, matches the trainer on the same short-run checkpoint. `early_quality` in `holds.json` is Gate A only. Gate B uses one rule: tolerance = the larger of 2 × the fit's held-out error and 2 × the eval spread near 1B tokens, for each group (three-group mean, code, Indic mean). Until the fit and a matched baseline exist, B is "not measured", and the Wed verdict covers only A and watcher lag | Team 9 verdict file | TSAI, 30 Nov 2026, for #951 | accepted; B is not measured |

Why these choices:

- **Bits per byte, not training loss.** Held-out bpb on the same bytes is the number every run reports and the one the
  fit will be made in. The training loss depends on the batch mix.
- **A window, not one eval.** Dry run 2's held-out bpb moved by about 0.1 between evals (TSAI's note), so one eval at
  1B tokens could pass or fail by chance. The tolerance also widens when the evals in the window are noisy, so a noisy
  run is not failed on noise, and the sd is shown so the noise itself is visible.
- **Only "worse than predicted" fails.** A run that beats the prediction passes. The gap is printed either way.
- **Real tokens, not positions.** The trainer's `tokens_per_second` counts padding. Dry run 2's row fill was 41.8%,
  so the padded rate overstates the real rate by about 2.4×.
- **PENDING is a no-go.** A gate with no evidence does not pass.
- **Same window only (#891).** The fit states the eval window it was scored at; a run scored at another window is
  reported as not comparable (PENDING), never as a pass or a fail. The run's window is its manifest's `block_size`.
- **The idle allowance is measured, not assumed.** Dry run 2 spent about 24% of its wall time outside training
  steps (evals, saves, start-up; #893 T4); the checker prints the measured share next to the allowance. To agree with
  Team 7 once its restart and save times are known.
- **The rate must come from packed rows.** The main run uses packed rows (#890), which gave about 2.24 × the real
  tokens/s on a T4 (#893). A rate from rows under 90% full is flagged as not the main-run rate.
- **The evaluation gate says which test carried each task:** the chance band, or the one-letter range only.
- **Gate A and Gate B are different checks.** Gate A checks that Team 9's held-out bits per byte, by group, matches the trainer on the same short-run checkpoint. `early_quality` in `holds.json` is that check only. Gate B is the comparison against the matched baseline: tolerance = the larger of 2 × the fit's held-out error and 2 × the eval spread near 1B tokens, for each group (three-group mean, code, Indic mean). Until the fit and a matched baseline exist, B is "not measured", and the Wed verdict covers only A and watcher lag. A go on Gate A does not pass Gate B.

## Dry run 2 through the checker

```
python3 teams/05-architecture/lab5/go_no_go/check_gates.py --run teams/05-architecture/results/dryrun2-1234
```

Gates for `teams/05-architecture/results/dryrun2-1234`: **NO-GO**

| Gate | Result | Detail |
|---|---|---|
| Run health | PASS | 1221 training steps, all finite |
| Loss vs scaling-law prediction at 1B tokens | PENDING | no scaling-law fit yet (lead addition 9); the run has seen 8,365,665 real tokens |
| Resume test (Team 7) | PENDING | no Team 7 restart or restore result on the main-run config yet |
| Router evenness | FAIL | worst busiest expert 8.00x the even share (step 50, layer 5); passes only under 5x = 31.25% at 16 experts in every layer (exactly 5x fails); over the line at 24 layer-steps, steps 50 to 300; an expert with zero tokens after step 200 at 33 layer-steps (first: step 250, layer 7) |
| Evaluation pass at step 0 (Team 9) | PENDING | no eval_mini_v1 scores for the main run's step-0 checkpoint yet |
| Tokens per second | PENDING | measured 2,299 real tokens/s (row fill 41.8%); measured idle share 24% (allowance 24%); rows not packed (fill under 90%), so this is not the main-run rate: measure the gate on a run with packed rows (#890); the token budget and the time budget are not set, so there is no floor yet |
| Team 9 holds: early quality, watcher lag (#931) | PENDING | no Team 9 verdict yet on early quality and watcher lag (#931) |

Read with TSAI's notes on dry run 2: one seed, and one English web shard, not the sample-v0 mix. Dry run 2 was not
meant to pass these gates. The run shows the checker on a real record:

- The router result agrees with the #892 report on the same file: 8 × the even share (50%) at step 50, over the
  5 × line until step 300, and experts with zero tokens late in the run.
- The tokens-per-second figure agrees with #892: 2,299 real tokens/s at 41.8% row fill.

## Tests

`python3 -m pytest -q teams/05-architecture/lab5/go_no_go/`: 42 tests in `test_check_gates.py`. Each gate on small synthetic records
(pass, fail, pending), the prediction formula, that the gates other than Team 9's accepted rule stay proposals,
that the budgets stay empty, and the dry run 2 record end to end.

## What is still open

1. **The fit** (lead addition 9). The loss gate needs `E, A, α, B, β`, the main model's active parameters and the
   fit's held-out error, in a `fit.json`.
2. **The token budget and the time budget.** They stay empty until posted. The corpus-v1 token count and TSAI's wall-clock budget set the
   tokens-per-second floor. With them: `--token-budget <tokens> --wall-hours <h>`. The 24% idle allowance is dry run 2's
   measured share, to agree with Team 7.
3. **The router numbers:** kept by #893 (30 Nov) from an early screen of #892's passing arm (one seed, fp32); still a proposal.
4. **The main-run checkpoint's step-0 scores** from Team 9's watcher, and Team 7's restart test on the main-run config.
5. **Team 9's verdicts** on Gate A and on watcher lag. The Gate B tolerance is accepted. B stays "not measured" until the fit and a matched baseline exist.

## What this cannot tell

A run that passes all seven gates at 1B tokens can still diverge later, and the gates say nothing about the data mix.
The loss gate is only as good as the fit; with a large held-out error it becomes loose.
