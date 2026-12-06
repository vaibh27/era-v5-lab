# D6 check runs: plan and acceptance criteria, frozen before the runs

Team 1 (Data A) · written 30 Nov 2026, before any of these runs started. It is committed and pushed to #1046 before the first launch, so its commit time shows that the criteria came first. Once the first run starts, nothing in this file changes, and any later analysis is labelled as added after the runs. Edited after the runs only to remove the author's name, the GPU model and money amounts (TSAI's reviews of 2 and 6 Dec); no criterion changed since `446112a3`.

It answers point 1 of the review on #1046. It keeps the criteria already written in section 7 of `d6_mix_v1.md` (at `7c14e38b`, before any check run) and adds four things: two seeds for Sswap, a report of each seed's deltas, rules for lane-level regressions, and W1 outcomes that cover every result without overlap.

## Runs (6)

| run | seeds | mix file |
|---|---|---|
| W1 | 1234, 1235, 1236 | `weights/W1.yaml` (english 0.335, code 0.292, code-adjacent 0.100, math 0.148, science 0.045, indic 0.08) |
| B0 | 1236 | `weights/B0.yaml` (pairs with W1 seed 1236; B0 seeds 1234 and 1235 exist) |
| Sswap | 1234, 1235 | `weights/Sswap.yaml` (english 0.50, code 0.15, code-adjacent 0.05, math 0.08, science 0.14, indic 0.08) |

**Same setup as the 16 runs, so the results compare with them.** The runs launch from a copy of commit `18007c38`, the code of the 16 runs: all 13 files in `code_files_sha256` (ours, Team 5's optimiser, Team 6's loader) equal the values in the 16 manifests. The mix files are the ones in this PR (sha256 `W1.yaml` `75758bec…`, `Sswap.yaml` `e4a2b236…`, `B0.yaml` `e87f7a28…`). torch is 2.15.0, as in the 16 runs (they record 2.15.0+cu132). The launch calls are exactly `main --arms W1 --seeds 1234,1235,1236`, `main --arms B0 --seeds 1236` and `main --arms Sswap --seeds 1234,1235`, from the frozen copy, so no other (arm, seed) starts. A run that fails is rerun once at the same seed and settings; no seed is added, dropped or swapped, and all six results are reported. The deltas are computed with the analysis code of `7c14e38b` (`analyze.py`, `results/d6_v1/scripts/`); any change to it is listed with the results. They also use the same 73 shards (same shard manifests and payload sha256), the same 100M tokens (6,103 steps of 16 × 1,024), the same optimiser, schedule and model, and the same evaluation: H1 is `heldout_v1` with `metric_v1` (549,042 tokens, 3,775,551 bytes), H2 is the validation shards. Before the launch a check confirms all of this, and that no run folder of these six names exists on the volume, so nothing is reused. The check's output goes into the results.

## Objective (unchanged)

The equal-weight mean of five lanes: english, code, math and science from H1, and code-adjacent from H2 (`weights/caps_noindic.yaml`). Every delta is paired by seed: arm minus B0 at the same seed.

## W1: the decision

The prediction is fixed and is not refitted for this decision: objective −0.0208 [−0.0270, −0.0147]. Widened by the objective's leave-one-out error, 0.0059 RMS, it is [−0.033, −0.009].

| outcome | rule (on the 3 seed-paired objective deltas; the first row that applies) |
|---|---|
| **refuted** | mean ≥ 0, or mean code-adjacent (H2) delta no better than Aup's observed −0.0419: the step beyond Aup adds nothing |
| **confirmed** | all three deltas below 0 and their mean inside [−0.033, −0.009] |
| **larger gain than predicted** | all three below 0 and the mean below −0.033 |
| **smaller gain than predicted** | all three below 0 and the mean between −0.009 and 0 |
| **inconclusive** | anything else (for example, the seeds disagree in sign) |

## W1: every lane, every seed

Reported for all of them, whatever the decision above: each seed's delta, the 3-seed mean, the document-bootstrap 95% interval (10,000 resamples for the 3-seed mean, as for the 16 runs; 5,000 for each seed, as in section 8), and the predicted change with its interval. That covers H1 english, code, math, science, Indic pooled, each Indic language, and H1 pooled; and H2 per lane.

A lane **regresses** when its mean delta is above 0 and passes the decision rule of section 2 of `d6_mix_v1.md`: |delta| above the larger 3-seed range of W1 and B0, and the interval excludes 0.
- **Expected:** english (+0.036 predicted) and science (+0.035) are the trade W1 makes. For these the report says whether the observed rise is inside the predicted interval widened by that lane's LOO RMS: english [+0.0266, +0.0451], science [+0.0224, +0.0465] (the predicted interval ± that lane's LOO RMS, 0.0043 and 0.0058).
- **Not expected:** any other lane that regresses, or english or science above the top of that widened interval, is flagged in the results. It does not change the W1 decision on the objective, but it is listed beside it.
- **Indic** is not in the objective, and its share does not change (0.08). An Indic regression (pooled or one language) is flagged by the same rule. Because the seed shift shared by all arms makes that rule too strict for Indic (section 2), the 3-seed paired delta, its SE and t are reported beside it, and |t| ≥ 3 is flagged too.

## Sswap: science tokens vs the English cut (2 seeds)

The question: was Sup's science result caused by its English cut? The fit predicts H1 sci −0.005 and H2 science −0.008, and code worse on H1 (+0.049) as a side check.

| outcome | rule |
|---|---|
| **science tokens help** | H1 sci and H2 science deltas below 0 in both seeds |
| **science tokens worth little at this scale** | both at or above 0 in both seeds, as for Sup (+0.008, +0.007) |
| **inconclusive** | anything else |

## B0 seed 1236

A measurement only. It gives the B0 range over 3 seeds, which becomes the threshold for the W1 lane rule, and shows whether seed 1235's Indic shift is typical.

## What these runs do not decide

The production mix stays as it is. W1 stays a candidate until three things are done: the check runs, a feasible production mix (supply and the four-read limit, from #959), and TSAI's approval. A refit with the new runs may be reported, labelled as secondary; it does not replace the decision above.

**Compute:** six runs on Modal (one GPU, about 11 minutes of training plus staging and scoring each; timeout 23 minutes).
