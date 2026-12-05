# Studies 15 and 15B: Live quantized rollouts on a shared-expert MoE

The studies compared rollout precision and routing on the same pinned Qwen1.5-MoE-A2.7B-Chat checkpoint and Team 10 rl-code-v1 held-out cohort. Each trained arm used 12 rollout batches. Optimizer updates varied with mixed-reward availability, and are listed separately in the run evidence. The two seeds are 1234 and 4242. Evaluation used the first 64 of 255 held-out problems in frozen order. Those 64 comprise 37 HackerEarth, 14 CodeChef and 13 Aizu problems. All five held-out AtCoder problems fall outside the evaluated prefix, so the reported scores cover three judges.

The original study specified a pass@1 lower bound of −3 percentage points for protected W8 replay versus BF16 Dynamic. The observed paired difference was −3.13 points [−7.81, +1.56], so that decision rule failed. Within replay, protecting the shared expert lowered both log-ratio divergence (K3) and the fraction of out-of-band importance ratios at all three measured steps. Pass@1 rose from 2.34% to 5.08% and pass@4 from 6.25% to 12.50%, meeting the original directional rule. The paired pass@1 difference was +2.73 points [−1.56, +7.03]. These results motivated the missing Dynamic arm in the follow-up.

At seed 1234, W8 with the gate and shared expert protected and Dynamic routing reached 8.20% pass@1 and 18.75% pass@4, the same point estimates as BF16 Dynamic. Held-out scoring evaluated the BF16 learner after each rollout-training condition. The protected W8 arm’s paired pass@1 difference from BF16 Dynamic was 0.00 points [95% interval -5.08, +5.08]. Its pass@1 point estimates exceeded those of W8-All and protected W8 with R3-idx, satisfying the follow-up's point-estimate rule. Both paired intervals for those comparisons include zero. Of the 64 problems, BF16 Dynamic and protected W8 Dynamic both solved seven at least once, and each solved five that the other missed. Success counts differed on 15 problems. The 1.85x compression figure estimates packed rollout weight storage. The run used fake quantization and does not measure a packed-kernel performance improvement.

In a matched-workload repeat at seed 1234, protected W8 Dynamic took eight optimizer steps and scored 5.86% pass@1 and 12.50% pass@4. This placed it below the original W8-All point estimate (6.25% pass@1) and above the original protected replay estimate (5.08%). Those two controls were measured in the original study. The ordering required by the follow-up rule did not persist. At the first active update, in batch 3, the two runs recorded identical first-epoch loss but different gradient norms. By batch 4, the original run produced two passing samples and one mixed-reward group; the repeat produced four passing samples and zero mixed groups. This divergence preceded the pre-evaluation checkpoint restore.

At seed 4242, BF16 Dynamic scored 6.64% pass@1 and BF16 R3-idx scored 5.86%. The +0.78-point difference [95% interval -2.34, +4.30] fell between the preregistered decision thresholds. BF16 Dynamic and R3-idx took 10 and 6 optimizer updates, respectively. The paired intervals resample problems within a trained comparison and do not estimate variation across training seeds.

Across the three repeated training arms, pass@1 fell by 2.34, 3.52 and 5.47 percentage points, enough variation to overturn the protected W8 ordering and leave the follow-up without a stable ranking.

## Evidence

- [Study 15 recorded events](study15/run_events.json) and [Study 15B recorded events](study15b/run_events.json), extracted from the original logs using an allowlist of phase, arm, step, update and timing fields. Study 15 event times restart at invocation boundaries.
- [Arm counts, timings, and failure breakdown](RUN_EVIDENCE.md)
- [Study 15 run receipt](study15/run.json) and [matched horizon calibration](study15/calibration.json)
- [Study 15B run receipt](study15b/run.json) and [seven paired comparisons](study15b/paired.json)

The [interrupted Study 15 receipt](study15/interrupted_run.json) records 1,122.34 seconds. It had saved the baseline and three trained arms when execution stopped during step 3 of the next arm. The four saved evaluation records match the final copies byte for byte. Its final invocation took 666.32 GPU function seconds, reused the baseline and three saved trained arms, and ran the two remaining arms. Study 15B took 1,107.36 GPU function seconds for its baseline and three trained arms. The run evidence table is reconstructed from the saved aggregate receipts. From this directory, `shasum -a 256 -c SHA256SUMS.txt` verifies the package.

The original Study 15 source snapshot was not archived. The training jobs used local study modules and a pinned model and verifier. This package supports reanalysis of the saved problem counts. Historical training reproduction requires additional source and input artifacts.

Run `python verify_paired.py` from this directory with Python 3 and NumPy to reproduce the 30 saved intervals and their means for 15 problem-paired contrasts (two metrics per contrast). The script compares both bounds of each interval. In the pinned split, all 64 evaluated statements and their full test suites were distinct. None matched a training statement after Unicode and whitespace normalization, or a training test suite after removal of test ordering. This check covers exact matches under those rules.

### Independent execution

The [matched repeat](replication/run.json) used the same checkpoint, pinned inputs, verifier, sampling seeds, batch schedule and evaluation cohort. It added durable checkpoint save and restore around evaluation. The exact-image CPU smoke passed nine tests. The detached job allocated one 141 GB cloud CUDA GPU, eight CPU cores and 64 GiB of host memory. Its final receipt recorded all four evaluations complete in 1,227.14 seconds versus 1,107.36 seconds originally (+10.82%). Both times cover one full function invocation. Checkpoint I/O changed between runs.

| Arm | Original pass@1 | Repeat pass@1 | Original pass@4 | Repeat pass@4 | Updates, original / repeat |
|---|---:|---:|---:|---:|---:|
| Base, seed 4242 | 1.95% | 1.95% | 6.25% | 6.25% | 0 / 0 |
| Protected W8 Dynamic, seed 1234 | 8.20% | 5.86% | 18.75% | 12.50% | 12 / 8 |
| BF16 Dynamic, seed 4242 | 6.64% | 3.13% | 15.63% | 9.38% | 10 / 6 |
| BF16 replay, seed 4242 | 5.86% | 0.39% | 12.50% | 1.56% | 6 / 6 |

The baseline reproduced every problem count. All three training arms first differed in recorded optimizer telemetry at batch 3, before checkpoint restore. Replay had 228 parse failures in the repeat versus 45 originally despite the same total number of optimizer updates. The repeat Dynamic-minus-replay pass@1 difference was +2.73 points (problem-paired 95% interval +0.39 to +5.86). It stayed below the preregistered three-point threshold. The logs locate the divergence but leave its numerical cause unresolved. These are repeated executions of the same seeds. [Run events](replication/events.json) and [paired comparisons](replication/paired.json).

Run `python verify_paired.py --repeat` to verify the eight frozen original contrasts and seven follow-up contrasts using the independent repeat.
