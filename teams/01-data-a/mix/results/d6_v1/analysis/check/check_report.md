# D6 check runs: results of the frozen plan

Analysis of `teams/01-data-a/mix/d6_check_plan_v1.md` (frozen before the runs; rules are not changed here). Deltas are arm minus B0 at the same seed; negative is better. Bootstrap: documents resampled within each slice or pack, 95% interval (2.5 and 97.5 percentiles), 10,000 resamples for the multi-seed means and 5,000 for each seed, RNG seed 20261130 (the code and seeds of `proxy/analyze.py`). `*` passes the rule of section 2 (|delta| above the larger 3-seed range of W1 and B0, interval excludes 0); `†` interval excludes 0 but |delta| is not above the threshold.

## 1. W1 decision

**Objective (equal-weight mean of english, code, math, science, code-adjacent), delta vs B0, 95% document-bootstrap interval**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

|  | observed delta [interval] | predicted [interval] | predicted, widened by the LOO RMS 0.0059 |
|---|---|---|---|
| seed 1234 | -0.0095 [-0.0123, -0.0068] |  |  |
| seed 1235 | -0.0096 [-0.0128, -0.0060] |  |  |
| seed 1236 | -0.0080 [-0.0115, -0.0043] |  |  |
| 3-seed mean | -0.0090 [-0.0117, -0.0063] | -0.0208 [-0.0270, -0.0147] | [-0.033, -0.009] |

**W1 outcome table (ordered; the first row that applies)**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| outcome | rule | this row's condition holds | applies |
|---|---|---|---|
| refuted | mean >= 0, or mean code-adjacent delta >= Aup's -0.0419 | no |  |
| confirmed | all 3 deltas < 0 and mean in [-0.033, -0.009] | yes | **YES** |
| larger gain than predicted | all 3 < 0 and mean < -0.033 | no |  |
| smaller gain than predicted | all 3 < 0 and mean between -0.009 and 0 | no |  |
| inconclusive | anything else | yes |  |

**Outcome: confirmed**.  
Objective mean -0.0090 [-0.0117, -0.0063]; per seed [-0.0095, -0.0096, -0.0080]. Code-adjacent (H2) mean delta -0.05414 against Aup's -0.0419 (Aup exact from these runs: -0.0419); better than Aup.

**The five lanes of the objective: delta vs B0 by seed**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| lane | s1234 | s1235 | s1236 | 3-seed mean |
|---|---|---|---|---|
| english | +0.0345 | +0.0410 | +0.0402 | +0.0386 |
| code | -0.0460 | -0.0425 | -0.0493 | -0.0459 |
| math | -0.0169 | -0.0278 | -0.0147 | -0.0198 |
| science | +0.0377 | +0.0352 | +0.0354 | +0.0361 |
| code-adjacent | -0.0569 | -0.0538 | -0.0517 | -0.0541 |
| **objective** | -0.0095 | -0.0096 | -0.0080 | -0.0090 |

**Observed bpb of the objective lanes, every run used**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| run | english | code | math | science | code-adjacent | objective |
|---|---|---|---|---|---|---|
| B0/s1234 | 1.4579 | 1.1351 | 1.5277 | 1.2239 | 1.0410 | 1.2771 |
| B0/s1235 | 1.4584 | 1.1300 | 1.5565 | 1.2299 | 1.0418 | 1.2833 |
| B0/s1236 | 1.4565 | 1.1300 | 1.5227 | 1.2286 | 1.0338 | 1.2743 |
| W1/s1234 | 1.4924 | 1.0892 | 1.5108 | 1.2617 | 0.9840 | 1.2676 |
| W1/s1235 | 1.4994 | 1.0876 | 1.5287 | 1.2651 | 0.9880 | 1.2738 |
| W1/s1236 | 1.4966 | 1.0807 | 1.5080 | 1.2640 | 0.9821 | 1.2663 |
| Sswap/s1234 | 1.4556 | 1.1900 | 1.5387 | 1.2196 | 1.0639 | 1.2935 |
| Sswap/s1235 | 1.4562 | 1.1849 | 1.5314 | 1.2242 | 1.0645 | 1.2922 |

## 2. W1: every lane, every seed

**H1 (heldout_v1), delta vs B0 by seed and mean**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| lane | s1234 | s1235 | s1236 | 3-seed mean [95% interval] | threshold (B0 3-seed range, W1 range) | predicted [interval] | regresses / flag |
|---|---|---|---|---|---|---|---|
| english (en) | +0.0345 [+0.0299, +0.0398] | +0.0410 [+0.0359, +0.0463] | +0.0402 [+0.0353, +0.0453] | +0.0386 [+0.0347, +0.0429]* | 0.0070 (0.0020, 0.0070) | +0.0360 [+0.0309, +0.0408] | REGRESSES |
| code | -0.0460 [-0.0520, -0.0403] | -0.0425 [-0.0472, -0.0376] | -0.0493 [-0.0542, -0.0448] | -0.0459 [-0.0495, -0.0425]* | 0.0085 (0.0051, 0.0085) | -0.0611 [-0.0746, -0.0474] |  |
| math | -0.0169 [-0.0274, -0.0065] | -0.0278 [-0.0406, -0.0119] | -0.0147 [-0.0294, +0.0018] | -0.0198 [-0.0312, -0.0077]† | 0.0338 (0.0338, 0.0207) | -0.0401 [-0.0596, -0.0212] |  |
| science (sci) | +0.0377 [+0.0340, +0.0415] | +0.0352 [+0.0310, +0.0399] | +0.0354 [+0.0311, +0.0397] | +0.0361 [+0.0329, +0.0393]* | 0.0059 (0.0059, 0.0034) | +0.0345 [+0.0282, +0.0407] | REGRESSES |
| indic (pooled) | +0.0123 [+0.0088, +0.0168] | +0.0050 [+0.0013, +0.0097] | +0.0064 [+0.0046, +0.0087] | +0.0079 [+0.0051, +0.0116]† | 0.0277 (0.0218, 0.0277) | - | FLAG: abs(t) >= 3 |
| indic_mean (11 slices) | +0.0121 [+0.0107, +0.0136] | +0.0049 [+0.0037, +0.0061] | +0.0064 [+0.0053, +0.0075] | +0.0078 [+0.0070, +0.0087]† | 0.0270 (0.0213, 0.0270) | +0.0012 [-0.0320, +0.0340] | FLAG: abs(t) >= 3 |
| H1 pooled (15 slices) | +0.0096 [+0.0067, +0.0131] | +0.0040 [+0.0008, +0.0077] | +0.0054 [+0.0035, +0.0075] | +0.0063 [+0.0039, +0.0092]† | 0.0207 (0.0165, 0.0207) | - |  |

**H1 Indic languages, delta vs B0 by seed and mean**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| lane | s1234 | s1235 | s1236 | 3-seed mean [95% interval] | threshold (B0 3-seed range, W1 range) | predicted [interval] | regresses / flag |
|---|---|---|---|---|---|---|---|
| indic: hi | +0.0017 [-0.0003, +0.0036] | +0.0002 [-0.0020, +0.0026] | +0.0046 [+0.0023, +0.0077] | +0.0022 [+0.0010, +0.0037]† | 0.0147 (0.0147, 0.0118) | - |  |
| indic: bn | +0.0283 [+0.0243, +0.0321] | -0.0074 [-0.0096, -0.0046] | +0.0035 [+0.0012, +0.0060] | +0.0081 [+0.0068, +0.0097]† | 0.1630 (0.1347, 0.1630) | - |  |
| indic: ta | +0.0137 [+0.0111, +0.0165] | +0.0018 [+0.0002, +0.0035] | +0.0068 [+0.0051, +0.0090] | +0.0074 [+0.0064, +0.0086]† | 0.0281 (0.0213, 0.0281) | - |  |
| indic: te | +0.0030 [+0.0009, +0.0065] | +0.0009 [-0.0011, +0.0027] | +0.0052 [+0.0018, +0.0065] | +0.0031 [+0.0016, +0.0040]† | 0.0264 (0.0264, 0.0242) | - |  |
| indic: kn | +0.0001 [-0.0027, +0.0025] | -0.0074 [-0.0100, -0.0047] | +0.0038 [+0.0018, +0.0060] | -0.0012 [-0.0029, +0.0002] | 0.0150 (0.0150, 0.0062) | - |  |
| indic: ml | +0.0036 [+0.0022, +0.0052] | -0.0082 [-0.0114, -0.0056] | +0.0038 [+0.0016, +0.0061] | -0.0003 [-0.0017, +0.0011] | 0.0304 (0.0186, 0.0304) | - |  |
| indic: mr | +0.0035 [+0.0013, +0.0057] | +0.0028 [+0.0002, +0.0055] | +0.0003 [-0.0021, +0.0036] | +0.0022 [+0.0011, +0.0033]† | 0.0176 (0.0169, 0.0176) | - | FLAG: abs(t) >= 3 |
| indic: gu | +0.0021 [-0.0001, +0.0044] | -0.0074 [-0.0103, -0.0050] | -0.0030 [-0.0053, -0.0007] | -0.0028 [-0.0041, -0.0016]† | 0.0105 (0.0028, 0.0105) | - |  |
| indic: pa | +0.0835 [+0.0740, +0.0970] | +0.0881 [+0.0825, +0.0984] | +0.0410 [+0.0336, +0.0485] | +0.0708 [+0.0659, +0.0794]* | 0.0525 (0.0525, 0.0495) | - | REGRESSES; FLAG: Indic regression (rule) |
| indic: or | -0.0010 [-0.0037, +0.0015] | -0.0066 [-0.0090, -0.0039] | +0.0055 [+0.0030, +0.0080] | -0.0007 [-0.0023, +0.0009] | 0.0158 (0.0158, 0.0094) | - |  |
| indic: as | -0.0056 [-0.0158, +0.0013] | -0.0027 [-0.0119, +0.0026] | -0.0013 [-0.0071, +0.0039] | -0.0032 [-0.0099, +0.0005] | 0.0562 (0.0562, 0.0534) | - |  |

**H2 (validation shards), delta vs B0 by seed and mean**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| lane | s1234 | s1235 | s1236 | 3-seed mean [95% interval] | threshold (B0 3-seed range, W1 range) | predicted [interval] | regresses / flag |
|---|---|---|---|---|---|---|---|
| H2 english | +0.0431 [+0.0414, +0.0449] | +0.0471 [+0.0454, +0.0488] | +0.0480 [+0.0461, +0.0499] | +0.0461 [+0.0446, +0.0476]* | 0.0039 (0.0039, 0.0027) | - | REGRESSES; FLAG: unexpected regression (H2 counterpart of an expected lane) |
| H2 code | -0.0454 [-0.0470, -0.0439] | -0.0465 [-0.0481, -0.0449] | -0.0402 [-0.0415, -0.0390] | -0.0440 [-0.0451, -0.0430]* | 0.0094 (0.0094, 0.0036) | - |  |
| H2 code-adjacent | -0.0569 [-0.0597, -0.0543] | -0.0538 [-0.0561, -0.0514] | -0.0517 [-0.0544, -0.0490] | -0.0541 [-0.0564, -0.0519]* | 0.0080 (0.0080, 0.0059) | -0.0733 [-0.0838, -0.0628] |  |
| H2 math | -0.0183 [-0.0240, -0.0131] | -0.0158 [-0.0219, -0.0107] | -0.0149 [-0.0211, -0.0098] | -0.0164 [-0.0219, -0.0117]* | 0.0058 (0.0058, 0.0046) | - |  |
| H2 science | +0.0385 [+0.0282, +0.0464] | +0.0433 [+0.0320, +0.0532] | +0.0350 [+0.0254, +0.0414] | +0.0390 [+0.0292, +0.0457]* | 0.0077 (0.0006, 0.0077) | - | REGRESSES; FLAG: unexpected regression (H2 counterpart of an expected lane) |
| H2 indic | +0.0058 [+0.0049, +0.0066] | -0.0051 [-0.0071, -0.0037] | +0.0038 [+0.0027, +0.0045] | +0.0015 [+0.0003, +0.0023]† | 0.0307 (0.0230, 0.0307) | - |  |
| H2 pooled (all packs) | -0.0209 [-0.0223, -0.0196] | -0.0241 [-0.0254, -0.0228] | -0.0183 [-0.0194, -0.0171] | -0.0211 [-0.0222, -0.0200]* | 0.0126 (0.0126, 0.0099) | - |  |

No predicted change is fixed in the plan for the other lanes (shown as `-`); the plan fixes the five objective lanes and indic_mean.

## 3. Regressions

**Expected regressions: english and science (H1)**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| lane | observed 3-seed delta [interval] | regresses by the rule | predicted [interval] | predicted, widened by the lane's LOO RMS | observed inside the widened interval |
|---|---|---|---|---|---|
| english (en) | +0.0386 [+0.0347, +0.0429] | yes | +0.0360 [+0.0309, +0.0408] | [+0.0266, +0.0451] | yes |
| science (sci) | +0.0361 [+0.0329, +0.0393] | yes | +0.0345 [+0.0282, +0.0407] | [+0.0224, +0.0465] | yes |

**Other lanes that regress (not expected, flagged):** H2 english (+0.0461 [0.0446, 0.0476]), H2 science (+0.0390 [0.0292, 0.0457]).  
**All flags:** indic (pooled): abs(t) >= 3; indic_mean (11 slices): abs(t) >= 3; indic: mr: abs(t) >= 3; indic: pa: Indic regression (rule); H2 english: unexpected regression (H2 counterpart of an expected lane); H2 science: unexpected regression (H2 counterpart of an expected lane).

Flags do not change the W1 decision on the objective; they are listed beside it. H2 english and H2 science are not in the plan's expected set (its predictions are the H1 lanes), so a rise there is listed as an unexpected regression.

## 4. Indic

**Indic: delta vs B0 (paired by seed, mean of 3), the rule, SE and t. abs(t) >= 3 is flagged**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| slice / lane | 3-seed delta [95% interval] | regresses (rule) | SE (pooled paired noise of the 16 runs, df 7) | t | SE (own 3 seed deltas, df 2; information only) | t (own) | flag |
|---|---|---|---|---|---|---|---|
| indic (pooled) | +0.0079 [+0.0051, +0.0116]† | no | 0.0022 | +3.7 | 0.0022 | +3.5 | abs(t) >= 3 |
| indic_mean (11 slices) | +0.0078 [+0.0070, +0.0087]† | no | 0.0021 | +3.6 | 0.0022 | +3.6 | abs(t) >= 3 |
| indic: hi | +0.0022 [+0.0010, +0.0037]† | no | 0.0008 | +2.8 | 0.0013 | +1.7 |  |
| indic: bn | +0.0081 [+0.0068, +0.0097]† | no | 0.0080 | +1.0 | 0.0105 | +0.8 |  |
| indic: ta | +0.0074 [+0.0064, +0.0086]† | no | 0.0027 | +2.8 | 0.0035 | +2.2 |  |
| indic: te | +0.0031 [+0.0016, +0.0040]† | no | 0.0016 | +1.9 | 0.0012 | +2.5 |  |
| indic: kn | -0.0012 [-0.0029, +0.0002] | no | 0.0020 | -0.6 | 0.0033 | -0.4 |  |
| indic: ml | -0.0003 [-0.0017, +0.0011] | no | 0.0020 | -0.1 | 0.0040 | -0.1 |  |
| indic: mr | +0.0022 [+0.0011, +0.0033]† | no | 0.0005 | +4.3 | 0.0010 | +2.3 | abs(t) >= 3 |
| indic: gu | -0.0028 [-0.0041, -0.0016]† | no | 0.0033 | -0.9 | 0.0027 | -1.0 |  |
| indic: pa | +0.0708 [+0.0659, +0.0794]* | yes | 0.0280 | +2.5 | 0.0150 | +4.7 | Indic regression (rule) |
| indic: or | -0.0007 [-0.0023, +0.0009] | no | 0.0032 | -0.2 | 0.0035 | -0.2 |  |
| indic: as | -0.0032 [-0.0099, +0.0005] | no | 0.0054 | -0.6 | 0.0013 | -2.5 |  |
| H2 indic | +0.0015 [+0.0003, +0.0023]† | no | 0.0025 | +0.6 | 0.0033 | +0.4 |  |

The pooled SE is the estimator of `analysis/paired_noise_by_target.csv`: SE of a mean of 3 seed-paired deltas = sqrt(s2d / 3), where s2d = mean over the 7 non-baseline arms (Cup, Mup, Sup, Aup, Eup, Cdn, E30C42) of (d1234 - d1235)^2 / 2. The own SE uses only the 3 seed deltas of W1 (df 2, rough). A row is flagged when abs(t) of the pooled SE reaches 3 (the estimator used for the 16 runs); the own-SE t is shown for information and is not used (df 2).

## 5. Sswap: science tokens vs the English cut (2 seeds)

**Sswap delta vs B0 (paired by seed)**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: Sswap 1234, 1235 (each paired with B0 at the same seed).*

| lane | s1234 | s1235 | 2-seed mean | fit predicts |
|---|---|---|---|---|
| H1 sci | -0.0044 [-0.0073, -0.0015] | -0.0056 [-0.0084, -0.0029] | -0.0050 [-0.0071, -0.0030]† | -0.005 |
| H2 science | -0.0036 [-0.0074, -0.0002] | -0.0077 [-0.0110, -0.0044] | -0.0056 [-0.0084, -0.0030]* | -0.008 |
| H1 code (side check) | +0.0549 [+0.0495, +0.0603] | +0.0548 [+0.0502, +0.0600] | +0.0549 [+0.0508, +0.0592]* | +0.049 |

**Outcome: science tokens help** (rule: H1 sci and H2 science below 0 in both seeds = science tokens help; both at or above 0 in both seeds = worth little at this scale; anything else inconclusive).

**Sswap: all lanes, delta vs B0 (added for context; not in the plan)**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: Sswap 1234, 1235 (each paired with B0 at the same seed).*

| lane | s1234 | s1235 | 2-seed mean [95% interval] |
|---|---|---|---|
| english (en) | -0.0023 [-0.0056, +0.0006] | -0.0023 [-0.0047, +0.0004] | -0.0023 [-0.0042, -0.0005]* |
| code | +0.0549 [+0.0495, +0.0603] | +0.0548 [+0.0502, +0.0600] | +0.0549 [+0.0508, +0.0592]* |
| math | +0.0109 [+0.0031, +0.0199] | -0.0252 [-0.0602, -0.0014] | -0.0071 [-0.0216, +0.0037] |
| science (sci) | -0.0044 [-0.0073, -0.0015] | -0.0056 [-0.0084, -0.0029] | -0.0050 [-0.0071, -0.0030]† |
| indic_mean (11 slices) | +0.0004 [-0.0016, +0.0033] | -0.0016 [-0.0028, -0.0002] | -0.0006 [-0.0021, +0.0014] |
| H1 pooled (15 slices) | +0.0043 [+0.0024, +0.0060] | +0.0003 [-0.0027, +0.0023] | +0.0023 [+0.0008, +0.0036]† |
| H2 english | -0.0030 [-0.0038, -0.0023] | -0.0020 [-0.0028, -0.0011] | -0.0025 [-0.0031, -0.0019]† |
| H2 code | +0.0485 [+0.0472, +0.0498] | +0.0490 [+0.0475, +0.0507] | +0.0488 [+0.0477, +0.0499]* |
| H2 code-adjacent | +0.0230 [+0.0216, +0.0244] | +0.0227 [+0.0213, +0.0241] | +0.0228 [+0.0217, +0.0240]* |
| H2 math | -0.0003 [-0.0032, +0.0029] | -0.0006 [-0.0039, +0.0024] | -0.0005 [-0.0028, +0.0021] |
| H2 science | -0.0036 [-0.0074, -0.0002] | -0.0077 [-0.0110, -0.0044] | -0.0056 [-0.0084, -0.0030]* |
| H2 indic | +0.0004 [-0.0001, +0.0009] | -0.0050 [-0.0059, -0.0043] | -0.0023 [-0.0028, -0.0019]† |
| H2 pooled (all packs) | +0.0245 [+0.0235, +0.0255] | +0.0230 [+0.0217, +0.0242] | +0.0237 [+0.0227, +0.0247]* |

## 6. B0 ranges

**B0 bpb by seed and its range (max - min); the larger of the B0 and arm ranges is the threshold of the rule**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| lane | B0 s1234 | B0 s1235 | B0 s1236 | B0 range (3 seeds) | B0 range (s1234, s1235) | W1 range |
|---|---|---|---|---|---|---|
| english (en) | 1.4579 | 1.4584 | 1.4565 | 0.0020 | 0.0006 | 0.0070 |
| code | 1.1351 | 1.1300 | 1.1300 | 0.0051 | 0.0051 | 0.0085 |
| math | 1.5277 | 1.5565 | 1.5227 | 0.0338 | 0.0288 | 0.0207 |
| science (sci) | 1.2239 | 1.2299 | 1.2286 | 0.0059 | 0.0059 | 0.0034 |
| indic (pooled) | 1.0796 | 1.0600 | 1.0578 | 0.0218 | 0.0196 | 0.0277 |
| indic_mean (11 slices) | 1.0763 | 1.0573 | 1.0550 | 0.0213 | 0.0190 | 0.0270 |
| indic: hi | 0.8016 | 0.7961 | 0.7869 | 0.0147 | 0.0055 | 0.0118 |
| indic: bn | 1.0254 | 0.8980 | 0.8908 | 0.1347 | 0.1274 | 0.1630 |
| indic: ta | 0.8150 | 0.8006 | 0.7937 | 0.0213 | 0.0144 | 0.0281 |
| indic: te | 0.8958 | 0.8805 | 0.8694 | 0.0264 | 0.0153 | 0.0242 |
| indic: kn | 0.9255 | 0.9306 | 0.9156 | 0.0150 | 0.0051 | 0.0062 |
| indic: ml | 0.8244 | 0.8058 | 0.8073 | 0.0186 | 0.0186 | 0.0304 |
| indic: mr | 0.9012 | 0.8843 | 0.8902 | 0.0169 | 0.0169 | 0.0176 |
| indic: gu | 0.9615 | 0.9605 | 0.9588 | 0.0028 | 0.0010 | 0.0105 |
| indic: pa | 2.2091 | 2.2539 | 2.2616 | 0.0525 | 0.0449 | 0.0495 |
| indic: or | 0.7826 | 0.7792 | 0.7667 | 0.0158 | 0.0034 | 0.0094 |
| indic: as | 1.6968 | 1.6406 | 1.6638 | 0.0562 | 0.0562 | 0.0534 |
| H1 pooled (15 slices) | 1.1484 | 1.1361 | 1.1319 | 0.0165 | 0.0123 | 0.0207 |
| H2 english | 1.3011 | 1.2999 | 1.2972 | 0.0039 | 0.0012 | 0.0027 |
| H2 code | 0.9694 | 0.9699 | 0.9605 | 0.0094 | 0.0005 | 0.0036 |
| H2 code-adjacent | 1.0410 | 1.0418 | 1.0338 | 0.0080 | 0.0009 | 0.0059 |
| H2 math | 1.4466 | 1.4462 | 1.4407 | 0.0058 | 0.0004 | 0.0046 |
| H2 science | 1.3659 | 1.3658 | 1.3663 | 0.0006 | 0.0002 | 0.0077 |
| H2 indic | 0.8626 | 0.8428 | 0.8396 | 0.0230 | 0.0199 | 0.0307 |
| H2 pooled (all packs) | 0.9863 | 0.9801 | 0.9737 | 0.0126 | 0.0061 | 0.0099 |

**Indic seed shift: is seed 1235's shift typical? (bpb by seed, and later seeds minus the first)**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| target | arm | bpb by seed | shifts |
|---|---|---|---|
| h1.lane.indic_mean | B0 | s1234 1.0763 / s1235 1.0573 / s1236 1.0550 | s1235 - s1234 -0.0190, s1236 - s1234 -0.0213 |
| h1.lane.indic_mean | W1 | s1234 1.0883 / s1235 1.0622 / s1236 1.0614 | s1235 - s1234 -0.0261, s1236 - s1234 -0.0270 |
| h1.slice.bn | B0 | s1234 1.0254 / s1235 0.8980 / s1236 0.8908 | s1235 - s1234 -0.1274, s1236 - s1234 -0.1347 |
| h1.slice.bn | W1 | s1234 1.0537 / s1235 0.8907 / s1236 0.8942 | s1235 - s1234 -0.1630, s1236 - s1234 -0.1595 |
| h2.lane.indic | B0 | s1234 0.8626 / s1235 0.8428 / s1236 0.8396 | s1235 - s1234 -0.0199, s1236 - s1234 -0.0230 |
| h2.lane.indic | W1 | s1234 0.8684 / s1235 0.8377 / s1236 0.8433 | s1235 - s1234 -0.0307, s1236 - s1234 -0.0250 |

**The 16 runs: s1235 minus s1234 for every arm**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| arm | H1 indic_mean | H1 bn | H2 indic |
|---|---|---|---|
| B0 | -0.0190 | -0.1274 | -0.0199 |
| Cup | -0.0239 | -0.1533 | -0.0283 |
| Mup | -0.0231 | -0.1356 | -0.0242 |
| Sup | -0.0115 | -0.1589 | -0.0274 |
| Aup | -0.0185 | -0.1299 | -0.0207 |
| Eup | -0.0243 | -0.1466 | -0.0278 |
| Cdn | -0.0251 | -0.1455 | -0.0260 |
| E30C42 | -0.0242 | -0.1424 | -0.0238 |

## 7. Analysis code and checks

* Analysis code: `proxy/analyze.py` sha256 `fcd1aae1e3b6de8e...`; difference against `7c14e38b` (`git diff --stat`): **none**; working tree: clean; repo HEAD fe4fc01a.
* Reused unchanged from `analyze.py`: `load_runs`, `check_same_docs`, `groups_for`, `group_value`, `compare_level` (paired by seed over the shared seeds, per-document bits averaged over them), `bootstrap_sums` and `boot_group` (per-stratum RNG `SeedSequence([20261130, crc32(name)])`).
* New in `d6_v1_check.py` (the only differences from the 7c14e38b analysis): the outcome logic, the bootstrap of the objective (same strata and draws as `compare_level`; its lane intervals match `compare_level`'s to 0.0e+00), the per-seed comparisons (`compare_level` with one seed per arm label), the Indic t with the pooled paired noise, and the reports.
* The setup line above each table is TSAI's, verbatim from `d6_mix_v1.md`; it names seeds 1234 and 1235 (the 16 runs), so each table here adds the seeds it actually uses.

**Run checks: each run against the first B0 run and the mix files**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| run | checks passed | failed |
|---|---|---|
| B0 s1234 | 23 of 23 | none |
| B0 s1235 | 23 of 23 | none |
| B0 s1236 | 23 of 23 | none |
| W1 s1234 | 23 of 23 | none |
| W1 s1235 | 23 of 23 | none |
| W1 s1236 | 23 of 23 | none |
| Sswap s1234 | 23 of 23 | none |
| Sswap s1235 | 23 of 23 | none |

The checks: steps; step_tokens; total_tokens; code_files_sha256; train_shard_manifests_sha256; train_shard_set_sha256; tokenizer_sha256; vocab_size; model; params; optimizer; optim_config; grad_clip; torch; device_name; exclude_packs; arm/seed = folder; lane_weights = weights/<arm>.yaml; weights_sha256 = sha256(weights/<arm>.yaml); h1 eval: seed, weights_name; h1 eval: file sha, tokens, bytes (549,042 / 3,775,551); eval tokenizer = training tokenizer; total_tokens = 99,991,552.

