# D6: find the data mix by experiment

Team 1 (Data A) · Lab 5, task D6 · 30 Nov 2026

TSAI's check for D6: "proxy runs with error bars". This note reports 16 proxy runs (8 mixes, 2 seeds each), what they show, a predicted best mix (W1), and the check runs that are still to be done. All numbers are bits per byte (bpb) on held-out text; lower is better.

## 1. Question and short answer

**Question.** The batch has six lanes (english, code, code-adjacent, math, science, indic). Indic is fixed at 8% of every batch (TSAI, G1, 29 Nov 19:42 IST). How should the other 92% be split?

**Short answer.**
* The English share is the strongest lever, and it is paid for in several lanes. English 0.50 to 0.30 (E30C42; code 0.42) raised English bpb by +0.053 and science by +0.052 (H1); 0.50 to 0.651 lowered them by -0.023 and -0.016 but raised code by +0.071.
* Code share is well determined (H1 beta -0.115 per ln-unit, SE 0.011). More math lowers math bpb (Mup: H1 -0.037, H2 -0.027; negative in both seeds). Doubling science did not lower science bpb: science tracks English.
* Indic: no Indic lane (H1 pooled, indic_mean, H2) passes the decision rule; the few single-slice passes (kn, gu, pa, or) are seed noise (section 8); with paired SEs only Cup stands out (+0.009, t 3.3). Seed 1235 is lower than 1234 on Indic in every arm by about the same amount, so the gap is a shared shift.
* Predicted best mix **W1**: english 0.335, code 0.292, code-adjacent 0.100, math 0.148, science 0.045, indic 0.080. Predicted change of the 5-lane objective vs B0: **-0.0208 [-0.0270, -0.0147]** bpb. It is a trade (English +0.036, science +0.035; code -0.061, code-adjacent -0.073, math -0.040), and the interval counts parameter uncertainty only.
* **Check runs (1 Dec, section 7): W1 is confirmed by the frozen rule, at the edge.** Objective -0.0090 [-0.0117, -0.0063] (better than B0 in all three seeds), 43% of the predicted gain; on the same two seeds it ties Aup on the objective with a larger trade. **Sswap:** science tokens help a little (H1 sci -0.005, H2 science -0.006 in both seeds), so Sup's science loss most likely came from its English cut.
* W1 is the mix this proxy prefers, not a production mix: at #959's supply and four-read limit neither B0 nor W1 fits, and W1 would need about 2.6T more unique tokens of code, code-adjacent, math and Indic (section 12). The production mixture stays as it is.

## 2. Setup

**Data.** Shards from Team 1's pipeline on the 33 staged sample-v0 packs (run `d6-sample33-noh3`; H3 was skipped on the local machine because of its 180-minute limit; production's H3 removes a train document that translates a held-out one, hi-en only, so these shards may keep such documents; see `results/d6_v1/evidence/README.md`). Train: 1,012,619 documents, 887,558,196 tokens (code 485.0M, code-adjacent 106.7M, english 70.7M, indic 165.1M, math 20.8M, science 39.3M). Validation: 10,219 documents, 8.90M tokens. `verify_shards`: 0 problems. Checked on the shards themselves (`results/d6_v1/evidence/`): B4 leak check passed (0 validation docs in train), F2 with fingerprints v2 0 flagged of 1,022,838 decoded docs, 0 canary hits, 0 `heldout_v1` docs in the shards. F2 set 2826a3b8; tokenizer p1536 (sha256 e6b93a93...); cleaner pinned to main at d3fb672b; `shards_summary.json` sha256 3fdc822a..., `pipeline_manifest.json` 711c65ac....

**Model and training.** Dense decoder, 92,021,248 parameters (24.9M non-embedding): d=512, 8 layers, 8 heads, SwiGLU 1,344, RoPE, tied embeddings, vocabulary 131,072. Sequence 1,024 x 16 rows = 16,384 tokens per step; 6,103 steps = 99,991,552 tokens per run. Optimizer: Team 5's `build_optimizer` (`teams/05-architecture/harness/week2/optim.py`; its Muon is the plain-loop port of Team 6's `optim.py` at commit `0968eb8`): Muon, lr 0.006, on every 2D matrix including the tied embedding, as in TSAI's Lab 5 contract; AdamW, lr 0.001, on 0D/1D. WSD schedule (5% warmup, 10% decay), gradient clip 1.0, bf16 autocast, fp32 weights. Attention is causal and masked at document boundaries (cuDNN on GPU; the device self-test passed). Modal GPU, one run each.

**Sampler** (`mix/proxy/mixture.py`). Indic is exactly 8% of every batch (1,310 or 1,311 of 16,384 tokens), with the translated `sangraha-s` packs inside the 8%. The other lanes take fixed-offset pieces (1,024 tokens) with quota debt, so a lane's context length does not depend on its weight. Same seed, same documents in the same order for every arm. In all 16 runs every pack stayed in its first epoch (no document repeated), Indic got 7,999,324 tokens, and each lane's delivered share was within 1e-5 of its weight.

**Evaluation.**
* **H1** = `heldout_v1` (1,059 documents, 15 slices) with Team 9's `metric_v1`: 549,042 scored tokens, 3,775,551 bytes (reproduced); 216 context resets at 1,024-token windows (66 is the 2,048 figure). Lanes: english = slice en, code, math, science = slice sci; indic pooled, and `indic_mean` = mean of its 11 slices.
* **H2** = our validation shards (33 packs, 6 lanes), bits over `n_raw_bytes` of the stored text. heldout_v1 has no code-adjacent slice, so that lane exists only in H2.

**Error bars.** 2 seeds per arm (1234, 1235); the seed sets both initialisation and data draw. For each slice, lane or pack and arm: delta = arm minus B0 at the same seed, averaged over the 2 seeds. A paired bootstrap resamples documents (10,000 resamples within each slice or pack, same documents for every arm; per-document bits averaged over the shared seeds).

**Decision rule, exactly.** A delta counts (`*`) only if (i) |delta| > threshold, where threshold = max(arm seed spread, B0 seed spread) and spread = max - min over the 2 seeds (the full range), AND (ii) the 95% bootstrap interval excludes 0. `†` = interval excludes 0 but |delta| is not above the threshold. The interval contains document sampling only, no seed variance. The rule compares a seed-paired delta with an unpaired range; where all arms share a seed shift (Indic) it is too strict, so the paired SEs further below are given as well.

## 3. The mixes

Token share of each batch (Indic 0.08 in every arm). Mup, Aup and Eup, as first listed, summed to 0.999; english is 0.453, 0.472 and 0.651 so each sums to 1. Cdn and E30C42 are mixed arms (they move lanes that the one-lane arms never move, which lets the fit separate the lanes). W1 and Sswap are not yet run.

| mix | what it moves | english | code | code-adjacent | math | science | indic | status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| B0 | baseline | 0.500 | 0.220 | 0.050 | 0.080 | 0.070 | 0.080 | run, seeds 1234 and 1235 |
| Cup | code up | 0.343 | 0.440 | 0.034 | 0.055 | 0.048 | 0.080 | run, seeds 1234 and 1235 |
| Mup | math up | 0.453 | 0.199 | 0.045 | 0.160 | 0.063 | 0.080 | run, seeds 1234 and 1235 |
| Sup | science up | 0.459 | 0.202 | 0.046 | 0.073 | 0.140 | 0.080 | run, seeds 1234 and 1235 |
| Aup | code-adjacent up | 0.472 | 0.207 | 0.100 | 0.075 | 0.066 | 0.080 | run, seeds 1234 and 1235 |
| Eup | english up | 0.651 | 0.141 | 0.032 | 0.051 | 0.045 | 0.080 | run, seeds 1234 and 1235 |
| Cdn | code down, the small lanes up | 0.520 | 0.100 | 0.080 | 0.120 | 0.100 | 0.080 | run, seeds 1234 and 1235 |
| E30C42 | english down, code up | 0.300 | 0.420 | 0.050 | 0.080 | 0.070 | 0.080 | run, seeds 1234 and 1235 |
| W1 | fitted best mix | 0.335 | 0.292 | 0.100 | 0.148 | 0.045 | 0.080 | not yet run (section 7) |
| Sswap | science up, taken from code | 0.500 | 0.150 | 0.050 | 0.080 | 0.140 | 0.080 | not yet run (section 7) |

## 4. Results by lane

Mean bpb over 2 seeds, seed range (max - min) in brackets. The last row of each pair is the pooled score over all slices (H1) or all packs (H2).

**H1 (heldout_v1), mean bpb**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| lane | B0 | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| en | 1.4581 (0.0006) | 1.5055 (0.0005) | 1.4654 (0.0009) | 1.4676 (0.0051) | 1.4638 (0.0015) | 1.4352 (0.0004) | 1.4473 (0.0005) | 1.5111 (0.0049) |
| code | 1.1326 (0.0051) | 1.0583 (0.0136) | 1.1489 (0.0077) | 1.1534 (0.0108) | 1.1242 (0.0050) | 1.2032 (0.0068) | 1.2132 (0.0025) | 1.0584 (0.0050) |
| math | 1.5421 (0.0288) | 1.5661 (0.0042) | 1.5054 (0.0058) | 1.5468 (0.0096) | 1.5300 (0.0058) | 1.5677 (0.0082) | 1.5120 (0.0105) | 1.5473 (0.0067) |
| sci | 1.2269 (0.0059) | 1.2736 (0.0000) | 1.2320 (0.0029) | 1.2350 (0.0006) | 1.2363 (0.0033) | 1.2110 (0.0018) | 1.2165 (0.0062) | 1.2789 (0.0038) |
| indic (pooled) | 1.0698 (0.0196) | 1.0788 (0.0246) | 1.0730 (0.0237) | 1.0723 (0.0120) | 1.0734 (0.0191) | 1.0712 (0.0250) | 1.0657 (0.0258) | 1.0748 (0.0248) |
| indic_mean (11 slices) | 1.0668 (0.0190) | 1.0755 (0.0239) | 1.0699 (0.0231) | 1.0691 (0.0115) | 1.0703 (0.0185) | 1.0681 (0.0243) | 1.0626 (0.0251) | 1.0718 (0.0242) |
| pooled (all 15 slices) | 1.1423 (0.0123) | 1.1518 (0.0192) | 1.1440 (0.0184) | 1.1469 (0.0085) | 1.1445 (0.0136) | 1.1472 (0.0184) | 1.1411 (0.0179) | 1.1483 (0.0186) |

**H1, delta vs B0 (paired by seed, mean of 2) [95% document-bootstrap interval]**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| lane | B0 range | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---|---|---|---|---|---|---|
| en | 0.0006 | +0.0473 [+0.0435, +0.0519]* | +0.0073 [+0.0045, +0.0109]* | +0.0094 [+0.0074, +0.0112]* | +0.0056 [+0.0035, +0.0077]* | -0.0230 [-0.0260, -0.0198]* | -0.0108 [-0.0128, -0.0086]* | +0.0530 [+0.0496, +0.0566]* |
| code | 0.0051 | -0.0743 [-0.0799, -0.0689]* | +0.0163 [+0.0130, +0.0196]* | +0.0208 [+0.0175, +0.0243]* | -0.0084 [-0.0117, -0.0051]* | +0.0706 [+0.0662, +0.0753]* | +0.0806 [+0.0746, +0.0870]* | -0.0741 [-0.0789, -0.0697]* |
| math | 0.0288 | +0.0240 [+0.0080, +0.0380]† | -0.0368 [-0.0514, -0.0236]* | +0.0047 [-0.0115, +0.0156] | -0.0121 [-0.0267, -0.0015]† | +0.0256 [+0.0146, +0.0361]† | -0.0301 [-0.0492, -0.0147]* | +0.0052 [-0.0067, +0.0170] |
| sci | 0.0059 | +0.0467 [+0.0438, +0.0497]* | +0.0051 [+0.0027, +0.0075]† | +0.0081 [+0.0056, +0.0105]* | +0.0094 [+0.0076, +0.0112]* | -0.0159 [-0.0187, -0.0130]* | -0.0104 [-0.0125, -0.0083]* | +0.0520 [+0.0486, +0.0554]* |
| indic (pooled) | 0.0196 | +0.0090 [+0.0059, +0.0127]† | +0.0032 [+0.0001, +0.0073]† | +0.0025 [+0.0007, +0.0044]† | +0.0036 [+0.0008, +0.0072]† | +0.0014 [-0.0003, +0.0033] | -0.0041 [-0.0058, -0.0026]† | +0.0050 [+0.0033, +0.0069]† |
| indic_mean (11 slices) | 0.0190 | +0.0088 [+0.0074, +0.0106]† | +0.0031 [+0.0020, +0.0042]† | +0.0024 [+0.0011, +0.0036]† | +0.0035 [+0.0022, +0.0055]† | +0.0013 [+0.0001, +0.0028]† | -0.0042 [-0.0055, -0.0027]† | +0.0050 [+0.0038, +0.0066]† |
| pooled (all 15 slices) | 0.0123 | +0.0095 [+0.0069, +0.0125]† | +0.0017 [-0.0011, +0.0050] | +0.0047 [+0.0030, +0.0063]† | +0.0022 [-0.0002, +0.0051] | +0.0049 [+0.0033, +0.0066]† | -0.0011 [-0.0032, +0.0007] | +0.0060 [+0.0043, +0.0079]† |

**H2 (validation shards), mean bpb**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| lane | B0 | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| english | 1.3005 (0.0012) | 1.3511 (0.0021) | 1.3096 (0.0003) | 1.3120 (0.0026) | 1.3077 (0.0006) | 1.2710 (0.0020) | 1.2896 (0.0000) | 1.3623 (0.0021) |
| code | 0.9696 (0.0005) | 0.8892 (0.0068) | 0.9840 (0.0047) | 0.9883 (0.0013) | 0.9605 (0.0010) | 1.0323 (0.0014) | 1.0413 (0.0006) | 0.8935 (0.0029) |
| code-adjacent | 1.0414 (0.0009) | 1.0266 (0.0060) | 1.0521 (0.0043) | 1.0592 (0.0010) | 0.9995 (0.0048) | 1.0921 (0.0039) | 1.0387 (0.0023) | 1.0118 (0.0007) |
| math | 1.4464 (0.0004) | 1.4805 (0.0049) | 1.4191 (0.0042) | 1.4583 (0.0002) | 1.4485 (0.0019) | 1.4576 (0.0065) | 1.4281 (0.0074) | 1.4669 (0.0020) |
| science | 1.3658 (0.0002) | 1.4170 (0.0063) | 1.3759 (0.0018) | 1.3725 (0.0026) | 1.3740 (0.0009) | 1.3593 (0.0007) | 1.3552 (0.0005) | 1.4100 (0.0012) |
| indic | 0.8527 (0.0199) | 0.8546 (0.0283) | 0.8507 (0.0242) | 0.8529 (0.0274) | 0.8507 (0.0207) | 0.8495 (0.0278) | 0.8479 (0.0260) | 0.8551 (0.0238) |
| pooled (all packs) | 0.9832 (0.0061) | 0.9510 (0.0129) | 0.9907 (0.0104) | 0.9950 (0.0093) | 0.9749 (0.0065) | 1.0139 (0.0102) | 1.0130 (0.0082) | 0.9522 (0.0092) |

**H2, delta vs B0**

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| lane | B0 range | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---|---|---|---|---|---|---|
| english | 0.0012 | +0.0506 [+0.0493, +0.0519]* | +0.0091 [+0.0083, +0.0099]* | +0.0115 [+0.0107, +0.0123]* | +0.0072 [+0.0066, +0.0078]* | -0.0294 [-0.0305, -0.0284]* | -0.0109 [-0.0115, -0.0103]* | +0.0618 [+0.0602, +0.0634]* |
| code | 0.0005 | -0.0805 [-0.0822, -0.0787]* | +0.0144 [+0.0135, +0.0152]* | +0.0187 [+0.0179, +0.0195]* | -0.0092 [-0.0101, -0.0083]* | +0.0627 [+0.0614, +0.0642]* | +0.0717 [+0.0700, +0.0733]* | -0.0761 [-0.0776, -0.0746]* |
| code-adjacent | 0.0009 | -0.0148 [-0.0171, -0.0124]* | +0.0107 [+0.0096, +0.0119]* | +0.0178 [+0.0169, +0.0188]* | -0.0419 [-0.0440, -0.0399]* | +0.0507 [+0.0487, +0.0527]* | -0.0027 [-0.0048, -0.0007]* | -0.0296 [-0.0316, -0.0275]* |
| math | 0.0004 | +0.0341 [+0.0282, +0.0410]* | -0.0272 [-0.0326, -0.0229]* | +0.0119 [+0.0099, +0.0141]* | +0.0021 [+0.0005, +0.0037]* | +0.0112 [+0.0067, +0.0165]* | -0.0183 [-0.0224, -0.0148]* | +0.0205 [+0.0161, +0.0257]* |
| science | 0.0002 | +0.0511 [+0.0467, +0.0555]* | +0.0100 [+0.0035, +0.0162]* | +0.0067 [+0.0026, +0.0105]* | +0.0081 [+0.0053, +0.0102]* | -0.0065 [-0.0121, +0.0003] | -0.0106 [-0.0136, -0.0080]* | +0.0441 [+0.0370, +0.0504]* |
| indic | 0.0199 | +0.0019 [+0.0004, +0.0030]† | -0.0020 [-0.0026, -0.0015]† | +0.0002 [-0.0012, +0.0012] | -0.0020 [-0.0031, -0.0001]† | -0.0032 [-0.0035, -0.0028]† | -0.0048 [-0.0056, -0.0042]† | +0.0024 [+0.0015, +0.0031]† |
| pooled (all packs) | 0.0061 | -0.0322 [-0.0339, -0.0305]* | +0.0075 [+0.0069, +0.0080]† | +0.0118 [+0.0111, +0.0124]* | -0.0083 [-0.0091, -0.0074]* | +0.0307 [+0.0293, +0.0320]* | +0.0298 [+0.0283, +0.0313]* | -0.0310 [-0.0327, -0.0294]* |

Reading the verdicts.
* **H1.** en and code pass for all 7 arms; sci for 6 of 7 (Mup +0.0051 is `†`). Math passes only for Mup (-0.0368) and Cdn (-0.0301): the B0 math seed range is 0.0288 (mostly one document), so Cup, Aup, Eup are `†` and Sup, E30C42 are inside noise. **Indic (pooled, indic_mean) and H1 pooled: nothing passes.** Slice passes in kn, gu, pa, or are not findings (section 8).
* **H2.** english, code, code-adjacent, math pass for every arm; science for every arm but Eup (-0.0065 [-0.0121, +0.0003]); Indic: nothing; pooled: all but Mup. The B0 seed ranges are 0.0002 to 0.0012 outside Indic, so almost every difference passes. H2 intervals show direction well; they do not show how large the effect is on other seeds.
* **Alternative noise estimate** (pooled over the 7 arms, variance of one seed's paired delta, df 7), SE of a 2-seed-mean delta: h1 en 0.0014; h1 code 0.0021; h1 math 0.0126; h1 sci 0.0034; h1 indic_mean 0.0026; h2 english 0.0009; h2 code 0.0019; h2 code-adjacent 0.0021; h2 math 0.0022; h2 science 0.0014; h2 indic 0.0031.

## 5. The fit

Per target, bpb = alpha + sum over lanes of beta_l ln(w_l), 5 free lanes (Indic fixed), 16 runs, 8 mixes: 6 parameters, 10 residual df. beta = change in bpb per unit of ln(lane weight). In brackets the OLS standard error; `**` = |beta| > 2 SE. Lack-of-fit F has (2, 8) df. My OLS reproduces `analyze.py`'s alpha, beta, F and df to 1e-6.

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| target | alpha | beta english | beta code | beta code-adjacent | beta math | beta science | seed SD (pure) | resid SD | F(2,8) | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 english (en) | 1.3702 | -0.0988 (0.0075)** | +0.0049 (0.0040) | -0.0029 (0.0018) | -0.0060 (0.0021)** | -0.0016 (0.0019) | 0.0018 | 0.0021 | 2.50 | 0.144 |
| H1 code | 0.8983 | +0.0119 (0.0207) | -0.1148 (0.0110)** | -0.0284 (0.0049)** | -0.0020 (0.0057) | +0.0066 (0.0053) | 0.0055 | 0.0058 | 1.45 | 0.290 |
| H1 math | 1.3492 | -0.0128 (0.0291) | -0.0019 (0.0155) | -0.0175 (0.0069)** | -0.0518 (0.0080)** | +0.0018 (0.0075) | 0.0088 | 0.0081 | 0.32 | 0.735 |
| H1 science (sci) | 1.1171 | -0.0973 (0.0095)** | +0.0013 (0.0051) | -0.0005 (0.0023) | -0.0116 (0.0026)** | -0.0060 (0.0025)** | 0.0026 | 0.0027 | 1.14 | 0.368 |
| H1 indic_mean (11 slices) | 1.0763 | +0.0023 (0.0494) | +0.0072 (0.0264) | -0.0004 (0.0118) | -0.0003 (0.0136) | -0.0014 (0.0127) | 0.0153 | 0.0138 | 0.07 | 0.933 |
| H2 code-adjacent | 0.8830 | +0.0417 (0.0159)** | -0.0248 (0.0085)** | -0.0653 (0.0038)** | +0.0027 (0.0044) | +0.0133 (0.0041)** | 0.0025 | 0.0044 | 11.81 | 0.004 |
| H2 english | 1.2221 | -0.1118 (0.0048)** | +0.0069 (0.0025)** | -0.0011 (0.0011) | -0.0042 (0.0013)** | +0.0006 (0.0012) | 0.0011 | 0.0013 | 2.72 | 0.126 |
| H2 code | 0.8390 | +0.0456 (0.0153)** | -0.0933 (0.0081)** | -0.0234 (0.0036)** | +0.0051 (0.0042) | +0.0123 (0.0039)** | 0.0023 | 0.0043 | 13.66 | 0.003 |
| H2 math | 1.2797 | -0.0479 (0.0099)** | -0.0048 (0.0053) | -0.0055 (0.0024)** | -0.0472 (0.0027)** | +0.0036 (0.0025) | 0.0030 | 0.0028 | 0.20 | 0.825 |
| H2 science | 1.2323 | -0.0865 (0.0138)** | -0.0003 (0.0074) | -0.0067 (0.0033)** | -0.0098 (0.0038)** | -0.0122 (0.0036)** | 0.0018 | 0.0039 | 18.45 | 0.001 |
| H2 indic | 0.8671 | +0.0027 (0.0564) | +0.0062 (0.0301) | -0.0007 (0.0134) | -0.0002 (0.0155) | +0.0024 (0.0145) | 0.0176 | 0.0158 | 0.00 | 0.998 |

**Leave-one-mix-out** (drop both seeds of one arm, refit on 14 runs, predict its 2-seed mean; RMS over the 8 arms):

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| target | LOO RMS | LOO max (arm) | seed SD of a 2-seed mean | LOO RMS / seed SD |
|---|---:|---|---:|---:|
| H1 english (en) | 0.0043 | 0.0060 (Sup) | 0.0013 | 3.3 |
| H1 code | 0.0129 | 0.0197 (Cdn) | 0.0039 | 3.3 |
| H1 math | 0.0083 | 0.0132 (Sup) | 0.0062 | 1.3 |
| H1 science (sci) | 0.0058 | 0.0091 (Sup) | 0.0019 | 3.1 |
| H1 indic_mean (11 slices) | 0.0079 | 0.0128 (Sup) | 0.0108 | 0.7 |
| H2 code-adjacent | 0.0153 | 0.0243 (Cdn) | 0.0018 | 8.7 |
| H2 english | 0.0033 | 0.0053 (Sup) | 0.0008 | 4.1 |
| H2 code | 0.0149 | 0.0237 (Cdn) | 0.0016 | 9.3 |
| H2 math | 0.0018 | 0.0035 (Eup) | 0.0021 | 0.9 |
| H2 science | 0.0130 | 0.0208 (Sup) | 0.0013 | 10.1 |
| H2 indic | 0.0015 | 0.0025 (Sup) | 0.0125 | 0.1 |

**Where the log form fails.**
* **H2 code-adjacent (p 0.004), H2 code (p 0.003), H2 science (p 0.001) fail the lack-of-fit test.** The leave-one-out errors agree: 0.015, 0.015, 0.013 bpb, 9 to 10 times the seed SD of a 2-seed mean. The H2 code-adjacent target is part of the objective, so the objective rests on a target that fails.
* H1 en, code, sci pass F (p 0.14, 0.29, 0.37) but their LOO errors are about 3 times the seed noise (0.004, 0.013, 0.006): the form holds to roughly 0.005 to 0.013 bpb. H1 math passes F (p 0.74); its LOO RMS 0.008 is 1.3 times the seed SD, so noise is the limit.
* H1 indic_mean and H2 indic fit nothing (all beta within 1 SE of 0): the fit only absorbs seed noise.
* Adding a seed fixed effect leaves the point estimates of the objective lanes essentially unchanged and the three H2 failures stay. H1 code also fails (F 6.87, p 0.022) once the seed effect is taken out of the pure error.

## 6. Predicted best mix, W1

**Objective.** The mean of five lanes, equal weights: english, code, math, science (H1 slices) and code-adjacent (H2), predicted from the fit. **Indic is left out** because its share is fixed at 0.08, none of the five lanes predicts it (all beta within 1 SE of 0), and its differences between arms are seed noise. The `analyze.py` default (six lanes, Indic included) gives nearly the same mix (weights differ by at most 0.008): english 0.339, code 0.284, code-adjacent 0.100, math 0.153, science 0.045; predicted gain -0.0171 [-0.0250, -0.0095]. Constraints: Indic 0.08, sum 1, each free lane within the range of weights actually tried (english 0.300 to 0.651, code 0.100 to 0.440, code-adjacent 0.032 to 0.100, math 0.051 to 0.160, science 0.045 to 0.140), supply caps math <= 0.20 and english <= 0.70.

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| mix | english | code | code-adjacent | math | science | indic |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.500 | 0.220 | 0.050 | 0.080 | 0.070 | 0.080 |
| Aup (nearest tried, in ln-weights) | 0.472 | 0.207 | 0.100 | 0.075 | 0.066 | 0.080 |
| (a) default objective, MAIN | 0.339 | 0.284 | 0.100 | 0.153 | 0.045 | 0.080 |
| (a) default objective, EXTRAPOLATED | 0.296 | 0.248 | 0.222 | 0.133 | 0.020 | 0.080 |
| **W1** = (b) no-Indic objective, MAIN | 0.335 | 0.292 | 0.100 | 0.148 | 0.045 | 0.080 |
| (b) no-Indic objective, EXTRAPOLATED | 0.295 | 0.257 | 0.218 | 0.130 | 0.020 | 0.080 |

**Predicted change of W1 vs B0 (no-Indic objective, MAIN).** Interval: parametric bootstrap of the fit, 20,000 draws (t, 10 df); parameter uncertainty only, not lack of fit.

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| lane | predicted change vs B0 (bpb) | 95% interval | P(change < 0) | share of objective change | LOO RMS of this lane |
|---|---:|---|---:|---:|---:|
| english | +0.0360 | [+0.0309, +0.0408] | 0.000 | +0.0072 | 0.0043 |
| code | -0.0611 | [-0.0746, -0.0474] | 1.000 | -0.0122 | 0.0129 |
| code-adjacent | -0.0733 | [-0.0838, -0.0628] | 1.000 | -0.0147 | 0.0153 |
| math | -0.0401 | [-0.0596, -0.0212] | 1.000 | -0.0080 | 0.0083 |
| science | +0.0345 | [+0.0282, +0.0407] | 0.000 | +0.0069 | 0.0058 |
| indic (not in objective) | +0.0012 | [-0.0320, +0.0340] | 0.466 | - | 0.0079 |
| **objective (mean of 5 lanes)** | **-0.0208** | [-0.0270, -0.0147] | 1.0000 | | |

Re-optimised over 2,000 parameter draws (2.5 / 50 / 97.5 percentile): english 0.300 / 0.336 / 0.385; code 0.264 / 0.294 / 0.325; math 0.103 / 0.149 / 0.160; code-adjacent stays at 0.100 and science at 0.045 across the 2.5 to 97.5 percentiles, so the optimum is a boundary solution: the data say "go further", not how far. W1 is 0.92 ln-units from the nearest tried mix in ln-weights, Aup (by total variation Mup is slightly closer, 0.148 vs 0.158). Model-free anchor: Aup is the only arm better than B0 on the same five lanes: -0.0095 observed (-0.0074 and -0.0116 by seed), where the fit says -0.0117. 70% of W1's predicted gain (-0.0147 of -0.0208) is the code-adjacent lane, whose target fails the lack-of-fit test, and the leave-one-out error of the objective itself is 0.0059 RMS. The unconstrained (EXTRAPOLATED) minimiser, english 0.295, code 0.257, code-adjacent 0.218, math 0.130, science 0.020, predicts -0.0318 [-0.0452, -0.0187] but lies outside the tried range in three lanes; nothing in the data supports it.

## 7. Check runs

**Results (1 Dec 2026).** Full tables: [`results/d6_v1/analysis/check/check_report.md`](results/d6_v1/analysis/check/check_report.md) (made by `results/d6_v1/scripts/d6_v1_check.py`, which imports `proxy/analyze.py` of `7c14e38b` unchanged); the pre-launch checks and the launch record: [`results/d6_v1/analysis/check/prelaunch.md`](results/d6_v1/analysis/check/prelaunch.md). The plan was committed and pushed on 30 Nov at 13:18 IST, before any launch. The six runs used the frozen code of the 16 (all 13 code hashes equal), the same mixes, shards and settings.

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

*Seeds in this table: W1 1234, 1235, 1236 (each paired with B0 at the same seed).*

| | seed 1234 | seed 1235 | seed 1236 | 3-seed mean [95% interval] | predicted [interval] |
|---|---:|---:|---:|---|---|
| W1 objective vs B0 | -0.0095 | -0.0096 | -0.0080 | -0.0090 [-0.0117, -0.0063] | -0.0208 [-0.0270, -0.0147] |
| english (H1) | +0.0345 | +0.0410 | +0.0402 | +0.0386 | +0.0360 |
| code (H1) | -0.0460 | -0.0425 | -0.0493 | -0.0459 | -0.0611 |
| math (H1) | -0.0169 | -0.0278 | -0.0147 | -0.0198 | -0.0401 |
| science (H1) | +0.0377 | +0.0352 | +0.0354 | +0.0361 | +0.0345 |
| code-adjacent (H2) | -0.0569 | -0.0538 | -0.0517 | -0.0541 | -0.0733 |

* **W1: confirmed by the frozen rule, but only just.** All three seed deltas are below 0, and the mean is inside the widened interval [-0.033, -0.009] by 0.00003 (by 0.0003 against the unrounded -0.0088); code-adjacent (-0.054) is better than Aup's -0.042, so the "refuted" row does not apply. The gain is 43% of the prediction and lies outside the fit's own interval: the costs came as predicted (English +0.039, science +0.036, both inside their widened intervals), and every gain came in smaller (code -0.046 vs -0.061, code-adjacent -0.054 vs -0.073, math -0.020 vs -0.040, the last within B0's 3-seed math range of 0.034).
* **W1 against Aup**, the only earlier arm better than B0 on the objective, on the same two seeds: a tie on the objective (-0.0095 vs -0.0095), reached with a larger trade (English +0.032 and science +0.027 worse than Aup). On the objective, the step beyond Aup adds nothing.
* **Indic.** Pooled +0.008 (t 3.7 on the pooled paired noise), but almost all of it is Punjabi (+0.071), which has no training pack here and is worse than B0 in all nine other mixes too (+0.015 to +0.080 on average); without Punjabi the change is +0.0015 (t 0.7), and H2 Indic is +0.0015 (t 0.6). The Marathi flag (+0.0022, t 4.3) is at the level one of 14 rows can reach by chance.
* **Sswap: science tokens help, a little.** With English held at 0.50, doubling science lowered H1 sci by 0.005 and H2 science by 0.006, in both seeds (fit: 0.005 and 0.008), at a cost of +0.055 on code (fit +0.049). So Sup's science loss most likely came from its English cut; part of Sswap's gain may come from its English bpb also improving (by 0.002).
* **B0 seed 1236** gives the 3-seed B0 ranges used above. Its Indic (indic_mean 1.055, Bengali 0.891) is close to seed 1235's (1.057, 0.898), not to seed 1234's (1.076, 1.025): seed 1234 is the high one, so the seed shift seen in section 8 is not an oddity of seed 1235.
* **Independent check of the six runs.** Recomputed from the per-document scores with the method and code of #1085's
  `check/d6_bootstrap_check.py` (not this note's analysis code) by `check/d6_check_runs.py`; 161 numbers compared with
  `results/d6_v1/analysis/check/check.json`, 160 agree (points exactly, interval bounds within 0.001). W1's objective reproduces:
  -0.0095 / -0.0096 / -0.0080, mean -0.0090 [-0.0117, -0.0063]. The one difference is a rule choice: Sswap's H2 English (-0.0025)
  counts there because its bar is B0's range on Sswap's 2 seeds (0.0012), against B0's 3-seed range here (0.0039); no conclusion
  changes. Report: [`check/results/d6_v1_check/check_runs_report.md`](check/results/d6_v1_check/check_runs_report.md); the script
  imports `d6_bootstrap_check.py` from #1085 (on main).
* Nothing here changes the production mix. W1 stays a candidate until the plan's other two conditions (a feasible production mix, section 12, and TSAI's approval) are met. If it is handed over, the file is [`handover/W1_loader.yaml`](handover/W1_loader.yaml), in Team 6's loader format (#991).

**The criteria, as written before the runs** (kept as they were). The criteria below were written before the runs; I propose them for review. Pairing by seed needs a B0 run at every seed used. **They are frozen in [`d6_check_plan_v1.md`](d6_check_plan_v1.md)**, pushed before the first launch, which also adds a second seed for Sswap, each seed's deltas and rules for lane-level regressions; where the two differ, the plan holds.

| run | what it tests | confirms | refutes |
|---|---|---|---|
| **W1 x 3 seeds** (1234, 1235, 1236) | the combined prediction (the 5-lane objective, lane by lane) | all three seed-paired objective changes below 0, and their mean inside [-0.033, -0.009] (the interval widened by the objective's LOO RMS 0.0059); code-adjacent below Aup's observed -0.042 | mean change >= 0, or code-adjacent no better than Aup: the step beyond Aup adds nothing. A negative mean smaller than -0.009 in size means "a real but smaller gain than predicted" |
| **B0 seed 1236** | seed noise: a third B0 seed gives the B0 range on 3 seeds (H1 math range 0.029, Bengali 1.03 vs 0.90) and the pair for W1 seed 1236 | n/a (a measurement) | n/a. It shows whether the Indic seed shift of 1235 is typical |
| **Sswap, seed 1234** (`teams/01-data-a/mix/weights/Sswap.yaml`: english 0.50, science 0.14 taken from code 0.22 to 0.15) | whether Sup's science result came from its English cut | H1 sci and H2 science both below B0 (fit says -0.005 and -0.008; residual SD 0.003 and 0.004). Then science tokens help and the English cut hurt | both at or above B0 (as Sup: +0.008, +0.007). Then science tokens are worth little at this scale. Mixed: inconclusive. The fit also predicts code worse (H1 +0.049) as a side check |

## 8. Science, math, Indic

**Science (Sup, science 0.07 to 0.14): worse, not better.** Paired deltas vs B0:

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| | H1 en d | H1 sci d | H2 english d | H2 sci-finepdfs d |
|---|---:|---:|---:|---:|
| Sup s1234 | +0.0072 | +0.0114 [+0.0081, +0.0146] | +0.0096 | +0.0079 [+0.0019, +0.0131] |
| Sup s1235 | +0.0117 | +0.0049 [+0.0016, +0.0081] | +0.0134 | +0.0055 [+0.0010, +0.0097] |
| Sup 2 seeds | +0.0094 | +0.0081 [+0.0056, +0.0105] * | +0.0115 | +0.0067 [+0.0026, +0.0105] * |

Per-seed intervals: document bootstrap, 5,000 resamples. Seed 1235 confirms the sign on H1 and H2; the size is uncertain (+0.0049 against +0.0114 on H1; B0 s1234 was the lower-science seed). **Science tracks English:** over the 14 (arm, seed) deltas, H1 sci d = 0.93 (SE 0.05) x H1 en d + 0.002, r = 0.985. The 5 arms whose English bpb is above B0's (Cup, Mup, Sup, Aup, E30C42) have science bpb above B0's; the 2 with English below (Eup, Cdn) have science below, in both seeds. Fit: beta_english -0.097 (0.010) vs beta_science -0.0060 (0.0025) on H1 sci. It is not shown that science tokens are useless, only that here they are worth far less than English tokens for these test sets (the pack is mixed PDF text, the H1 slice is paper excerpts). Sswap (section 7) tests this.

**Math: more math lowers math bpb.** Dose-response (ln(w/0.08) is the log weight ratio):

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| arm | math w | ln(w / 0.08) | H1 d s1234 | H1 d s1235 | H1 d mean | H2 d s1234 | H2 d s1235 | H2 d mean | fitted partial H1 | fitted partial H2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cup | 0.055 | -0.375 | +0.0405 | +0.0075 | +0.0240 | +0.0364 | +0.0318 | +0.0341 | +0.0194 | +0.0177 |
| Mup | 0.160 | +0.693 | -0.0194 | -0.0541 | -0.0368 | -0.0253 | -0.0291 | -0.0272 | -0.0359 | -0.0327 |
| Sup | 0.073 | -0.092 | +0.0143 | -0.0049 | +0.0047 | +0.0116 | +0.0122 | +0.0119 | +0.0047 | +0.0043 |
| Aup | 0.075 | -0.065 | -0.0006 | -0.0237 | -0.0121 | +0.0009 | +0.0033 | +0.0021 | +0.0033 | +0.0030 |
| Eup | 0.051 | -0.450 | +0.0359 | +0.0153 | +0.0256 | +0.0143 | +0.0082 | +0.0112 | +0.0233 | +0.0213 |
| Cdn | 0.120 | +0.405 | -0.0209 | -0.0393 | -0.0301 | -0.0221 | -0.0144 | -0.0183 | -0.0210 | -0.0191 |
| E30C42 | 0.080 | +0.000 | +0.0162 | -0.0059 | +0.0052 | +0.0213 | +0.0197 | +0.0205 | -0.0000 | -0.0000 |

Slope of the delta on ln(math weight ratio) over the 7 arms: H1 -0.058 (SE 0.008), r = -0.96; H2 -0.046 (0.011), r = -0.87. The fit's beta_math gives about 0.036 (H1) and 0.033 (H2) per doubling; Mup observed -0.037 (H1) and -0.027 (H2). The cost to other lanes in Mup was small (English +0.007, code +0.016, science +0.005). Verdict: direction and dose-response are established (H2 strongly; H1 at the 2-sigma level, paired SE of a 2-seed H1 math delta 0.0126, Mup t = -2.9). The size on H1 and any curvature are not.

**Indic: nothing to optimise here.** All arms get the same 7,999,324 Indic tokens. s1235 minus s1234 on indic_mean is -0.019 for B0 and -0.012 to -0.025 for every other arm (Bengali -0.127 for B0, -0.130 to -0.159 in the other 7 arms): a shift common to all arms that cancels in seed-paired comparisons but swamps any single-seed one. Paired delta of indic_mean (2-seed mean, SE 0.0026, df 7): Cup +0.0088 (t +3.3, the only one that stands out), E30C42 +0.0050, Aup +0.0035, Mup +0.0031, Sup +0.0024, Eup +0.0013, Cdn -0.0042 (t -1.6); H2 Indic lane: nothing beyond |t| 1.6. The rule's single-slice passes (kn, gu, pa, or) come from small or very noisy seed ranges (pa moves by up to 0.2 between seeds of the same arm) and are not findings. The experiment says nothing about other Indic shares.

## 9. Deviations and limits

* **Model and tokens, against the brief.** D5's task defines a proxy run as 49M, 500M tokens and 2 seeds; D6's task asks for proxy runs without repeating a size, and the brief's rule for architecture experiments allows 49M to 100M parameters and 100M to 500M tokens with at least 2 seeds. D6 uses 92M dense, 100M tokens and 2 seeds; D5's arms are planned on the same setup so that they compare with its baseline. TSAI accepted this for D6 and D5 (G1, 30 Nov 13:42 IST): D5 stays on D6's setup so its arms compare with D6's baseline, and the run does not go to 500M tokens (at 50% English that would read the staged English lane about 3.5 times, past the repeat rule). As TSAI asked, the setup is written at the top of each results table.
* **Model.** 92M dense with Muon on every 2D matrix including the tied embedding, not the 49M KAS-head model. Muon on the tied embedding is new with TSAI's 28 Nov grouping rule (embeddings used AdamW before), so B0 seed 1234 was run first and checked. It trained stably: its 500-step mean loss falls in every window and the grad norm window mean goes from 2.3 to 0.38. All 16 runs have finite losses. 13 of 16 runs have a 500-step window where mean loss rises (by up to 0.21, counting the last window of 103 steps; the training loss mixes lanes), and single-step grad norms reach up to 17.2 before the clip at 1.0.
* **Tokens.** 100M per run, because English supply is 70.7M (500M would repeat English). Eup uses 92% of the English pack and Mup 77% of the math pack, both in the first epoch. Whether 100M tokens on a 92M model carries over to a longer run is not shown.
* **Data.** H3 skipped, so hi-en translations of held-out documents may remain in train (section 2; likely none: earlier H3 runs on the sample found no pair with a held-out document).
* **Seeds.** Two per arm: 8 df for noise. Seed effects are partly shared across arms, so the unpaired range overstates and the paired SE may understate the noise.
* **Fit.** Log form, no interactions between lanes; H2 code-adjacent, code and science fail lack of fit (section 5). Equal objective weights: another weighting moves the answer. Untried: science beyond 0.14, math beyond 0.16, English below 0.30, code-adjacent beyond 0.10, Indic other than 0.08.
* **W1 was checked at 3 seeds** (section 7): confirmed by the frozen rule at the edge, with 43% of the predicted gain; it ties Aup on the objective.
* The probe: one GPU gave 146k tokens/s (compute only), and the cuDNN masked-attention self-test passed.

## 10. Reproduce

Everything is under `teams/01-data-a/mix/` (paths in the bullets are relative to it). Every command is run from the repo root and is written with full paths.

* Code that produced the runs: `proxy/` (frozen copy in commit C1; later changes in C2).
* Mixes: `weights/*.yaml`; the objective of W1: `weights/caps_noindic.yaml`.
* Run files and analysis output: `results/d6_v1/runs/<arm>/s<seed>/` (manifest, sampler and score summaries, flat, no subfolder) and `results/d6_v1/analysis/`. The scripts that make the fit SEs, leave-one-out and the parameter bootstrap are in `results/d6_v1/scripts/` (they import `analyze.py` read-only).
* Per-document scores, training curves and the other evidence files (7 files, about 27 MB) are not in the repo (the repo guard refuses archives, data files and files over 5 MB); they are to be published as assets of a release of this repo (tag `d6-v1-evidence`, created by a maintainer), and until then they can be read from commit `7b0a7b6d3b4642d07ff81cd3ebe0961c40f954be` of PR #1046. `evidence/README.md` lists each with its size and sha256 and has the download and check steps. The unpacking and analysis commands (get `d6_v1_docs.tar.gz` into `evidence/` and check it, unpack it with `-C teams/01-data-a/mix/results/d6_v1/runs`, run `analyze.py` with `--runs-dir teams/01-data-a/mix/results/d6_v1/runs --out teams/01-data-a/mix/results/d6_v1/analysis`, run it again with `--caps teams/01-data-a/mix/weights/caps_noindic.yaml` for W1, then the four scripts) are in `teams/01-data-a/mix/results/d6_v1/README.md`; they are not repeated here. The 22 `run_manifest.json` files were scrubbed of the device name only (`evidence/README.md` has the old and new sha256 of each).

Tests: `PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider teams/01-data-a/mix/proxy/tests -q` gives 187 tests: 184 pass and 3 are skipped without the real data files (they run when `D6_REAL_SHARDS`, `PROXY_TOKENIZER` and `D6_REAL_RUNS` are set; see `proxy/README.md`). Training one run (Modal path `proxy/modal_app.py`) is described in `proxy/README.md`.

## 11. Compute used

Each of the 16 runs took about 11 minutes of training plus scoring on one GPU; the probe (300 steps) was shorter. The check runs (W1 x 3, B0 seed 1236, Sswap x 2) were six more runs; a first launch of them was lost when the local machine running the launcher went to sleep and they were launched again (see `results/d6_v1/analysis/check/prelaunch.md`).

## 12. W1 against production supply (#959) and the Indic split (#1038)

**W1 is the mix this proxy prefers. It is not a production mix.** The check below uses #959's Stage 1 size (20T tokens), its four-read rule ("each dataset may be read at most 4 times"), and its unique-token supply (draft `43854e40`, raw, p1536 tokens). Reads = share × 20T / supply.

| lane | supply (B) | max share at 4 reads | B0 reads | W1 reads | unique tokens W1 still needs (B) |
|---|---:|---:|---:|---:|---:|
| english (dclm only, as #959 counts it) | 3,664 | 73.3% | 2.7 | 1.8 | 0 |
| code | 84.3 | 1.69% | 52 | 69 | 1,376 |
| code-adjacent | 11.0 | 0.22% | 91 | 182 | 489 |
| math | 219.4 | 4.39% | 7.3 | 13.5 | 521 |
| science | 1,206.9 | 24.1% | 1.2 | 0.7 | 0 |
| indic (22 packs, an upper bound; includes ind-hi-hplt, which is not staged) | 144.1 | 2.88% | 11.1 | 11.1 | 256 |

- **Neither B0 nor W1 fits.** Both read code, code-adjacent, math and Indic more than 4 times.
- **W1 needs about 2.6T more unique tokens:** code 1.38T, code-adjacent 0.49T, math 0.52T, Indic 0.26T.
- **New sources.** The measured rows that #959's preliminary new-source list marks as new supply add about 0.18T of code (0.15T of it passes the licence rule), 0.04T of code-adjacent and 0.06T of math. commitpack (full), about 0.94T (measured on 3 files) and passing the licence rule, is marked there as overlapping commitpackft (its superset), so it is not in the 0.04T; if most of it is new, it alone would cover the code-adjacent gap.
- **#959's cleaned figures** (raw × 0.9794) raise every read count by about 2% and the gap from 2.64T to 2.65T.
- **The 3-read reading.** #1038 quotes TSAI's G6 answer that "3 repeats" means 3 reads in total. Under that reading the gap is about 3.7T.
- **No mix with Indic at 8% fits this supply:** Indic is read 11 times in any such mix. For the other lanes to stay within 4 reads, code is capped at 1.7%, code-adjacent at 0.2% and math at 4.4%, and the rest goes to English and science. Giving the freed share to English and science in W1's proportion, with English stopped at its own cap (73.3%), gives english 73.3%, science 12.4%, code 1.7%, code-adjacent 0.2%, math 4.4%, Indic 8%.
  - Such a mix is far outside the range the 16 runs tried (code 0.10 to 0.44, code-adjacent 0.032 to 0.10, math 0.051 to 0.16), so the fit says nothing about it.
- **What carries over from the proxy:** at 100M tokens and under one epoch, more code, code-adjacent and math tokens help their own lanes, and the English share is the strongest lever for English and science.
- **What these runs do not test:** whether a code token still helps on its 50th read.
- **So the production mix stays as it is.** The proxy result is an argument for finding more code, code-adjacent and math data, not a mix to adopt.

**Indic split (#1038).** The proxy and #1038 split the 8% differently, by up to 5.4 points of the Indic lane:
- The proxy splits it over the 21 staged Indic packs by train tokens, with no floor (`mixture.py`; no mix file sets `indic_split`).
- #1038's `indic_share_v2` (approved by TSAI) gives each language a 0.3-point floor and splits the other 5.0 points by tokens. It was made on sample-v0 shards that had none for ml and or, and only one of ta's three packs.

*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.*

| | hi | bn | te | kn | mr | gu | sa | ta | ml | or |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #1038 v2, share of Indic | 20.25% | 11.12% | 11.00% | 11.00% | 10.88% | 11.62% | 10.62% | 6.00% | 3.75% | 3.75% |
| proxy, served (B0 s1234) | 19.98% | 9.01% | 9.04% | 8.68% | 8.56% | 9.64% | 9.80% | 7.99% | 8.12% | 9.18% |

- **Arm comparisons are unaffected.** The Indic share and split are the same in every arm (per-pack tokens served are identical across the 8 arms at seed 1234).
- **The Indic bpb values belong to the proxy's split,** not to #1038's.
- **The check runs keep the proxy's split,** so they compare with the 16 runs.

## 13. Supply-constrained alternative to W1 (#959 as merged, #974)

The lead's review asks for the supply check against #959 as merged, estimated and possibly overlapping supply apart, and a mix that fits it. Supply is
#959's `supply/supply_by_part.md` at `110730e9` (raw p1536 tokens). The figures for the 38 packs are the ones section 12 used; the
new-source figures are the merged ones. Lanes as #959 maps them (english = real + synthetic, code = code + synthetic code); post-training
sets TSAI reserves are left out. Stage 1 = 20T; reads = share x 20T / supply; at most 4 reads, the existing repeat rule, which this
section keeps (any change needs TSAI's approval).

| Supply tier | code | code-adjacent | math | science | Indic | What it takes |
|---|---:|---:|---:|---:|---:|---|
| S0, the 38 packs: estimated full-source supply | 84.3B: 1.7% | 11.0B: 0.2% | 219.4B: 4.4% | 1,206.9B: 24.1% | 144.1B: 2.9% | nothing |
| S1, + new sources sure to be new | 242.1B: 4.8% | 31.4B: 0.6% | 253.9B: 5.1% | 1,290.3B: 25.8% | 144.1B: 2.9% | B2 (#974) onboarding them; today only pilots |
| S2, + sources that may overlap | 242.1B: 4.8% | 1,049.2B: 21.0% | 398.5B: 8.0% | 1,327.6B: 26.6% | 242.7B: 4.9% | S1, plus commitpack (full, 0.94T) and Nemotron-CC-Math surviving dedup |

Max share at 4 reads after each figure. English is never short (S0: 111% of 20T). S0 is #959's estimate of the 38 packs' full
sources (measured p1536 rates times full source sizes), not what is staged today (for example, staged English is fineweb-edu only).

**Mixes, scored with D6's fit** (the 16 runs, W1's five-lane objective; change against B0 in bits per byte, negative = better):

| Mix | english | code | code-adj | math | science | Objective vs B0 | Reads: code / code-adj / math / Indic | Still short at 4 reads |
|---|---:|---:|---:|---:|---:|---:|---|---|
| B0 | 0.50 | 0.22 | 0.05 | 0.08 | 0.07 | 0 | S0 52 / 91 / 7.3 / 11.1; S2 18.2 / 1.0 / 4.0 / 6.6 | S2: code 858B, Indic 157B |
| W1 | 0.335 | 0.292 | 0.10 | 0.148 | 0.045 | -0.0208 | S0 69 / 182 / 13.5 / 11.1; S2 24.1 / 1.9 / 7.4 / 6.6 | S2: code 1,218B, math 342B, Indic 157B |
| capped-S0, extrapolated | 0.837 | 0.017 | 0.002 | 0.044 | 0.02 | +0.130 | 4 / 4 / 4 / 11.1 | Indic 256B |
| capped-S1, extrapolated | 0.795 | 0.048 | 0.006 | 0.051 | 0.02 | +0.077 | 4 / 4 / 4 / 11.1 | Indic 256B |
| capped-S2, extrapolated | 0.562 | 0.048 | 0.210 | 0.080 | 0.02 | +0.001 | 4 / 4 / 4 / 6.6 | Indic 157B |
| **W1s (S2), near-feasible candidate** | **0.595** | **0.10** | **0.10** | **0.080** | **0.045** | **-0.0012** | **8.3 / 1.9 / 4.0 / 6.6** | **code 258B, Indic 157B** |
| W1s (S1), near-feasible candidate | 0.651 | 0.10 | 0.032 | 0.051 | 0.086 | +0.030 | 8.3 / 20.4 / 4.0 / 11.1 | code 258B, code-adj 129B, Indic 256B |

Indic is 0.08 in every mix. "Capped" mixes put code, code-adjacent and math at their 4-read cap and let the fit place the rest; their caps
sit below every share the runs tried (code 0.10, code-adjacent 0.032, math 0.051), so their numbers are extrapolation. W1s keeps every
lane inside the tried range: code at its lowest tried share (0.10, as in Cdn), the other lanes under the tier's cap where the range allows.

- **With the estimated supply of the 38 packs (S0) or sure-new supply (S1), no mix inside the tried range fits 4 reads.** Code alone breaks it: its lowest
  tried share needs 8.3 reads of S1 code (23.7 of S0). A mix that fits is far outside the runs, and the fit, taken that far, puts it
  0.08 to 0.13 bpb worse than B0.
- **W1s (S2) is a near-feasible candidate, not a feasible mix.** It needs commitpack (full) and the math sources that may overlap to survive dedup and
  be onboarded by B2 (#974). Then everything but code and Indic fits 4 reads.
  - Predicted objective -0.0012 against B0: a tie, within the fit's leave-one-mix-out error (0.003 to 0.009 on the objective). Cdn,
    the run nearest it on code, measured +0.0053.
  - The trade by lane: code +0.070 (worse), against english -0.022, science -0.016, code-adjacent -0.024, math -0.013.
  - It gives up almost all of W1's predicted gain (-0.0208), because W1's gain is mostly code and code-adjacent share.
  - It is still short at 4 reads: code is read 8.3 times (258B more unique code needed), and Indic 6.6 times on aggregate (157B
    short; 196.3B summed by language, table below).
  - It reads code less than B0 does (8.3 against 18.2 on S2), so it is closer to feasible than B0, at the same predicted bpb.
- **What would close the code gap under the 4-read rule:** 258B more unique code, about 1.6 times the code the sure new sources add
  (158B, synthetic code included), or a code share under 0.05, which the runs never tried.
- **So W1 stays the mix the proxy prefers; it is not feasible on any tier.** No mix the runs support is feasible on
  any tier either; W1s (S2) is the nearest, conditional on commitpack's dedup, more code and more Indic in nine of ten languages. A proxy run of W1s would replace the predicted -0.0012 with a measurement;
  it is not run here.

**Indic by language** (#959's table, Data B's `indic_share_v2.csv` split of the 8%, 4 reads). Indic is 0.08 in every mix above, so
this holds for B0, W1 and W1s alike. The aggregate gap understates it, because Hindi's surplus cannot fill another language.

| Language | Share of every batch | Unique needed (B) | Supply in the 38 (B) | Reads needed now | Gap, S0/S1 (B) | Gap, S2 (B) |
|---|---:|---:|---:|---:|---:|---:|
| Hindi | 1.24% | 62.2 | 76.9 | 3.2 | 0.0 | 0.0 |
| Gujarati | 0.83% | 41.6 | 1.6 | 106.4 | 40.0 | 31.9 |
| Bengali | 0.77% | 38.3 | 20.4 | 7.5 | 17.9 | 0.0 |
| Malayalam | 0.76% | 38.2 | 2.4 | 64.3 | 35.8 | 23.9 |
| Marathi | 0.76% | 38.1 | 6.1 | 25.0 | 32.0 | 24.9 |
| Odia | 0.76% | 37.9 | 0.6 | 254.0 | 37.3 | 35.3 |
| Kannada | 0.74% | 36.9 | 9.4 | 15.7 | 27.5 | 22.1 |
| Telugu | 0.73% | 36.5 | 12.1 | 12.1 | 24.4 | 16.8 |
| Tamil | 0.73% | 36.3 | 14.6 | 10.0 | 21.7 | 9.8 |
| Sanskrit | 0.68% | 34.2 | 0.1 | 2,307.9 | 34.1 | 31.6 |
| **All** | **8.00%** | **400.0** | **144.1** | **11.1** | **270.7** | **196.3** |

Aggregate against per-language gap: 256B against 270.7B (S0/S1), 157B against 196.3B (S2). Only Hindi meets its share now; with every
new source Bengali does too. No new Indic source counts as sure new, so S1 = S0 for Indic.

Reproduce: `python teams/01-data-a/mix/results/d6_v1/scripts/d6_v1_supply.py --runs-dir <the 16 runs with their per-document files> --out
teams/01-data-a/mix/results/d6_v1/analysis/supply` writes `analysis/supply/supply_alternative.json` (every number in this section; the Indic per-language figures are copied from #959).
