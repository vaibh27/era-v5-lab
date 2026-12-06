**H1 lanes (heldout_v1): mean bpb over 2 seeds (seed range = max - min in brackets)**

| lane | B0 | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| en | 1.4581 (0.0006) | 1.5055 (0.0005) | 1.4654 (0.0009) | 1.4676 (0.0051) | 1.4638 (0.0015) | 1.4352 (0.0004) | 1.4473 (0.0005) | 1.5111 (0.0049) |
| code | 1.1326 (0.0051) | 1.0583 (0.0136) | 1.1489 (0.0077) | 1.1534 (0.0108) | 1.1242 (0.0050) | 1.2032 (0.0068) | 1.2132 (0.0025) | 1.0584 (0.0050) |
| math | 1.5421 (0.0288) | 1.5661 (0.0042) | 1.5054 (0.0058) | 1.5468 (0.0096) | 1.5300 (0.0058) | 1.5677 (0.0082) | 1.5120 (0.0105) | 1.5473 (0.0067) |
| sci | 1.2269 (0.0059) | 1.2736 (0.0000) | 1.2320 (0.0029) | 1.2350 (0.0006) | 1.2363 (0.0033) | 1.2110 (0.0018) | 1.2165 (0.0062) | 1.2789 (0.0038) |
| indic (pooled) | 1.0698 (0.0196) | 1.0788 (0.0246) | 1.0730 (0.0237) | 1.0723 (0.0120) | 1.0734 (0.0191) | 1.0712 (0.0250) | 1.0657 (0.0258) | 1.0748 (0.0248) |
| indic_mean (11 slices) | 1.0668 (0.0190) | 1.0755 (0.0239) | 1.0699 (0.0231) | 1.0691 (0.0115) | 1.0703 (0.0185) | 1.0681 (0.0243) | 1.0626 (0.0251) | 1.0718 (0.0242) |

**H1 lanes (heldout_v1): delta vs B0, paired by seed, mean over 2 seeds [95% document-bootstrap CI]**. `*` passes the rule; `†` CI excludes 0 but |delta| is not above the threshold.

| lane | B0 range | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---|---|---|---|---|---|---|
| en | 0.0006 | +0.0473 [+0.0435, +0.0519]* | +0.0073 [+0.0045, +0.0109]* | +0.0094 [+0.0074, +0.0112]* | +0.0056 [+0.0035, +0.0077]* | -0.0230 [-0.0260, -0.0198]* | -0.0108 [-0.0128, -0.0086]* | +0.0530 [+0.0496, +0.0566]* |
| code | 0.0051 | -0.0743 [-0.0799, -0.0689]* | +0.0163 [+0.0130, +0.0196]* | +0.0208 [+0.0175, +0.0243]* | -0.0084 [-0.0117, -0.0051]* | +0.0706 [+0.0662, +0.0753]* | +0.0806 [+0.0746, +0.0870]* | -0.0741 [-0.0789, -0.0697]* |
| math | 0.0288 | +0.0240 [+0.0080, +0.0380]† | -0.0368 [-0.0514, -0.0236]* | +0.0047 [-0.0115, +0.0156] | -0.0121 [-0.0267, -0.0015]† | +0.0256 [+0.0146, +0.0361]† | -0.0301 [-0.0492, -0.0147]* | +0.0052 [-0.0067, +0.0170] |
| sci | 0.0059 | +0.0467 [+0.0438, +0.0497]* | +0.0051 [+0.0027, +0.0075]† | +0.0081 [+0.0056, +0.0105]* | +0.0094 [+0.0076, +0.0112]* | -0.0159 [-0.0187, -0.0130]* | -0.0104 [-0.0125, -0.0083]* | +0.0520 [+0.0486, +0.0554]* |
| indic (pooled) | 0.0196 | +0.0090 [+0.0059, +0.0127]† | +0.0032 [+0.0001, +0.0073]† | +0.0025 [+0.0007, +0.0044]† | +0.0036 [+0.0008, +0.0072]† | +0.0014 [-0.0003, +0.0033] | -0.0041 [-0.0058, -0.0026]† | +0.0050 [+0.0033, +0.0069]† |
| indic_mean (11 slices) | 0.0190 | +0.0088 [+0.0074, +0.0106]† | +0.0031 [+0.0020, +0.0042]† | +0.0024 [+0.0011, +0.0036]† | +0.0035 [+0.0022, +0.0055]† | +0.0013 [+0.0001, +0.0028]† | -0.0042 [-0.0055, -0.0027]† | +0.0050 [+0.0038, +0.0066]† |

Arm range above the B0 range (the threshold is then the arm range): en/Mup (arm range 0.0009 > B0 range 0.0006); en/Sup (arm range 0.0051 > B0 range 0.0006); en/Aup (arm range 0.0015 > B0 range 0.0006); en/E30C42 (arm range 0.0049 > B0 range 0.0006); code/Cup (arm range 0.0136 > B0 range 0.0051); code/Mup (arm range 0.0077 > B0 range 0.0051); code/Sup (arm range 0.0108 > B0 range 0.0051); code/Eup (arm range 0.0068 > B0 range 0.0051); sci/Cdn (arm range 0.0062 > B0 range 0.0059); indic (pooled)/Cup (arm range 0.0246 > B0 range 0.0196); indic (pooled)/Mup (arm range 0.0237 > B0 range 0.0196); indic (pooled)/Eup (arm range 0.0250 > B0 range 0.0196); indic (pooled)/Cdn (arm range 0.0258 > B0 range 0.0196); indic (pooled)/E30C42 (arm range 0.0248 > B0 range 0.0196); indic_mean (11 slices)/Cup (arm range 0.0239 > B0 range 0.0190); indic_mean (11 slices)/Mup (arm range 0.0231 > B0 range 0.0190); indic_mean (11 slices)/Eup (arm range 0.0243 > B0 range 0.0190); indic_mean (11 slices)/Cdn (arm range 0.0251 > B0 range 0.0190); indic_mean (11 slices)/E30C42 (arm range 0.0242 > B0 range 0.0190)

**H1 pooled: mean bpb over 2 seeds (seed range = max - min in brackets)**

| pooled | B0 | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 pooled | 1.1423 (0.0123) | 1.1518 (0.0192) | 1.1440 (0.0184) | 1.1469 (0.0085) | 1.1445 (0.0136) | 1.1472 (0.0184) | 1.1411 (0.0179) | 1.1483 (0.0186) |

**H1 pooled: delta vs B0, paired by seed, mean over 2 seeds [95% document-bootstrap CI]**. `*` passes the rule; `†` CI excludes 0 but |delta| is not above the threshold.

| pooled | B0 range | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---|---|---|---|---|---|---|
| H1 pooled | 0.0123 | +0.0095 [+0.0069, +0.0125]† | +0.0017 [-0.0011, +0.0050] | +0.0047 [+0.0030, +0.0063]† | +0.0022 [-0.0002, +0.0051] | +0.0049 [+0.0033, +0.0066]† | -0.0011 [-0.0032, +0.0007] | +0.0060 [+0.0043, +0.0079]† |

Arm range above the B0 range (the threshold is then the arm range): H1 pooled/Cup (arm range 0.0192 > B0 range 0.0123); H1 pooled/Mup (arm range 0.0184 > B0 range 0.0123); H1 pooled/Aup (arm range 0.0136 > B0 range 0.0123); H1 pooled/Eup (arm range 0.0184 > B0 range 0.0123); H1 pooled/Cdn (arm range 0.0179 > B0 range 0.0123); H1 pooled/E30C42 (arm range 0.0186 > B0 range 0.0123)

**H2 lanes (validation shards): mean bpb over 2 seeds (seed range = max - min in brackets)**

| lane | B0 | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| english | 1.3005 (0.0012) | 1.3511 (0.0021) | 1.3096 (0.0003) | 1.3120 (0.0026) | 1.3077 (0.0006) | 1.2710 (0.0020) | 1.2896 (0.0000) | 1.3623 (0.0021) |
| code | 0.9696 (0.0005) | 0.8892 (0.0068) | 0.9840 (0.0047) | 0.9883 (0.0013) | 0.9605 (0.0010) | 1.0323 (0.0014) | 1.0413 (0.0006) | 0.8935 (0.0029) |
| code-adjacent | 1.0414 (0.0009) | 1.0266 (0.0060) | 1.0521 (0.0043) | 1.0592 (0.0010) | 0.9995 (0.0048) | 1.0921 (0.0039) | 1.0387 (0.0023) | 1.0118 (0.0007) |
| math | 1.4464 (0.0004) | 1.4805 (0.0049) | 1.4191 (0.0042) | 1.4583 (0.0002) | 1.4485 (0.0019) | 1.4576 (0.0065) | 1.4281 (0.0074) | 1.4669 (0.0020) |
| science | 1.3658 (0.0002) | 1.4170 (0.0063) | 1.3759 (0.0018) | 1.3725 (0.0026) | 1.3740 (0.0009) | 1.3593 (0.0007) | 1.3552 (0.0005) | 1.4100 (0.0012) |
| indic | 0.8527 (0.0199) | 0.8546 (0.0283) | 0.8507 (0.0242) | 0.8529 (0.0274) | 0.8507 (0.0207) | 0.8495 (0.0278) | 0.8479 (0.0260) | 0.8551 (0.0238) |

**H2 lanes (validation shards): delta vs B0, paired by seed, mean over 2 seeds [95% document-bootstrap CI]**. `*` passes the rule; `†` CI excludes 0 but |delta| is not above the threshold.

| lane | B0 range | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---|---|---|---|---|---|---|
| english | 0.0012 | +0.0506 [+0.0493, +0.0519]* | +0.0091 [+0.0083, +0.0099]* | +0.0115 [+0.0107, +0.0123]* | +0.0072 [+0.0066, +0.0078]* | -0.0294 [-0.0305, -0.0284]* | -0.0109 [-0.0115, -0.0103]* | +0.0618 [+0.0602, +0.0634]* |
| code | 0.0005 | -0.0805 [-0.0822, -0.0787]* | +0.0144 [+0.0135, +0.0152]* | +0.0187 [+0.0179, +0.0195]* | -0.0092 [-0.0101, -0.0083]* | +0.0627 [+0.0614, +0.0642]* | +0.0717 [+0.0700, +0.0733]* | -0.0761 [-0.0776, -0.0746]* |
| code-adjacent | 0.0009 | -0.0148 [-0.0171, -0.0124]* | +0.0107 [+0.0096, +0.0119]* | +0.0178 [+0.0169, +0.0188]* | -0.0419 [-0.0440, -0.0399]* | +0.0507 [+0.0487, +0.0527]* | -0.0027 [-0.0048, -0.0007]* | -0.0296 [-0.0316, -0.0275]* |
| math | 0.0004 | +0.0341 [+0.0282, +0.0410]* | -0.0272 [-0.0326, -0.0229]* | +0.0119 [+0.0099, +0.0141]* | +0.0021 [+0.0005, +0.0037]* | +0.0112 [+0.0067, +0.0165]* | -0.0183 [-0.0224, -0.0148]* | +0.0205 [+0.0161, +0.0257]* |
| science | 0.0002 | +0.0511 [+0.0467, +0.0555]* | +0.0100 [+0.0035, +0.0162]* | +0.0067 [+0.0026, +0.0105]* | +0.0081 [+0.0053, +0.0102]* | -0.0065 [-0.0121, +0.0003] | -0.0106 [-0.0136, -0.0080]* | +0.0441 [+0.0370, +0.0504]* |
| indic | 0.0199 | +0.0019 [+0.0004, +0.0030]† | -0.0020 [-0.0026, -0.0015]† | +0.0002 [-0.0012, +0.0012] | -0.0020 [-0.0031, -0.0001]† | -0.0032 [-0.0035, -0.0028]† | -0.0048 [-0.0056, -0.0042]† | +0.0024 [+0.0015, +0.0031]† |

Arm range above the B0 range (the threshold is then the arm range): english/Cup (arm range 0.0021 > B0 range 0.0012); english/Sup (arm range 0.0026 > B0 range 0.0012); english/Eup (arm range 0.0020 > B0 range 0.0012); english/E30C42 (arm range 0.0021 > B0 range 0.0012); code/Cup (arm range 0.0068 > B0 range 0.0005); code/Mup (arm range 0.0047 > B0 range 0.0005); code/Sup (arm range 0.0013 > B0 range 0.0005); code/Aup (arm range 0.0010 > B0 range 0.0005); code/Eup (arm range 0.0014 > B0 range 0.0005); code/Cdn (arm range 0.0006 > B0 range 0.0005); code/E30C42 (arm range 0.0029 > B0 range 0.0005); code-adjacent/Cup (arm range 0.0060 > B0 range 0.0009); code-adjacent/Mup (arm range 0.0043 > B0 range 0.0009); code-adjacent/Sup (arm range 0.0010 > B0 range 0.0009); code-adjacent/Aup (arm range 0.0048 > B0 range 0.0009); code-adjacent/Eup (arm range 0.0039 > B0 range 0.0009); code-adjacent/Cdn (arm range 0.0023 > B0 range 0.0009); math/Cup (arm range 0.0049 > B0 range 0.0004); math/Mup (arm range 0.0042 > B0 range 0.0004); math/Aup (arm range 0.0019 > B0 range 0.0004); math/Eup (arm range 0.0065 > B0 range 0.0004); math/Cdn (arm range 0.0074 > B0 range 0.0004); math/E30C42 (arm range 0.0020 > B0 range 0.0004); science/Cup (arm range 0.0063 > B0 range 0.0002); science/Mup (arm range 0.0018 > B0 range 0.0002); science/Sup (arm range 0.0026 > B0 range 0.0002); science/Aup (arm range 0.0009 > B0 range 0.0002); science/Eup (arm range 0.0007 > B0 range 0.0002); science/Cdn (arm range 0.0005 > B0 range 0.0002); science/E30C42 (arm range 0.0012 > B0 range 0.0002); indic/Cup (arm range 0.0283 > B0 range 0.0199); indic/Mup (arm range 0.0242 > B0 range 0.0199); indic/Sup (arm range 0.0274 > B0 range 0.0199); indic/Aup (arm range 0.0207 > B0 range 0.0199); indic/Eup (arm range 0.0278 > B0 range 0.0199); indic/Cdn (arm range 0.0260 > B0 range 0.0199); indic/E30C42 (arm range 0.0238 > B0 range 0.0199)

**H2 pooled: mean bpb over 2 seeds (seed range = max - min in brackets)**

| pooled | B0 | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H2 pooled | 0.9832 (0.0061) | 0.9510 (0.0129) | 0.9907 (0.0104) | 0.9950 (0.0093) | 0.9749 (0.0065) | 1.0139 (0.0102) | 1.0130 (0.0082) | 0.9522 (0.0092) |

**H2 pooled: delta vs B0, paired by seed, mean over 2 seeds [95% document-bootstrap CI]**. `*` passes the rule; `†` CI excludes 0 but |delta| is not above the threshold.

| pooled | B0 range | Cup | Mup | Sup | Aup | Eup | Cdn | E30C42 |
|---|---:|---|---|---|---|---|---|---|
| H2 pooled | 0.0061 | -0.0322 [-0.0339, -0.0305]* | +0.0075 [+0.0069, +0.0080]† | +0.0118 [+0.0111, +0.0124]* | -0.0083 [-0.0091, -0.0074]* | +0.0307 [+0.0293, +0.0320]* | +0.0298 [+0.0283, +0.0313]* | -0.0310 [-0.0327, -0.0294]* |

Arm range above the B0 range (the threshold is then the arm range): H2 pooled/Cup (arm range 0.0129 > B0 range 0.0061); H2 pooled/Mup (arm range 0.0104 > B0 range 0.0061); H2 pooled/Sup (arm range 0.0093 > B0 range 0.0061); H2 pooled/Aup (arm range 0.0065 > B0 range 0.0061); H2 pooled/Eup (arm range 0.0102 > B0 range 0.0061); H2 pooled/Cdn (arm range 0.0082 > B0 range 0.0061); H2 pooled/E30C42 (arm range 0.0092 > B0 range 0.0061)
