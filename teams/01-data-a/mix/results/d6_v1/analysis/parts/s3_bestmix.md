**Weights**

| mix | english | code | code-adjacent | math | science | indic |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.500 | 0.220 | 0.050 | 0.080 | 0.070 | 0.080 |
| Aup (nearest tried) | 0.472 | 0.207 | 0.100 | 0.075 | 0.066 | 0.080 |
| (a) default objective, MAIN | 0.339 | 0.284 | 0.100 | 0.153 | 0.045 | 0.080 |
| (a) default objective, EXTRAPOLATED | 0.296 | 0.248 | 0.222 | 0.133 | 0.020 | 0.080 |
| (b) no-Indic objective, MAIN | 0.335 | 0.292 | 0.100 | 0.148 | 0.045 | 0.080 |
| (b) no-Indic objective, EXTRAPOLATED | 0.295 | 0.257 | 0.218 | 0.130 | 0.020 | 0.080 |

**(b) no-Indic objective, MAIN**: weights english 0.335, code 0.292, code-adjacent 0.100, math 0.148, science 0.045, indic 0.080. Outside the tried range: none. Independent-per-target draws give the objective interval [-0.0263, -0.0154].

| lane | predicted change vs B0 (bpb) | 95% interval | P(change < 0) | share of objective change | LOO RMS of this lane |
|---|---:|---|---:|---:|---:|
| english | +0.0360 | [+0.0309, +0.0408] | 0.000 | +0.0072 | 0.0043 |
| code | -0.0611 | [-0.0746, -0.0474] | 1.000 | -0.0122 | 0.0129 |
| code-adjacent | -0.0733 | [-0.0838, -0.0628] | 1.000 | -0.0147 | 0.0153 |
| math | -0.0401 | [-0.0596, -0.0212] | 1.000 | -0.0080 | 0.0083 |
| science | +0.0345 | [+0.0282, +0.0407] | 0.000 | +0.0069 | 0.0058 |
| indic (not in objective) | +0.0012 | [-0.0320, +0.0340] | 0.466 | +nan | 0.0079 |
| **objective (mean of 5 lanes)** | **-0.0208** | [-0.0270, -0.0147] | 1.0000 | | |

Re-optimised w* over 2,000 parameter draws (2.5 / 25 / 50 / 75 / 97.5 percentile): english 0.300/0.313/0.336/0.353/0.385; code 0.264/0.283/0.294/0.311/0.325; code-adjacent 0.100/0.100/0.100/0.100/0.100; math 0.103/0.134/0.149/0.160/0.160; science 0.045/0.045/0.045/0.045/0.045

Nearest tried mixes (L2 distance of ln-weights over the 5 free lanes / total-variation distance incl. Indic / largest single-lane weight gap): Aup 0.92 / 0.158 / 0.137; Mup 1.00 / 0.148 / 0.118; E30C42 1.09 / 0.153 / 0.128

**(a) default objective, MAIN**: weights english 0.339, code 0.284, code-adjacent 0.100, math 0.153, science 0.045, indic 0.080. Outside the tried range: none. Independent-per-target draws give the objective interval [-0.0243, -0.0100].

| lane | predicted change vs B0 (bpb) | 95% interval | P(change < 0) | share of objective change | LOO RMS of this lane |
|---|---:|---|---:|---:|---:|
| english | +0.0346 | [+0.0295, +0.0394] | 0.000 | +0.0058 | 0.0043 |
| code | -0.0577 | [-0.0713, -0.0440] | 1.000 | -0.0096 | 0.0129 |
| code-adjacent | -0.0720 | [-0.0826, -0.0616] | 1.000 | -0.0120 | 0.0153 |
| math | -0.0418 | [-0.0613, -0.0228] | 1.000 | -0.0070 | 0.0083 |
| science | +0.0331 | [+0.0267, +0.0393] | 0.000 | +0.0055 | 0.0058 |
| indic | +0.0011 | [-0.0322, +0.0339] | 0.472 | +0.0002 | 0.0079 |
| **objective (mean of 6 lanes)** | **-0.0171** | [-0.0250, -0.0095] | 0.9997 | | |

Re-optimised w* over 2,000 parameter draws (2.5 / 25 / 50 / 75 / 97.5 percentile): english 0.300/0.307/0.342/0.366/0.405; code 0.248/0.273/0.289/0.315/0.336; code-adjacent 0.100/0.100/0.100/0.100/0.100; math 0.086/0.130/0.153/0.160/0.160; science 0.045/0.045/0.045/0.045/0.050

Nearest tried mixes (L2 distance of ln-weights over the 5 free lanes / total-variation distance incl. Indic / largest single-lane weight gap): Aup 0.93 / 0.154 / 0.133; Mup 0.98 / 0.140 / 0.114; E30C42 1.12 / 0.161 / 0.136

**(b) no-Indic objective, EXTRAPOLATED**: weights english 0.295, code 0.257, code-adjacent 0.218, math 0.130, science 0.020, indic 0.080. Outside the tried range: ['english', 'code-adjacent', 'science']. Independent-per-target draws give the objective interval [-0.0435, -0.0200].

| lane | predicted change vs B0 (bpb) | 95% interval | P(change < 0) | share of objective change | LOO RMS of this lane |
|---|---:|---|---:|---:|---:|
| english | +0.0477 | [+0.0368, +0.0584] | 0.000 | +0.0095 | 0.0043 |
| code | -0.0751 | [-0.1050, -0.0452] | 1.000 | -0.0150 | 0.0129 |
| code-adjacent | -0.1373 | [-0.1600, -0.1147] | 1.000 | -0.0275 | 0.0153 |
| math | -0.0467 | [-0.0892, -0.0056] | 0.986 | -0.0093 | 0.0083 |
| science | +0.0527 | [+0.0389, +0.0661] | 0.000 | +0.0105 | 0.0058 |
| indic (not in objective) | +0.0009 | [-0.0700, +0.0726] | 0.489 | +nan | 0.0079 |
| **objective (mean of 5 lanes)** | **-0.0318** | [-0.0452, -0.0187] | 0.9999 | | |

Re-optimised w* over 2,000 parameter draws (2.5 / 25 / 50 / 75 / 97.5 percentile): english 0.150/0.260/0.293/0.319/0.358; code 0.231/0.249/0.257/0.264/0.280; code-adjacent 0.158/0.196/0.219/0.247/0.337; math 0.090/0.118/0.131/0.145/0.187; science 0.020/0.020/0.020/0.020/0.020

Nearest tried mixes (L2 distance of ln-weights over the 5 free lanes / total-variation distance incl. Indic / largest single-lane weight gap): Aup 1.61 / 0.223 / 0.177; Mup 2.02 / 0.231 / 0.173; E30C42 2.05 / 0.218 / 0.168

**(a) default objective, EXTRAPOLATED**: weights english 0.296, code 0.248, code-adjacent 0.222, math 0.133, science 0.020, indic 0.080. Outside the tried range: ['english', 'code-adjacent', 'science']. Independent-per-target draws give the objective interval [-0.0421, -0.0108].

| lane | predicted change vs B0 (bpb) | 95% interval | P(change < 0) | share of objective change | LOO RMS of this lane |
|---|---:|---|---:|---:|---:|
| english | +0.0470 | [+0.0360, +0.0578] | 0.000 | +0.0078 | 0.0043 |
| code | -0.0717 | [-0.1019, -0.0414] | 1.000 | -0.0119 | 0.0129 |
| code-adjacent | -0.1377 | [-0.1606, -0.1147] | 1.000 | -0.0229 | 0.0153 |
| math | -0.0483 | [-0.0913, -0.0066] | 0.987 | -0.0081 | 0.0083 |
| science | +0.0520 | [+0.0380, +0.0655] | 0.000 | +0.0087 | 0.0058 |
| indic | +0.0006 | [-0.0713, +0.0733] | 0.493 | +0.0001 | 0.0079 |
| **objective (mean of 6 lanes)** | **-0.0263** | [-0.0433, -0.0096] | 0.9969 | | |

Re-optimised w* over 2,000 parameter draws (2.5 / 25 / 50 / 75 / 97.5 percentile): english 0.020/0.242/0.294/0.329/0.380; code 0.194/0.235/0.247/0.258/0.283; code-adjacent 0.138/0.190/0.225/0.273/0.465; math 0.074/0.114/0.135/0.157/0.200; science 0.020/0.020/0.020/0.020/0.043

Nearest tried mixes (L2 distance of ln-weights over the 5 free lanes / total-variation distance incl. Indic / largest single-lane weight gap): Aup 1.63 / 0.222 / 0.176; Mup 2.03 / 0.227 / 0.177; E30C42 2.08 / 0.226 / 0.172
