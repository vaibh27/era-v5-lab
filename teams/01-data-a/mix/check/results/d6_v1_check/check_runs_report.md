# D6 check runs: independent check

Method and code of d6_bootstrap_check.py (#1085); paired document bootstrap, 10000 resamples, seed 20261130.

- **W1 vs B0** (seeds 1234, 1235, 1236): objective -0.0095 / -0.0096 / -0.0080, mean -0.0090 [-0.0117, -0.0063]
- **Sswap vs B0** (seeds 1234, 1235): objective +0.0164 / +0.0089, mean +0.0127 [+0.0096, +0.0152]

| arm | set | target | mean delta | 95% CI | threshold | flag |
|---|---|---|---:|---|---:|---|
| W1 | h1 | en | +0.0386 | [+0.0347, +0.0428] | 0.0070 | * |
| W1 | h1 | code | -0.0459 | [-0.0495, -0.0425] | 0.0085 | * |
| W1 | h1 | math | -0.0198 | [-0.0314, -0.0076] | 0.0338 | † |
| W1 | h1 | sci | +0.0361 | [+0.0329, +0.0392] | 0.0059 | * |
| W1 | h1 | indic_mean | +0.0078 | [+0.0070, +0.0087] | 0.0270 | † |
| W1 | h1 | pooled | +0.0063 | [+0.0039, +0.0092] | 0.0207 | † |
| W1 | h2 | english | +0.0461 | [+0.0446, +0.0476] | 0.0039 | * |
| W1 | h2 | code | -0.0440 | [-0.0451, -0.0430] | 0.0094 | * |
| W1 | h2 | code-adjacent | -0.0541 | [-0.0563, -0.0519] | 0.0080 | * |
| W1 | h2 | math | -0.0164 | [-0.0218, -0.0117] | 0.0058 | * |
| W1 | h2 | science | +0.0390 | [+0.0292, +0.0459] | 0.0077 | * |
| W1 | h2 | indic | +0.0015 | [+0.0003, +0.0023] | 0.0307 | † |
| W1 | h2 | pooled | -0.0211 | [-0.0222, -0.0199] | 0.0126 | * |
| W1 | obj | objective | -0.0090 | [-0.0117, -0.0063] | 0.0090 | * |
| Sswap | h1 | en | -0.0023 | [-0.0042, -0.0005] | 0.0006 | * |
| Sswap | h1 | code | +0.0549 | [+0.0507, +0.0592] | 0.0051 | * |
| Sswap | h1 | math | -0.0071 | [-0.0217, +0.0039] | 0.0288 |  |
| Sswap | h1 | sci | -0.0050 | [-0.0070, -0.0029] | 0.0059 | † |
| Sswap | h1 | indic_mean | -0.0006 | [-0.0021, +0.0014] | 0.0209 |  |
| Sswap | h1 | pooled | +0.0023 | [+0.0008, +0.0036] | 0.0163 | † |
| Sswap | h2 | english | -0.0025 | [-0.0031, -0.0019] | 0.0012 | * |
| Sswap | h2 | code | +0.0488 | [+0.0477, +0.0498] | 0.0010 | * |
| Sswap | h2 | code-adjacent | +0.0228 | [+0.0217, +0.0240] | 0.0009 | * |
| Sswap | h2 | math | -0.0005 | [-0.0029, +0.0021] | 0.0007 |  |
| Sswap | h2 | science | -0.0056 | [-0.0085, -0.0030] | 0.0042 | * |
| Sswap | h2 | indic | -0.0023 | [-0.0028, -0.0019] | 0.0253 | † |
| Sswap | h2 | pooled | +0.0237 | [+0.0227, +0.0247] | 0.0076 | * |
| Sswap | obj | objective | +0.0127 | [+0.0096, +0.0152] | 0.0062 | * |

## Comparison with D6's check.json

Numbers compared: 161; outside tolerance: 1 (points 1e-09, interval bounds 0.001).
- Sswap h2 english counts under the rule: here *, D6 False (threshold here 0.0012 (B0 range on seeds 1234, 1235); D6 0.0039)
