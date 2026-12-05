# Control: the same rebuild under torch 2.14.1 (dry run 2's version) instead of 2.15.0

```
torch 2.15.0  main/step_00000000-e1/__0_0.distcp  231ff6e4fe7ce9b61c3a5a315f7d19f04282c9dbdea25a2f69d47af6df222c76
torch 2.14.1  main/step_00000000-e1/__0_0.distcp  231ff6e4fe7ce9b61c3a5a315f7d19f04282c9dbdea25a2f69d47af6df222c76
```

| bpb | rebuild (CPU, fp32) | dry run 2 log (GPU, bf16) | difference | limit | |
|---|---:|---:|---:|---:|---|
| pooled | 2.160658 | 2.160741 | -0.000082 | ±0.001 | ok |
| three-group | 2.984851 | 2.984932 | -0.000081 | ±0.002 | ok |
| english | 3.187853 | 3.187987 | -0.000134 | ±0.002 | ok |
| code | 4.142497 | 4.142554 | -0.000057 | ±0.002 | ok |
| indic_mean | 1.624202 | 1.624254 | -0.000052 | ±0.002 | ok |
| slice as | 1.854152 | 1.854426 | -0.000274 | ±0.002 | ok |
| slice bn | 1.775068 | 1.775309 | -0.000241 | ±0.002 | ok |
| slice code | 4.142497 | 4.142554 | -0.000057 | ±0.002 | ok |
| slice en | 3.187853 | 3.187987 | -0.000134 | ±0.002 | ok |
| slice gu | 1.726780 | 1.726858 | -0.000079 | ±0.002 | ok |
| slice hi | 1.322944 | 1.322989 | -0.000045 | ±0.002 | ok |
| slice kn | 1.698466 | 1.698534 | -0.000067 | ±0.002 | ok |
| slice math | 4.134837 | 4.135036 | -0.000199 | ±0.002 | ok |
| slice ml | 1.489715 | 1.489755 | -0.000040 | ±0.002 | ok |
| slice mr | 1.373536 | 1.373605 | -0.000069 | ±0.002 | ok |
| slice or | 1.538017 | 1.537844 | +0.000173 | ±0.002 | ok |
| slice pa | 1.973615 | 1.973659 | -0.000044 | ±0.002 | ok |
| slice sci | 3.033740 | 3.033977 | -0.000237 | ±0.002 | ok |
| slice ta | 1.428399 | 1.428324 | +0.000075 | ±0.002 | ok |
| slice te | 1.685527 | 1.685494 | +0.000033 | ±0.002 | ok |

largest slice difference: 0.000274
scored tokens 549,042 / 549,042, UTF-8 bytes 3,775,551 / 3,775,551; 32 of 32 counts equal
RESULT PASS
