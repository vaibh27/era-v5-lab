# val_bpb: reference

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `manifest.json` (sha256 `b9a9baa4b648add6…`), weights: `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`
- rule: lab (metric_v1: summed -log2 p / UTF-8 bytes as stored, no cross-doc context; lab rule: BOS start, final EOS not scored)
- device cpu, float32, segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: all
- text not in NFC: 0 of 1,059 docs (0 bytes)
- wall time 804.8 s, 682 scored tokens/s

Compared with `teams/05-architecture/results/dryrun2-1234/metrics.jsonl` (sha256 `2b7645019ca8abf5…`) at step 1221. Limits: ALL ±0.001, each group ±0.002; scored tokens and bytes must be equal.

| row | bpb | reference | difference | limit | bpb result | tokens | ref tokens | bytes | ref bytes | counts |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| ALL (pooled) | 2.056005 | 2.056087 | -0.000081 | ±0.001 | PASS | 549,042 | 549,042 | 3,775,551 | 3,775,551 | PASS |
| three-group mean | 2.377746 | 2.377783 | -0.000037 | ±0.002 | PASS |  |  |  |  |  |
| english | 1.768646 | 1.768698 | -0.000052 | ±0.002 | PASS |  |  |  |  |  |
| code | 3.407382 | 3.407342 | +0.000041 | ±0.002 | PASS |  |  |  |  |  |
| indic mean | 1.957210 | 1.957311 | -0.000101 | ±0.002 | PASS |  |  |  |  |  |
| slice: as | 2.232564 | 2.232655 | -0.000091 |  |  | 30,229 | 30,229 | 253,230 | 253,230 | PASS |
| slice: bn | 2.157838 | 2.157892 | -0.000054 |  |  | 30,311 | 30,311 | 265,042 | 265,042 | PASS |
| slice: code | 3.407382 | 3.407342 | +0.000041 |  |  | 64,445 | 64,445 | 250,262 | 250,262 | PASS |
| slice: en | 1.768646 | 1.768698 | -0.000052 |  |  | 52,871 | 52,871 | 247,056 | 247,056 | PASS |
| slice: gu | 2.064570 | 2.064701 | -0.000131 |  |  | 31,388 | 31,388 | 250,826 | 250,826 | PASS |
| slice: hi | 1.898070 | 1.898167 | -0.000097 |  |  | 29,410 | 29,410 | 255,134 | 255,134 | PASS |
| slice: kn | 1.877966 | 1.877993 | -0.000027 |  |  | 28,243 | 28,243 | 250,459 | 250,459 | PASS |
| slice: math | 2.482432 | 2.482467 | -0.000035 |  |  | 71,444 | 71,444 | 259,449 | 259,449 | PASS |
| slice: ml | 1.714114 | 1.714168 | -0.000054 |  |  | 24,389 | 24,389 | 251,018 | 251,018 | PASS |
| slice: mr | 1.862287 | 1.862372 | -0.000084 |  |  | 26,912 | 26,912 | 250,524 | 250,524 | PASS |
| slice: or | 1.794360 | 1.794564 | -0.000205 |  |  | 24,704 | 24,704 | 225,421 | 225,421 | PASS |
| slice: pa | 2.255099 | 2.255255 | -0.000156 |  |  | 32,329 | 32,329 | 254,686 | 254,686 | PASS |
| slice: sci | 1.610740 | 1.610811 | -0.000071 |  |  | 49,611 | 49,611 | 250,710 | 250,710 | PASS |
| slice: ta | 1.783237 | 1.783405 | -0.000168 |  |  | 24,353 | 24,353 | 256,545 | 256,545 | PASS |
| slice: te | 1.889202 | 1.889247 | -0.000045 |  |  | 28,403 | 28,403 | 255,189 | 255,189 | PASS |

Largest slice difference: 0.000205. **Verdict: PASS**
