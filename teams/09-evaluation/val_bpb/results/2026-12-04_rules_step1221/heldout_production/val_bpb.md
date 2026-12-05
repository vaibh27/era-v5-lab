# val_bpb: reference

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `manifest.json` (sha256 `b9a9baa4b648add6…`), weights: `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`
- rule: production (metric_v1: summed -log2 p / UTF-8 bytes as stored, no cross-doc context; production rule: one leading EOS, final EOS scored (0 bytes))
- device cpu, float32, segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: all
- text not in NFC: 0 of 1,059 docs (0 bytes)
- wall time 787.2 s, 699 scored tokens/s

| slice | bpb | scored tokens | UTF-8 bytes |
|---|---:|---:|---:|
| as | 2.2517 | 30,249 | 253,230 |
| bn | 2.1833 | 30,338 | 265,042 |
| code | 3.4389 | 64,783 | 250,262 |
| en | 1.7940 | 53,011 | 247,056 |
| gu | 2.0934 | 31,419 | 250,826 |
| hi | 1.9358 | 29,444 | 255,134 |
| kn | 1.9053 | 28,281 | 250,459 |
| math | 2.4914 | 71,499 | 259,449 |
| ml | 1.7415 | 24,419 | 251,018 |
| mr | 1.8969 | 26,950 | 250,524 |
| or | 1.8328 | 24,757 | 225,421 |
| pa | 2.2834 | 32,356 | 254,686 |
| sci | 1.6453 | 49,781 | 250,710 |
| ta | 1.8035 | 24,390 | 256,545 |
| te | 1.8979 | 28,424 | 255,189 |
| ALL | 2.0823 | 550,101 | 3,775,551 |
