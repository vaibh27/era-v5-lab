# val_bpb: shards

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `manifest.json` (sha256 `b9a9baa4b648add6…`), weights: `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`
- rule: lab (metric_v1: summed -log2 p / UTF-8 bytes as stored, no cross-doc context; lab rule: BOS start, final EOS not scored)
- device cpu, float32, segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: 2
- bytes: docs.parquet n_raw_bytes (the text as stored); tokens: the shards' own; lane checked on every shard; NFC: not checked here (shards hold tokens, not text)
- wall time 148.0 s, 520 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| cadj-commits | code-adjacent | 2 | 2,741 | 713 | 8,783.3 | 3.2044 |
| cadj-notebooks | code-adjacent | 2 | 21,089 | 5,764 | 59,798.4 | 2.8355 |
| cadj-stackexchange | code-adjacent | 2 | 4,919 | 1,188 | 11,096.5 | 2.2558 |
| code-cpp | code | 2 | 3,353 | 917 | 12,760.1 | 3.8056 |
| code-go | code | 2 | 5,490 | 1,803 | 25,252.5 | 4.5997 |
| code-java | code | 2 | 637 | 164 | 2,304.5 | 3.6178 |
| code-js-ts | code | 2 | 16,014 | 4,586 | 56,858.8 | 3.5506 |
| code-python | code | 2 | 3,137 | 873 | 9,705.6 | 3.0939 |
| code-rust | code | 2 | 36,654 | 9,706 | 124,457.6 | 3.3955 |
| en-fineweb-edu | english | 2 | 14,769 | 3,360 | 26,020.4 | 1.7618 |
| ind-bn-fw2 | indic | 2 | 7,483 | 803 | 15,499.2 | 2.0713 |
| ind-bn-sangraha-v | indic | 2 | 27,744 | 3,662 | 67,034.8 | 2.4162 |
| ind-gu-fw2 | indic | 2 | 16,595 | 2,142 | 35,079.2 | 2.1138 |
| ind-hi-fw2 | indic | 2 | 8,930 | 1,067 | 17,018.1 | 1.9057 |
| ind-hi-indiccorp | indic | 2 | 2,418 | 328 | 4,842.4 | 2.0027 |
| ind-hi-sangraha-s | indic | 2 | 25,361 | 3,282 | 51,478.1 | 2.0298 |
| ind-hi-sangraha-v | indic | 2 | 14,694 | 1,637 | 27,644.8 | 1.8814 |
| ind-kn-fw2 | indic | 2 | 39,080 | 5,679 | 88,359.8 | 2.2610 |
| ind-kn-sangraha-s | indic | 2 | 14,875 | 1,672 | 28,005.5 | 1.8827 |
| ind-kn-sangraha-v | indic | 2 | 5,664 | 557 | 9,668.2 | 1.7070 |
| ind-ml-fw2 | indic | 2 | 4,661 | 455 | 8,016.4 | 1.7199 |
| ind-mr-fw2 | indic | 2 | 19,511 | 2,321 | 38,978.9 | 1.9978 |
| ind-mr-sangraha-v | indic | 2 | 2,880 | 317 | 5,303.2 | 1.8414 |
| ind-or-fw2 | indic | 2 | 5,338 | 612 | 9,566.4 | 1.7921 |
| ind-sa-fw2 | indic | 2 | 22,400 | 3,729 | 56,636.5 | 2.5284 |
| ind-ta-fw2 | indic | 2 | 26,133 | 2,704 | 50,625.5 | 1.9372 |
| ind-ta-sangraha-s | indic | 2 | 3,524 | 411 | 7,327.8 | 2.0794 |
| ind-ta-sangraha-v | indic | 2 | 6,511 | 739 | 12,401.1 | 1.9046 |
| ind-te-fw2 | indic | 2 | 7,045 | 929 | 15,209.5 | 2.1589 |
| ind-te-sangraha-s | indic | 2 | 93,302 | 10,384 | 179,082.3 | 1.9194 |
| ind-te-sangraha-v | indic | 2 | 8,336 | 1,077 | 17,489.7 | 2.0981 |
| math-megamath | math | 2 | 6,078 | 2,194 | 18,334.9 | 3.0166 |
| sci-finepdfs | science | 2 | 5,729 | 1,241 | 9,677.8 | 1.6893 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 6 | 12 | 65,285 | 18,049 | 231,339.2 | 3.5435 | 3.6772 |
| code-adjacent | 3 | 6 | 28,749 | 7,665 | 79,678.2 | 2.7715 | 2.7653 |
| english | 1 | 2 | 14,769 | 3,360 | 26,020.4 | 1.7618 | 1.7618 |
| indic | 21 | 42 | 362,485 | 44,507 | 745,267.5 | 2.0560 | 2.0118 |
| math | 1 | 2 | 6,078 | 2,194 | 18,334.9 | 3.0166 | 3.0166 |
| science | 1 | 2 | 5,729 | 1,241 | 9,677.8 | 1.6893 | 1.6893 |
| ALL | 33 | 66 | 483,095 | 77,016 | 1,110,317.9 | 2.2983 | 2.3962 |
