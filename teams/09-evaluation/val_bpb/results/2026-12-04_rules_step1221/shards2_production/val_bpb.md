# val_bpb: shards

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `manifest.json` (sha256 `b9a9baa4b648add6…`), weights: `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`
- rule: production (metric_v1: summed -log2 p / UTF-8 bytes as stored, no cross-doc context; production rule: one leading EOS, final EOS scored (0 bytes))
- device cpu, float32, segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: 2
- bytes: docs.parquet n_raw_bytes (the text as stored); tokens: the shards' own; lane checked on every shard; NFC: not checked here (shards hold tokens, not text)
- wall time 145.7 s, 529 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| cadj-commits | code-adjacent | 2 | 2,741 | 715 | 8,847.3 | 3.2278 |
| cadj-notebooks | code-adjacent | 2 | 21,089 | 5,766 | 59,858.3 | 2.8384 |
| cadj-stackexchange | code-adjacent | 2 | 4,919 | 1,190 | 11,177.2 | 2.2722 |
| code-cpp | code | 2 | 3,353 | 919 | 12,801.6 | 3.8180 |
| code-go | code | 2 | 5,490 | 1,805 | 25,402.6 | 4.6271 |
| code-java | code | 2 | 637 | 166 | 2,325.9 | 3.6513 |
| code-js-ts | code | 2 | 16,014 | 4,588 | 56,907.5 | 3.5536 |
| code-python | code | 2 | 3,137 | 875 | 9,738.8 | 3.1045 |
| code-rust | code | 2 | 36,654 | 9,708 | 124,562.4 | 3.3983 |
| en-fineweb-edu | english | 2 | 14,769 | 3,362 | 26,113.8 | 1.7682 |
| ind-bn-fw2 | indic | 2 | 7,483 | 805 | 16,020.5 | 2.1409 |
| ind-bn-sangraha-v | indic | 2 | 27,744 | 3,664 | 67,711.0 | 2.4406 |
| ind-gu-fw2 | indic | 2 | 16,595 | 2,144 | 35,603.1 | 2.1454 |
| ind-hi-fw2 | indic | 2 | 8,930 | 1,069 | 17,566.3 | 1.9671 |
| ind-hi-indiccorp | indic | 2 | 2,418 | 330 | 5,107.6 | 2.1123 |
| ind-hi-sangraha-s | indic | 2 | 25,361 | 3,284 | 52,118.8 | 2.0551 |
| ind-hi-sangraha-v | indic | 2 | 14,694 | 1,639 | 28,322.9 | 1.9275 |
| ind-kn-fw2 | indic | 2 | 39,080 | 5,681 | 88,653.7 | 2.2685 |
| ind-kn-sangraha-s | indic | 2 | 14,875 | 1,674 | 28,297.7 | 1.9024 |
| ind-kn-sangraha-v | indic | 2 | 5,664 | 559 | 9,942.2 | 1.7553 |
| ind-ml-fw2 | indic | 2 | 4,661 | 457 | 8,323.4 | 1.7857 |
| ind-mr-fw2 | indic | 2 | 19,511 | 2,323 | 39,480.7 | 2.0235 |
| ind-mr-sangraha-v | indic | 2 | 2,880 | 319 | 5,639.4 | 1.9581 |
| ind-or-fw2 | indic | 2 | 5,338 | 614 | 9,866.9 | 1.8484 |
| ind-sa-fw2 | indic | 2 | 22,400 | 3,731 | 57,461.6 | 2.5653 |
| ind-ta-fw2 | indic | 2 | 26,133 | 2,706 | 51,054.4 | 1.9536 |
| ind-ta-sangraha-s | indic | 2 | 3,524 | 413 | 7,441.7 | 2.1117 |
| ind-ta-sangraha-v | indic | 2 | 6,511 | 741 | 12,547.7 | 1.9271 |
| ind-te-fw2 | indic | 2 | 7,045 | 931 | 15,439.9 | 2.1916 |
| ind-te-sangraha-s | indic | 2 | 93,302 | 10,386 | 179,301.3 | 1.9217 |
| ind-te-sangraha-v | indic | 2 | 8,336 | 1,079 | 17,702.8 | 2.1237 |
| math-megamath | math | 2 | 6,078 | 2,196 | 18,423.0 | 3.0311 |
| sci-finepdfs | science | 2 | 5,729 | 1,243 | 9,790.6 | 1.7090 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 6 | 12 | 65,285 | 18,061 | 231,738.8 | 3.5496 | 3.6921 |
| code-adjacent | 3 | 6 | 28,749 | 7,671 | 79,882.8 | 2.7786 | 2.7795 |
| english | 1 | 2 | 14,769 | 3,362 | 26,113.8 | 1.7682 | 1.7682 |
| indic | 21 | 42 | 362,485 | 44,549 | 753,603.5 | 2.0790 | 2.0536 |
| math | 1 | 2 | 6,078 | 2,196 | 18,423.0 | 3.0311 | 3.0311 |
| science | 1 | 2 | 5,729 | 1,243 | 9,790.6 | 1.7090 | 1.7090 |
| ALL | 33 | 66 | 483,095 | 77,082 | 1,119,552.6 | 2.3175 | 2.4280 |
