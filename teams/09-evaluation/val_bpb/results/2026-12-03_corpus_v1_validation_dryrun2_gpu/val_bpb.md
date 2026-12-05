# val_bpb: shards

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `manifest.json` (sha256 `b9a9baa4b648add6…`), weights: `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`
- device cuda, bf16 autocast (as train_week2.py), segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: all
- bytes: docs.parquet n_raw_bytes (the text as stored); tokens: the shards' own; lane checked on every shard; NFC: not checked here (shards hold tokens, not text)
- wall time 4438.8 s, 8,425 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| cadj-commits | code-adjacent | 3,255 | 3,059,752 | 803,041 | 10,650,033.2 | 3.4807 |
| cadj-notebooks | code-adjacent | 674 | 5,991,860 | 1,639,225 | 18,723,312.4 | 3.1248 |
| cadj-stackexchange | code-adjacent | 1,635 | 4,709,851 | 1,215,996 | 12,022,172.0 | 2.5526 |
| code-cpp | code | 2,411 | 21,084,242 | 6,018,902 | 76,446,470.0 | 3.6258 |
| code-go | code | 3,244 | 10,093,527 | 2,997,022 | 39,808,644.2 | 3.9440 |
| code-java | code | 3,376 | 13,725,277 | 3,214,106 | 43,262,844.2 | 3.1521 |
| code-js-ts | code | 4,644 | 12,798,195 | 3,419,812 | 42,242,597.4 | 3.3007 |
| code-python | code | 2,792 | 13,172,528 | 3,435,937 | 40,916,983.1 | 3.1062 |
| code-rust | code | 2,381 | 12,961,740 | 3,404,183 | 42,369,928.1 | 3.2688 |
| en-fineweb-edu | english | 2,893 | 13,571,971 | 2,895,105 | 22,568,195.0 | 1.6629 |
| ind-bn-fw2 | indic | 432 | 2,420,406 | 277,990 | 5,207,317.4 | 2.1514 |
| ind-bn-sangraha-v | indic | 397 | 2,824,415 | 348,334 | 6,418,464.4 | 2.2725 |
| ind-gu-fw2 | indic | 953 | 5,516,316 | 695,813 | 11,344,085.3 | 2.0565 |
| ind-hi-fw2 | indic | 520 | 3,089,787 | 358,566 | 5,852,043.5 | 1.8940 |
| ind-hi-indiccorp | indic | 4,341 | 3,017,738 | 347,583 | 5,536,289.3 | 1.8346 |
| ind-hi-sangraha-s | indic | 323 | 2,087,392 | 258,663 | 4,069,335.7 | 1.9495 |
| ind-hi-sangraha-v | indic | 475 | 2,404,372 | 281,895 | 4,599,269.1 | 1.9129 |
| ind-kn-fw2 | indic | 325 | 1,934,780 | 209,573 | 3,542,536.4 | 1.8310 |
| ind-kn-sangraha-s | indic | 212 | 1,572,753 | 179,039 | 2,965,677.4 | 1.8857 |
| ind-kn-sangraha-v | indic | 350 | 1,711,550 | 183,649 | 3,118,957.3 | 1.8223 |
| ind-ml-fw2 | indic | 740 | 5,798,733 | 572,768 | 10,142,304.6 | 1.7491 |
| ind-mr-fw2 | indic | 379 | 3,729,173 | 408,746 | 7,083,078.0 | 1.8994 |
| ind-mr-sangraha-v | indic | 508 | 2,877,559 | 307,718 | 5,309,145.1 | 1.8450 |
| ind-or-fw2 | indic | 1,312 | 5,489,819 | 622,482 | 10,093,326.3 | 1.8386 |
| ind-sa-fw2 | indic | 224 | 6,537,582 | 1,060,697 | 16,138,806.6 | 2.4686 |
| ind-ta-fw2 | indic | 232 | 1,912,921 | 184,738 | 3,431,147.4 | 1.7937 |
| ind-ta-sangraha-s | indic | 144 | 1,485,592 | 156,206 | 2,815,687.0 | 1.8953 |
| ind-ta-sangraha-v | indic | 259 | 1,966,785 | 196,025 | 3,587,527.7 | 1.8241 |
| ind-te-fw2 | indic | 230 | 2,055,353 | 232,085 | 3,937,740.1 | 1.9158 |
| ind-te-sangraha-s | indic | 172 | 1,423,445 | 171,355 | 2,822,576.3 | 1.9829 |
| ind-te-sangraha-v | indic | 332 | 1,828,134 | 216,792 | 3,620,792.3 | 1.9806 |
| math-megamath | math | 559 | 2,253,836 | 565,240 | 4,975,320.6 | 2.2075 |
| sci-finepdfs | science | 234 | 2,238,426 | 517,828 | 4,548,301.0 | 2.0319 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 6 | 18,848 | 83,835,509 | 22,489,962 | 285,047,466.9 | 3.4001 | 3.3996 |
| code-adjacent | 3 | 5,564 | 13,761,463 | 3,658,262 | 41,395,517.5 | 3.0081 | 3.0527 |
| english | 1 | 2,893 | 13,571,971 | 2,895,105 | 22,568,195.0 | 1.6629 | 1.6629 |
| indic | 21 | 12,860 | 61,684,605 | 7,270,717 | 121,636,107.1 | 1.9719 | 1.9430 |
| math | 1 | 559 | 2,253,836 | 565,240 | 4,975,320.6 | 2.2075 | 2.2075 |
| science | 1 | 234 | 2,238,426 | 517,828 | 4,548,301.0 | 2.0319 | 2.0319 |
| ALL | 33 | 40,958 | 177,345,810 | 37,397,114 | 480,170,908.2 | 2.7075 | 2.3109 |
