# sample-1pct held-out token loss per pack

Model: `dryrun2-1234`; block size 2048; nats per token, float32 cross entropy over the main head. Each document token except the first is a target once.

All packs: 36; documents 114; scored tokens 105,638; token-weighted mean 8.1917; pack-averaged mean 10.2857.

| pack | lang | domain | docs | scored tokens | mean NLL | perplexity | note |
|---|---|---|---:|---:|---:|---:|---|
| `cadj-commits` | code | code-adjacent | 8 | 3,566 | 9.2099 | 9995.2 |  |
| `cadj-notebooks` | code | code-adjacent | 2 | 3,455 | 7.4282 | 1682.7 |  |
| `cadj-stackexchange` | en | code-adjacent | 4 | 4,410 | 6.3956 | 599.2 |  |
| `code-cpp` | cpp | code | 6 | 5,858 | 9.0844 | 8816.7 |  |
| `code-go` | go | code | 8 | 6,044 | 9.7034 | 16373.7 |  |
| `code-java` | java | code | 8 | 8,131 | 9.3999 | 12086.8 |  |
| `code-js-ts` | js-ts | code | 11 | 5,503 | 9.2720 | 10636.0 |  |
| `code-python` | python | code | 7 | 4,296 | 8.8603 | 7046.9 |  |
| `code-rust` | rust | code | 6 | 17,427 | 9.1512 | 9425.7 |  |
| `en-dclm` | en | english | 6 | 14,258 | 6.0195 | 411.4 |  |
| `en-fineweb-edu` | en | english | 7 | 4,378 | 5.3991 | 221.2 |  |
| `ind-bn-fw2` | bn | indic | 1 | 458 | 13.4203 | 673556.4 | fewer than 1,000 tokens: small sample |
| `ind-bn-sangraha-v` | bn | indic | 1 | 598 | 13.4111 | 667348.4 | fewer than 1,000 tokens: small sample |
| `ind-gu-fw2` | gu | indic | 2 | 450 | 11.6364 | 113138.3 | fewer than 1,000 tokens: small sample |
| `ind-hi-fw2` | hi | indic | 1 | 431 | 11.2048 | 73479.9 | fewer than 1,000 tokens: small sample |
| `ind-hi-hplt` | hi | indic | 1 | 724 | 11.1399 | 68864.7 | fewer than 1,000 tokens: small sample |
| `ind-hi-indiccorp` | hi | indic | 11 | 699 | 12.0594 | 172714.3 | fewer than 1,000 tokens: small sample |
| `ind-hi-sangraha-s` | hi | indic | 1 | 108 | 10.6992 | 44320.5 | fewer than 1,000 tokens: small sample |
| `ind-hi-sangraha-v` | hi | indic | 1 | 1,243 | 11.3704 | 86713.8 |  |
| `ind-kn-fw2` | kn | indic | 1 | 288 | 12.3416 | 229017.7 | fewer than 1,000 tokens: small sample |
| `ind-kn-sangraha-s` | kn | indic | 1 | 134 | 11.1284 | 68075.2 | fewer than 1,000 tokens: small sample |
| `ind-kn-sangraha-v` | kn | indic | 1 | 261 | 12.7716 | 352069.4 | fewer than 1,000 tokens: small sample |
| `ind-ml-fw2` | ml | indic | 2 | 606 | 12.5016 | 268773.3 | fewer than 1,000 tokens: small sample |
| `ind-mr-fw2` | mr | indic | 1 | 283 | 11.2061 | 73575.7 | fewer than 1,000 tokens: small sample |
| `ind-mr-sangraha-v` | mr | indic | 1 | 390 | 13.2172 | 549764.4 | fewer than 1,000 tokens: small sample |
| `ind-or-fw2` | or | indic | 3 | 1,707 | 11.2682 | 78294.9 |  |
| `ind-sa-fw2` | sa | indic | 1 | 948 | 10.9992 | 59826.5 | fewer than 1,000 tokens: small sample |
| `ind-ta-fw2` | ta | indic | 1 | 496 | 12.6411 | 308996.7 | fewer than 1,000 tokens: small sample |
| `ind-ta-sangraha-s` | ta | indic | 1 | 175 | 12.3078 | 221419.4 | fewer than 1,000 tokens: small sample |
| `ind-ta-sangraha-v` | ta | indic | 1 | 330 | 13.6865 | 878959.3 | fewer than 1,000 tokens: small sample |
| `ind-te-fw2` | te | indic | 1 | 2,177 | 11.7804 | 130672.3 |  |
| `ind-te-sangraha-s` | te | indic | 1 | 136 | 11.2171 | 74391.4 | fewer than 1,000 tokens: small sample |
| `ind-te-sangraha-v` | te | indic | 1 | 275 | 12.1553 | 190093.9 | fewer than 1,000 tokens: small sample |
| `math-finemath` | en | math | 2 | 1,574 | 6.0436 | 421.4 |  |
| `math-megamath` | en | math | 2 | 6,455 | 5.9264 | 374.8 |  |
| `sci-finepdfs` | en | sci | 1 | 7,366 | 4.2278 | 68.6 |  |

Nothing here reads a benchmark item. Shard hashes are in the JSON.
