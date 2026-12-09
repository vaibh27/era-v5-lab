# R1: layer attention unchunked, chunked, and chunked with checkpointing (#1627)

Code: b89488af033de694708c2080e6f4115b7e5d68f9. one GPU (hardware type only); torch 2.14.1+cu130. dtype bf16. Warm-up 40, timed steps 20, seed 0. Every process ran under the 90% cap.

These tables were rebuilt from r1_lattn_chunked.json by the code at 17cd6d613a7a3c47820b66972c9fd19cf3003a7a (number format only). Every measurement is from the run at b89488af033de694708c2080e6f4115b7e5d68f9.

Chunk sizes: 512, 1024, 2048. Fixed settings (not stage values): layer_attention_per_slice_norm false.

Source files read (sha256, first 8): lattn.py 7d32fb36, matches_pin True, chunked_lattn.py 10e9e904.

## Shape values used

| stage | width | seq_len | rows | layers | lattn_heads | kegram_n | hash_slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| s4096 | 4096 | 4096 | 1 | 24 | 1 | 3 | 0 |
| s8192 | 4096 | 8192 | 1 | 24 | 1 | 3 | 0 |
| w2048_s2048_r4 | 2048 | 2048 | 4 | 16 | 1 | 3 | 0 |

kegram_n and hash_slots are not used by this comparison.

## Times and memory (bf16; median ms per forward and backward step; layer attention only)

| stage | arm | chunk size | sum over blocks, ms | deepest block, ms | peak MiB (timer) | peak GiB allocated (cap) | status |
|---|---|---:|---:|---:|---:|---:|---|
| s4096 | unchunked |  | 1,375.9 | 103.6 | 8,433 | 8.23 | ok |
| s4096 | chunked | 512 | 1,315.6 | 103.3 | 5,917 | 5.78 | ok |
| s4096 | chunked_ckpt | 512 | 1,704.4 | 136.4 | 3,224 | 3.15 | ok |
| s4096 | chunked | 1024 | 1,343.1 | 103.7 | 6,281 | 6.13 | ok |
| s4096 | chunked_ckpt | 1024 | 1,746.5 | 136.8 | 3,968 | 3.88 | ok |
| s4096 | chunked | 2048 | 1,356.1 | 104.0 | 7,009 | 6.84 | ok |
| s4096 | chunked_ckpt | 2048 | 1,763.5 | 137.8 | 5,456 | 5.33 | ok |
| s8192 | unchunked |  |  |  |  | 10.8 | OOM |
| s8192 | chunked | 512 | 2,640.7 | 207.6 | 11,474 | 11.2 | ok |
| s8192 | chunked_ckpt | 512 | 3,416.5 | 273.4 | 6,416 | 6.27 | ok |
| s8192 | chunked | 1024 | 2,699.2 | 208.5 | 11,818 | 11.5 | ok |
| s8192 | chunked_ckpt | 1024 | 3,505.7 | 274.4 | 6,432 | 6.28 | ok |
| s8192 | chunked | 2048 | 2,725.4 | 208.6 | 12,546 | 12.2 | ok |
| s8192 | chunked_ckpt | 2048 | 3,542.1 | 274.5 | 7,920 | 7.73 | ok |
| w2048_s2048_r4 | unchunked |  | 642.0 | 71.0 | 5,617 | 5.49 | ok |
| w2048_s2048_r4 | chunked | 512 | 634.9 | 71.0 | 4,233 | 4.13 | ok |
| w2048_s2048_r4 | chunked_ckpt | 512 | 819.4 | 93.4 | 2,688 | 2.63 | ok |
| w2048_s2048_r4 | chunked | 1024 | 641.7 | 71.3 | 4,705 | 4.59 | ok |
| w2048_s2048_r4 | chunked_ckpt | 1024 | 823.4 | 93.3 | 3,665 | 3.58 | ok |
| w2048_s2048_r4 | chunked | 2048 | 646.5 | 71.2 | 5,617 | 5.49 | ok |
| w2048_s2048_r4 | chunked_ckpt | 2048 | 832.9 | 93.6 | 5,617 | 5.49 | ok |

## Parity, deepest block (output and every input gradient)

Each cell: bit-equal or not, the largest absolute difference, and in brackets the largest absolute value of the first arm's tensor, for scale.

| stage | chunk size | compared | all bit-equal | output | grad x and y | grad deltas |
|---|---:|---|---|---|---|---|
| s4096 | 512 | chunked vs chunked_rerun | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 512 | chunked vs chunked_ckpt | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 512 | unchunked vs chunked | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 512 | unchunked vs chunked_ckpt | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 1024 | chunked vs chunked_rerun | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 1024 | chunked vs chunked_ckpt | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 1024 | unchunked vs chunked | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 1024 | unchunked vs chunked_ckpt | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 2048 | chunked vs chunked_rerun | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 2048 | chunked vs chunked_ckpt | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 2048 | unchunked vs chunked | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s4096 | 2048 | unchunked vs chunked_ckpt | yes | yes, 0 (5.53) | yes, 0 (5.16) | 23 of 23, 0 (4.09) |
| s8192 | 512 | chunked vs chunked_rerun | yes | yes, 0 (5.97) | yes, 0 (5.47) | 23 of 23, 0 (4.22) |
| s8192 | 512 | chunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 23 of 23, 0 (4.22) |
| s8192 | 1024 | chunked vs chunked_rerun | yes | yes, 0 (5.97) | yes, 0 (5.47) | 23 of 23, 0 (4.22) |
| s8192 | 1024 | chunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 23 of 23, 0 (4.22) |
| s8192 | 2048 | chunked vs chunked_rerun | yes | yes, 0 (5.97) | yes, 0 (5.47) | 23 of 23, 0 (4.22) |
| s8192 | 2048 | chunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 23 of 23, 0 (4.22) |
| w2048_s2048_r4 | 512 | chunked vs chunked_rerun | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 512 | chunked vs chunked_ckpt | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 512 | unchunked vs chunked | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 512 | unchunked vs chunked_ckpt | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 1024 | chunked vs chunked_rerun | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 1024 | chunked vs chunked_ckpt | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 1024 | unchunked vs chunked | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 1024 | unchunked vs chunked_ckpt | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 2048 | chunked vs chunked_rerun | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 2048 | chunked vs chunked_ckpt | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 2048 | unchunked vs chunked | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |
| w2048_s2048_r4 | 2048 | unchunked vs chunked_ckpt | yes | yes, 0 (5.47) | yes, 0 (5.16) | 15 of 15, 0 (4.97) |

Not timed: s8192 unchunked: run_capped: out of memory under the 90% cap (this shape does not fit).

Parity notes: s8192 chunk 512: unchunked out of memory (this arm does not fit at this shape); s8192 chunk 1024: unchunked out of memory (this arm does not fit at this shape); s8192 chunk 2048: unchunked out of memory (this arm does not fit at this shape).
