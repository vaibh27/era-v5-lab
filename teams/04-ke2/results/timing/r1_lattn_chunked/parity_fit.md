# R1: chunked layer attention against the unchunked arm at the deepest block that fits (#1637)

Code: 26458f6306aee826763b89c4ff25e70394e5d3c6. one GPU (hardware type only); torch 2.14.1+cu130. dtype bf16, seed 0. Every process ran under the 90% cap. Chunk sizes: 512, 1024, 2048.

## s8192: width 4096, seq_len 8192, rows 1, layers 24, lattn_heads 1

Probes (one untimed step of the unchunked arm at block k):

| block k | deltas read | status | peak GiB allocated (cap) |
|---:|---:|---|---:|
| 11 | 11 | ok | 8.95 |
| 17 | 17 | ok | 12.7 |
| 18 | 18 | OOM | 11.3 |
| 20 | 20 | OOM | 12.3 |
| 23 | 23 | OOM | 12.3 |

Deepest block where the unchunked arm fits: 17. Parity block: 17.

Each cell: bit-equal or not, the largest absolute difference, and in brackets the largest absolute value of the first arm's tensor.

| chunk size | compared | all bit-equal | output | grad x and y | grad deltas |
|---:|---|---|---|---|---|
| 512 | chunked vs chunked_rerun | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 512 | chunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 512 | unchunked vs chunked | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 512 | unchunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 1024 | chunked vs chunked_rerun | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 1024 | chunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 1024 | unchunked vs chunked | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 1024 | unchunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 2048 | chunked vs chunked_rerun | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 2048 | chunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 2048 | unchunked vs chunked | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
| 2048 | unchunked vs chunked_ckpt | yes | yes, 0 (5.97) | yes, 0 (5.47) | 17 of 17, 0 (3.89) |
