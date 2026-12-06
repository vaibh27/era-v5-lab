# head_v5: the V5 head code (exact head, TST bag loss, sampled head, KASHead and codec)

Code of the V5 lab model's output head that is not yet on main, with the time scripts that made the head time table. Imports use main's paths (`kernels.kas_head...` and `head_v5...`), so with `teams/06-performance` on `sys.path` (as main's tests do) everything runs from a fresh clone.

## Files
| file | what it is |
|---|---|
| `embedding_head.py` | `KASCodec` (default `onehot8192`: identity byte code, 32 byte positions x 256 values = 8,192 cells), `KASInput` (embedding from the bytes of a token, `forward_bags` = mean over a bag of tokens, optional input residual), `KASHead` (byte-code score x beta[length] + unigram + low-rank per-token term; compact byte table; `begin_step` draws the one row-dropout mask per optimizer step). |
| `head_ce.py` | The training loss. `fused_kas_ce` (mean softcapped cross-entropy over all rows, CUDA/Triton kernel `kernels.kas_head.v10`, CPU/no-Triton fallback `kernels.kas_head.stream`), `fused_kas_ce_multi` (NTP + MTP heads share one table build), `fused_kas_bag_ce` (TST bag loss, one vocabulary pass for s targets). Target -100 is skipped. |
| `tst.py` | `bag_loss` (TST multi-hot CE, paper Eq. 3; `single_pass=True` is the fast path, `False` the s-pass reference), `bag_loss_sampled` (the same on the sampled head), `BagInputs`. |
| `head_sampled.py` | Sampled-softmax loss over a very large vocabulary (`sampled_ce`, `sampled_ce_sparse`, `sampled_ce_multi`): i.i.d. candidates from q proportional to (count + 0.1)^0.75, one draw per step shared by the batch and by every head, log(M q) correction, accidental hits masked, optional row-sparse update of `tok_u` and `unigram`. |
| `smoke_cpu.py` | CPU test, no data and no GPU. Prints `SMOKE_PASS`. |
| `time_exact.py`, `time_sampled.py`, `time_step_share.py` | The three scripts behind the head time table (below). |

Kernel changes in the same PR (`kernels/kas_head/`): `v10.py` gains `kas_head_bag_ce` (the single-pass TST bag loss on CUDA; without it `fused_kas_bag_ce` works only on the CPU path) and `stream.py` casts the table, weights and low-rank factors to one dtype (a bf16 table with fp32 weights raised on the CPU path). Nothing else in those two files changes.

## Exact or sampled (the switch)
Exact is the production training head: `head_ce.fused_kas_ce` over all V rows; the model calls only this. The sampled form is kept as a switch: call `head_sampled.sampled_ce_multi` / `tst.bag_loss_sampled` in its place (it needs the byte table `rows, lens`, a proposal `q` over the V rows and the number of candidates M, e.g. 32,768, which is a number of sampled ROWS). The sampled loss converges to the exact one as M grows only with `target_correct=False`; the E2 runs used `target_correct=True` (denominator without the target). Which one trains better is open.

## How the head time table is made
Head forward + backward only (no trunk, no optimizer), width 4,096, V = 1,131,084 rows, bf16 autocast, row dropout on, mean of 3 steps after 2 warm-ups; M = tokens (positions) per call for the exact head.
- `time_exact.py --V 1131084 --width 4096 --ms 8192,16384,32768` prints ms and peak GiB per M (exact head). Reference values: 634 ms / 4.1 GiB, 1,270 ms / 4.5 GiB, 3,284 ms / 5.2 GiB.
- `time_sampled.py --out f.json --V 1131084 --d 4096 --N 8192 --ms 8192,16384,32768` times the sampled head at 8,192 tokens with M sampled rows, plus the exact head at V = 131,072 for reference. Reference values: 206 ms, 358 ms, 646 ms for M = 8,192, 16,384, 32,768.
- `time_step_share.py` (needs the V5 model tree, not on main) splits a whole step into per-layer and fixed parts to give the head's share of a shallow stage 0 step.
All reference values were measured on one 24 GB consumer card; re-measure on the target card before relying on them.

## Test
```
python teams/06-performance/head_v5/smoke_cpu.py          # SMOKE_PASS: exact CE, bag CE (one pass = s passes), sampled head = exact with every row as candidate, bag inputs
python teams/06-performance/head_v5/time_exact.py --device cpu --V 3000 --width 64 --ms 64,128 --iters 2
python teams/06-performance/head_v5/time_sampled.py --device cpu --out /tmp/h.json --V 3000 --d 64 --N 64 --ms 64,128 --exact_V 512 --iters 2 --warm 1
```
Main's own kernel tests (`correctness/test_kas_stream.py`, `test_kas_fold.py`, `test_kas_head.py`) pass with the kernel changes (one existing test, `test_determinism_across_two_processes`, fails when the whole file runs, on main and with this PR alike).
