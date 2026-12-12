# R5: Muon step speed before/after batched Newton-Schulz

> **Correction (6 Dec 2026):** The dryrun2 T2 proxy result below (Section "Results") includes
> `head.weight` in the Muon NS chains. In the production harness, the KAS head's 2D parameters
> (`W_out`, `tok_c`, `tok_u`) go to AdamW; head NS cost is zero in production. The
> production-accurate speedup at d=4096 with head on AdamW is **1.038x step, 1.107x NS**
> (see Section "Production shape").

**Owner:** @adinathauti  
**Source PRs:** class [#1217](https://github.com/theschoolofai/era-v5-lab/pull/1217) (shape-based rule, merge `4afee25e`), class [#1218](https://github.com/theschoolofai/era-v5-lab/pull/1218) (NS cost bench, merge `26a6675b`)

## What was changed

**Before (loop NS, name-based Muon rule):** one NS chain per matrix, 296 chains from `blocks.*.weight` only.

**After (batched NS, shape-based Muon rule):** same-shape matrices stacked, 299 chains (296 `blocks.*` + `tok.proj.weight`, `pos.weight`, `head.weight`) grouped into 7 shape classes.

The switch is `optim.muon_impl=batched` with no model or checkpoint change. The shape-based rule is `optim.muon_rule=shape` (class #1217).

## Bench method

`run_dryrun2_muon_ns.py` / `job_muon_ns.py` (class #1218), `perfkit.bench --modes clean,layer --level 3`, 20 timed steps + 5 warmup, 2 seeds (1234, 4321), synthetic tokens. Numbers below are seed-averaged.

**Proxy config (dryrun2 T2):** 8 layers, d 512, 16+1 experts top-2, batch 8x2048, bf16, Muon + AdamW, one cloud GPU.

Production config is set at the Sat 5 Dec briefing. The bench job is parameterized (`--gpu <type>`) and can be rerun at any config via shape overrides; KE2 reruns all numbers independently.

## Results (dryrun2 T2 proxy, d=512)

> Note: `head.weight` (131072x512 at d=512) is included in the Muon NS chains in this run.
> In the production harness the KAS head's parameters go to AdamW; see correction note at top.

| impl | step ms | NS ms | NS %step | NS %Muon | NS calls |
|---|---:|---:|---:|---:|---:|
| loop (before, shape-based) | 599.6 | 185.1 | 30.2% | 94.3% | 299 |
| batched (after, shape-based) | 451.7 | 39.1 | 8.4% | 81.8% | 7 |

**Step speedup loop->batched: 1.328x**  
**NS time speedup loop->batched: 4.736x**

Spread: loop p10 592 ms * p90 607 ms, batched p10 450 ms * p90 455 ms.

GPU utilisation: loop 78-88% (clean), batched 100% (clean).

### Pre-/post-shape-rule comparison

| | loop step | loop NS | batched step | batched NS | step x | NS x |
|---|---:|---:|---:|---:|---:|---:|
| pre-#913 (name-based, 296 chains) | 584.1 ms | 162.8 ms | 439.2 ms | 19.3 ms | 1.330x | 8.44x |
| post-#913 (shape-based, 299 chains) | 599.6 ms | 185.1 ms | 451.7 ms | 39.1 ms | 1.328x | 4.74x |
| delta | +2.6% | +13.7% | +2.8% | +103% | ~same | down |

The 3 extra chains include `head.weight` (131072x512), which forms a singleton shape group in the batched impl and accounts for most of the extra 19.8 ms. The step speedup ratio is preserved.

## Production shape

### d=4096, head in Muon

Bench at d=4096, 8L, 12 routed experts with `head.weight` still in Muon (shape-based rule, 235 NS calls per step).

| impl | step ms (seed avg) | NS ms | NS %step | NS %Muon | NS calls |
|---|---:|---:|---:|---:|---:|
| loop (before) | 1105.9 | 628.5 | 55.9% | 94.2% | 235 |
| batched (after) | 1077.5 | 597.3 | 54.6% | 93.6% | 7 |

**Step speedup loop->batched: 1.026x**  
**NS time speedup loop->batched: 1.052x**

Config: n_embd=4096, 8 layers, 12 experts, bf16, `optim.name=muon`. Seeds: 1234, 4321.  
Result sha256: `33f38711994ee2bdbde3deaf0588dc95d30da390c71b7b176ba9bd2456c12c50`

### d=4096, head on AdamW (corrected, matches production)

Re-time with `optim.muon_no_head=true`: `head.weight` routed to AdamW, same as the production KAS head grouping. 234 NS calls per step (one fewer than above).

| impl | step ms (seed avg) | NS ms | NS %step | NS %Muon | NS calls |
|---|---:|---:|---:|---:|---:|
| loop (before) | 809.1 | 340.8 | 42.1% | 93.4% | 234 |
| batched (after) | 779.6 | 308.1 | 39.5% | 91.8% | 6 |

**Step speedup loop->batched: 1.038x**  
**NS time speedup loop->batched: 1.107x**

Config: n_embd=4096, 8 layers, 12 experts, bf16, `optim.name=muon`, `optim.muon_no_head=true`.  
Seeds: 1234, 4321.  
Result sha256: `5a0cfe57760c3762cf8fddee01101a218c6a7fc0e3428060c5827f3eb8f21517`

### Result files and the V3-PF-001 correction

The two d=4096 JSONs record `batch_size` 8 and `block_size` 2048 (the dryrun2 T2 labels), but the runs used B=1, T=4096. `positions_per_s` and `scored_tokens_per_s` were derived from the labels and are 4x high; recompute them as 4096 / (`step_ms_clean` / 1000). `bytes_per_s` is invalid: it was computed as `positions_per_s` x 2, while `docs/METRICS.md` defines bytes/s from the UTF-8 byte lengths of scored tokens, and that accounting was not recorded. `step_ms_clean`, `tokens_per_s` and the `opt_muon_ns` fields are measured and hold (`tokens_per_s` x step time = 4096 in every case). Each result JSON now carries a `correction` key with this note and names the team as owner; no measured value was changed. The sha256 values above are of the committed files with that key. `results/result_muon_ns.json` (d=512 proxy, head in Muon) carries a `correction` key too: it points to the 1.038x / 1.107x figures and marks its `bytes_per_s` invalid for the same reason.

## Reproduce

```bash
# CPU smoke (exit 0, synthetic tokens, no GPU needed):
cd teams/06-performance
python -B jobs/run_dryrun2_muon_ns.py --smoke-cpu

# GPU full run (20 steps, 2 seeds): the job script jobs/job_muon_ns.py, run with a GPU argument

# Production shape (d=4096, B=1, T=4096, 8L, 12 experts, head on AdamW): the same script, run with a GPU argument and
#   --width 4096 --layers 8 --experts 12 --seq 4096 --batch-size 1 --no-head --out result_muon_ns_d4096_adamw_head.json
```

Result JSONs: `results/result_muon_ns_d4096.json`, `results/result_muon_ns_d4096_adamw_head.json`.

## CPU smoke (needs perfkit and torch)

```
python -B jobs/run_dryrun2_muon_ns.py --smoke-cpu
```

Exits 0 on the bench machine (Linux, CPU, synthetic tokens, tiny smoke config). **Needs GPU run** at production config once set Sat 5 Dec; KE2 reruns all numbers.
