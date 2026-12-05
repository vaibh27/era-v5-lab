# R5: Muon step speed before/after batched Newton-Schulz

**Owner:** @adinathauti  
**GPU rerun:** @jssunil (once production config is set at Sat 5 Dec briefing)  
**Source PRs:** class [#1217](https://github.com/theschoolofai/era-v5-lab/pull/1217) (shape-based rule, merge `4afee25e`), class [#1218](https://github.com/theschoolofai/era-v5-lab/pull/1218) (NS cost bench, merge `26a6675b`)

## What was changed

**Before (loop NS, name-based Muon rule):** one NS chain per matrix, 296 chains from `blocks.*.weight` only.

**After (batched NS, shape-based Muon rule):** same-shape matrices stacked, 299 chains (296 `blocks.*` + `tok.proj.weight`, `pos.weight`, `head.weight`) grouped into 7 shape classes.

The switch is `optim.muon_impl=batched` with no model or checkpoint change. The shape-based rule is `optim.muon_rule=shape` (class #1217).

## Bench method

`run_dryrun2_muon_ns.py` / `modal_muon_ns.py` (class #1218), `perfkit.bench --modes clean,layer --level 3`, 20 timed steps + 5 warmup, 2 seeds (1234, 4321), synthetic tokens. Numbers below are seed-averaged.

**Proxy config (dryrun2 T2):** 8 layers, d 512, 16+1 experts top-2, batch 8×2048, bf16, Muon + AdamW, WSD, one cloud GPU (40 GB).

Production config is set at the Sat 5 Dec briefing. The bench job is parameterized (`--gpu <type>`) and will be rerun at production config once set; KE2 reruns all numbers independently.

## Results

| impl | step ms | NS ms | NS %step | NS %Muon | NS calls |
|---|---:|---:|---:|---:|---:|
| loop (before, shape-based) | 599.6 | 185.1 | 30.2% | 94.3% | 299 |
| batched (after, shape-based) | 451.7 | 39.1 | 8.4% | 81.8% | 7 |

**Step speedup loop→batched: 1.328x**  
**NS time speedup loop→batched: 4.736x**

Spread: loop p10 592 ms · p90 607 ms, batched p10 450 ms · p90 455 ms.

GPU utilisation: loop 78–88% (clean), batched 100% (clean).

### Pre-/post-shape-rule comparison

| | loop step | loop NS | batched step | batched NS | step× | NS× |
|---|---:|---:|---:|---:|---:|---:|
| pre-#913 (name-based, 296 chains) | 584.1 ms | 162.8 ms | 439.2 ms | 19.3 ms | 1.330× | 8.44× |
| post-#913 (shape-based, 299 chains) | 599.6 ms | 185.1 ms | 451.7 ms | 39.1 ms | 1.328× | 4.74× |
| delta | +2.6% | +13.7% | +2.8% | +103% | ≈same | ↓ |

The 3 extra chains include `head.weight` (131072×512), which forms a singleton shape group in the batched impl and accounts for most of the extra 19.8 ms. The step speedup ratio is preserved.

## Reproduce

```bash
# CPU smoke (exit 0, synthetic tokens, no GPU needed):
cd teams/06-performance
python -B jobs/run_dryrun2_muon_ns.py --smoke-cpu

# GPU full run (20 steps, 2 seeds; use a 40 GB GPU to match the report):
modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <type>

# Loop baseline (before):
modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <type> --steps 20
# (default is batched; to force loop, edit DRYRUN2_T2_OVERRIDES in run_dryrun2_muon_ns.py:
#  add "optim.muon_impl=loop" to the overrides list)
```

Result JSON: `results/result_muon_ns.json` sha256 `337ff67599ca31e3036beae41115ee18473b5e508b984ccf41530c7d6f5ee9cd` (at merge `26a6675b`).

## CPU smoke (needs perfkit and torch)

```
python -B jobs/run_dryrun2_muon_ns.py --smoke-cpu
```

Exits 0 on the bench machine (Linux, CPU, synthetic tokens, tiny smoke config). **Needs GPU run** at production config once set Sat 5 Dec; KE2 reruns all numbers.
