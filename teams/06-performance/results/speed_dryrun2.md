# Speed for dry run 2: G6 week-4 work on the G5 trainer

**In PR #97:** only the SDPA switch. The other rows (step caches, grouped_mm, compile, micro-batch, fused, and the combined runs) come from separate branches that are not merged; their PRs follow.

**Status:** GPU smoke, full per-branch run and merged run done. All switches on (except grouped_mm) plus compile: 1.66x at micro-batch 1, 2.02x at micro-batch 2, 0 graph breaks. Open: grouped_mm on pre-SM90 GPUs. TSAI A/B (28 Nov, class [#805](https://github.com/theschoolofai/era-v5-lab/pull/805)): `dryrun2-sdpa-1234` beside eager `dryrun2-1234` — 1.33x wall, 1.48x median tok/s, quality no claim (section below).
**Raw results:** recorded in the run summaries and per-case JSONs below.
**Target:** `teams/05-architecture/harness/train_week2.py` with `configs/arms/dryrun2.yaml` (dry run 2 and the main run).
**Not ours:** the KE2 input embedding and the KAS output head (Team 4 owns their kernels).

## Branches

All five branch from `g6/dev @ 369fd0d1`. Every switch defaults to the current behaviour.

| Branch | Commit | Switch | Numeric trace |
|---|---|---|---|
| `g6/w4-g5-sdpa` | `5570bd53` | `model.attn_impl: sdpa` (global layers; local layers stay eager) | changes |
| `g6/w4-g5-step-caches` | `b7abcc3f` | none: stacked expert weights and RoPE cos/sin cached per step, skipped under `torch.compile` | bit-exact |
| `g6/w4-g5-moe-grouped-mm` | `b5b7b7ab` | `model.moe.dispatch: grouped_mm` | changes |
| `g6/w4-g5-launch-overhead` | `817e5ed3` | `run.compile: true` (blocks only); `run.micro_batch_size` (resolution key, no code) | changes |
| `g6/w4-g5-fused-norm-swiglu` | `fec6d164` | `model.norm_impl: fused`, `model.swiglu_impl: triton` | changes (small) |

Per-branch write-ups: `teams/05-architecture/results/{sdpa_global_attention,step_caches,moe_grouped_mm,launch_overhead,fused_norm_swiglu}.md`. Dry run 1 counterparts: `speed_dryrun1.md`, `profile_dryrun1.md`.

## Method

- One cloud GPU container per branch, torch 2.14.1+cu130, Python 3.13. Code under test is a `git archive` of each branch's committed tip.
- Per container: the branch's new test file (CUDA-only tests included), the full G5 suite (full run only), then the bench cases. Every A/B is against a baseline run in the same container.
- Bench (`g5_speed_bench.py`): the trainer's step on the resolved dry run 2 config (T2: 8 layers, d 512, 16 experts top-2, vocab 131,072, batch 8 x 2048, Muon + AdamW, WSD, bf16 autocast) with the trainer's deterministic settings. Microbatch loop with `scored_ntp_loss` / scored count, clip, lr scale, optimizer step, CUDA sync around the timed region.
- Data is synthetic (uniform token ids, about 10% right padding per row): the real trainer needs the TSAI tokenizer, byte table and shards. Loss values are not quality numbers; traces are compared only between cases on the same data.
- Reported: median step time over the timed steps (warm-up excluded), first-step time (includes compile), peak allocated memory, max loss-trace difference vs the baseline, and model hash.

## GPU smoke (2 timed steps + 1 warm-up per case)

Indicative only: two timed steps per case. Base step time differs between containers (671 to 1031 ms on the same code), so compare only within a block.

| Branch | Case | Median ms | vs base | Peak GB | First step ms | Check |
|---|---|---|---|---|---|---|
| sdpa | base | 687 | 1.000 | 10.17 | 2791 | |
| | sdpa | 571 | **1.204** | 8.64 | 1747 | trace diff 7.3e-5 |
| cache | base (`g6/dev`) | 671 | 1.000 | 10.18 | 1903 | |
| | cache | 648 | 1.035 | 10.16 | 1769 | bitwise vs base: PASS |
| grouped_mm | base | 953 | 1.000 | 10.18 | 3520 | |
| | grouped_mm | 1104 | **0.863** | 8.74 | 2008 | trace diff 6.7e-5 |
| launch | base | 963 | 1.000 | 10.18 | 3843 | |
| | micro-batch 2 | 597 | **1.613** | 16.56 | 3190 | trace diff 7.1e-5 |
| | micro-batch 4 | 528 | **1.823** | 29.44 | 3086 | trace diff 8.2e-5 |
| | compile | 572 | **1.684** | 9.09 | 19151 | trace diff 3.8e-5, 0 graph breaks |
| | compile again | 534 | 1.804 | 9.08 | 4983 | bitwise vs compile: PASS |
| fused | base | 1031 | 1.000 | 10.18 | 3837 | |
| | fused | 1003 | 1.028 | 9.72 | 3573 | trace diff 9.1e-5 |

New test files on CUDA:

| Branch | Result |
|---|---|
| sdpa | PASS (bf16 closeness, bitwise repeat under deterministic mode) |
| cache | PASS (bf16 training bit-identical to the per-call code) |
| grouped_mm | 1 FAIL: `test_no_host_synchronisation` (see below); bf16 closeness, deterministic repeat, fp32 refusal PASS |
| launch | PASS |
| fused | PASS (Triton SwiGLU on 3D expert activations, bf16 model closeness, bitwise repeat) |

## Findings

- **SDPA:** 1.05x (full run; the smoke's 1.2x was two-step noise) and 1.5 GB less peak memory. Matches the official #536 A/B direction (1.098x, 11.12 -> 9.56 GiB).
- **Step caches:** bit-exact on CUDA (loss trace and model hash equal to `g6/dev`), 1.02x. The first version broke `torch.compile` (15 graphs per block, a recompile after every optimizer step: `torch.is_inference_mode_enabled()` and `data_ptr()` in the cache key). Fixed in `b7abcc3f`: both caches step aside while compiling; CPU tests assert 1 graph, 0 breaks and no recompiles across optimizer steps.
- **Compile:** the largest gain, 1.60x with no extra memory, 0 graph breaks, run-to-run bitwise repeatable. First step 13 to 19 s cold, 3 to 5 s with a warm inductor cache; count it outside step time.
- **Microbatch size:** 1.19x at 2 (16.8 GB, fits a 24 GB card), 1.30x at 4 (29.7 GB, does not). Changes only the summation order.
- **Fused RMSNorm + Triton SwiGLU:** 1.04x and 0.5 GB less; likely redundant once blocks are compiled (inductor fuses the same ops).
- **grouped_mm:** slower, and synchronises with the host. On CUDA devices below SM90, torch 2.14's `torch._grouped_mm` runs `_grouped_mm_fallback`, a host loop over experts (inductor's Triton grouped GEMM is also gated to SM90+). SM80 cards and the lab's 24 GB cards (SM86) both take this path. The routing code is not the cause. Options: SM90+-only, or a Triton grouped GEMM for SM80/86 (the ScatterMoE / MegaBlocks approach).

## Full per-branch run (20 timed steps + 3 warm-up, full G5 suite)

grouped_mm was left out (see Findings). Same method; raw results in volume folder `20261123-202419/`.

| Branch | Case | Median ms | vs base | Peak GB | First step ms | Check |
|---|---|---|---|---|---|---|
| sdpa | base | 687 | 1.000 | 10.19 | 3096 | |
| | sdpa | 655 | **1.049** | 8.65 | 2063 | trace diff 8.1e-5 |
| cache | base (`g6/dev`) | 662 | 1.000 | 10.20 | 1863 | |
| | cache | 647 | **1.024** | 10.18 | 1758 | bitwise vs base: PASS |
| launch | base | 679 | 1.000 | 10.20 | 2347 | |
| | micro-batch 2 | 573 | **1.186** | 16.84 | 1901 | trace diff 1.4e-4 |
| | micro-batch 4 | 523 | **1.298** | 29.72 | 1845 | trace diff 1.2e-4 |
| | compile | 423 | **1.604** | 9.10 | 13249 | trace diff 1.1e-4, 0 graph breaks |
| | compile again | 424 | 1.602 | 9.11 | 2994 | bitwise vs compile: PASS |
| fused | base | 664 | 1.000 | 10.20 | 1910 | |
| | fused | 636 | **1.044** | 9.73 | 1707 | trace diff 1.5e-4 |

Base step time is now consistent across containers (662 to 687 ms); the smoke's spread (671 to 1031 ms) came from two-step medians.

Tests: every branch's new test file passes on CUDA. Full G5 suite: 209 to 214 passed, 3 skipped, 8 failed in every container. All 8 are `ModuleNotFoundError: g5_adapter` in the Team 8 logger, expert-load and Team 7 checkpoint tests: the archived tree left out `teams/08-monitoring`. Not a code failure; the script now includes it, and the merged run repeats the suite.

Micro-batch 4 logged one allocator OOM-and-retry (4 GB request with 2 GB free on 80 GB) and still finished; reserved memory is well above the 29.7 GB allocated peak.

## Merged run, first pass (before the SwiGLU compile fix)

Branch `g6/w4-g5-merged @ b578bbc2`: the five branches merged (six conflicts resolved, CPU compile check recorded in `results/merged_g5_compile_check.md`) plus the step-cache compile fix. CPU: 236 passed, 14 skipped; a block with every switch on traces as 1 graph, 0 breaks (15 graphs, 14 breaks before the fix).
"All on" = `attn_impl: sdpa`, `norm_impl: fused`, `swiglu_impl: triton` (grouped_mm left out, see Findings). One cloud GPU container, 20 timed steps + 3 warm-up; raw results in volume folder `20261123-203952/`. This container's base was slower (773 ms) than the per-branch run (662 to 687 ms); compare within the table.

| Case | Median ms | vs base | Peak GB | First step ms | Graph breaks | Check |
|---|---|---|---|---|---|---|
| base (`dryrun2.yaml`) | 773 | 1.000 | 10.18 | 2189 | 0 | |
| all on, eager | 694 | **1.113** | 8.17 | 2040 | 0 | trace diff 9.0e-5 |
| all on, compile | 697 | **1.109** | 8.09 | 20508 | 11 | trace diff 1.3e-4 |
| all on, compile again | 659 | 1.174 | 8.09 | 6724 | 11 | bitwise vs compile: PASS |
| all on, compile, micro-batch 2 | 402 | **1.923** | 12.68 | 18079 | 11 | trace diff 1.9e-4 |
| all on, compile, micro-batch 4 | 329 | **2.349** | 21.46 | 18730 | 11 | trace diff 1.3e-4 |

Full G5 suite on CUDA: 246 passed, 3 skipped, 1 failed (`test_no_host_synchronisation`, the known grouped_mm fallback; the switch is off in every case above).

Reading:

- Compile gains nothing on top of the eager switches (697 vs 694 ms), against 1.60x for compile alone in the per-branch run. The 11 graph breaks come from `swiglu_impl: triton`: the copied kernel wrapper's `once_differentiable` backward and its `torch.cuda.device(...)` context cannot be traced by Dynamo, so every MoE layer splits the compiled block.
- Micro-batch still pays on top: 1.92x at 2 (12.7 GB, fits a 24 GB card), 2.35x at 4 (21.5 GB allocated; reserved memory is higher and one allocator OOM-and-retry was logged, so too tight for a 24 GB card).
- Peak memory with all switches on is 2 GB below base at micro-batch 1.

Fix: the SwiGLU wrapper uses the torch ops while compiling (`torch.compiler.is_compiling()`), as the step caches do; inductor fuses `silu(g) * u` itself (`g6/w4-g5-fused-norm-swiglu @ fec6d164`). New tests: a CPU test that a block with the kernel enabled traces as 1 graph, 0 breaks (fails without the fix), and the same check on CUDA.

## Merged run (all switches together)

Branch `g6/w4-g5-merged @ 1467a652` (first pass plus the SwiGLU fix). CPU: 237 passed, 15 skipped. Same cases, one cloud GPU container, 20 timed steps + 3 warm-up; raw results in volume folder `20261123-220836/`.

| Case | Median ms | vs base | Peak GB | First step ms | Graph breaks | Check |
|---|---|---|---|---|---|---|
| base (`dryrun2.yaml`) | 662 | 1.000 | 10.18 | 1806 | 0 | |
| all on, eager | 550 | **1.203** | 8.17 | 1701 | 0 | trace diff 9.0e-5 |
| all on, compile | 399 | **1.659** | 8.06 | 10551 | 0 | trace diff 1.5e-4 |
| all on, compile again | 400 | 1.655 | 8.06 | 2750 | 0 | bitwise vs compile: PASS |
| all on, compile, micro-batch 2 | 328 | **2.019** | 12.62 | 10380 | 0 | trace diff 1.4e-4 |
| all on, compile, micro-batch 4 | 296 | **2.239** | 21.36 | 10153 | 0 | trace diff 1.5e-4 |

Full G5 suite on CUDA: 248 passed, 3 skipped, 1 failed (`test_no_host_synchronisation`, the known grouped_mm fallback; off in every case above). The new CUDA no-graph-break test passes.

Reading:

- With the fix, compile works with every other switch on: 0 graph breaks, 1.38x on top of the eager switches (550 -> 399 ms), run-to-run bitwise repeatable.
- Micro-batch 2 adds 1.22x on top and fits a 24 GB card (12.6 GB). Micro-batch 4 adds a little more (2.24x) but needs 21.4 GB allocated, logged an allocator OOM-and-retry, and is too tight for 24 GB.
- First step about 10 s cold (compile), about 3 s with a warm inductor cache; it is outside the step-time median.
- Every switch on lowers peak memory by about 2 GB at micro-batch 1.

## SDPA on the current dry run 2 config (24 Nov)

Class main changed `dryrun2.yaml` after the runs above: KAS V2 output head (#717), Muon lr 0.006 (#725), router default (#736, #740). SDPA rerun on class main `eef1834d` plus the SDPA commits (the same G5 code as `g6/dev`), one cloud GPU container, 20 timed steps + 3 warm-up; raw results in run `20261124-104204`.

| Case | Median ms | vs base | Peak GB | First step ms | Check |
|---|---|---|---|---|---|
| base (`dryrun2.yaml`, eager) | 1378 | 1.000 | 10.39 | 3563 | |
| sdpa | 1315 | **1.049** | 8.85 | 2744 | trace diff 4.8e-4 |

- Same SDPA ratio as on the older config (1.049x) and the same 1.5 GB saving.
- Backend: Flash. Profiled with no backend forced under the trainer's deterministic settings, the attention kernels are Flash (not the math fallback); Flash alone also serves the call, and its backward repeats bitwise.
- The dry run 2 step on the same GPU type doubled with the new config (687 -> 1378 ms base). The KAS V2 head is the likely cause; worth a profile for Team 5.
- CUDA: SDPA tests pass; full suite passes apart from one Team 9 loader test whose script was not uploaded (passes on CPU; the driver now uploads it).

## Dry run 2 wall: outside-step share — eval + checkpoint (class #869)

The eager dry run 2 job (`dryrun2-1234`) wall from TSAI's run record, class [#869](https://github.com/theschoolofai/era-v5-lab/pull/869) (PR head `0d3df057`, merged `83e98a6e`; record files in `teams/05-architecture/results/dryrun2-1234/`), split into in-step and outside-step time by Design 6's `perfkit/waste.py between`: class [#920](https://github.com/theschoolofai/era-v5-lab/pull/920), run at `7b0bc95`, merged as `228bf52`; `between_dryrun2-1234.json` sha256 `35fd83c371d4ba5c33fab8ba15e5697f1c36c946aed584ec7b7d18fd7cb7ffee`; #869 `summary.json` sha256 `be354857…`. Every number below is from that analysis ([`results/design6_waste.md`](design6_waste.md) §2, incl. the per-checkpoint-interval table).

In `train_week2.py`, `perf/step_ms` is synchronized at both ends and includes `stream.next` (data loading); evaluation (every 50 steps, `configs/runtime.yaml`), checkpoint saves (`--checkpoint-interval-s 600`) and logging are outside it.

| | Value |
|---|---:|
| Wall (`summary.json`) | 4,788.2 s |
| Sum of `perf/step_ms` (1,221 steps) | 3,638.2 s |
| **Outside the steps (eval + checkpoint + logging)** | **1,150.0 s (24.0%)** |
| Evaluations | 26 (step 0, every 50, final) |

Least-squares fit over the first seven checkpoint intervals: outside = 35.0 s + 45.5 s per evaluation — about 15 steps' worth at ~3 s per step. **Estimate from interval totals, not a direct timing of evaluation or save.**

- The gap follows the evaluation count, not the loader: loader time is inside `perf/step_ms` and is not part of it.
- Record anomaly: the first-to-last commit span (5,038.8 s) is longer than `wall_seconds` (4,788.2 s); the record does not say why. The shares above use `wall_seconds`.
- Between-job idle (queue gaps) cannot be computed from what is published — #869 and the #805 post give no job start or end times. Needs TSAI timestamps.
- This is the eager arm the #805 SDPA A/B compares against (the same 4,788 s wall is in TSAI's #805 post). Bring-up analysis (Design 6 status): this row makes no 2× claim.

Command: `python -B perfkit/waste.py between --run-dir <#869 dryrun2-1234 files> --out between_dryrun2-1234.json`

## Muon Newton-Schulz cost (W5 Design Task 5)

**Owner:** G6 Performance  
**GPU:** one cloud GPU (40 GB) · torch 2.5.1+cu124  
**Branch:** `g6/w5-muon-ns-cost` (shape-based Muon rule, post-G5-#913)  
**Method:** `perfkit.bench --modes clean,layer --level 3`, 20 timed steps + 5 warmup,
synthetic tokens, 2 seeds (1234, 4321). Numbers below are seed-averaged.
NS region: `opt:opt.muon.ns` at profiler level 3.
Step time and tokens/s from clean mode. Chunked CE (`model.ce_impl=chunked`) avoids
materialising the 8 GB fp32 logit tensor at V=131,072 on 40 GB; does not affect NS cost.

**Muon grouping rule:** shape-based (G5 #913) - every trainable 2D parameter → Muon,
0D/1D → AdamW. Adds `tok.proj.weight` (512×8192), `pos.weight` (2048×512), and
`head.weight` (131072×512) vs the previous name-based rule (`blocks.*.weight` only).

### Post-#913 results (shape-based rule, 299 chains, 2 seeds avg)

| impl | step ms | tok/s | opt.muon ms | muon %step | NS ms | NS %step | NS %Muon | NS calls/step |
|------|--------:|------:|------------:|-----------:|------:|---------:|---------:|--------------:|
| loop | 599.6 | 27,329 | 196.4 | 32.0% | 185.1 | **30.2%** | **94.3%** | 299 |
| batched | 451.7 | 36,276 | 47.8 | 10.3% | 39.1 | **8.4%** | **81.8%** | 7 |

Spread: loop p10 592 ms · p90 607 ms, batched p10 450 ms · p90 455 ms.

**Step speedup loop → batched: 1.328x**  
**NS time speedup loop → batched: 4.736x**

> **Correction (V3-PF-001):** this is the d=512 proxy, with `head.weight` among the Muon chains. In the production harness the head's 2D parameters go to AdamW. The current figures are **1.038x step, 1.107x NS** at d=4096 with the head on AdamW; see `results/r5_muon_step_speed.md`. Do not quote 1.328x or 4.736x as the production speedup.

### Pre-#913 baseline (name-based rule, 296 chains, seed 1234)

For comparison, the original measurement under the old `blocks.*.weight` name filter
(pre-#913 commit, before shape-based rule added 3 non-block matrices):

| impl | step ms | tok/s | NS ms | NS %step | NS %Muon | NS calls/step |
|------|--------:|------:|------:|---------:|---------:|--------------:|
| loop | 584.1 | 28,050 | 162.8 | **27.5%** | **93.3%** | 296 |
| batched | 439.2 | 37,307 | 19.3 | **4.3%** | **75.0%** | 4 |

Step speedup 1.330x, NS speedup 8.444x.

### Pre/post comparison

| | loop step | loop NS | batched step | batched NS | step ×  | NS × |
|---|----------:|--------:|-------------:|-----------:|--------:|-----:|
| pre-#913 | 584.1 ms | 162.8 ms | 439.2 ms | 19.3 ms | 1.330× | 8.44× |
| post-#913 | 599.6 ms | 185.1 ms | 451.7 ms | 39.1 ms | 1.328× | 4.74× |
| delta | +2.6% | +13.7% | +2.8% | +103% | ≈same | ↓ |

**NS calls:** loop 296→299 (+3 non-block chains), batched 4→7 (+3 new singleton shape groups).

The post-#913 row is the proxy value superseded by the correction note above.

**Why NS speedup halved:** `head.weight` (131072×512) has a unique shape; in the batched
impl it forms its own singleton group that cannot be stacked. Its NS chain alone accounts
for most of the extra 19.8 ms. The 4 original stacked groups (512×512, 128×512, 768×512,
512×768) are unchanged; the step speedup ratio is therefore preserved.

**KAS head caveat (Yasir #856, #1059):** The perfkit model uses a dense linear head (131072×512).
KAS V2 uses a folded `tok_u` projection (131072×64); for d=512 the KAS head NS cost is ≈ **3.3%**
of the dense head measured here (3.3% / 2.3% / 1.0% at d = 512 / 1024 / 4096 per flops() formula;
see #856 comment and #1059 pin_1b rows I2). The numbers above are worst-case for the dense head.

### Reading

- With the loop impl, NS orthogonalization is **30.2% of total step time** and **94.3% of
  all Muon time** - the dominant optimizer cost by a large margin.
- The loop runs **299 NS chains/step**: 296 from `blocks.*` (attn + all experts), plus
  `tok.proj.weight`, `pos.weight`, and `head.weight`. SDPA at 73 ms is the next-largest
  single region (12% of step).
- The batched impl groups those 299 matrices into **7 shape classes** (4 original stacked
  groups + 3 new singletons) and runs one bmm NS chain per class - **7 chains vs 299**,
  a 4.7x NS speedup.
- The batched impl cuts the full step from ~600 ms to ~452 ms (**1.33x speedup**) with no
  model or numeric change. `opt:opt.muon` drops from 196 ms to 48 ms; fwd and bwd unchanged.
- GPU utilisation rises from 78-88% (loop, clean) to 100% (batched, clean).
- **This is a free switch:** `optim.muon_impl=batched` with no model or checkpoint change.

### Reproduce

```bash
# Smoke (3 steps): the job script jobs/job_muon_ns.py, run with a GPU argument and --smoke

# Full run (20 steps, 2 seeds, B8T2048 only): the same script, run with a GPU argument and --batch B8T2048
```


## TSAI A/B: `dryrun2-sdpa-1234` beside eager `dryrun2-1234` (class #805, 28 Nov)

The full-trainer A/B behind a possible main-run SDPA default. Run `dryrun2-sdpa-1234` (`dryrun2_sdpa.yaml`, `model.attn_impl: sdpa`, seed 1234; config landed in class [#804](https://github.com/theschoolofai/era-v5-lab/pull/804), merge `a685a439`) beside the eager run `dryrun2-1234` (class [#720](https://github.com/theschoolofai/era-v5-lab/pull/720)): same staged inputs, same seed, same machine. Job requested in class [#805](https://github.com/theschoolofai/era-v5-lab/pull/805); every number below is TSAI's result post on that PR ([comment](https://github.com/theschoolofai/era-v5-lab/pull/805#issuecomment-7235066675)).

Run status: COMPLETED, exit 0. 1,221 of 1,221 steps. No NaN or inf. Finished inside the 90-minute limit.

| Metric | sdpa | eager | Source |
|---|---|---|---|
| GPU | not reported by TSAI | same machine (both arms) | TSAI #805 |
| Run SHA | not reported by TSAI | not reported by TSAI | TSAI #805 |
| Wall time | 3,610 s (60.2 min) | 4,788 s | TSAI #805 |
| Median tokens per second | 8,043 | 5,438 | TSAI #805 |
| Train cross-entropy, first step | 10.2706 | 10.2705 | TSAI #805 |
| Train cross-entropy, last step | 5.2248 | 5.2447 | TSAI #805 |
| Held-out bits per byte, step 0 | 2.1607 | 2.1607 | TSAI #805 |
| Held-out bits per byte, step 1,221 | 2.1013 | 2.0561 | TSAI #805 |
| Held-out bpb swing, after step 600 | 2.02–2.66 | 2.05–2.44 | TSAI #805 |
| Max grad norm | 26.87 | 26.87 | TSAI #805 |

- **Speed, as posted by TSAI:** sdpa is 1.33x faster in wall time and 1.48x faster in median tokens per second.
- **Quality: no claim.** Held-out bpb changes a lot from one evaluation to the next in both runs (sdpa 2.02–2.66, eager 2.05–2.44, after step 600); the 0.045 difference at the last step is inside that change, for one seed. The G5 "within noise" band for the main-run default decision is still open (job note in #805).
- **Other, as posted:** the final model hashes differ, as the job note said they would. Job outputs (`summary.json`, `metrics.jsonl`, `losses.txt`, `manifest.json`) are on the job machine.

Label: `dryrun2_sdpa.yaml` / seed 1234 / TSAI A/B #805 — end-to-end trainer wall and tokens/s (train steps + held-out evals + checkpointing in one job). Distinct from the cloud GPU `g5_speed_bench` step medians above (1.049x is the isolated-step number on synthetic data); do not put the two ratios side by side. The outside-step share of this wall (eval + checkpoint) is #869's fill, not this row's.

Command (the queued job command from #805; the eager arm #720 is the same command with `--config .../arms/dryrun2.yaml`, `--run-id dryrun2-1234`, `--out ./out/dryrun2-1234` — `teams/05-architecture/jobs/2026-11-22-dryrun2.md`):

```text
PYTHONPATH=teams/07-infrastructure python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/dryrun2_sdpa.yaml --runtime teams/05-architecture/configs/runtime.yaml --resolution ./inputs/resolution.yaml --tokenizer-release frozen-p1536 --tokenizer ./inputs/tokenizer_p1536.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --train-data ./inputs/train.jsonl --heldout-data ./inputs/heldout_v1.jsonl --heldout-sources ./inputs/heldout_v1_sources.jsonl --heldout-sha256 ./inputs/heldout_v1.sha256 --heldout-report ./inputs/heldout_report.json --device cuda --seed 1234 --run-id dryrun2-sdpa-1234 --checkpoint-store /shared/ckpt --checkpoint-interval-s 600 --checkpoint-at-start --expert-load-every 50 --out ./out/dryrun2-sdpa-1234
```

## Recommendation for the main run

1. `model.attn_impl: sdpa`, `run.compile: true`, step caches (always on), `run.micro_batch_size: 2` on the GPU class: about 2x the dry run 2 step on the GPU class, same model and data. Each changes the numeric trace except the caches, so it needs TSAI's agreement before the main run.
2. `model.norm_impl: fused` and `model.swiglu_impl: triton` matter only for eager runs; under compile inductor does the same fusion. Keep them for eager fallbacks or drop them.
3. grouped_mm: off. It needs SM90+ for a fused kernel in torch 2.14; on pre-SM90 cards (including the GPU class) it is slower. A Triton grouped GEMM for SM80/86 is the follow-up if the dense path's 8x expert FLOPs become the bottleneck.

## Reproduce

```
# the job script, run with a GPU argument and:
--stage parts --smoke             # this smoke
--stage parts                     # full per-branch run
--stage all --merged <branch>     # merged run
```

Raw results (every run's summary, per-case JSON and logs, plus the bench and job scripts) are stored on the cloud volume `g6-g5-speed`; files are named `<run>__<branch>__...` for runs `20261123-201227` (smoke), `20261123-202419` (full per-branch run), `20261123-203952` (merged run, first pass), `20261123-220836` (merged run) and `20261124-104204` (SDPA on the current config).
