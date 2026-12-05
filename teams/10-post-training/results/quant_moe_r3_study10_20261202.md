# Cross-Precision Quantized MoE RL Rollouts with Rollout Routing Replay (`W8A16` / `W4A16_g128` on `OLMoE-1B-7B`)

> **Scope:** Public-model method study (`allenai/OLMoE-1B-7B-0125-Instruct` at revision `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e` on MBPP), with no claim about the capstone model at the production scale TSAI sets. No MBPP item enters any lab data pool, chat template, or SFT/RL training set for the capstone model. Splits: MBPP `full` @ `4bb6404f`; the 24-prompt diagnostic uses the official `train` split only (`0` validation items, `0` test items), consistent with TSAI's 30 November ruling (`theschoolofai/era-v5-lab#1072`, condition (a): no MBPP test-split item in training). Note: this is a fixed-weight single-step Stage A diagnostic; multi-step RLVR convergence is tested separately in Stage B.

## 1. Question and Experimental Matrix

When serving quantized MoE rollout weights against a BF16 RL learner, how much train-infer mismatch (`K3`, trust-region outlier fraction `f_out`, top-8 routing flips, and live one-batch parameter-gradient cosine) is eliminated by:
1. Keeping the 0.03% router gate weights (`mlp.gate`) in BF16 (`NoGate`),
2. Keeping both `self_attn` and `mlp.gate` in BF16 while 4-bit quantizing only MoE experts (`W4-ExpertsOnly`), and
3. Replaying rollout discrete top-8 expert indices during the learner forward (`R3-idx`, preserving differentiable 64-way FP32 router softmax)?

All 6 schemes ran on a single 24 GB cloud GPU with simulated symmetric per-channel `W8A16` and group-128 `W4A16_g128` fake quantization applied directly to the fused 3D expert tensors (`gate_up_proj`, `down_proj`) with bit-exact BF16 restoration verified between schemes. Two independent analysis replays from archived raw outputs produced byte-identical JSON (`a59911774483dd9e...`) and Markdown (`6c5dbc4d987fa6b9...`) summaries.

## 2. Main Results (`24 prompts x 8 draws`, Paired 10,000-Resample Bootstrap)

| Scheme | Replay Mode | Weight Comp | Pass Rate | Mixed Groups | K3 | `f_out` | `f_out` (`p<0.1`) | Top-1 Flip | Top-8 Flip | TIS rESS | `V_mask` Grad Cos | `D_tis` Grad Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16-Control` | Dynamic | 1.00x | 26.04% | 10 | 0.001155 | 1.18% | 16.42% | 18.13% | 48.42% | 0.9977 | 0.9069 | 1.0000 |
| `BF16-Control` | `R3-idx` | 1.00x | 26.04% | 10 | 0.000301 | 0.17% | 2.46% | 6.22% | 0.00% | 0.9994 | 1.0000 | 1.0000 |
| `BF16-Control` | `R3-idx+w` | 1.00x | 26.04% | 10 | 0.000248 | 0.09% | 1.32% | 0.00% | 0.00% | 0.9995 | - | - |
| `W8-All` | Dynamic | 1.94x | 25.52% | 11 | 0.003445 | 3.07% | 35.14% | 38.34% | 79.69% | 0.9942 | 0.8230 | 0.9662 |
| `W8-All` | `R3-idx` | 1.94x | 25.52% | 11 | 0.000864 | 0.84% | 11.77% | 26.27% | 0.00% | 0.9982 | 0.9538 | 1.0000 |
| `W8-All` | `R3-idx+w` | 1.94x | 25.52% | 11 | 0.000687 | 0.58% | 9.43% | 0.00% | 0.00% | 0.9986 | - | - |
| `W8-NoGate` | Dynamic | 1.94x | 27.08% | 11 | 0.002231 | 2.24% | 27.85% | 25.81% | 66.77% | 0.9958 | 0.8674 | 1.0000 |
| **`W8-NoGate`** | **`R3-idx`** | **1.94x** | **27.08%** | **11** | **0.000694** | **0.64%** | **9.90%** | **12.17%** | **0.00%** | **0.9986** | **0.9679** | **1.0000** |
| `W8-NoGate` | `R3-idx+w` | 1.94x | 27.08% | 11 | 0.000623 | 0.49% | 7.60% | 0.00% | 0.00% | 0.9988 | - | - |
| `W4-All` | Dynamic | 3.57x | 20.83% | 10 | 0.090904 | 17.26% | 84.33% | 95.49% | 100.00% | 0.9341 | 0.3926 | 0.7607 |
| `W4-All` | `R3-idx` | 3.57x | 20.83% | 10 | 0.080272 | 16.41% | 85.02% | 94.91% | 0.00% | 0.9398 | 0.4069 | 0.7661 |
| `W4-All` | `R3-idx+w` | 3.57x | 20.83% | 10 | 0.059429 | 15.28% | 83.84% | 0.00% | 0.00% | 0.9479 | - | - |
| `W4-NoGate` | Dynamic | 3.57x | 22.40% | 12 | 0.070220 | 15.75% | 82.28% | 84.49% | 99.99% | 0.9435 | 0.3824 | 0.7415 |
| `W4-NoGate` | `R3-idx` | 3.57x | 22.40% | 12 | 0.062217 | 15.05% | 80.61% | 80.51% | 0.00% | 0.9474 | 0.4117 | 0.7632 |
| `W4-NoGate` | `R3-idx+w` | 3.57x | 22.40% | 12 | 0.056437 | 14.60% | 81.32% | 0.00% | 0.00% | 0.9502 | - | - |
| `W4-ExpertsOnly` | Dynamic | 3.24x | 26.04% | 11 | 0.033286 | 12.29% | 77.95% | 68.85% | 99.05% | 0.9635 | 0.4865 | 0.8165 |
| `W4-ExpertsOnly` | `R3-idx` | 3.24x | 26.04% | 11 | 0.027942 | 11.49% | 77.54% | 62.88% | 0.00% | 0.9673 | 0.4896 | 0.8400 |
| `W4-ExpertsOnly` | `R3-idx+w` | 3.24x | 26.04% | 11 | 0.025597 | 11.09% | 75.26% | 0.00% | 0.00% | 0.9692 | - | - |

### Paired Contrasts (10,000 Prompt Bootstrap Resamples)

| Contrast | Mean | 95% CI |
|---|---:|---|
| `BF16-Control`: `R3-idx - Dynamic` (`f_out`) | -1.015 pp | [-1.180, -0.862] pp |
| `W8-All`: `R3-idx - Dynamic` (`f_out`) | -2.242 pp | [-2.562, -1.965] pp |
| `W8-NoGate`: `R3-idx - Dynamic` (`f_out`) | -1.599 pp | [-1.853, -1.364] pp |
| `W8-NoGate (R3-idx) - BF16 (Dynamic)` (`f_out`, post-hoc cross-scheme, different continuations) | -0.547 pp | [-0.695, -0.408] pp |
| `W8-NoGate (R3-idx) - BF16 (Dynamic)` (`K3`, post-hoc cross-scheme, different continuations) | -0.000461 | [-0.000577, -0.000349] |
| `W4-All`: `R3-idx - Dynamic` (`f_out`) | -0.846 pp | [-1.060, -0.627] pp |
| `W4-NoGate`: `R3-idx - Dynamic` (`f_out`) | -0.708 pp | [-0.955, -0.460] pp |
| `W4-ExpertsOnly`: `R3-idx - Dynamic` (`f_out`) | -0.796 pp | [-1.031, -0.548] pp |
| `W8-NoGate - BF16`: pass rate (computed once per rollout scheme) | +1.04 pp | [-2.08, +4.17] pp |
| `W4-All - BF16`: pass rate | -5.21 pp | [-12.50, +0.52] pp |
| `W4-ExpertsOnly - BF16`: pass rate | +0.00 pp | [-9.38, +8.33] pp |

## 3. Key Takeaways for Team 10 x Team 12

1. **`W8-NoGate + R3-idx` (modeled 1.94x weight-storage compression) reduces fixed-weight mismatch below unquantized `BF16-Dynamic`, while `BF16 + R3-idx` remains the lowest-mismatch ceiling.** Keeping the 0.03% `mlp.gate` weights in BF16 plus replaying rollout top-8 indices achieves `K3 = 0.000694` (post-hoc cross-scheme diff `-0.000461 [-0.000577, -0.000349]` vs `BF16-Dynamic` `0.001155`), `f_out = 0.64%` (`-0.547 pp [-0.695, -0.408]` vs `BF16-Dynamic` `1.18%`, and `-1.599 pp [-1.853, -1.364]` vs `W8-NoGate Dynamic`), and one-batch within-mode `V_mask` gradient cosine `0.9679` (vs `BF16-Dynamic`'s `0.9069`). `BF16 + R3-idx` remains lower (`K3 = 0.000301`, `f_out = 0.17%`). Rollout pass rate was `52/192` (`27.08%`) vs `50/192` (`26.04%`, `+1.04 pp [-2.08, +4.17]`). These are fixed-weight diagnostics, not multi-step RL convergence proof (tested separately in Stage B).
2. **Router preservation alone leaves large mismatch at W8 (`NoGate` without `R3-idx`).** Quantized expert residual cascades still drive `66.77%` top-8 routing flips, `2.24%` `f_out`, and `V_mask cos = 0.8674`. If `R3-idx` is unavailable on a serving backend, bounded TIS (`D_tis cos = 1.0000`) stays far closer to the unmasked gradient than hard `[0.8, 1.2]` masking (`V_mask` `cos = 0.8230` on `W8-All Dynamic`).
3. **Much larger residual mismatch at `W4A16_g128`: `R3` alone does not remove 4-bit divergence.** Keeping `self_attn + mlp.gate` in BF16 (`W4-ExpertsOnly`, modeled 3.24x weight-storage compression) matched `BF16`'s point-estimate rollout pass rate (`50/192 = 26.04%`, `0.00 pp [-9.38, +8.33]`, wide interval; `W4-All` was `20.83%`, `-5.21 pp [-12.50, +0.52]`) and lowered `K3` 2.7x (`0.0909 -> 0.0333`). Even with `R3-idx` (or `R3-idx+w`), however, residual mismatch stayed high (`f_out = 11.49%` / `11.09%`, `77.54%` low-probability outliers, `V_mask` gradient cosine `0.4896`). Note that `1.94x / 3.24x / 3.57x` are modeled weight-storage ratios (`s10_quant.py`), not measured resident VRAM or serving-speed gains.

## 4. Stage B: Multi-Step Quantized MoE RLVR (`32` Updates/Arm, `256 x 4` Held-Out MBPP)

To test whether Stage A's fixed-weight gains hold across live multi-step RLVR with trainable routers (`q_proj`/`v_proj` `lr=1.5e-5` + `mlp.gate.weight` `gate_lr=5e-6`, `16` rollout steps x `2` PPO epochs = `32` updates/arm, `dr_grpo + TIS(2.0)`, seed `1234`, `374` official train problems (0 validation items, 0 test items), `256 x 4 = 1,024` unfiltered `test`-split held-out draws, `torch 2.10.0+cu128`, `grouped_mm`, single 80 GB cloud GPU, `1,738.6 s` total), we trained four matched arms (`B0..B3`). Two independent local replays of `analyze_s10b.py` produced byte-identical `RESULTS_STUDY10_B.json` (`eaddd45902c0b45d...`) and `RESULTS_STUDY10_B.md` (`bf75588b06674398...`).

| Arm | Config | Updates | `pass@1` | `pass@4` | Held-Out Trunc | `no_function` | `mean_tok` | `H_mean` | Ep1 `K3` (16 steps) | Ep1 `f_out` | Ep1 Top-8 Flip (4 probed steps) | Ep2 `f_out` | Ep2 Clip | `g2/g1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | Unmodified | 0 | 21.97% | 35.94% | 92.38% | 14.06% | 188.2 | 0.2806 | - | - | - | - | - | - |
| `B0` | `BF16-Dynamic` | 32 | 25.88% | 42.58% | 99.32% | 10.94% | 191.7 | 0.2388 | 0.00092 | 0.81% | 40.44% | 2.94% | 2.48% | 0.604x |
| `B1` | `W8-All-Dynamic` | 32 | 25.98% | 40.62% | 93.85% | 4.88% | 189.7 | 0.2821 | 0.00286 | 2.81% | 80.28% | 4.43% | 2.82% | 0.592x |
| `B2` | `W8-NoGate-Dynamic` | 32 | 26.86% | **43.75%** | 91.70% | **3.52%** | 189.1 | 0.2289 | 0.00211 | 2.17% | 67.08% | 3.98% | 2.79% | 0.575x |
| **`B3`** | **`W8-NoGate + R3-idx`** | **32** | **28.12%** | 41.02% | **77.93%** | 4.20% | **182.0** | 0.2260 | **0.00062** | **0.60%** | **0.00%** | **2.78%** | **2.23%** | 0.606x |

### Stage B Paired Contrasts (`10,000` Problem Bootstrap Resamples, Seed `2911`)

| Contrast | `pass@1` Delta `[95% CI]` | `pass@4` Delta `[95% CI]` |
|---|---|---|
| `B0 - Base` | +3.91 pp [+1.17, +6.74] | +6.64 pp [+2.34, +10.94] |
| `B1 - Base` | +4.00 pp [+1.27, +6.93] | +4.69 pp [-0.39, +9.77] |
| `B2 - Base` | +4.88 pp [+1.95, +7.91] | **+7.81 pp [+2.73, +13.28]** |
| **`B3 - Base`** | **+6.15 pp [+2.93, +9.38]** | +5.08 pp [+0.39, +10.16] |
| `B3 - B0` (`W8-NoGate+R3` vs unquantized `BF16`) | +2.25 pp [-0.78, +5.37] | -1.56 pp [-5.86, +2.73] |
| `B3 - B1` (`W8-NoGate+R3` vs naive `W8-All`) | +2.15 pp [-0.59, +4.98] | +0.39 pp [-3.91, +4.69] |
| `B3 - B2` (`R3-idx` within `W8-NoGate`) | +1.27 pp [-1.46, +4.10] | -2.73 pp [-7.42, +1.95] |
| `B2 - B1` (`NoGate` without `R3-idx`) | +0.88 pp [-1.76, +3.61] | +3.12 pp [-1.56, +7.81] |

Key Stage B findings:
1. **Multi-step mechanism transfer confirmed:** Across all 32 updates, `B3 (W8-NoGate + R3-idx)` held lower mismatch and clipping than unquantized `B0 (BF16-Dynamic)` (`ep1 K3`: `0.00062` vs `0.00092`; `ep1 f_out`: `0.60%` vs `0.81%`; `ep2 f_out`: `2.78%` vs `2.94%`; `ep2 clip`: `2.23%` vs `2.48%`; `0.00%` top-8 flips on all 8 probed replayed epochs vs `40.44%/49.09%` in `B0` and `80.28%/81.29%` in `B1`).
2. **Quality and truncation behavior:** `B3` recorded the highest observed `pass@1` (`28.12%`, `+6.15 pp [+2.93, +9.38]` over base) and lowered held-out truncation to `77.93%` (vs `92.38%` base and `99.32%` in `B0`), while `B2` recorded the highest observed `pass@4` (`43.75%`, `+7.81 pp [+2.73, +13.28]` over base). `B1 (W8-All)` was the only arm whose `pass@4` gain over base did not clear zero (`+4.69 pp [-0.39, +9.77]`). Between-arm `pass@1` and `pass@4` intervals overlap zero on 1 seed / 32 updates, so these are observed leads rather than confirmatory quality separation.

## 5. Scope and Transfer Limits

- Simulated symmetric fake quantization (`W8A16` per-channel, `W4A16_g128`) in BF16 compute on public `OLMoE-1B-7B` (64 experts, top-8): Stage A covers 24 MBPP `train` prompts at fixed weights; Stage B covers 1 seed (`1234`), `32` updates, `256 x 4` MBPP `test` prompts (`0` test items in training, `#1072` compliant).
- Does not establish real serving INT8/FP8 kernels (vLLM/SGLang/TensorRT-LLM), resident-memory/throughput speedups (simulated BF16 backup cache uses `46.4 GiB` vs `22.0 GiB` for `B0`), multi-seed variance, or transfer to the 16-expert / shared-expert capstone MoE.

[Selected aggregate run logs](study10_run_evidence.json)

## Reproduce the aggregate analysis

**Not reproducible from this repository alone.** The aggregate reports and selected logs are public. The commands below require the retained study workspace, its analysis harness and the original inputs. Paths are relative to the named study workspace. The replay checks analysis of a recorded execution. It does not repeat model training.

Workspace `study10_quant_moe_r3`. Harness SHA-256 `6dd32860a9ad4f76007c122c1928193d015b4f51f90014380d70c06d2cdf0bad`.

```sh
python3 exec/analyze_s10.py --raw attempt1/raw --out replay_output
```

Expected `RESULTS_STUDY10.json` SHA-256: `a59911774483dd9e8a5ed067f370eb7928c5a13627df45866257ed55bc1a4e5e`. Input SHA-256 values:

```text
bbe733fb5856002a9b59f54a41f3a37bc2cae2e55b7419eb5f2f8fa6c34232bc  attempt1/raw/stage_a/stage_a.json
```

Workspace `study10_quant_moe_r3`. Harness SHA-256 `0477875d76a4602bd600ab3e904eee127a8e874a0dcd0d0765e5aba4efcb49f1`.

```sh
python3 exec/analyze_s10b.py --raw stage_b/raw --out replay_output
```

Expected `RESULTS_STUDY10_B.json` SHA-256: `eaddd45902c0b45dcd4e4228a2f6aadd8dc4c396de385c7ff55331bcef9d6302`. Input SHA-256 values:

```text
424aaee388fd2bc52ae56f330d1ec199122c8dc4a2b56f68662ec8bd09fecafd  stage_b/raw/B0/arm.json
6dbe2779db9e51299365225a4b3ac3e8a9ee3c8b7e11158ca66db48380d4865a  stage_b/raw/B0/config.json
2510a43b4009a3304081c69f617c437535c8c4645c78efdb1f53ec8a81cff493  stage_b/raw/B0/heldout.json
fc9651b04b47b64ec6c6e6ba88319df3286ccc7abf3f3b1978bc66393d029943  stage_b/raw/B0/steps.json
43bc817210b132507f878b722de270b5aad9fe4aaa2d638aeb6bc60933c5f436  stage_b/raw/B1/arm.json
16ec40612a1e2353f8fef2c3446e155615076bffd5cef901284cf6b768b8aebd  stage_b/raw/B1/config.json
a73a012da84e062dd1c530eacbb24809c5d122e047b4ffde64939a38d5009750  stage_b/raw/B1/heldout.json
79c97cefaeb0d9a96f1a3e1319c5ab5bce913bfcc2745806efd8a754272f66c4  stage_b/raw/B1/steps.json
fb85dbaaf2848e310b6b9def468aa02b69136b8ec1c7a51d0ed1cb170a702ee3  stage_b/raw/B2/arm.json
c10d8b024b72f5d277b9fe4d3b2b6bdd6b5182b623ad38d70adc71dc0126e301  stage_b/raw/B2/config.json
b82027bac5b9b32726a94e943102ca294f870af0468f412ba76e0ded4a01ebd1  stage_b/raw/B2/heldout.json
fb32eb6245243ddd15530d05406258a708a1c321c05e0fb574cd47d04a627b37  stage_b/raw/B2/steps.json
be5435d9ed27ab065a962ff2c59ca1a9d7efb2771b633fc2f59ae18792b1a977  stage_b/raw/B3/arm.json
3e2022538b5854e92098155c2bfb79e5163d9936488b6351c1533d645ea92883  stage_b/raw/B3/config.json
bdb5453eef0bea2dce0b1dd87b40974ec1f5f0399328e677112727fcfeb285ae  stage_b/raw/B3/heldout.json
0e17539e2c363c3ce44b4dc80bf52be29ff49d99391c538a9283f2cfccdf8ff5  stage_b/raw/B3/steps.json
6523376aa48e133ec419e21cc583d42286346d05088be1545212a35b422e8c7b  stage_b/raw/stage0/heldout.json
```

Stage B matches the saved final analyses in `stage_b/analyzed1` and `stage_b/analyzed2`. The earlier output in `stage_b/out` has a different digest (`94f368363894714b1a7694f4dc834c701ee8870e8551748d829a9bd241123f0f`).
