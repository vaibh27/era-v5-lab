# Study 11: Cross-Architecture MoE Quantized Rollout and R3-idx Transfer (14.3B Shared-Expert and 30.5B 128-Expert)

> **Scope and benchmark notice (TSAI #1072):** Public-model architectural transfer diagnostic on `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`ec052fda178e`) and `Qwen/Qwen3-30B-A3B` (`ad44e777bcd1`) using MBPP revision `4bb6404f`, 24 pinned `train`-split prompts x 8 draws (192 rollouts per scheme, seed 1234, cohort SHA-256 `0d1cbd5c2fb4016c`, 0 MBPP test items). The measurements apply to these public models. Capstone model quality remains unmeasured. No MBPP data or public-model generations enter any capstone dataset, training mix, or model checkpoint.

## 1. Motivation and Capstone Relevance

Team 5's real `dryrun2-1234` capstone MoE checkpoint uses `num_shared = 1` (an always-active shared expert alongside routed experts), whereas our earlier quantized-rollout diagnostics (Study 10) used `allenai/OLMoE-1B-7B-0125-Instruct` (7B, 16 layers, 64 routed experts, 0 shared experts). Study 11 tests two architectural questions directly relevant to the Team 10 x Team 12 quantized RL rollout contract:

1. **Shared-expert isolation (`11A`, `Qwen/Qwen1.5-MoE-A2.7B-Chat`, 14.32B params, 24 layers, 60 routed top-4 + 1 sigmoid-gated shared expert):** Does keeping `mlp.shared_expert` (plus its gate) in BF16 alongside `mlp.gate` materially improve off-policy mismatch (`K3`, `f_out`) and gradient alignment (`V_mask`, `D_tis`, shared-expert gradient cosine)?
2. **Scale and expert-granularity transfer (`11B`, `Qwen/Qwen3-30B-A3B`, 30.53B params, 48 layers, 128 routed experts top-8, `norm_topk_prob=True`):** Does unquantized routing-flip mismatch worsen with depth and expert count, does `W8-NoGate + R3-idx` still beat unquantized `BF16-Dynamic`, and does 30.5B scale make naive per-group 4-bit routed-expert quantization (`W4-RoutedOnly + R3-idx`) viable for RL?

## 2. Setup, Hardware, and Invariants

- **Hardware and stack:** One 141 GB CUDA GPU per model run (`torch 2.10.0+cu128`, `transformers 5.22.1`, native `torch.nn.functional.grouped_mm` verified on both models, offline container with `block_network=True`).
- **Cohort and sampling:** 24 MBPP `train` prompts x 8 draws (`max_new=192`, `temperature=1.0`, `top_p=1.0`, `top_k=0`, `micro_rows=4`, seed `1234`).
- **Quantization schemes:** Simulated symmetric fake quantization in BF16 storage/compute (`BF16`, `W8-All`, `W8-NoGate`, `W8-NoGate-NoShared`, `W4-All`, `W4-NoGate`, `W4-NoGate-NoShared`, `W4-RoutedOnly` where `W4` uses `group_size=128`). On `11B` (0 shared experts), `*-NoGate-NoShared` is an identical-target alias of `*-NoGate`.
- **Hard invariants passed on all 16 scheme evaluations (8 per model):**
  - `restored_exact == True` (bit-exact BF16 weight restoration between schemes).
  - `top_k_set_flip == 0.00%` under both `R3-idx` and `R3-idx+w`.
  - `raw_mass_shift == 0.00000` under `R3-idx+w`.
  - 3x independent analyzer replays byte-identical (`11A`: JSON `0d0bcbaa6f5685b5`, MD `283d4e955a3d9913`; `11B`: JSON `82791732556e5eac`, MD `cf41fc6afd059476`).

## 3. Cross-Scale Summary (7B -> 14.3B Shared-Expert -> 30.5B 128-Expert)

All paired differences are prompt-paired bootstrap means and 95% CIs across the 24 prompts (10,000 resamples, seed `2911`).

| Architecture | Depth / Experts / Shared | `BF16-Dynamic` Top-k Flip % | `BF16-Dynamic` `K3` / `f_out` / `V_mask cos` | Recommended `W8 + R3-idx` Scheme (Est. Comp) | `W8 + R3-idx` `K3` / `f_out` / `V_mask cos` / `D_tis cos` | Paired `Delta f_out` vs `BF16-Dynamic` (95% CI) |
|---|---|---:|---:|---|---:|---:|
| `OLMoE-1B-7B` (Study 10A) | 16L / 64E (k=8) / 0 | 48.4% | 0.001155 / 1.18% / 0.9069 | `W8-NoGate + R3-idx` (1.94x) | 0.000694 / 0.64% / 0.9679 / 1.0000 | -0.547 pp [-0.695, -0.408] |
| `Qwen1.5-MoE-A2.7B` (Study 11A) | 24L / 60E (k=4) / 1 | 84.29% | 0.007830 / 5.61% / 0.7759 | `W8-NoGate-NoShared + R3-idx` (1.814x) | 0.003692 / 3.59% / 0.8770 / 1.0000 | -2.088 pp [-2.473, -1.706] |
| `Qwen3-30B-A3B` (Study 11B) | 48L / 128E (k=8) / 0 | 97.76% | 0.001598 / 1.77% / 0.7887 | `W8-NoGate + R3-idx` (1.956x) | 0.000762 / 0.93% / 0.9332 / 1.0000 | -0.878 pp [-1.117, -0.647] |

## 4. Study 11A Results: `Qwen/Qwen1.5-MoE-A2.7B-Chat` (14.32B, 60 Routed + 1 Shared Expert)

| Scheme | Est. Comp | Replay | Reward % | `K3` | `f_out` % | `p<0.1` Out % | Top-4 Flip % | `V_mask` cos | `D_tis` cos | Router `V / D` | Shared `V / D` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16` | 1.000x | Dynamic | 19.27 | 0.007830 | 5.61 | 52.38 | 84.29 | 0.7759 | 1.0000 | 0.6788 / 0.9037 | 0.7825 / 1.0000 |
| `BF16` | 1.000x | `R3-idx` | 19.27 | 0.001112 | 1.31 | 17.35 | 0.00 | 1.0000 | 1.0000 | 0.8905 / 0.9811 | 1.0000 / 1.0000 |
| `W8-All` | 1.915x | Dynamic | 22.92 | 0.018310 | 8.94 | 68.61 | 97.04 | 0.6853 | 1.0000 | 0.6020 / 0.8697 | 0.6997 / 1.0000 |
| `W8-All` | 1.915x | `R3-idx` | 22.92 | 0.006196 | 4.93 | 49.78 | 0.00 | 0.7445 | 1.0000 | 0.6574 / 0.9385 | 0.7751 / 1.0000 |
| `W8-NoGate` | 1.914x | Dynamic | 21.88 | 0.014276 | 8.02 | 63.00 | 94.02 | 0.6936 | 1.0000 | 0.5870 / 0.8849 | 0.7072 / 1.0000 |
| `W8-NoGate` | 1.914x | `R3-idx` | 21.88 | 0.004942 | 4.01 | 44.44 | 0.00 | 0.8519 | 1.0000 | 0.7417 / 0.9477 | 0.8686 / 1.0000 |
| `W8-NoGate-NoShared` | 1.814x | Dynamic | 22.40 | 0.013621 | 7.74 | 60.32 | 93.16 | 0.6838 | 1.0000 | 0.6169 / 0.8986 | 0.7015 / 1.0000 |
| **`W8-NoGate-NoShared`** | **1.814x** | **`R3-idx`** | **22.40** | **0.003692** | **3.59** | **38.19** | **0.00** | **0.8770** | **1.0000** | **0.7609 / 0.9392** | **0.9013 / 1.0000** |
| `W4-All` | 3.447x | `R3-idx` | 20.83 | 0.393709 | 27.29 | 93.29 | 0.00 | 0.1776 | 0.5597 | 0.1844 / 0.4863 | 0.1841 / 0.5894 |
| `W4-NoGate` | 3.445x | `R3-idx` | 27.08 | 0.319595 | 26.82 | 92.77 | 0.00 | 0.1999 | 0.5643 | 0.1799 / 0.4910 | 0.2319 / 0.5952 |
| `W4-NoGate-NoShared` | 3.000x | `R3-idx` | 26.04 | 0.290495 | 24.93 | 91.13 | 0.00 | 0.2074 | 0.6171 | 0.2056 / 0.5375 | 0.2004 / 0.6205 |
| `W4-RoutedOnly` | 2.823x | `R3-idx` | 28.65 | 0.149585 | 19.42 | 86.82 | 0.00 | 0.4024 | 0.7809 | 0.3028 / 0.6653 | 0.4126 / 0.7956 |

- **Preregistered Rule S11-1 (Confirmed):** Keeping the shared expert in BF16 (`W8-NoGate-NoShared + R3-idx` vs `W8-NoGate + R3-idx`) reduces token-weighted `K3` by an extra 25.3% (`0.004942 -> 0.003692`, prompt-paired `Delta K3 = -0.00119 [-0.00239, -0.00019]`), reduces `f_out` by `-0.463 pp [-0.798, -0.138]`, and lifts shared-expert gradient cosine `0.8686 -> 0.9013`, for a 0.10x weight-compression trade (`1.914x -> 1.814x`, 5.8% of parameters).

## 5. Study 11B Results: `Qwen/Qwen3-30B-A3B` (30.53B, 48 Layers, 128 Experts, `norm_topk_prob=True`)

| Scheme | Est. Comp | Replay | Reward % | Strict Pass3 % | `K3` | `f_out` % | `p<0.1` Out % | Top-8 Flip % | `V_mask` cos | `D_tis` cos | Router `V / D` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16` | 1.000x | Dynamic | 68.23 | 64.06 | 0.001598 | 1.77 | 41.69 | 97.76 | 0.7887 | 1.0000 | 0.8178 / 0.9802 |
| `BF16` | 1.000x | `R3-idx` | 68.23 | 64.06 | 0.000450 | 0.60 | 26.48 | 0.00 | 0.9956 | 1.0000 | 0.9688 / 0.9959 |
| `W8-All` | 1.957x | Dynamic | 69.79 | 65.62 | 0.003128 | 2.85 | 59.95 | 99.99 | 0.7334 | 0.9953 | 0.7229 / 0.9637 |
| `W8-All` | 1.957x | `R3-idx` | 69.79 | 65.62 | 0.001050 | 1.23 | 38.24 | 0.00 | 0.8015 | 0.9945 | 0.7848 / 0.9624 |
| `W8-NoGate` | 1.956x | Dynamic | 69.79 | 65.62 | 0.002025 | 2.16 | 50.39 | 99.25 | 0.7888 | 0.9831 | 0.7885 / 0.9571 |
| **`W8-NoGate`** | **1.956x** | **`R3-idx`** | **69.79** | **65.62** | **0.000762** | **0.93** | **33.07** | **0.00** | **0.9332** | **1.0000** | **0.8894 / 0.9881** |
| `W4-All` | 3.664x | `R3-idx` | 57.29 | 53.12 | 0.059310 | 10.60 | 90.95 | 0.00 | 0.1956 | 0.5768 | 0.1703 / 0.5127 |
| `W4-NoGate` | 3.660x | `R3-idx` | 62.50 | 58.85 | 0.039058 | 8.61 | 87.08 | 0.00 | 0.2659 | 0.6646 | 0.2619 / 0.6548 |
| `W4-RoutedOnly` | 3.387x | `R3-idx` | 64.58 | 60.42 | 0.014827 | 6.13 | 74.08 | 0.00 | 0.3830 | 0.7723 | 0.3671 / 0.7357 |

- **Preregistered Rule S11-2 (Confirmed 3-for-3):** `W8-NoGate + R3-idx` (1.956x) beats unquantized `BF16-Dynamic` by 2.10x on `K3` (`Delta K3 = -0.00085 [-0.00120, -0.00054]`) and -47.5% on `f_out` (`Delta f_out = -0.878 pp [-1.117, -0.647]`), lifting `V_mask` gradient cosine `0.7887 -> 0.9332`. Router exclusion also helps independently (`W8-NoGate + R3-idx` vs `W8-All + R3-idx`: `Delta f_out = -0.297 pp [-0.478, -0.123]`, `V_mask cos 0.8015 -> 0.9332`).
- **Preregistered Rule S11-3 (Failed across all 3 scales):** Even at 30.5B with attention + router + norms in BF16 (`W4-RoutedOnly + R3-idx`), `f_out = 6.13%` (fails `<= 3.0%` gate) and `V_mask cos = 0.3830` (fails `>= 0.85` gate). Naive per-group symmetric RTN 4-bit quantization is not RL-safe even at 30.5B scale.

## 6. Transfer Limits

- Fixed-weight Stage A diagnostic (24 x 8 MBPP `train` prompts, single seed `1234`, no multi-step RLVR weight updates on 14.3B or 30.5B).
- Simulated symmetric fake quantization in BF16 storage/compute; estimated weight-byte compression ratios (`inventory.est_compression_ratio`) are reported rather than measured real serving INT8/FP8/INT4 kernel VRAM savings.
- Capstone transfer requires confirming on Team 5's trained checkpoint once multi-step quantized rollout kernels are integrated with Team 12.

[Selected aggregate run logs](study11_run_evidence.json)

## Reproduce the aggregate analysis

**Not reproducible from this repository alone.** The aggregate reports and selected logs are public. The commands below require the retained study workspace, its analysis harness and the original inputs. Paths are relative to the named study workspace. The replay checks analysis of a recorded execution. It does not repeat model training.

Workspace `study11_moe_transfer`. Harness SHA-256 `552580afc18fab1f1b2d75c36132913193fdaad296141a50ada093ab10debf85`.

```sh
python3 exec/analyze_s11.py --raw runs/q15_out/q15_stage_a_20261202 --out replay_output
```

Expected `RESULTS_STUDY11.json` SHA-256: `0d0bcbaa6f5685b577c408b30c9bccc77c503602075443ad7fcdf6639f4dec7a`. Input SHA-256 values:

```text
1b7673966be093eaaa6a436071a1df637e82a5a3e53857c606c43b679cb3f250  runs/q15_out/q15_stage_a_20261202/stage_a/stage_a.json
```

Workspace `study11_moe_transfer`. Harness SHA-256 `552580afc18fab1f1b2d75c36132913193fdaad296141a50ada093ab10debf85`.

```sh
python3 exec/analyze_s11.py --raw runs/q3_30b_out/q3_30b_stage_a_20261202 --out replay_output
```

Expected `RESULTS_STUDY11.json` SHA-256: `82791732556e5eacf6905e7520e779a38c9399fd184f244307b2fdff8d7f78c9`. Input SHA-256 values:

```text
7040752580ef6a9371e112639b14db9d2090827f23576e5b450ae76db821dcb0  runs/q3_30b_out/q3_30b_stage_a_20261202/stage_a/stage_a.json
```
