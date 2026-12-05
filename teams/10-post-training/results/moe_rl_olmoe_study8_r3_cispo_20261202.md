# 64-expert MoE RLVR stabilization: Rollout Routing Replay (R3), router training, widened GSPO, and decoupled CISPO (OLMoE-1B-7B, MBPP, 2 Dec 2026)

> **Scope:** Public-model method study (`allenai/OLMoE-1B-7B-0125-Instruct` on MBPP), with no claim about the capstone model at the production scale TSAI sets. No MBPP item enters any lab data pool, chat template, or SFT/RL training set for the capstone model. Splits: MBPP `full` @ `4bb6404f`; the 374-problem RL pool uses the official `train` split only (`0` validation items, `0` test items), and the 256 held-out problems are from the `test` split only, consistent with TSAI's 30 November ruling (`theschoolofai/era-v5-lab#1072`, condition (a): no MBPP test-split item in training).

Follows `moe_rl_olmoe_study7_20261201.md` (Study 7), testing five stabilization recipes over a 2x longer horizon (`16` rollout steps x `2` PPO epochs = `32` updates, `256 x 4 = 1,024` held-out MBPP draws) with unfrozen router weights (`mlp.gate.weight`, `16` tensors / `2,097,152` params) on one 80 GB CUDA GPU.

**Question.** On a real 64-expert, top-8 bf16 MoE (`OLMoE-1B-7B-0125-Instruct`, `norm_topk_prob=False`) running multi-epoch RLVR (`ppo_epochs = 2`):
1. How much of same-engine MoE mismatch (`K3`, `f_out` outside `[0.8, 1.2]`) is eliminated by replaying only discrete top-8 rollout expert indices (`R3-idx`, keeping full 64-way FP32 router softmax differentiable) vs also freezing rollout weights (`R3-idx+w`)?
2. Does Rollout Routing Replay with trainable routers (`A2 R3-UR`) improve held-out `pass@1` and `pass@4` over dynamic routing with trainable routers (`A1 D-UR`), frozen-router `dr_grpo + TIS` (`A0 D-FR`), widened-clip GSPO (`A3 GSPO-W`, `clip_eps = 1e-2`), and decoupled `CISPO-CH` (`A4`, `[0.80, 1.28]`)?

**Answer.** Five preregistered results from Stage 0c and all five completed arms (`A0..A4`):
1. **Stage 0c causal decomposition (`R3-idx` slashes `f_out` by `11.9x` without freezing router weights).** On `36,475` real completion tokens at fixed weights, `R3-idx` reduced **`f_out` by `91.6%` (`1.077% -> 0.090%`, matching dense 0.5B's `0.06-0.09%` floor)** and **`K3` by `74.8%` (`0.001065 -> 0.000268`, `3.97x` drop)** at `+3.3%` decode capture overhead (`12.38s` vs `11.99s` on a timed decode workload on an 80 GB CUDA GPU; end-to-end training overhead is separate). Replaying recorded router mixture weights at fixed parameters (`R3-idx+w`, distinct from freezing trainable gate parameters in `A0`) gave little further reduction (`K3 = 0.000233`, `f_out = 0.096%`), showing discrete top-8 expert flips (`42.40% -> 0.00%`) account for `~92%` of the fixed-weight outlier tail.
2. **Primary `pass@1` contrast (`A2 - A1`) was inconclusive; `A2 (R3-UR)` recorded the highest observed `pass@4` (`42.19%`) and lowest mismatch.** Four of five arms beat step-0 base `pass@1` (`22.66%`) with paired 95% CIs excluding zero (`A0` `26.86%`, `A1` `26.56%`, `A2` `26.17%`, `A3` `25.59%`). The preregistered primary `A2 - A1` contrast was inconclusive (`pass@1 -0.39 pp [-3.22, +2.44]`, `pass@4 +2.34 pp [-2.34, +7.03]`). Across the 8 probed training epochs (both epochs at steps 1, 5, 11, and 16), `A2 (R3-UR)` maintained `8.3x` lower epoch-1 `f_out` (`0.119%` vs `0.991%`), `0.00%` top-8 flips on the replayed path (enforced by index replay, not free-running routing), the lowest epoch-2 token clipping (`2.46%`), clean degeneracy status, higher entropy (`0.2349` vs `A1`'s `0.2141`), and `108/256` solved problems at `pass@4` (`42.19%`; `+4.69 pp [-0.39, +9.77]` over base `37.50%`, and `+5.08 pp [+0.39, +10.16]` over `A3 GSPO-W` on an exploratory, unadjusted paired problem interval; 1 seed, 16 steps, 2 epochs, 192-tok cap; observed lead, not a confirmatory winner claim).
3. **Unfreezing `mlp.gate.weight` at `1/3` LR (`5e-6`) cleared the training-side degeneracy trigger.** Frozen-router `A0 (D-FR)` matched `pass@1` (`26.86%`) and stayed below the `95%` held-out truncation threshold (`92.38%`), but its final training truncation reached `97.66%` (`DEGENERATE_LENGTH_OR_ENTROPY` flag) while held-out `pass@4` stayed near base (`38.28%`, `+0.78 pp`). Unfrozen-router `A1` and `A2` cleared the degeneracy flag cleanly (`pass@4` `39.84%` and `42.19%`).
4. **Decoupled `CISPO-CH` (`A4`, `[0.80, 1.28]`) tripped the length-degeneracy guardrail (`96.48%` held-out truncated, `g2/g1 = 1.016x`).** `A4` had `pass@1 +1.46 pp [-2.05, +4.88]` and `pass@4 -1.17 pp [-5.86, +3.52]` vs base (and both `A4 - A1` CIs include zero), while tripping `DEGENERATE_LENGTH_OR_ENTROPY` (`191.0/192` mean tokens). Epoch-2 gradient norm stayed at **`1.016x`** of epoch 1 (`0.501 -> 0.509`, vs `0.575x-0.628x` in `A0..A2`), with the largest last-epoch gate bf16 delta (`157,834` vs `127,433` in `A1`) and highest epoch-2 mismatch (`f_out = 4.021%`, `top8_flip = 53.98%`). Because clipping rules, bounds, and gradient formulations all differ between `A4` and `A1`, this run scopes `A4`'s failure to its length guardrail without isolating nonzero clipped-token gradients as the sole cause.
5. **Widened `GSPO-W` (`A3`, `clip_eps = 1e-2`) compresses length (`72.36%` trunc) while clipping `51.4%` of sequences and trailing `A2` on exploratory `pass@4`.** Even `25x` wider than the GSPO paper (`4e-4 -> 1e-2`), epoch-2 sequence-ratio drift (`0.0159`) still triggered `51.44%` sequence clipping (`g2/g1 = 0.326x`; note `A3` reports sequence clipping whereas `A0..A2` and `A4` report token clipping) and held-out `pass@4` was `37.11%` (`-5.08 pp [-10.16, -0.39]` vs `A2`, exploratory).

## Setup

| Item | Value |
|---|---|
| Model | `allenai/OLMoE-1B-7B-0125-Instruct` @ `b89a7c4b` (Apache-2.0, 64 experts, top-8, 16 layers, `norm_topk_prob=False`, bf16, `grouped_mm`, `use_cache=True`) |
| Trainable parameters | `q_proj` + `v_proj` (`134,217,728` params, `lr = 1.5e-5`, fp32 masters); in `A1..A4`, all `16` `mlp.gate.weight` tensors (`2,097,152` params, `gate_lr = 5e-6`, fp32 masters). `A0` keeps all `16` router tensors frozen and checksum-verified unchanged |
| Data | MBPP `full` @ `4bb6404f` (CC-BY-4.0). RL pool: `374` official `train`-split problems. Held-out: `256` official `test`-split problems, unfiltered, `4` draws each (`1,024` rows/arm) |
| Settings | `seed = 1234`, `16` rollout steps x `2` PPO epochs (`32` updates), `16` prompts x `8` draws (`128` rollouts/step), `max_new = 192`, `temperature = 1.0`, `top_k = 0`, `top_p = 1.0`, no `repetition_penalty`, AdamW, `grad_clip = 1.0`, no KL term, function-only MBPP extractor (`630/630` refs `pass3`, `0` stub reward) |
| Arms | `A0` (`D-FR`: `dr_grpo+TIS(2.0)`, dynamic, frozen router); `A1` (`D-UR`: `dr_grpo+TIS(2.0)`, dynamic, trainable router); `A2` (`R3-UR`: `dr_grpo+TIS(2.0)` + `R3-idx`, trainable router); `A3` (`GSPO-W`: `gspo`, `clip_eps=1e-2`, dynamic, trainable router); `A4` (`CISPO-CH`: decoupled `TIS * sg(clip(r, 0.80, 1.28))`, dynamic, trainable router) |
| Hardware | One 80 GB CUDA GPU (peak reserved `21.60-21.94` GiB across all 5 arms, `868-892` s/arm) |

## Stage 0c: Fixed-Weight Ordered Routing Decomposition (`36,475` Completion Tokens)

Decode capture timing (`16` rows x `192` new tokens, 3 repeats on one 80 GB CUDA GPU, `same_sequences = true`): native `[11.994, 11.975, 12.001]` s (mean `11.990` s); `lp_only` `[12.079, 12.047, 12.112]` s (`1.007x`); full `R3` capture `[12.352, 12.366, 12.426]` s (**`1.033x`**).

| Routing mode | `K3` | `K3` ratio | Mean abs | Outside `[0.8, 1.2]` | Top-1 flip (any layer) | Top-8 set flip (any layer) | Mass shift |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dynamic` | `0.0010651` | `1.000` | `0.013309` | `1.077%` | `15.317%` | `42.404%` | `0.006070` |
| **`R3-idx`** | **`0.0002680`** | **`0.252`** | `0.007060` | **`0.090%`** | `5.080%` | **`0.000%`** | `0.001658` |
| `R3-idx+w` | `0.0002331` | `0.219` | `0.006325` | `0.096%` | `0.000%` | `0.000%` | `0.000000` |

## Training Arms (`A0..A4`, `16` Steps x `2` Epochs)

### Held-Out Quality (`256 x 4 = 1,024` Draws; `256` Independent Problems) and Training Telemetry

Note: `top8_flip` is probed on 8 epochs (both epochs at steps 1, 5, 11, 16); `Gate bf16 delta` is the last-epoch changed-entry record (not cumulative); `Ep2 clip%` is sequence clipping for `A3` (`gspo`) and token clipping for `A0..A2` and `A4`; `A0`'s degeneracy flag was triggered by final *training* truncation (`97.66%`), while held-out truncation stayed `92.38%`.

| Arm | Pass@1 | Pass@4 | Mean tok | Truncated | `no_function` | `H_mean` | Ep1 `K3` / `f_out` | Ep2 `f_out` / `top8_flip` | Ep2 `grad` (`g2/g1`) | Ep2 `clip%` | Last-ep gate `bf16` delta | Degeneracy |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|
| Step 0 | `22.66%` | `37.50%` | `188.1` | `91.50%` | `12.01%` | `0.2791` | N/A | N/A | N/A | N/A | `0` | N/A |
| `A0 D-FR` | `26.86%` | `38.28%` | `187.9` | `92.38%` | `7.71%` | `0.2460` | `0.00110` / `0.974%` | `3.471%` / `51.29%` | `0.279` (`0.628x`) | `2.82%` | `0` | `DEGENERATE_LENGTH_OR_ENTROPY` |
| `A1 D-UR` | `26.56%` | `39.84%` | `186.9` | `88.48%` | `6.54%` | `0.2141` | `0.00101` / `0.991%` | `3.397%` / `52.84%` | `0.299` (`0.589x`) | `2.84%` | `127,433` | Clean |
| **`A2 R3-UR`** | `26.17%` | **`42.19%`** | `185.8` | `85.35%` | `12.60%` | `0.2349` | **`0.00025` / `0.119%`** | **`2.794%` / `0.00%`** | `0.276` (`0.575x`) | **`2.46%`** | `132,193` | Clean |
| `A3 GSPO-W` | `25.59%` | `37.11%` | **`176.7`** | **`72.36%`** | **`6.15%`** | `0.2425` | `0.00097` / `0.940%` | `3.210%` / `52.28%` | `0.359` (`0.326x`) | `51.44%` | `127,795` | Clean |
| `A4 CISPO-CH` | `24.12%` | `36.33%` | `191.0` | `96.48%` | `4.10%` | `0.2743` | `0.00134` / `1.249%` | `4.021%` / `53.98%` | **`0.509` (`1.016x`)** | `3.31%` | **`157,834`** | `DEGENERATE_LENGTH_OR_ENTROPY` |

### Paired Bootstrap Contrasts (Percentage Points, 95% CIs, 10,000 Problem Resamples)

| Contrast | Pass@1 pp `[95% CI]` | Pass@4 pp `[95% CI]` |
|---|---:|---:|
| `A0 - step0` | `+4.20 [+1.17, +7.32]` | `+0.78 [-4.30, +5.86]` |
| `A1 - step0` | `+3.91 [+0.98, +6.93]` | `+2.34 [-2.74, +7.81]` |
| `A2 - step0` | `+3.52 [+0.59, +6.64]` | `+4.69 [-0.39, +9.77]` |
| `A3 - step0` | `+2.93 [+0.10, +5.86]` | `-0.39 [-5.47, +4.69]` |
| `A4 - step0` | `+1.46 [-2.05, +4.88]` | `-1.17 [-5.86, +3.52]` |
| `A1 - A0` | `-0.29 [-2.73, +2.15]` | `+1.56 [-3.12, +6.25]` |
| `A2 - A1` (primary) | `-0.39 [-3.22, +2.44]` | `+2.34 [-2.34, +7.03]` |
| **`A3 - A2`** | `-0.59 [-3.32, +2.15]` | **`-5.08 [-10.16, -0.39]`** |
| `A4 - A1` | `-2.44 [-5.27, +0.29]` | `-3.52 [-7.81, +0.78]` |
| `A4 - A3` | `-1.46 [-4.59, +1.76]` | `-0.78 [-5.86, +3.91]` |

## What Follows for Lab 6 / DR2 Capstone Post-Training

1. **Prioritize `dr_grpo + TIS (2.0)` + `R3-idx` (index-only Rollout Routing Replay with differentiable FP32 router softmax) + low-LR trainable router (`gate_lr = lr / 3`)** as G10's primary candidate MoE RLVR recipe for multi-seed follow-up. `R3-idx` eliminates `91.6%` of same-engine outlier tokens at `+3.3%` decode capture overhead, enforces `0.00%` top-8 flips on all 8 probed replayed epochs, and recorded the highest observed `pass@4` (`42.19%`) cleanly (primary `A2 - A1` `pass@1` was inconclusive on 1 seed / 16 steps).
2. **Do not adopt `CISPO-CH` as a default for multi-epoch MoE RLVR (`ppo_epochs >= 2`) without length-guardrail mitigation.** In this 1-seed run, `A4` held `g2/g1` at `1.016x`, had the largest last-epoch gate delta (`157,834`), and tripped the length guardrail at `96.48%` held-out truncation.
3. **Treat `GSPO-W` (`clip_eps = 1e-2`) as a length-compression lever rather than a general MoE exploration default:** sequence clipping stays above `50%` on epoch 2 and exploratory `pass@4` trailed `A2 (R3-UR)` by `5.08 pp [-10.16, -0.39]`.

## Not Measured / Does Not Transfer

- One training seed (`1234`), `16` rollout steps (`32` updates), `q_proj`/`v_proj` + `mlp.gate.weight` AdamW on public `OLMoE-1B-7B` (`64` experts, top-8, `norm_topk_prob=False`), MBPP `192`-token cap, single-engine `grouped_mm`.
- Does not measure multi-seed variance, cross-precision quantized rollouts (`W8A16` / `W4A16`, tested next in Study 10), served vLLM/G5 samplers, Hybrid Muon, or the capstone model at the production scale TSAI sets.

## Reproduce

Study harness code and per-run archives live outside this repository. Three independent runs of `analyze_s8.py` on the finalized Attempt 7 raw receipts produced byte-identical outputs, all 27 CPU unit tests passed, and the 25-file `research_gate.py` seal verified `OK` before and after execution.

| Record | SHA-256 |
|---|---|
| Preregistration (`PREREG_STUDY8.md`) | `c15d93f34cfc8c58c8fb7cb6c9fa778453b6a5dcd8c3c738bceb35db5d69dd49` |
| Research contract (`contract.json`) | `7c41c1e5b36eb8938d1787ba89d466755f703a4a23c8e456fec02755461e602d` |
| Study aggregate (`RESULTS_STUDY8.json`, 3x byte-identical) | `23bf3e68be45d3d8dbf15d95f608452357d627347bc31043779cfdf0031385a9` |
| Study report (`RESULTS_STUDY8.md`, 3x byte-identical) | `7709484e1fb366817270995041dc7c7c4ff8ded4ad5f6a13d726acaa56630c2f` |

[Selected aggregate run logs](study8_run_evidence.json)

## Reproduce the aggregate analysis

**Not reproducible from this repository alone.** The aggregate reports and selected logs are public. The commands below require the retained study workspace, its analysis harness and the original inputs. Paths are relative to the named study workspace. The replay checks analysis of a recorded execution. It does not repeat model training.

The capture timing and training arms came from the same 80 GB GPU class in attempt 7. The run did not record a complete parameter-by-parameter census of missing and zero gradients under replay.

Workspace `study8_moe_frontier`. Harness SHA-256 `0a1e4b3306dada90e14385adee7c030be4d184c51f4e79838890b09b919f89d4`.

```sh
python3 exec/analyze_s8.py --raw attempt7/raw --out replay_output
```

Expected `RESULTS_STUDY8.json` SHA-256: `23bf3e68be45d3d8dbf15d95f608452357d627347bc31043779cfdf0031385a9`. Input SHA-256 values:

```text
181909d7b9fc71f4f9a2e2f911826c9385c2610e64a080ab75ecfcf0e4eed7b1  attempt7/raw/A0/arm.json
71daa76320f23a03ab5bf9c820c443ff39649f1d51e35950d7ca0d0d84e4f29d  attempt7/raw/A0/config.json
800b8e5320654e1137a3f6fcd131286dfb52d1e7357e45f0328f1fc4a30aa27e  attempt7/raw/A0/done.json
9a8e5e47bc7e300a86eced155b6cc87869536a154f55e2dbf49180e649530012  attempt7/raw/A0/heldout.json
d7737d4f952457b9bc792503a0605f496f503943f061f62ffbcce5fb11388238  attempt7/raw/A0/steps.json
f15e24435abd80fd74def0e1eabf83c41edb09ce4a7db99fb6aa8fb44c299d2f  attempt7/raw/A1/arm.json
d91e320b2ca3c68a118e7fb26aa9f46a23d2815e5511a21b5b6e4503ba5904b9  attempt7/raw/A1/config.json
5950f9ce1f314e9c1b210a616415ff97a282c78610be90932fe80e59e2905766  attempt7/raw/A1/done.json
27c988637b9e51b6da11b8f38fdb1c9f3324cf2318401d2c77ed0630bf49b72c  attempt7/raw/A1/heldout.json
428b91369f6d8bc27b7ad03e76f0aeace9b320a2f74d26e4882cd5bac56e5fbf  attempt7/raw/A1/steps.json
c6c331097e33e5328e7ceeb7f554b2a36d4ef1c81f6a670af7beb4ffeb8e47b6  attempt7/raw/A2/arm.json
f061060b2b03b529ed4d5863e6decf80d2e9b785d67b2cae585c32fb550462d5  attempt7/raw/A2/config.json
4e716cae49ff737f810220d6286a44248cd910d1db84452f037163b8e5d5f2df  attempt7/raw/A2/done.json
50cd46ff2c9da422263365dc0b3dcf04496a0b446e69b449ea2513767aef5124  attempt7/raw/A2/heldout.json
6fe95a83b4db7d2e9b59777ee60039b707680a18a999ff00f4aba19afb0a7f6e  attempt7/raw/A2/steps.json
5ff1d1879c4ea56a6377910e6a86886cd49f8cd7d39ece6f76c5e17522c528e7  attempt7/raw/A3/arm.json
d600bbb128ff9e69f7165f894dc0ec60ac0c13f9c51cf8cacbc1c4a3cce17c5f  attempt7/raw/A3/config.json
32b0bf283d9f0c0fe83ff3e389ac47152544edfdbf573c6c8deb272b3d1cd2b6  attempt7/raw/A3/done.json
b782f0206dbf898d4baad9d36f2dd8a2ae6858783ca9d2ba29e5aa6846427129  attempt7/raw/A3/heldout.json
0859af8b86100b57ff82610e099a4393f64b8b67bfcda41426853cae08eef125  attempt7/raw/A3/steps.json
4d2d041fe93917394a1be14afdfa7a686f456995313c1dd874cc6074df535b7c  attempt7/raw/A4/arm.json
d90e278fb5444adca11f6e4f2e1cfa37c8880129d59749ad618748624f7cd4ee  attempt7/raw/A4/config.json
e59ab94d57b8de4df36f339e485bf609fe1c6b31ee865c3a17f5e1d1520ad706  attempt7/raw/A4/done.json
11c79fbc123465ea4702c2065a6c22cb6754d70aa71cc9594242e847cde75e7a  attempt7/raw/A4/heldout.json
4220d32992a7f25a3f77c5c1fbe7ac5ef983eb5f26902acbeaba77de0caa6d0b  attempt7/raw/A4/steps.json
71daa76320f23a03ab5bf9c820c443ff39649f1d51e35950d7ca0d0d84e4f29d  attempt7/raw/stage0/config.json
e88c1645d5795a62be03b9cd713668623fbb865858cd55ad5a1851e1a3acbaa4  attempt7/raw/stage0/done.json
95ab7d22572fbc91a4a716ebacc08e584937970aff116af3ccb4f81091d27652  attempt7/raw/stage0/heldout.json
ae8087f301554ea700f2cff5fb2eed5aacbf947772a674045dde6f1d92565bea  attempt7/raw/stage0/stage0c.json
```
