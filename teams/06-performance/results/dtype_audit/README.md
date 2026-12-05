# R4: bf16 dtype audit of the training step, with a profile per component

Board row R4 (TSAI): "bf16 dtype audit: list every fp32 island in the training step, with a profile per component".
This PR covers the training step (Shashank). The kernels (Sunil, from the Team 6 review PR) are in
[Kernels](#kernels-from-the-team-6-review-pr) below.

**What is audited.** The V5 step is fixed at the 5 Dec briefing, so the tool takes the model and the step as input.
Two steps are audited now:

- **V4.** The step of `jobs/run_v4_baseline_1b.py`:
  - V4 body in bf16 with no autocast.
  - KAS head (`kas_v2`, `ce_impl kas_v10`) in fp32.
  - `MasterAdamW` on fp32 master copies.
- **bench.** `perfkit/bench.py`'s own build and `train_step`:
  - `models/gpt.py`, `configs/base.yaml`.
  - fp32 weights with bf16 autocast.
  - `polar_muon_adamw`.

The same command runs on the V5 config once it exists (`--config` plus `key=value`).

## Tool

`perfkit/dtype_audit.py`:

- **`audit_step(model, step, optimizers=...)`** runs one step under a `TorchDispatchMode`. It records every aten op with these fields:
  - phase: forward, backward, or after_backward (the optimizer);
  - component: the module path, with layer indices folded to `*`;
  - output and input dtypes, and whether the op casts up or down;
  - calls and output elements.

  Islands, parameters, gradients and optimizer state:
  - An **fp32 island** is an op whose output is wider than the compute dtype (bf16). Views are not counted.
  - Parameter, gradient and optimizer-state dtypes are listed too.
- **Backward ops** go to the module whose forward created the autograd node. That is the node under
  `torch._C._current_autograd_node()`, found by walking back from each module's outputs to the nodes made after its
  forward began (autograd sequence number). Nodes made by a child module stay the child's.
- **`profile_step(model, step)`** runs one step under `torch.profiler` with a `record_function` label per component
  and phase:
  - On CUDA, each kernel goes to the innermost label on the thread that launched it (chrome-trace correlation id).
  - A kernel launched from a custom autograd Function's backward with no labelled op above it is reported as
    `node:<Function>Backward`.
  - On CPU it reports aten self time (smoke check only).
- **`jobs/run_dtype_audit.py --target bench|v4`** writes `<name>.json` and `<name>.md`. Both files hold the audit,
  the profile and the environment.

**CPU test:** `correctness/test_dtype_audit.py`, 7 tests. It checks these things:

- an fp32 RMS island is found in forward and backward of its module;
- bf16 linears are not islands;
- a parent's own op stays the parent's in backward;
- views are excluded;
- MuonAdamW state dtypes are listed (bf16 params give bf16 buffers);
- the bench step runs from a config (`G6_DTYPE_AUDIT_CONFIG`, default `configs/tiny_cpu.yaml`);
- the CPU profile covers the step;
- the CUDA attribution works on a hand-made trace.

```
$ cd teams/06-performance
$ PYTHONPATH=. python -m pytest correctness/test_dtype_audit.py -q -p no:cacheprovider
.......                                                                  [100%]
7 passed in 2.40s
```

(Same 7 passed in the GPU container: `tests.log`.)

## GPU run

The run used one cloud GPU (24 GB) with torch 2.14.1+cu130, triton 3.8.0, transformers 5.25.1 and Python 3.12.16.

Checkout:

- class main `5b6d7f77d2c9deeb9d1a13ad500bd56a052b3670`, plus the three files of this PR:
  - `perfkit/dtype_audit.py` `cb907244…`
  - `jobs/run_dtype_audit.py` `6fa5e78a…`
  - `correctness/test_dtype_audit.py` `5bdc1dd7…`

  These files are untracked in the checkout, which is why `git_dirty` is true in the JSON.
- V4 `The-School-of-AI/LLM` at `2c18402e6394de37b7d6b1a1655c7ca878ad377f`.
- fla at `d792da6dd544d28980205817b20535500c3f243e`.

```
PYTHONPATH=. python -m pytest correctness/test_dtype_audit.py -q -p no:cacheprovider
PYTHONPATH=. python jobs/run_dtype_audit.py --target v4 --out results/dtype_audit --name dtype_audit_v4_kas_v10 \
    model.ce_impl=kas_v10
PYTHONPATH=. python jobs/run_dtype_audit.py --target bench --config configs/base.yaml --out results/dtype_audit \
    --name dtype_audit_bench_base_bf16 data.source=synthetic run.device=cuda
```

Each step runs twice untimed first, then once under the audit and once under the profiler.

The V4 config is `configs/v4_baseline_1b.yaml` at its bring-up shape:

- hidden 1024, 8 layers (6 DeltaNet, 2 GSA) and an MTP block;
- batch 2, seq 2048;
- 215.5M parameters, of which 10.7M are the fp32 KAS head.

Paths in the copied files are repo-relative (the container paths were `/tmp/...`); no number changed.

**Environment note.** transformers 5.x installs the Hugging Face `kernels` package. Its import name clashes with
this folder's `kernels/` package, so `from fla... import` fails with `cannot import name 'Device' from 'kernels'`. The
run image does `pip uninstall -y kernels`. The V4 runner would need the same with a new transformers.

## V4 step: fp32 islands

Totals for one step:

| phase | ops | fp32 ops | fp32 out elements | share of out elements |
|---|---|---|---|---|
| forward | 2,176 | 197 | 165.4M | 2.4% |
| backward | 3,945 | 297 | 501.3M | 3.0% |
| optimizer (after backward) | 720 | 343 | 202.8M | 49.7% |

Per component, largest first. The full table and every op are in `dtype_audit_v4_kas_v10.md`.

| island | phase | where (V4 `2c18402e` / this folder) | fp32 out elements | intended? |
|---|---|---|---|---|
| **DeltaNet post-norm backward in PyTorch, fp32** | backward | `kernels/triton_deltanet_post_train.py`: `FusedDeltaNetPostFn.backward` (lines 123-169). The fp32 `rstd` (line 87) is saved, so `d_o = d_o_normed_w * rstd_4d - c * rstd_4d**3 * o_pre` and every product after it is fp32 at full `[B,T,H,D]` | 353.7M (90 `mul`, 30 `sum`, 6 each of `sub`, `pow`, `add_`), plus 0.8M of fla's own fp32 buffers | **no: candidate** |
| MasterAdamW | optimizer | `jobs/run_v4_baseline_1b.py` lines 81, 95: bf16 grads up to fp32 (336 casts), fp32 AdamW on the masters, copy down to bf16 (377) | 202.8M up + 204.8M down | yes (V4 design) |
| KAS head + loss | forward / backward | `models/v4_kas.py` lines 207, 218, 228 (`h.float()`); fp32 head params `W_out`, `beta`, `unigram`, `tok_u`, `tok_c` | 97.2M fwd / 89.7M bwd | yes (head fp32 by design; `kas_v10` cell table is bf16, line 260) |
| GSA indexer | forward | V4 `kernels/triton_indexer_streaming.py` lines 109-150: fp32 scores, variance and adaptive `k_t` (`floor`, `clamp`); no gradient | 46.6M (layers) + 16.8M (MTP) | yes (selection only) |
| GSA sparse attention backward | backward | fp32 accumulators (`zeros_like`, `empty_like`, an up-cast) in `TritonSparseAttnFnV2` backward | 33.6M (layers) + 16.8M (MTP) | yes (accumulation) |
| RMSNorm backward (Liger) | backward | fp32 partial `dW` buffers and their `sum` | 0.5M-1.9M per norm site | yes |
| rotary table | forward | `recurrence_model_1b_non_rev.py` lines 775, 793: `inv_freq`, `cos`, `sin` in fp32, cast at line 806 | 2.8M | yes (small) |
| MTP aux loss | forward | line 2265 (`total_aux_loss` fp32), `models/v4_kas.py` line 349 | scalars | yes |

Not islands in this step:

- **DeltaNet inputs.** `T17_DN_FLA_NATIVE_DTYPE` defaults to 1, so `q, k, v, g, beta` enter fla in bf16. The fp32
  path at lines 1102-1106 is off.
- **RMSNorm.** The forward uses the Triton kernel, so the fp32 fallback at line 735 does not run.

**Candidate.** `FusedDeltaNetPostFn` runs its forward in Triton but its backward in PyTorch. It is the only island
here that is neither intended nor small. Its profile row is `backward body.layers.*.attn_block.sublayer`: 37.4 ms,
10.0% of the step, which also holds the projections' own backward kernels. The options are:

- cast `rstd` to bf16 before the elementwise chain; or
- move the backward into Triton (like the forward), which would remove these launches.

Either one needs its own loss and gradient check. This PR does not change V4.

## V4 step: profile per component

One step took 374.3 ms of CUDA time: forward 65.4 ms, backward 261.7 ms, optimizer 47.2 ms. Every kernel was
attributed; there is no unlabelled row.

| phase | component | ms | share |
|---|---|---|---|
| backward | `node:_KASCEBackward` (KAS head `kas_v10`) | 55.0 | 14.7% |
| after_backward | `<outside>` (MasterAdamW) | 47.2 | 12.6% |
| backward | `body.layers.*.attn_block.sublayer` | 37.4 | 10.0% |
| backward | `body.layers.*.mlp_block` | 22.3 | 5.9% |
| backward | `body.layers.*.attn_block` | 22.1 | 5.9% |
| forward | `body.layers.*.attn_block.sublayer` | 18.5 | 4.9% |
| backward | `<root>` (KAS head, loss) | 15.9 | 4.3% |
| forward | `<root>` (KAS head, loss) | 13.2 | 3.5% |
| backward | `node:TritonSparseAttnFnV2Backward` | 9.7 | 2.6% |
| backward | `node:LigerRMSNormFunctionBackward` | 8.7 | 2.3% |
| backward | `node:ChunkGatedDeltaRuleFunctionBackward` (fla) | 7.7 | 2.1% |
| backward | `body.mtp_block.attn` | 7.2 | 1.9% |
| backward | `body.layers.*.{attn,mlp}_block.coeffs.phi_{pre,post}` | 4 x 5.1-5.2 | 4 x 1.4% |

The rest are rows under 1% each. The full table is in `dtype_audit_v4_kas_v10.md`.

## Bench step (`configs/base.yaml`, fp32 weights + bf16 autocast)

| phase | fp32 out elements | share | CUDA ms |
|---|---|---|---|
| forward | 1,205.1M | 29.2% | 53.0 |
| backward | 1,528.4M | 22.8% | 90.3 |
| optimizer | 280.9M | 16.7% | 28.8 |

Where the fp32 comes from:

- **The dense loss.** It is 90% of the forward fp32 and 87% of the backward fp32: `logits.float()` and
  `log_softmax` on `[B·T, V]`, 536.9M elements each.
  `<root>` is 108.7 ms, 63% of the step. This is the bench's dense cross-entropy, not the KAS head.
- **Eager attention.** Softmax in fp32 under autocast, 50.3M elements.
- **LayerNorm.** fp32 under autocast.
- **KE2 embedding.** fp32.
- **polar_muon_adamw.** It runs on fp32 weights, so its state is fp32.

The full table is in `dtype_audit_bench_base_bf16.md`.

## Muon state dtype (for the V5 step)

- **MuonAdamW** (`models/optim.py` lines 169, 173) creates `momentum_buffer` and `second_momentum_buffer` in the
  parameter's dtype. AdamW's `exp_avg` and `exp_avg_sq` are always fp32 (lines 152-153).
  - With fp32 weights, as in the bench, the buffers are fp32 (audited above).
  - With bf16 weights, Muon momentum would be bf16. The CPU test shows this.

  If the V5 step keeps bf16 weights and steps them with Muon, this is an island in reverse: momentum narrower than
  intended.
- **Team 10's review PR #3** (`v5/stage/transition.py`) found the same class of problem on the upcycle path. The
  routed experts' Muon `buf` was cast to the parameter dtype, which rounds fp32 momentum. Their fix keeps `buf`'s own
  dtype.

## Kernels (from the Team 6 review PR)

The kernel side of R4, by @jssunil (G6 Performance). Source: the Team 6 review of TSAI's V5 kernels,
[era-v5-review-team-06 PR #1](https://github.com/theschoolofai/era-v5-review-team-06/pull/1) at head `7896fa79`
(approved there by the G6 lead after a GPU rerun: 92 passed, 1 xfailed). File paths below are in that repository
(`v5/kernels/`). Dtypes are read from the code at that head. The error and time numbers are quoted from PR #1, where
they are measured: errors against float64 in its tests, times on one local GPU at test shapes (not the production
scale TSAI sets). "Training path" means bf16 inputs.

| kernel (file) | inputs | compute / accumulator | outputs and gradients | fp32 by design? | unintended precision loss |
|---|---|---|---|---|---|
| KAS head v10 (`kas_head/v10.py`), `cell_dtype=bf16` (default) | h, codec tables S^T, hc, u cast to bf16 | every `tl.dot` accumulates in fp32; lse, target logit, loss in fp32 | loss fp32. g, dS^T, dhc, du stored bf16; dh, dQ, dtok_c GEMMs in bf16 with fp32 accumulation; dunigram and dw (dbeta) fp32 end to end | yes: lse, loss, reductions | none found; gradients sit near bf16 error (gate 3e-2) |
| KAS head v10, `cell_dtype=fp32` / `fp64` | fp32 / fp64 | IEEE fp32 dots / fp64 everywhere | same, in fp32 / fp64 | reference and gradcheck paths, not for training | none |
| KAS stream (`kas_head/stream.py`, PyTorch) | h cast to `compute_dtype` (bf16) | the two [N, Vc] x d GEMMs in bf16, results `.float()`; running max, sum, target, dh, dunigram in fp32 | loss fp32; dh cast back to h's dtype; dW in W's dtype | yes: online-softmax state, gradient accumulators | none (the #1216 port converts the token count to the accumulator dtype) |
| Sparse attention v2 (`triton_sparse_attn_v2.py`) | q, k, v any dtype; mask fp32; indices int64 | all loads converted to fp32, elementwise products in fp32 (no `tl.dot`); lse fp32 | out fp32, cast to q's dtype; dq fp32, dk/dv in fp32 SPLIT_K workspaces, cast to k/v dtype | yes for accuracy, but it is the slow part | no accuracy loss. Cost: the kernel runs on fp32 units, not tensor cores: forward and backward 68.5 ms vs 3.3 ms for dense causal SDPA forward and backward at the test shape (T 4096, k_sel 64), forward kernel 4,732 register spills (one local GPU). A `tl.dot` bf16 forward is in PR #1's list for TSAI |
| MoE grouped GEMM (`triton_moe_grouped_gemm.py`) | a, b bf16 (or fp32) | `tl.dot` with an fp32 accumulator; fp32 inputs now `input_precision="ieee"` | c in a's dtype; dB in b's dtype (fp32 accumulator, cast on store) | yes: the accumulator | fixed in PR #1: fp32 inputs used to run TF32 (10-bit mantissa) without saying so; bf16 unchanged |
| Fused linear CE (`triton_cross_entropy.py`) | h, W bf16 | logits `h @ W^T` in bf16 (stored bf16); the CE kernel converts each row to fp32 for max, sum, softcap and loss | loss fp32; dlogits written in bf16; grad_input and grad_weight GEMMs in bf16, **grad_weight summed across chunks in bf16** | yes: per-row softmax and loss | **yes: grad_weight accumulated in bf16 across chunks.** dW error vs float64: 5.4e-3 in 1 chunk, 1.31e-2 in 64 chunks (N 4096; a strict xfail in PR #1). An fp32 accumulator gives about 4e-3 at any chunk count. Proposal for TSAI; no kernel change |
| Fused beta/gk projection (`triton_fused_proj.py`, backward `FusedBetaGkFn` in `fixed_kernels.py`) | x, W, optional bias bf16 (or fp32) | forward `tl.dot` with an fp32 accumulator, bias and sigmoid on the fp32 accumulator; fp32 inputs now IEEE | beta, gk in x's dtype. Backward: dpre in fp32, the dx and dW GEMMs in W's dtype, db summed in fp32 then cast | yes: accumulator and dpre | fixed in PR #1: fp32 inputs used to run TF32; bf16 unchanged |
| Fused MoE scatter (`FusedScatterFn` in `fixed_kernels.py`, PyTorch) | sorted expert outputs, routing weights | products and sum in the gradient's dtype (PyTorch's bf16 sum accumulates in fp32) | d_sorted in the outputs' dtype, d_w in the weights' dtype | n/a | none found |

**Summary.** In these kernels every fp32 island is by design (accumulators, softmax and loss state). The one
unintended precision loss is the fused CE grad_weight summed in bf16 across chunks. Two fp32-input paths (MoE GEMM,
beta/gk projection) ran TF32 without saying so; PR #1 makes them exact fp32. That changes only fp32 callers.

**Production callers passing fp32** (the G6 lead's follow-up on PR #1). No code in the review repo (`v5/model/` at
`7896fa79`) or in this repository's main (`43434d17`) calls `triton_grouped_gemm` or `fused_beta_gk_proj_triton`;
the only mention on main is a note in `models/v4_kas.py`. `fixed_kernels.install(M)` patches a model module that is
in neither repository, so the production V5 callers are in TSAI's tree. Whether they pass fp32 depends on how the V5
step holds its weights. With bf16 weights (as in the V4 step above) the inputs are bf16 and the TF32 / IEEE change does
not apply. With fp32 master weights under bf16 autocast (as in the bench step above), autocast does not convert the
inputs of a direct Triton call, so W reaches the kernel as fp32 and takes the exact-fp32 path: slower, not less
accurate. To settle after the 5 Dec briefing: run the tool above on the V5 step and read the dtypes of these two calls.

## Seen in passing, not part of R4

`audit.params` lists 41 bf16 parameters with no gradient after `backward()` in the V4 step:

- **DeltaNet `b_proj` and `gk_proj` (weights and biases, all 6 layers).** With CUDA, V4 computes `beta` and `gk`
  with `fused_beta_gk_proj_triton` (`recurrence_model_1b_non_rev.py` lines 1058-1061). That function
  (`kernels/triton_fused_proj.py` line 212) is a raw Triton launch with no autograd Function, so these projections
  get no gradient. Not investigated further; flagged for the V4/V5 owners.
- **GSA indexer `W_Iq`, `W_Ik`, `W_Iw` and `gate_bias`.** They feed top-k selection only.
- **`memory_ln`, `memory_gate_proj` and `lambda_r_raw`.** Not on this config's path.

## Files

All files are in `results/dtype_audit/`.

| file | what | sha256 |
|---|---|---|
| `dtype_audit_v4_kas_v10.json` | V4: audit (every op), params, optimizer state, profile, environment | `28aeea9332ef78b3f678229019f8545c40e51ce24009c0855ee5d5de156b8efd` |
| `dtype_audit_v4_kas_v10.md` | V4: tables | `f33979453140c9d80d37ca0702f18d6c5aea122af75a14e6f5f97a21a7674659` |
| `v4_kas_v10.log` | V4: run log | `94163cf0e332e30a8f4c31e86954febef727f7bca07d63213187b6791c7ac9a9` |
| `dtype_audit_bench_base_bf16.json` | bench: same | `6aa7d89c2518872e68cbcf5c3514145d85d555b2ea02799d0bb9bb9a8d58d45a` |
| `dtype_audit_bench_base_bf16.md` | bench: tables | `659b1c0742da751597155d9f922383dc269011e3a071016bb38de5bcfa9a8d15` |
| `bench_base_bf16.log` | bench: run log | `730a3b51a8f21f73351b98eed6839f51f3ccaede714304d8149f0fd627371e1e` |
| `tests.log` | CPU tests in the GPU container | `87952e933adb4390e3eb70d55dea08f7e430b260f9f382481936421fbd43378b` |
| `fla_import.log` | torch / triton / transformers versions, fla import | `6d51dfc2280385aeb8db78149ad84b6f4986045f7eb60e9c0d92f1216f31bed9` |
