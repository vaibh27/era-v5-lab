# W8A16 for dryrun2-1234: the procedure, and the check against the bf16 export on minibench_v1

**Status: the W8A16 run itself needs GPU run** (a GPU of compute capability 8.0 or higher). The Instructor asked for the exact vLLM command, the model files and the check; TSAI runs it and posts the log in the PR. **Everything up to the int8 step was run and validated** on a 16 GB class GPU below that capability, where the quantized step is refused (see below).

Author: SomaKorada07 (Team 12, Quantization). Checkpoint: dry run 2 (`dryrun2-1234`, step 1,221).

## What is quantized
vLLM's `experts_int8`: weight-only int8 for the MoE **experts**, activations stay bf16/fp16 (W8A16 for the experts). The expert weights are quantized per output channel when the model is loaded, with **no calibration data**. Attention, the shared expert, the router, the embedding and the head stay in bf16. It is **not GPTQ**, and it quantizes the experts only. Why this route: the repo's W8A16 notebook (`rollout/rollout_vllm_w8a16.ipynb`) is for the dense Qwen2.5-Coder-1.5B and does not touch our checkpoint; GPTQ through `llm-compressor` needs the expert weights as separate linear layers, and the Granite export stores them as fused 3D tensors (I did not test whether `llm-compressor` handles them, so no GPTQ route is offered). On a 16 GB class GPU of compute capability below 8.0, vLLM refuses `experts_int8` ("Minimum capability: 80", checked on a free-tier GPU; vLLM loads and serves the same export in fp16 there).

## The model files
The Hugging Face folder made from the checkpoint (Granite MoE Shared), the same bytes on two machines (a laptop CPU and a free-tier GPU session):

| File | Bytes | sha256 |
|---|---|---|
| `model.safetensors` | 599,944,704 | `cb545b17793fd721eefc554afda20dc325e886a40dd54d87d353b6ab33c3b129` |
| `config.json` | 974 | `994ec70c333222c0458cd74241d649a940a29130db21438d23028b8a15987c85` |
| `generation_config.json` | 81 | `bebc41cc75ef5f8459421c8a19332b15bcea064c7df775e6ee08845fb5d4ec72` |
| `tokenizer_config.json` | 238 | `55fa5e3e34e26e7f5908b86d454859926aa2d10d1a3599b6a013eafc60384c9f` |
| `tokenizer.json` | 5,999,411 | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (the frozen p1536 tokenizer) |

```bash
# RUN = the dryrun2-1234 run folder: checkpoint.pt (sha256 03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac) and manifest.json (b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124)
python teams/12-quantization/scripts/export_hf.py --checkpoint RUN --out hf_export --tokenizer teams/03-tokenizer/release/tokenizer.json \
    --verify 8 --drop-router-bias --drop-head-bias
sha256sum hf_export/model.safetensors        # must be the value above
```
The export carries neither the head bias nor the logit softcap 15 (no vLLM architecture has them), and drops the router bias that Granite cannot hold (`A1 with router_bias zeroed: PASS` is the wiring check). The bf16 and the W8A16 run lack them alike, so the comparison isolates the quantization; it is not a comparison with the native model.

## Environment (the install line was run as written)
```bash
uv venv --python 3.12 venv-vllm
uv pip install --python venv-vllm/bin/python "vllm==0.33.0" "lm_eval==0.4.13" pyyaml tokenizers pyarrow huggingface_hub
```
Run with vllm 0.33.0, torch 2.14.0+cu130, CUDA 13.0, Python 3.12.3. `lm_eval`, `pyyaml`, `tokenizers` and `pyarrow` are what Team 9's `minibench_*` modules import. Stage Team 9's datasets once (MILU is gated: a Hugging Face read token of an account that accepted its terms):
```bash
HF_TOKEN=<token> python teams/12-quantization/scripts/stage_minibench_cache.py --yaml teams/09-evaluation/harness_lab/minibench_v1.yaml --cache <hub cache>
```

## The commands
Common arguments, as for `minibench_gguf.py`: `--model-config RUN/manifest.json --tokenizer hf_export/tokenizer.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --profile quick --cache <hub cache> --batch 4`. Run both on the same GPU.
```bash
# 1. the bf16 baseline
python teams/12-quantization/w8a16/minibench_vllm.py --model-dir hf_export --dtype bfloat16 --format vllm_bf16 --out out/vllm_bf16.json <common arguments>
# 2. W8A16 (experts int8): the exact vLLM setting is quantization="experts_int8", dtype bfloat16, max_model_len 2048, enforce_eager
python teams/12-quantization/w8a16/minibench_vllm.py --model-dir hf_export --dtype bfloat16 --quantization experts_int8 --format vllm_W8A16 --out out/vllm_W8A16.json <common arguments>
# 3. the check: Team 9's paired comparison (item by item, 95% intervals), same device so no --allow-device-change
python teams/09-evaluation/harness_lab/minibench_compare.py out/vllm_bf16.json out/vllm_W8A16.json > out/compare.json
```
The same engine settings as a server (not run): `vllm serve hf_export --dtype bfloat16 --quantization experts_int8 --max-model-len 2048 --enforce-eager --skip-tokenizer-init`. If step 2 fails to load or run, post the error text; no other route is provided (see above).

**What to post in the PR:** `vllm_bf16.json`, `vllm_W8A16.json`, `compare.json` and the last 30 lines of the console of each run. Do not paste a GPU name: vLLM's console and the GPU status tool print it; say "1 GPU, N GB" (the sidecars already record `hardware` that way).

## How to read the result
`compare.json` gives, per task, `gold_bpb_delta` (W8A16 minus bf16, bits per byte of the gold text, with a 95% interval over items), `accuracy_delta_points`, and `heldout_bpb_delta` per slice and overall. This checkpoint (1,221 steps) is at chance on the multiple-choice tasks, so the bits per byte of the gold text and the held-out bits per byte are the informative numbers; accuracy deltas are one or two items. **Noise floor, measured below:** the scoring path itself differs from Team 9's by at most 0.0022 bits per byte on a task and 0.00001 on the held-out text (fp16 against bf16, GPU against CPU), so only a W8A16 delta clearly above that is the quantization.

## What was validated, on a free-tier 16 GB class GPU (vLLM fp16, since that GPU has no bf16)
Team 9's scorer on the head-dropped bf16 GGUF of the same weights (CPU) against `minibench_vllm.py` on the same export in vLLM (GPU), same suite, items, held-out text and tokenizer hashes (checked by `minibench_compare.py` itself). `minibench_compare.py --allow-device-change`, 14 tasks (the internal-only HellaSwag results are left out, #909):

| Task | Items | gold bpb delta (vLLM fp16 minus GGUF bf16) | 95% interval | accuracy delta (points) |
|---|---|---|---|---|
| arc_challenge_cloze | 32 | +0.00005 | [-0.00008, +0.00019] | +0.0 |
| arc_easy_cloze | 32 | -0.00005 | [-0.00026, +0.00013] | +0.0 |
| arith_v1_add2 | 20 | +0.00118 | [+0.00036, +0.00204] | +0.0 |
| arith_v1_add2_deva | 20 | +0.00018 | [-0.00015, +0.00052] | +0.0 |
| arith_v1_add3 | 20 | +0.00162 | [+0.00082, +0.00242] | +0.0 |
| arith_v1_mul2x1 | 20 | +0.00197 | [+0.00133, +0.00261] | +0.0 |
| arith_v1_sub2 | 20 | +0.00218 | [+0.00083, +0.00368] | +5.0 |
| humaneval_gold | 16 | +0.00008 | [-0.00030, +0.00048] | gold text only |
| mbpp_gold | 16 | -0.00001 | [-0.00012, +0.00008] | gold text only |
| milu_Bengali_cloze | 20 | -0.00003 | [-0.00031, +0.00020] | +0.0 |
| milu_Hindi_cloze | 20 | +0.00001 | [-0.00015, +0.00013] | +0.0 |
| milu_Tamil_cloze | 20 | +0.00024 | [-0.00037, +0.00099] | +0.0 |
| milu_Telugu_cloze | 20 | +0.00005 | [-0.00019, +0.00017] | +0.0 |
| mmlu_cloze | 57 | +0.00013 | [+0.00001, +0.00025] | +0.0 |

- Held-out bits per byte: +0.000011 overall; the largest slice difference is 0.00014 (`val/slices/sci/bpb`).
- The largest task difference is 0.00218 bits per byte (`arith_v1_sub2`); every accuracy delta is 0 except `arith_v1_sub2`: +5.0 points, one item of 20.
- So the vLLM scoring path (prompt log-probabilities, the last target forced with `allowed_token_ids`) reproduces Team 9's GGUF scoring of the same weights; `test_minibench_vllm.py` shows the same equality on a fake model (9 tests, `pytest.log`).
- On the same GPU, `--quantization experts_int8` stops before loading with "needs a GPU of compute capability 8.0 or higher", instead of a vLLM traceback.

## Not validated
- The bf16 run on a GPU of compute capability 8.0 or higher, and the `experts_int8` load and run: both need such a GPU. Whether vLLM's `experts_int8` supports this Granite export beyond the capability check is not known.
- No claim is made about the size of the W8A16 effect. It is the question this procedure answers.
- The int8 weights are quantized online, so no quantized model file exists to hand over; only the bf16 export is the input.

## Files
`w8a16/minibench_vllm.py` (the scorer, built on Team 9's `FixedTokensLM`, items, scoring and sidecar format) and `w8a16/test_minibench_vllm.py`. Evidence in `jobs/evidence/2026-12-04-w8a16-procedure/`: `vllm_fp16.json` and `gguf_bf16_cpu.json` (the two sidecars, HellaSwag left out and the CPU architecture replaced by its type, recorded with the hash of each original in `redactions.json`), `compare_vllm_fp16_vs_gguf_bf16.json` (the comparison above, recomputed on those copies), `pytest.log`, `SHA256SUMS`.
