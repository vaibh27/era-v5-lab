# T12 R1: the exact head in the GGUF (output bias and logit softcap 15), with a patch for llama.cpp b11669 (4 Dec 2026)

Author: SomaKorada07 (Team 12, Quantization). Hardware type: CPU only (a laptop; CPU build of llama.cpp). Checkpoint: dry run 2 (`dryrun2-1234`, step 1,221), `model.safetensors` sha256 `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9`.

TSAI's two open points on #1294: (1) the logit softcap 15 is not applied in the export; (2) the head-bias fold is a fitted approximation, "try the exact fold". Both are the same gap: G5's head computes `logits = cap * tanh((W h + b) / cap)` with `b = head.unigram` and `cap = 15`, and stock llama.cpp b11669 has neither the bias nor the cap in its granite graphs (output bias exists in the qwen2, phi2, phi3 and dream graphs; the softcap in the gemma, grok, dflash and muse-glimmer graphs). This folder shows both added, exactly, in a patched llama.cpp.

## The patch (`llama_cpp_patch/granite_head.patch`, 43 lines, two files)
It applies with `patch -p1` in a llama.cpp b11669 checkout (commit `620d2225c`) and I verified that on a pristine copy: the result is byte-identical to the tree I built, and the two original files are the pinned b11669 files. The granite graph is shared by Granite and Granite MoE (`llama_model_granite_moe::graph = llama_model_granite::graph`), so it covers our export.
- an optional `output.bias` tensor (`{n_vocab}`, not required): added to the logits right after the lm_head, as in the qwen2 graph;
- an optional `granitemoe.final_logit_softcapping` key, read with `required = false`; `hparams` defaults this field to 30, so it is set to 0 (off) first; the cap is applied after the logit scale, as in the gemma3 graph.
Both are off when the GGUF has neither, so GGUFs without them run as before.
```diff
--- a/src/models/granite-moe.cpp
+++ b/src/models/granite-moe.cpp
@@ -6,6 +6,9 @@
     ml.get_key(LLM_KV_RESIDUAL_SCALE,              hparams.f_residual_scale, false);
     ml.get_key(LLM_KV_EMBEDDING_SCALE,             hparams.f_embedding_scale, false);
     ml.get_key(LLM_KV_ATTENTION_SCALE,             hparams.f_attention_scale, false);
+    // optional final logit softcap (cap * tanh(z / cap)); hparams defaults it to 30, so it is set to 0 (off) first
+    hparams.f_final_logit_softcapping = 0.0f;
+    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
 
     switch (hparams.n_layer()) {
         case 24: type = LLM_TYPE_1B_A400M; break;
@@ -26,6 +29,8 @@
     // output
     output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
     output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
+    // optional output (lm_head) bias, one value per token
+    output_b    = create_tensor(tn(LLM_TENSOR_OUTPUT,      "bias"),   {n_vocab}, TENSOR_NOT_REQUIRED);
 
     // if output is NULL, init from the input tok embed
     if (output == NULL) {
--- a/src/models/granite.cpp
+++ b/src/models/granite.cpp
@@ -194,8 +194,19 @@
     // lm_head
     cur = build_lora_mm(model.output, cur, model.output_s);
 
+    if (model.output_b != nullptr) {
+        cur = ggml_add(ctx0, cur, model.output_b);
+    }
+
     // For Granite architectures - scale logits
     cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_logit_scale);
+
+    // optional final logit softcap (set by granite-moe only; 0 = off)
+    if (hparams.f_final_logit_softcapping > 0.0f) {
+        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
+        cur = ggml_tanh(ctx0, cur);
+        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
+    }
     cb(cur, "result_output", -1);
     res->t_logits = cur;
 }
```

## How the GGUF is made
Export with `export_hf.py --drop-head-bias` (no fold), `convert_hf_to_gguf.py` as before, then `scripts/gguf_add_head.py --gguf <bf16.gguf> --checkpoint <run> --out <out.gguf> --softcap 15`: it copies every key and tensor unchanged (byte-identical, tested), writes `output.bias` as F32 from `head.unigram` and the cap key. `llama-quantize` of the patched build quantizes it; the bias stays F32 (0.5 MiB), the output weight becomes Q8_0 as usual. **Stock llama.cpp refuses such a file** (`done_getting_tensors: wrong number of tensors; expected 108, got 107`) instead of loading it with the head missing.

## Check against G5's exact computation (`scripts/check_head_runtime.py`)
For 10 held-out windows of 256 tokens per language (10 languages, text the head fold never saw; 100 windows), the server gets the window as a prompt of token ids and returns the top-5 log-probabilities of the next token. They are compared with G5's own `LanguageModel` (router bias zeroed, as every Granite export; weights rounded to bf16) with the exact head `cap * tanh((W h + b) / cap)`. Largest absolute difference over the five log-probabilities per window (A3's limit is 0.05):

| Setup | Windows | Same top-1 | Largest difference | Mean difference | Windows over 0.05 |
|---|---|---|---|---|---|
| patched server, exact-head GGUF, bf16 | 100 | 100 | 0.0171 | 0.00176 | 0 |
| patched server, exact-head GGUF, Q8_0 | 100 | 99 | 0.1692 | 0.00893 | 4 |
| patched server, exact-head GGUF, Q4_K_M | 100 | 94 | 0.2501 | 0.05097 | 92 |
| patched server, folded GGUF (no bias tensor, no cap key) | 100 | 97 | 4.0381 | 0.64015 | 100 |
| stock server, folded GGUF (no cap) | 100 | 97 | 4.038 | 0.64009 | 100 |
| stock server, GGUF without the head bias | 82 | 0 | 5.0137 | 2.76907 | 82 |

How to read it:
- **bf16: the patched server matches G5's exact head on every window** (100/100 same top-1, largest difference 0.0171 in bn, none over 0.05). This is the same comparison as A3, on text where the cap matters (English).
- **Q8_0 and Q4_K_M run and return logits of the size quantization noise gives.** Their reference is the bf16 model, so the differences include the quantization error itself and A3's 0.05 limit, meant for the bf16 file, does not apply; the earlier tables put the same effect at mean KL 0.008 (Q8_0) and 0.012 (Q4_K_M) against the native model. The other five formats use the same code path and were not run.
- **The stock paths are far off**: the folded GGUF on the stock server (approximate bias, no cap) differs by up to 4.038 in log-probability and on all 100 windows by more than 0.05, mostly because of the missing cap (the fold alone costs 0.004 nats per token); the GGUF without the head bias differs by up to 5.0137 and never has the right top-1 token. That row has 82 windows: for 18 requests the server returned no probabilities (it omits them when the token is part of a UTF-8 character).
- **The patch does not change GGUFs that lack the tensor and the key:** the patched server on the folded GGUF gives the stock server's numbers to within 0.0031 in a language's largest difference and 0.00106 in its mean; the top-1 counts and the windows over 0.05 are equal. They are not bit-identical because they are different builds (the stock build in this setup can use a GPU backend and a BLAS library, the patched one is CPU-only).

## What this solves and what it does not
- It gives the **exact** head (no fit) and the **cap in the runtime**, as TSAI asked, in a patched llama.cpp. It is not stock: **stock llama.cpp and Ollama (which ships its own llama.cpp) cannot load this GGUF.** For them the answer stays the folded GGUF (approximate bias; top-1 96.8% against native) and a scorer that caps the logits it reads (see `2026-12-04-chain-gpu-fold/`, section 5).
- Upstreaming the change to llama.cpp, or to Ollama's copy, is not attempted here.
- Only a CPU build was tested (no GPU build), and only bf16, Q8_0 and Q4_K_M. The comparison is on last-position top-5 log-probabilities of 100 windows, not whole-text bits per byte: the harness's `llama-cpp-python` bundles its own llama.cpp, so the patched runtime was checked through `llama-server`.
- The converter is stock: the bias and the cap are written after conversion by `gguf_add_head.py`.
- The dry run 2 checkpoint was trained without the cap (the G5 code at its commit has none), so with the cap on the head this checkpoint's native bits per byte are 1.9354 instead of 1.9507 (`gap_softcap_local.json`); the production checkpoint will be trained with it.

## Commands
```bash
# 1. patched llama.cpp (CPU build)
cd <llama.cpp b11669 checkout> && patch -p1 < <repo>/teams/12-quantization/llama_cpp_patch/granite_head.patch
# CPU-only: turn off the GPU backends of your platform (I built with them off)
cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8 --target llama-server llama-quantize
# 2. the exact-head GGUF from a bf16 GGUF made without the head bias
python teams/12-quantization/scripts/gguf_add_head.py --gguf <bf16.gguf> --checkpoint <inputs>/model.safetensors --out <exact-head-bf16.gguf> --softcap 15
<llama.cpp>/build/bin/llama-quantize <exact-head-bf16.gguf> <exact-head-Q8_0.gguf> Q8_0
# 3. the check, one run per GGUF and server
python teams/12-quantization/scripts/check_head_runtime.py --checkpoint <inputs>/model.safetensors --tokenizer <inputs>/tokenizer.json --texts <texts> \
    --gguf <exact-head-bf16.gguf> --llama-server <patched>/build/bin/llama-server --windows 10 --length 256 --softcap 15 --out result.json
```
CPU tests: `python -m pytest teams/12-quantization/scripts/test_gguf_add_head.py teams/12-quantization/scripts/test_check_head_runtime.py -v` (the full set in `pytest.log`).

## Files
`head_check_<run>.json` is the result of `check_head_runtime.py` (per language and pooled) and `.log` its console output; the run names: A = patched server with the exact-head bf16 GGUF, D = patched with the exact-head Q8_0 and Q4_K_M, E = patched on the folded GGUF, B = stock on the folded GGUF, C = stock on the GGUF without the head bias. `pytest.log` is the CPU test output. `SHA256SUMS` lists the files (without itself).
