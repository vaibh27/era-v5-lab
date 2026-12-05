# Dry run 2, real checkpoint: the Ollama path, the cost of the dropped biases, and the KV cache (2 Dec 2026)

Team 12 (Quantization). Three checks from the G12 channel's open list, run on TSAI's real `dryrun2-1234` checkpoint with the repository's own tools (`ollama/run_ollama_job.py`, `ollama/package_ollama.py --smoke`, `serving/kv_cache/llamacpp/kv_llamacpp.py memory`). Every number is read from the files in this folder.

## Inputs and what was packaged

| File | sha256 | Note |
|---|---|---|
| `model.safetensors` | `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9` | the file of #1220's committed runs (its model hash is TSAI's `final_model_sha256`) |
| `tokenizer.json` | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` | frozen p1536 |
| `era-v5-dryrun2-BF16.gguf` (606,019,584 bytes) | `e672f701811fdd442237dcaed28f15c312e4f7d47063e7975fc1684c24d720c7` | the packaged BF16 GGUF |
| `era-v5-dryrun2-Q8_0.gguf` (324,870,144 bytes) | `5be3e1a51d9ddf159e3344aa4f2c168539a5b06929b85e8ebbd001e1d24127bb` | the packaged Q8_0 GGUF |

The packaged BF16 GGUF is **not** byte-equal to the bf16 GGUF scored in #1220 (`ca5c0ef3…`): the packager renames 192 Gurmukhi tokens in the GGUF vocabulary (ids never change; ids [69440, 100388] retired) so llama.cpp's NFC-only normalization gives the training ids. Context length 2048; pre-tokenizer `granite-embed-multi-97m`.

## 1. The Ollama job (`run_ollama_job.py`)

Exit 0 in 10 min 11 s. Steps: `export_hf.py` (the Granite MoE Shared export, 299,966,976 parameters in bf16, both biases dropped, test A1 on 16 prompts), `measure_export_gaps.py` on Wikipedia text in 10 languages (staged with `stage_texts.py`, CC BY-SA, not committed), `package_ollama.py` (BF16 and Q8_0 GGUF, Modelfiles). The run is **not a release** (`release: False`; the ship check is skipped: "dry run 2 (dryrun2-1234, step 1,221): not a release; no per-item benchmark scores").

- A1 against the trained routing: **FAIL**, max logit difference 6.34, same top-1 on 869 of 1024; with router_bias zeroed: **PASS**, 5.72e-05, 1024 of 1024 (the same numbers as run 1 of #1220).
- Dropped: the router bias (max abs 0.331, `blocks.7.moe.router_bias`) and the head bias (max abs 10.69).

## 2. What the dropped biases cost, on real text (`job/gaps.json`)

Bits per byte (lower is better) of the checkpoint (`reference`), of the checkpoint without its router bias (`no_router`), without its head bias (`no_head`), without both (`granite`, **what the packaged GGUF is**), and of the fold variant (`granite_fold`, measured here, **not packaged**). `top-1` is the share of tokens with the same top-1 as the reference.

| Language | docs | reference | no_router | no_head | granite (packaged) | granite_fold | top-1 no_router | top-1 granite | top-1 fold |
|---|---|---|---|---|---|---|---|---|---|
| bn | 69 | 2.121 | 2.117 | 2.610 | 2.607 | 2.119 | 0.998 | 0.000 | 0.998 |
| en | 95 | 1.709 | 1.709 | 2.598 | 2.599 | 1.718 | 0.972 | 0.074 | 0.899 |
| gu | 14 | 2.105 | 2.103 | 3.045 | 3.044 | 2.100 | 0.990 | 0.000 | 0.979 |
| hi | 111 | 1.917 | 1.921 | 2.881 | 2.885 | 1.920 | 0.998 | 0.000 | 0.998 |
| kn | 79 | 1.917 | 1.916 | 2.565 | 2.565 | 1.917 | 0.990 | 0.001 | 0.987 |
| ml | 108 | 1.818 | 1.815 | 2.365 | 2.364 | 1.818 | 0.988 | 0.001 | 0.982 |
| mr | 204 | 1.937 | 1.936 | 2.821 | 2.821 | 1.939 | 0.994 | 0.001 | 0.991 |
| pa | 52 | 2.291 | 2.289 | 2.935 | 2.935 | 2.291 | 0.997 | 0.000 | 0.995 |
| ta | 55 | 1.775 | 1.776 | 2.336 | 2.338 | 1.776 | 0.969 | 0.001 | 0.951 |
| te | 154 | 2.010 | 2.009 | 2.716 | 2.715 | 2.009 | 0.956 | 0.002 | 0.952 |

- **Dropping the head bias is the cost.** Without it, bits per byte rises by 0.49 to 0.96 in every language (English 1.709 to 2.598), and top-1 agreement with the checkpoint falls to between 0.000 and 0.074.
- **Dropping the router bias costs little:** bits per byte changes by at most 0.0041; top-1 agreement stays between 0.956 and 0.998.
- **The fold variant recovers most of it:** bits per byte within -0.0045 to +0.0091 of the checkpoint across the 10 languages (English 1.718); top-1 agreement 0.899 to 0.998. The job does **not** package this variant, so the GGUF files above carry the full head-bias loss.
- Bengali and Punjabi also pay a tokenizer cost under llama.cpp's NFC-only normalization (`tokenizer_cost_bpb`: Bengali 0.1006, Punjabi 0.0122; every other language 0.0).

## 3. The Ollama smoke (`package_ollama.py --smoke`)

Ollama 0.40.19; `ollama create` for BF16 and Q8_0 (the smoke models are removed afterwards), 7 fixed prompts each (English, code, Hindi, Kannada, Punjabi precomposed and split, Bengali), 8 greedy tokens, compared with `llama-completion` on the same file (exit code 1 from the script, see below).

- **Same tokenization 14/14** (Ollama's `prompt_eval_count` equals llama.cpp's token count). Gurmukhi (split form) ids equal the training ids: 1/1; the precomposed form differs, as in the stand-in smoke (reported as info, not a failure).
- **Same text 13/14** (BF16 6/7, Q8_0 7/7). The 1 that is not "same" is the BF16 Kannada prompt: **Ollama and llama.cpp both produced an empty output** (0 characters each), and the script's rule is `same = bool(output) and output == other`, so an empty pair counts as different. I did not find out why both are empty. That is why the script exits 1 (`all_same: False`).

## 4. KV-cache memory in llama.cpp (`kv_llamacpp.py memory`)

78 runs (2 GGUFs x 13 cache choices x 3 contexts), all exit 0. The KV buffer llama.cpp reports equals the tool's formula `n_layer x n_kv_head x head_dim x bytes per element` in every run (largest difference 0.0 MiB), and is identical for the BF16 and Q8_0 weights (it depends on the cache type, not the weights). The model has 8 layers, 2 KV heads, head dim 64: **4096 bytes of KV per token at f16**.

| Cache (K/V) | 8,192 | 32,768 | 131,072 |  (MiB) |
|---|---|---|---|---|
| f16 | 32 | 128 | 512 | |
| q8_0 | 17 | 68 | 272 | |
| q5_0 | 11 | 44 | 176 | |
| q4_0 | 9 | 36 | 144 | |
| q8_0/q4_0 | 13 | 52 | 208 | |

The model was trained to 2,048 tokens, so the larger contexts only show the memory llama.cpp allocates, not a context the model can use.

## Limits

- **Memory only** for the KV run: the quality (KL divergence) and speed (`llama-bench`) subcommands were not run; quality needs Team 3's cleaned sample and `llama-bench` was not built.
- The smoke is 7 prompts x 2 formats of 8 greedy tokens on a model whose 20-item score is 0.0; it checks that Ollama and llama.cpp agree, not that the model is good. `ollama run hf.co/...` from Hugging Face needs TSAI's upload and was not tried.
- Text for the gap measurement is Wikipedia in 10 languages, 14 to 204 documents per language (Gujarati 14, small); one checkpoint, one run. Hardware is "one 64 GB laptop"; paths in the logs are rewritten to `.` and `<repo>`.
