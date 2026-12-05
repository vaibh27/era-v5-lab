# Dry run 2, real checkpoint: ERNIE in Ollama, KV-cache quality and KV-cache speed (2 Dec 2026)

Team 12 (Quantization). The items left open after #1254: the ERNIE export in Ollama, the KV quality (KL) run and the KV speed run, with the repository's own tools. Every number below is read from the files in this folder.

## 1. The ERNIE export in Ollama (`package_ollama.py --smoke`)

Export `ernie4_5_moe` (router bias **kept**, head bias dropped), packaged with the same frozen tokenizer and Gurmukhi remap as the Granite files of #1254. The GGUF says `general.architecture = ernie4_5-moe` (the Granite files are `granitemoe`).

| File | bytes | sha256 |
|---|---|---|
| `era-v5-dryrun2-ernie-BF16.gguf` | 606,020,704 | `add35e8913e48042f47322e859060d015f32c742b0be5042768e8fc71267b222` |
| `era-v5-dryrun2-ernie-Q8_0.gguf` | 324,871,200 | `03b9d4272c344e806f118f83bf7a01889d2ace9bd098c1bbbdd91753af08063d` |

Ollama 0.40.19, `ollama create` for both formats (the smoke models are removed afterwards), the same 7 fixed prompts x 2 formats, 8 greedy tokens, compared with `llama-completion` on the same file. **Exit code 0.**

- **Same tokenization 14/14; same text 14/14** (BF16 7/7, Q8_0 7/7); empty outputs: 0. Gurmukhi (split form) ids equal the training ids: 1/1.
- For comparison, the Granite files in #1254 gave same text 13/14: the BF16 Kannada prompt came out empty on both sides there, and it does not here. I did not investigate why.

`ollama run hf.co/...` from Hugging Face was **not** tried: `theschoolofai/era-v5-dryrun2` is not public (the Hugging Face API answers HTTP 401), so it needs TSAI's upload.

## 2. KV-cache quality (`kv_llamacpp.py quality`)

KL divergence and top-1 agreement of each cache choice against the f16 cache of the **same weights** (`era-v5-dryrun2-BF16.gguf`, sha256 `e672f701811fdd44…`, the packaged Granite BF16 file of #1254), `llama-perplexity` at context 2048 (the model's trained length), 4 chunks per pack, 5 packs: Wikipedia text in English, Hindi, Bengali, Tamil and Kannada (the stage of `ollama/stage_texts.py`; CC BY-SA 4.0, not committed; titles and revision ids in `kv_quality/texts_sources.json`). **This is a substitute for the tool's default text** (Team 3's cleaned tokenizer sample, which is not available here). 65 runs, all exit 0. Means over the packs; s.e. is the pooled standard error of the KLD.

| Cache (K/V) | mean KLD (s.e.) | same top-1 (%) |
|---|---|---|
| f16 | 0.00000 (0.00000) | 99.99 |
| bf16 | 0.00003 (0.00000) | 99.39 |
| q8_0 | 0.00005 (0.00000) | 99.13 |
| q8_0+norot | 0.00005 (0.00000) | 99.15 |
| q8_0/q5_0 | 0.00036 (0.00001) | 96.90 |
| q5_1 | 0.00054 (0.00002) | 95.88 |
| q5_0 | 0.00059 (0.00001) | 95.70 |
| q8_0/q4_0 | 0.00106 (0.00002) | 94.03 |
| q8_0/q4_0+norot | 0.00109 (0.00002) | 93.72 |
| iq4_nl | 0.00155 (0.00002) | 92.64 |
| q4_1 | 0.00161 (0.00002) | 92.80 |
| q4_0 | 0.00192 (0.00003) | 92.10 |
| q4_0+norot | 0.00196 (0.00003) | 91.84 |

- A quantized cache costs agreement with the f16 cache in the expected order: q8_0 99.13% top-1 (KLD 0.00005), q5_0 95.7%, q4_0 92.1% (KLD 0.00192). Keeping K at q8_0 and V at q4_0 (`q8_0/q4_0`) gives 94.0%.
- llama.cpp's Hadamard rotation of the quantized cache (on by default) against switched off (`+norot`): q8_0 0.00005 vs 0.00005, q4_0 0.00192 vs 0.00196. The differences are of the order of the standard errors above, so this run does not show a rotation effect either way.
- **This is cache quantization error only, not model quality**: the f16-cache perplexity of this model on the five packs ranges from 4,615 (wiki-en) to 34,397,280 (wiki-hi), which is that of a barely trained model (20-item score 0.0).

## 3. KV-cache speed (`kv_llamacpp.py speed`, `llama-bench`)

Same GGUF, 3 repetitions, prompt of 512 tokens (pp512) and 128 generated tokens (tg128), at depth 0 and at depth 1,024 (tokens already in the cache); four cache choices; values in tokens per second. **Speed numbers of a laptop, with large spread (see the +/-): not a speed claim.**

| Cache (K/V) | flash attention | pp512, depth 0 | tg128, depth 0 | pp512, depth 1,024 | tg128, depth 1,024 |
|---|---|---|---|---|---|
| f16 | [1] | 54,635 +/- 5,441 | 715 +/- 36 | 50,607 +/- 2,027 | 697 +/- 24 |
| q8_0 | [1] | 52,893 +/- 9,104 | 647 +/- 5 | 49,125 +/- 2,265 | 562 +/- 144 |
| q4_0 | [1] | 57,200 +/- 1,339 | 642 +/- 45 | 48,439 +/- 3,343 | 547 +/- 143 |
| q8_0/q4_0 | [1] | 7,673 +/- 63 | 164 +/- 0 | 2,894 +/- 46 | 157 +/- 7 |

- The mixed `q8_0/q4_0` cache is far slower than the others in this build (tg128 at depth 0: 164 against 715 tokens/s for f16). I did not look into why; the table shows the flash-attention setting llama-bench reported for each choice.

## Limits

- One model (the packaged Granite BF16 GGUF) for the KV quality and speed runs; the ERNIE files were only smoke-tested in Ollama. The KV buffer sizes are in #1254 and equal the formula.
- The quality text is Wikipedia in five languages (4 chunks of 2,048 tokens per pack), a **substitute** for Team 3's cleaned sample; the context is the trained 2,048 tokens. KLD is against the f16 cache, so it measures cache quantization only.
- Speed: a laptop, 3 repetitions, depth up to 1,024 only; not a speed claim. The tool's own `table` command stops with a `TypeError` on this quality file because the f16 row (identical to its own base) has no `ln_ratio`; the table above is computed by a script from the same rows, and the repository tool is not changed.
- `ollama run hf.co/...` is still not tried (TSAI's upload is needed). Hardware is "one 64 GB laptop"; paths in the logs are rewritten to `.` and `<repo>`.
