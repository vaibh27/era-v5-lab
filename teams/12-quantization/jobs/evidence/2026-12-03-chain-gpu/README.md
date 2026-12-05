# T12 R1: quantization chain on one GPU (3 Dec 2026)

> **Superseded by `../2026-12-04-chain-gpu-fold/`.** This first run used the export with the head bias dropped (`--drop-head-bias`), which TSAI's note on #1294 (Team 9's #1296: 0.73 bits per byte from the native model) showed to be the wrong baseline; it covers 5 of the 7 formats and has no `minibench_v1`. The numbers below are kept as the record of that run, not as the result of this PR.

Author: SomaKorada07 (Team 12, Quantization). Hardware type: 1 GPU, 15 GB (one device; `CUDA_VISIBLE_DEVICES=0`).

Checkpoint: dry run 2 (`dryrun2-1234`, step 1,221), `model.safetensors` sha256 `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9`; tokenizer p1536 sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`. llama.cpp b11669 (commit 620d2225c) built with CUDA.

## Command
```bash
CUDA_VISIBLE_DEVICES=0 python teams/12-quantization/scripts/chain_gpu.py --checkpoint <inputs>/model.safetensors --tokenizer <inputs>/tokenizer.json \
    --work <work> --out <out> --qe-args --llama-bin <llama.cpp>/build/bin --drop-router-bias --drop-head-bias
```
CPU check of the script: `python -m pytest teams/12-quantization/scripts/test_chain_gpu.py -v -p no:cacheprovider` (`pytest.log`, 10 passed).

## Result (one run per format, no repeat)
| Format | Size (GB) | bits per weight | Tokens/s | Score on 200 items | GGUF sha256 |
|---|---|---|---|---|---|
| bf16 | 0.61 | 16.00 | 320.3 | 0.0 | `5ab32092…2e9a` |
| Q8_0 | 0.32 | 8.58 | 597.5 | 0.0 | `4013e7e2…2a6f` |
| Q6_K | 0.27 | 7.09 | 615.8 | 0.0 | `e8994bbd…b9d0` |
| Q5_K_M | 0.24 | 6.37 | 630.2 | 0.0 | `6463a4f2…5951` |
| Q4_K_M | 0.22 | 5.69 | 635.4 | 0.0 | `3caf5ea1…0563` |

Full hashes are in `chain_summary.md` and `manifest_2026-12-03.json`. Tokens/s is `quantize_eval.py`'s generation speed through llama-server, one request at a time, all layers on the GPU, over the 200 items.

## Export checks (from `run.log`)
- A1 as trained: FAIL (max logit difference 12, same top-1 on 3554/4096). GraniteMoeShared cannot represent the router bias (max 0.331 at `blocks.7`) or the unigram head bias, so both are dropped (`--drop-router-bias --drop-head-bias`) and the export warns about it.
- A1 with the router bias zeroed: PASS (4.58e-05, same top-1 on 4096/4096): the wiring is right; the difference is the dropped bias.
- A3 (llama.cpp bf16 GGUF against G5, 16 prompts): PASS, 16/16 same top-1, max log-probability difference 0.0132 (limit 0.05).

## Agreement with bf16 on 100 fixed prompts (`flow_fixed_prompts.py`)
Greedy decoding (temperature 0, seed 0), 128 new tokens per prompt, the repo's `prompts/fixed_100.jsonl` (our own prompts, not from a benchmark). Run on CPU (`llama-cpp-python` 0.3.36) on the same GGUF files as above; every output of every format hit the 128-token limit.

| Format | Identical output to bf16 (of 100) | Mean share of the output before the first difference |
|---|---|---|
| Q8_0 | 40 | 0.552 |
| Q6_K | 23 | 0.361 |
| Q5_K_M | 14 | 0.243 |
| Q4_K_M | 9 | 0.168 |

The order follows the bit width. I recomputed all eight figures from `prompts/prompts_<format>.jsonl`; they equal `prompts/summary.json`. How to read it: this is agreement of the generated token ids with bf16, not accuracy. A 128-token greedy output stays identical only if no step ever picks a different token, and one early difference changes everything after it, so even Q8_0 matches on 40 of 100. The checkpoint is early (1,221 steps), so its next-token distributions are flat and near-ties flip easily; the numbers should not be read as typical for a trained model. No speed is taken from this run (CPU, single process).

Command (after the chain run, with the GGUF files still in the work folder):
```bash
python teams/12-quantization/scripts/flow_fixed_prompts.py --gguf-dir <work> --formats Q8_0,Q6_K,Q5_K_M,Q4_K_M --scores <out>/scores.json --out <out>/prompts
```

## What the numbers do not show
- **The score is 0.0 for every format, bf16 included.** The checkpoint (1,221 steps) answers none of the stand-in MMLU/GSM8K items, so that column cannot show what quantization costs here. The agreement table above is the quality measure for this checkpoint.
- Quality set: `quantize_eval.py`'s stand-in set (100 MMLU + 100 GSM8K public test items, seed 0, no gated data). `eval_mini_v1.json` holds scores of other models, not questions, so it cannot be used here; Team 9's `minibench_v1` runner comes later.
- Speed: one run per format on a shared free-tier GPU; the three smallest formats differ by under 3% and that is not a ranking. bf16 is slower than the quantized formats on this GPU type; no other claim is made about speed.
- W8A16 (vLLM): not run here, needs GPU run (CUDA, separate run).
- The chain was run once: no repeat to compare GGUF hashes on this machine type (the dry run 2 note records identical hashes across repeats on another one).

## Files
`chain_summary.md`, `runs.csv`, `scores.json`, `manifest_2026-12-03.json` are the files the run wrote (nothing edited). `run.log` is the console output with the hardware line, local paths and the clone/install progress lines replaced or left out (each marked). `pytest.log` is the CPU test output (paths removed). `prompts/` holds the output of the fixed-prompt step; its `summary.json` has the `machine` field replaced (it named the OS), nothing else edited. `SHA256SUMS` lists the files (without itself).
