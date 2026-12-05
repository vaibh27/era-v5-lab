# Peer table v1: our checkpoint and open models of similar active size, on Team 9's reported tasks

Built by `peer_table/build_table.py` from 9 record file(s) in `results/runs`, `published_scores.json` and `eval_mini_v1.json`. Scores in %, primary metric of each task (acc; ARC-C and HellaSwag acc_norm). Chance is 25% on every Tier A/B task.

## 1. Tier A and Tier B of eval_lab_v1 (same items, prompts, shots, seeds and scoring)

| Model | Format | MMLU | MILU hi | MILU te | MILU ta | MILU bn | **Tier A pooled** | ARC-C | HellaSwag | MMLU-Pro | Belebele hi | Belebele te | Belebele ta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours: dryrun2-1234 step 1,221 | fp32 | 26.1 | 23.0 | 21.0 | 25.0 | 27.0 | **25.3** ±1.4 | 21.8 | held (#909) | 10.3 | 17.0 | 22.0 | 20.0 |
| Qwen3-30B-A3B-Base | Q6_K | 81.4 | 60.0 | 56.0 | 63.0 | 53.0 | **71.8** ±1.4 | 58.2 | held (#909) | 56.0 | 77.0 | 69.0 | 77.0 |
| SmolLM3-3B-Base | bf16 | 63.0 | 36.0 | 31.0 | 29.0 | 22.0 | **49.2** ±1.6 | 50.6 | held (#909) | 31.0 | 55.0 | 32.0 | 33.0 |
| sarvam-1 | bf16 | 50.9 | 25.0 | 39.0 | 25.0 | 33.0 | **42.5** ±1.6 | 48.6 | held (#909) | 15.7 | 49.0 | 50.0 | 61.0 |
| sarvam-1 | fp32 | 49.8 | 24.0 | 36.0 | 27.0 | 31.0 | **41.4** ±1.6 | 47.8 | held (#909) | 14.0 | 52.0 | 46.0 | 56.0 |
| sarvam-30b-gguf | Q4_K_M | 70.5 | 46.0 | 31.0 | 44.0 | 44.0 | **58.5** ±1.6 | 46.6 | held (#909) | 37.0 | 71.0 | 52.0 | 80.0 |
| Kolibri Base (not released) | published only, not run here (section 3) | – | – | – | – | – | – | – | – | – | – | – | – |

Items per task: MMLU 570, MILU hi 100, MILU te 100, MILU ta 100, MILU bn 100, ARC-C 500, MMLU-Pro 300, Belebele hi 100, Belebele te 100, Belebele ta 100. Standard error at 50% accuracy: 5.0 points on 100 items, 1.6 on the 970 pooled Tier A items. Tier B tasks are diagnostics, not cleared for contamination (eval_lab_v1.yaml).

Backends: Q4_K_M = llama-cpp-python 0.3.36 (in-process, logits_all); Q6_K = llama-cpp-python 0.3.36 (in-process, logits_all); bf16 = llama-cpp-python 0.3.36 (in-process, logits_all); fp32 = hf; fp32 = lab.

HellaSwag: TSAI on #909 (wikiHow DMCA): internal scoring is allowed and TSAI decides what appears in public tables, so its numbers are held here and sent to the Team 9 lead only.

### 1b. 95% bootstrap intervals (2,000 resamples of the items, seed 0; per-item rows from `<record file>.items.jsonl`)

| Model | Format | MMLU | MILU hi | MILU te | MILU ta | MILU bn | **Tier A pooled** | ARC-C | HellaSwag | MMLU-Pro | Belebele hi | Belebele te | Belebele ta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours: dryrun2-1234 step 1,221 | fp32 | – | – | – | – | – | – | – | held (#909) | – | – | – | – |
| Qwen3-30B-A3B-Base | Q6_K | 78.2–84.6 | 51.0–69.0 | 46.0–65.0 | 54.0–72.0 | 43.0–63.0 | 69.0–74.6 | 53.6–62.4 | held (#909) | 50.3–61.7 | 68.0–85.0 | 60.0–78.0 | 68.0–85.0 |
| SmolLM3-3B-Base | bf16 | 58.9–66.8 | 27.0–45.0 | 22.0–40.0 | 20.0–38.0 | 14.0–31.0 | 46.3–52.1 | 46.2–55.0 | held (#909) | 25.7–36.0 | 45.0–64.0 | 24.0–41.0 | 24.0–42.0 |
| sarvam-1 | bf16 | 46.8–54.9 | 17.0–34.0 | 29.0–48.0 | 16.0–34.0 | 24.0–42.0 | 39.4–45.6 | 44.2–53.0 | held (#909) | 11.7–19.7 | 39.0–59.0 | 40.0–59.0 | 51.0–71.0 |
| sarvam-1 | fp32 | 45.6–53.9 | 16.0–33.0 | 27.0–46.0 | 18.0–36.0 | 22.0–40.0 | 38.2–44.4 | 43.4–52.0 | held (#909) | 10.3–18.0 | 42.0–61.0 | 36.0–55.0 | 46.0–66.0 |
| sarvam-30b-gguf | Q4_K_M | 66.8–74.4 | 37.0–55.0 | 22.0–40.0 | 34.0–54.0 | 35.0–54.0 | 55.6–61.4 | 42.2–51.0 | held (#909) | 31.7–42.3 | 62.0–80.0 | 42.0–61.0 | 72.0–87.0 |

### 1c. Runs

| Record file | Model | Revision | Format | Backend | Hardware | Load (s) | Scoring time per task call (s) | Requests truncated |
|---|---|---|---|---|---|---:|---|---|
| `dryrun2-1234.fp32.tier-a.lab.json` | lab:dryrun2-1234 | `8d1600b278a3` | fp32 | lab | arm | – |  | – |
| `dryrun2-1234.fp32.tier-b.lab.json` | lab:dryrun2-1234 | `8d1600b278a3` | fp32 | lab | arm | – |  | – |
| `qwen3-30b-a3b-base.Q6_K.check.json` | Qwen/Qwen3-30B-A3B-Base | `1b75feb79f60` | Q6_K | llama-cpp-python 0.3.36 (in-process, logits_all) | Tesla T4, 15360 MiB + Tesla T4, 15360 MiB | 175.7 | MMLU 5346.9 | 0 |
| `qwen3-30b-a3b-base.Q6_K.lab.json` | Qwen/Qwen3-30B-A3B-Base | `1b75feb79f60` | Q6_K | llama-cpp-python 0.3.36 (in-process, logits_all) | Tesla T4, 15360 MiB + Tesla T4, 15360 MiB | 74.8 | ARC-C 189.4, Belebele hi+Belebele ta+Belebele te+MILU bn+MILU hi+MILU ta+MILU te+MMLU-Pro 1411.3, MMLU 211.3 | 0 |
| `sarvam-1.bf16-gguf.lab.json` | sarvamai/sarvam-1 | `e9607337286d` | bf16 | llama-cpp-python 0.3.36 (in-process, logits_all) | Tesla T4, 15360 MiB + Tesla T4, 15360 MiB | 15.5 | ARC-C 193.0, Belebele hi+Belebele ta+Belebele te+MILU bn+MILU hi+MILU ta+MILU te+MMLU-Pro 562.5, MMLU 278.4 | 0 |
| `sarvam-1.fp32.lab.json` | sarvamai/sarvam-1 | `e9607337286d` | fp32 | hf | Tesla T4, 15360 MiB + Tesla T4, 15360 MiB | 49.6 | ARC-C 198.7, Belebele hi+Belebele ta+Belebele te+MILU bn+MILU hi+MILU ta+MILU te+MMLU-Pro 2317.0, MMLU 232.3 | – |
| `sarvam-30b.Q4_K_M.lab.json` | sarvamai/sarvam-30b-gguf | `54e15edbbcb1` | Q4_K_M | llama-cpp-python 0.3.36 (in-process, logits_all) | Tesla T4, 15360 MiB + Tesla T4, 15360 MiB | 16.5 | ARC-C 214.9, Belebele hi+Belebele ta+Belebele te+MILU bn+MILU hi+MILU ta+MILU te+MMLU-Pro 570.4, MMLU 210.5 | 0 |
| `smollm3-3b-base.bf16-gguf.lab.json` | HuggingFaceTB/SmolLM3-3B-Base | `d78a42f79198` | bf16 | llama-cpp-python 0.3.36 (in-process, logits_all) | Tesla T4, 15360 MiB + Tesla T4, 15360 MiB | 19.0 | ARC-C 251.2, Belebele hi+Belebele ta+Belebele te+MILU bn+MILU hi+MILU ta+MILU te+MMLU-Pro 1604.6, MMLU 584.1 | 0 |
| `smollm3-3b-base.fp32.check.json` | HuggingFaceTB/SmolLM3-3B-Base | `d78a42f79198` | fp32 | hf | Tesla T4, 15360 MiB + Tesla T4, 15360 MiB | 54.2 | ARC-C 505.5, ARC-Easy 857.1, PIQA 426.5 | – |

Canary scan (`canary_scan.py --lab-only`, `qwen3_sarvam-30b_sarvam-1-gguf_llamacpp.log`): docs 21476 with_canary 0 hits 0

Canary scan (`canary_scan.py --lab-only`, `sarvam-1_hf_fp32.log`): docs 2478 with_canary 0 hits 0

Canary scan (`canary_scan.py --lab-only`, `smollm3_hf_fp32_matched_runs.log`): docs 5392 with_canary 0 hits 0

Canary scan (`canary_scan.py --lab-only`, `smollm3_llamacpp_bf16.log`): docs 2481 with_canary 0 hits 0

## 2. Published numbers in the setting we ran (full split, the publisher's shots)

| Model | Benchmark | Published | Setting (as stated) | Ours | Format | Diff | Within 2 points? |
|---|---|---:|---|---:|---|---:|---|
| Qwen3-30B-A3B-Base | MMLU | 81.38 | 5-shot | 80.96 ±0.31 (n=14,042) | Q6_K | -0.42 | yes |
| SmolLM3-3B-Base | ARC-CF (Average) | 65.61 | zero-shot, cloze form, average of ARC-Easy and ARC-Challenge, lighteval; metric not stated | 64.58 ±0.85 (n=3,548) | fp32 | -1.03 | yes |
| SmolLM3-3B-Base | PIQA | 78.89 | zero-shot, lighteval; metric not stated | 78.45 ±0.96 (n=1,838) | fp32 | -0.44 | yes |

## 3. Published numbers with no run here in the same setting (not compared)

| Model | Benchmark | Published | Setting (as stated) | Source |
|---|---|---:|---|---|
| Qwen3-30B-A3B-Base | MMLU-Redux | 81.17 | 5-shot | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | MMLU-Pro | 61.49 | 5-shot, CoT | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | SuperGPQA | 35.72 | 5-shot, CoT | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | BBH | 81.54 | 3-shot, CoT | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | GPQA | 43.94 | 5-shot, CoT | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | GSM8K | 91.81 | 4-shot, CoT | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | MATH | 59.04 | 4-shot, CoT | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | EvalPlus | 71.45 | 0-shot (average of HumanEval, MBPP, HumanEval+, MBPP+) | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | MultiPL-E | 66.53 | 0-shot (8 languages) | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | MBPP | 74.4 | 3-shot | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | CRUX-O | 67.2 | 1-shot | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | MGSM | 79.11 | 8-shot, CoT | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | MMMLU | 81.46 | 5-shot | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B-Base | INCLUDE | 67.0 | 5-shot | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) |
| SmolLM3-3B-Base | HellaSwag | held (#909) | zero-shot, lighteval; metric not stated | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | Winogrande | 58.88 | zero-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | CommonsenseQA | 55.28 | zero-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | MMLU-CF (Average) | 44.13 | zero-shot, cloze form, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | MMLU Pro CF | 19.61 | zero-shot, cloze form, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | MMLU Pro MCF | 32.7 | zero-shot, multiple-choice form, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | OpenBookQA | 40.6 | zero-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | BoolQ | 78.99 | zero-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | HumanEval+ | 30.48 | zero-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | MBPP+ | 52.91 | zero-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | MATH | 46.1 | 4-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| SmolLM3-3B-Base | GSM8k | 67.63 | 5-shot, lighteval | [HuggingFaceTB/SmolLM3-3B-Base model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| sarvam-1 | MMLU (translated) | 44.44 | 'Translated Academic Benchmarks (Zero-shot)'; the card names neither the translations nor the languages | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-1 | ARC-Challenge (translated) | 58.5 | same | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-1 | TriviaQA (translated) | 90.62 | same | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-1 | BoolQ (translated) | 80.68 | same | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-1 | IndicGenBench Flores English-to-Indic | 39.83 | one-shot, chrF++ | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-1 | IndicGenBench CrossSum | 20.48 | one-shot, chrF++ | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-1 | IndicGenBench XORQA | 25.27 | one-shot, F1 | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-1 | IndicGenBench XQUAD | 41.58 | one-shot, F1 | [sarvamai/sarvam-1 model card](https://huggingface.co/sarvamai/sarvam-1) |
| sarvam-30b | MMLU | 85.1 | post-trained model, sampled (temperature 1.0, top_p 1.0, up to 65,536 new tokens) | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | MMLU Pro | 80.0 | same | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | MILU | 76.8 | post-trained model; the footnote does not list MILU's settings | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | Math500 | 97.0 | same as MMLU | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | HumanEval | 92.1 | same as MMLU | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | MBPP | 92.7 | same as MMLU | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | Live Code Bench v6 | 70.0 | temperature 1.0, top_p 1.0, max_new_tokens 65,536 | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | GPQA Diamond | 66.5 | same as MMLU | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| sarvam-30b | AIME 25 | 88.3 | same as MMLU; 96.7 with tools | [sarvamai/sarvam-30b model card](https://huggingface.co/sarvamai/sarvam-30b) |
| Kolibri Base (not released) | MMLU (EN) | 81.0 | eval-framework, sampled (temperature 0.6, top_p 0.6, max_tokens 1024); shots not given | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | ARC (EN) | 95.7 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | HellaSwag (EN) | held (#909) | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | PIQA (EN) | 89.5 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | MMLU-Pro (EN) | 61.1 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | TriviaQA (EN) | 77.2 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | GSM8K (EN) | 89.8 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | MATH Minerva (EN) | 80.1 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | HumanEval (EN) | 86.7 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |
| Kolibri Base (not released) | MBPP (EN) | 67.3 | same | [Aleph-Alpha/Kolibri-1 model card](https://huggingface.co/Aleph-Alpha/Kolibri-1) |

## 4. Backend check: one model, two backends (sarvam-1.fp32.lab.json vs sarvam-1.bf16-gguf.lab.json)

| Task | HF | GGUF | Diff | Items agreeing | Right only in HF | Right only in GGUF |
|---|---:|---:|---:|---:|---:|---:|
| MMLU | 49.82 | 50.88 | +1.06 | 93.3% of 570 | 16 | 22 |
| MILU hi | 24.00 | 25.00 | +1.00 | 95.0% of 100 | 2 | 3 |
| MILU te | 36.00 | 39.00 | +3.00 | 93.0% of 100 | 2 | 5 |
| MILU ta | 27.00 | 25.00 | -2.00 | 92.0% of 100 | 5 | 3 |
| MILU bn | 31.00 | 33.00 | +2.00 | 96.0% of 100 | 1 | 3 |
| ARC-C | 47.80 | 48.60 | +0.80 | 95.2% of 500 | 10 | 14 |
| HellaSwag | held (#909) | | | | | |
| MMLU-Pro | 14.00 | 15.67 | +1.67 | 95.7% of 300 | 4 | 9 |
| Belebele hi | 52.00 | 49.00 | -3.00 | 93.0% of 100 | 5 | 2 |
| Belebele te | 46.00 | 50.00 | +4.00 | 94.0% of 100 | 1 | 5 |
| Belebele ta | 56.00 | 61.00 | +5.00 | 89.0% of 100 | 3 | 8 |

## 5. Earlier Team 9 rows on the same items (`results/eval_mini_v1.json`, not rerun)

| Model | dtype | Device | MMLU | MILU hi | MILU te | MILU ta | MILU bn | ARC-C | HellaSwag | MMLU-Pro | Belebele hi | Belebele te | Belebele ta |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-3B | bfloat16 | Laptop GPU | – | 36.0 | 32.0 | 29.0 | 41.0 | – | held (#909) | 22.0 | 49.0 | 32.0 | 42.0 |
| Qwen2.5-0.5B | bfloat16 | Apple M2 Pro | 49.5 | – | – | – | – | 32.8 | held (#909) | – | – | – | – |
| Qwen2.5-1.5B | bfloat16 | Apple M2 Pro | 63.9 | – | – | – | – | 44.0 | held (#909) | – | – | – | – |
| Qwen2.5-1.5B | bfloat16 | Laptop GPU | – | 37.0 | 33.0 | 31.0 | 26.0 | – | held (#909) | 27.7 | 36.0 | 30.0 | 35.0 |
| SmolLM2-1.7B | bfloat16 | Apple M2 Pro | 53.7 | – | – | – | – | 45.2 | held (#909) | – | – | – | – |
| gemma-2-2b | bfloat16 | Laptop GPU | – | 31.0 | 28.0 | 30.0 | 34.0 | – | held (#909) | 23.3 | 45.0 | 35.0 | 42.0 |

## Inputs

- `dryrun2-1234.fp32.tier-a.lab.json`: sha256 `ff34fc314d81510d`
- `dryrun2-1234.fp32.tier-b.lab.json`: sha256 `d6c04adefa32ce83`
- `qwen3-30b-a3b-base.Q6_K.check.json`: sha256 `6b59ad40e2a0bb1e`
- `qwen3-30b-a3b-base.Q6_K.lab.json`: sha256 `e8504907f41a8fc0`
- `sarvam-1.bf16-gguf.lab.json`: sha256 `73de2bfe46e89126`
- `sarvam-1.fp32.lab.json`: sha256 `f9a3a10705f1a195`
- `sarvam-30b.Q4_K_M.lab.json`: sha256 `5af5fb32344584a2`
- `smollm3-3b-base.bf16-gguf.lab.json`: sha256 `c0192f7cddff0c50`
- `smollm3-3b-base.fp32.check.json`: sha256 `2710c48f7d5110b9`
- `published_scores.json`: sha256 `5011d4ae9ac15254`
- `eval_mini_v1.json`: sha256 `c4a5f55c8e4a4789`
