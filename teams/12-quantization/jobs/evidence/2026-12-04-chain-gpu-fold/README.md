# T12 R1: quantization chain on one GPU, head bias kept (fold), 7 formats (4 Dec 2026)

Author: SomaKorada07 (Team 12, Quantization). Hardware type: 1 GPU, 15 GB (one device, `CUDA_VISIBLE_DEVICES=0`) for the generation speed and for the native model in the gap measurement; CPU only for the fold's fit, the GGUF side of the gap measurement and `minibench_v1`. Checkpoint: dry run 2 (`dryrun2-1234`, step 1,221), `model.safetensors` sha256 `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9`; tokenizer p1536 sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`. llama.cpp b11669 (620d2225c) built with CUDA.

This answers TSAI's two comments on #1294: the head bias is kept (`export_hf.py --fold-head-bias`, evidence of the fold alone in `2026-12-03-head-bias-fold/`), all 7 default formats are covered, and `minibench_v1` is run next to the stand-in question set. It replaces the first run of this PR (`2026-12-03-chain-gpu/`), which used the export with the head bias dropped.

## Command
```bash
CUDA_VISIBLE_DEVICES=0 python teams/12-quantization/scripts/chain_gpu.py --checkpoint <inputs>/model.safetensors --tokenizer <inputs>/tokenizer.json \
    --work <work> --out <out> --fold-texts <texts> --fold-tokens 8000 --gap-python python3 --gap-device cuda \
    --mini-checkout <era-v5-lab main> --mini-python python3 --mini-profile quick --mini-cache <hf hub cache> --mini-cache <minibench cache> \
    --qe-args --llama-bin <llama.cpp>/build/bin --drop-router-bias
```
`<texts>` is ten per-language files of public Wikipedia paragraphs (kept in a private dataset, not in this repo). The Team 9 datasets were staged with `scripts/stage_minibench_cache.py` (MILU is gated). The fold was fitted on the CPU inside `quantize_eval.py`'s conversion environment (no CUDA torch there).

## 1. Formats, size, speed and the stand-in score (`chain_summary.md`, `runs.csv`, `scores.json`)
Generation speed is `quantize_eval.py`'s, through llama-server, one request at a time, all layers on the GPU, one run per format. The score is on `quantize_eval.py`'s stand-in set (100 MMLU + 100 GSM8K public test items, 200 items).

| Format | Size (GB) | bits per weight | tokens/s | Score | GGUF sha256 |
|---|---|---|---|---|---|
| bf16 | 0.61 | 16.0 | 0.055 | 311.7 | `11f46281…e2c2` |
| Q8_0 | 0.32 | 8.58 | 0.06 | 593.6 | `6bdb944c…0669` |
| Q6_K | 0.27 | 7.09 | 0.07 | 621.0 | `7a504a1d…5fae` |
| Q5_K_M | 0.24 | 6.37 | 0.065 | 632.7 | `b929fe1e…3c04` |
| Q4_K_M | 0.22 | 5.69 | 0.065 | 634.3 | `f0853634…4383` |
| Q3_K_M | 0.19 | 4.89 | 0.07 | 627.7 | `9c4d234b…8c0b` |
| Q2_K | 0.16 | 4.22 | 0.055 | 634.4 | `6830f08f…713e` |

Full hashes: `chain_summary.md`, `manifest_2026-12-03.json`. Speed stops growing from Q6_K down (621 to 634 tokens/s): the smaller files do not decode faster, so per-token overhead and not memory traffic limits generation here (Q8_0 is 594 and bf16 312). The scores (0.055 to 0.070 on 200 items, near chance) cannot tell the formats apart, and no ranking is drawn from them.

## 2. Native model against each GGUF (`gap.json`)
G5's own model in fp32 with its head bias, against each GGUF on the same held-out ids (53,566 tokens, 454,013 bytes, 10 languages, never used for the fold's fit; `scripts/measure_gguf_gap.py`). Native: 1.9507 bits per byte.

| Format | bits per byte | Gap to native | Gap to bf16 GGUF | Top-1 agreement with native | Mean KL (nats) |
|---|---|---|---|---|---|
| bf16 | 1.9505 | -0.0002 | +0.0000 | 96.8% | 0.00786 |
| Q8_0 | 1.9505 | -0.0002 | -0.0000 | 96.5% | 0.00793 |
| Q6_K | 1.9491 | -0.0016 | -0.0014 | 96.3% | 0.00817 |
| Q5_K_M | 1.9487 | -0.0020 | -0.0018 | 95.4% | 0.0096 |
| Q4_K_M | 1.9522 | +0.0014 | +0.0016 | 95.3% | 0.0124 |
| Q3_K_M | 1.9448 | -0.0060 | -0.0057 | 94.5% | 0.01711 |
| Q2_K | 1.9395 | -0.0112 | -0.0110 | 90.5% | 0.04442 |

Per language, gap to native in bits per byte / top-1 agreement:

| Language | Native bpb | Q8_0 | Q5_K_M | Q4_K_M | Q2_K |
|---|---|---|---|---|---|
| bn | 2.1553 | -0.0044 / 100% | -0.0092 / 100% | -0.0018 / 100% | -0.0317 / 100% |
| en | 1.6795 | +0.0088 / 90% | +0.0085 / 90% | +0.0111 / 88% | +0.0224 / 81% |
| gu | 2.0877 | -0.0021 / 97% | -0.0032 / 96% | -0.0015 / 95% | -0.0270 / 93% |
| hi | 1.9079 | +0.0037 / 100% | -0.0013 / 100% | -0.0007 / 100% | +0.0270 / 100% |
| kn | 1.8955 | -0.0024 / 98% | -0.0012 / 95% | +0.0014 / 95% | -0.0221 / 93% |
| ml | 1.9306 | -0.0024 / 96% | -0.0042 / 94% | +0.0009 / 93% | -0.0299 / 87% |
| mr | 1.8401 | -0.0001 / 100% | -0.0027 / 99% | -0.0054 / 99% | +0.0131 / 98% |
| pa | 2.3074 | -0.0016 / 98% | -0.0021 / 98% | +0.0031 / 98% | -0.0165 / 96% |
| ta | 1.7387 | +0.0007 / 93% | +0.0007 / 92% | +0.0082 / 93% | -0.0164 / 79% |
| te | 1.9903 | +0.0007 / 94% | -0.0019 / 90% | +0.0015 / 92% | -0.0222 / 79% |

How to read it: the bits-per-byte gap stays within ±0.011 for every format and is *negative* for several, because quantization noise can lower the loss of a weakly trained model; it hides the cost. Top-1 agreement and KL show it: they fall with bit width, from 96.8% and 0.00786 (bf16) to 90.5% and 0.04442 (Q2_K, KL 5.7 times bf16's). Q8_0 and Q6_K are indistinguishable from bf16; Q5_K_M and Q4_K_M cost about 1.5 points of top-1; Q2_K is the one that breaks (largest gap +0.0270 bpb in hi, lowest agreement 78.9% in ta).

## 3. `minibench_v1` (Team 9, `minibench_gguf.py`, quick profile, CPU)
Five formats (the script does not accept Q3_K_M or Q2_K). Accuracy in points for bf16 / Q8_0 / Q6_K / Q5_K_M / Q4_K_M, and the bits per byte of the gold text in bf16 with the largest difference of any other format to it.

| Task | items | accuracy (points) | gold bpb (bf16) | max difference in gold bpb |
|---|---|---|---|---|
| arc_challenge_cloze | 32 | 12.5 / 12.5 / 12.5 / 12.5 / 12.5 | 1.972 | 0.0011 |
| arc_easy_cloze | 32 | 21.9 / 21.9 / 21.9 / 21.9 / 25.0 | 1.819 | 0.0055 |
| arith_v1_add2 | 20 | 10.0 / 10.0 / 10.0 / 10.0 / 10.0 | 3.109 | 0.0139 |
| arith_v1_add2_deva | 20 | 20.0 / 20.0 / 20.0 / 20.0 / 20.0 | 3.711 | 0.0281 |
| arith_v1_add3 | 20 | 15.0 / 15.0 / 15.0 / 15.0 / 15.0 | 3.671 | 0.0291 |
| arith_v1_mul2x1 | 20 | 40.0 / 35.0 / 35.0 / 35.0 / 40.0 | 3.383 | 0.0232 |
| arith_v1_sub2 | 20 | 35.0 / 35.0 / 35.0 / 35.0 / 35.0 | 2.805 | 0.0344 |
| humaneval_gold | 16 | gold text only | 2.832 | 0.0052 |
| mbpp_gold | 16 | gold text only | 4.498 | 0.0067 |
| milu_Bengali_cloze | 20 | 20.0 / 20.0 / 20.0 / 20.0 / 20.0 | 2.589 | 0.0095 |
| milu_Hindi_cloze | 20 | 30.0 / 30.0 / 30.0 / 30.0 / 30.0 | 2.069 | 0.0067 |
| milu_Tamil_cloze | 20 | 20.0 / 20.0 / 20.0 / 20.0 / 20.0 | 2.766 | 0.0074 |
| milu_Telugu_cloze | 20 | 15.0 / 15.0 / 15.0 / 15.0 / 15.0 | 2.189 | 0.0021 |
| mmlu_cloze | 57 | 24.6 / 22.8 / 22.8 / 22.8 / 19.3 | 1.862 | 0.0031 |

Mean gold bpb over the tasks: bf16 2.8054 | Q8_0 2.8053 | Q6_K 2.8056 | Q5_K_M 2.8040 | Q4_K_M 2.8094. The accuracies are at chance and equal across formats (the largest difference from bf16 is 5.3 points; the smallest standard error of any task is 5.8); `humaneval_gold` and `mbpp_gold` have no accuracy, only the gold-text bits per byte. This checkpoint (1,221 steps) is too early for the benchmark to separate formats. The files are Team 9's output with two changes, listed in `mini/redactions.json`: the CPU architecture in `hardware` is replaced by its type, and the internal-only HellaSwag results are left out (#909), as in Team 9's own committed files.

### 3b. `minibench_v1` on Q3_K_M and Q2_K, and a cross-check (local CPU run, `mini_local/`)
TSAI asked for the benchmark on every format. Team 9's `minibench_gguf.py` accepts five `--format` names; the label is only recorded in the output, and the runner does not use it otherwise. I ran Team 9's script **unchanged**, through a wrapper that widens the allowed labels to all seven (the wrapper replaces the `choices` of `--format` and calls `runpy.run_path` on the script; the script file is not edited), on the CPU of a laptop, with Team 9's datasets staged at their pinned revisions. The GGUFs are the folded bf16 file of the local run and the formats quantized from it with the same commands as the Kaggle run, so they are different files from the Kaggle ones (same sizes). bf16 and Q4_K_M were run again as a cross-check against the Kaggle files in `mini/`.

Cross-check: the suite, item and held-out hashes are identical to the Kaggle run. Between the local and the Kaggle bf16 file the largest difference in gold-text bits per byte over the tasks is 0.0008, between the two Q4_K_M files 0.0038; 3 task results differ by one or two items (for example `arith_v1_mul2x1`, 35 against 40 points, one item of 20). That is what two slightly different GGUF files and another CPU give, and it is the size of difference to keep in mind when reading the table below next to the Kaggle one.

Gold-text bits per byte and accuracy in points, bf16 / Q4_K_M / Q3_K_M / Q2_K (local run):

| Task | gold bpb | accuracy (points) |
|---|---|---|
| arc_challenge_cloze | 1.972 / 1.972 / 1.975 / 1.965 | 12.5 / 12.5 / 15.6 / 18.8 |
| arc_easy_cloze | 1.819 / 1.814 / 1.815 / 1.817 | 21.9 / 25.0 / 21.9 / 25.0 |
| arith_v1_add2 | 3.109 / 3.125 / 3.064 / 3.414 | 10.0 / 10.0 / 15.0 / 10.0 |
| arith_v1_add2_deva | 3.711 / 3.683 / 3.666 / 3.804 | 20.0 / 20.0 / 20.0 / 25.0 |
| arith_v1_add3 | 3.672 / 3.703 / 3.626 / 3.819 | 15.0 / 15.0 / 10.0 / 15.0 |
| arith_v1_mul2x1 | 3.383 / 3.410 / 3.380 / 3.602 | 35.0 / 35.0 / 35.0 / 30.0 |
| arith_v1_sub2 | 2.804 / 2.838 / 2.747 / 3.001 | 35.0 / 35.0 / 35.0 / 35.0 |
| humaneval_gold | 2.832 / 2.826 / 2.821 / 2.842 | gold text only |
| mbpp_gold | 4.498 / 4.505 / 4.495 / 4.488 | gold text only |
| milu_Bengali_cloze | 2.589 / 2.592 / 2.597 / 2.495 | 20.0 / 20.0 / 20.0 / 25.0 |
| milu_Hindi_cloze | 2.069 / 2.063 / 2.058 / 2.053 | 30.0 / 30.0 / 30.0 / 30.0 |
| milu_Tamil_cloze | 2.767 / 2.759 / 2.767 / 2.747 | 20.0 / 20.0 / 15.0 / 20.0 |
| milu_Telugu_cloze | 2.189 / 2.189 / 2.188 / 2.162 | 15.0 / 15.0 / 15.0 / 15.0 |
| mmlu_cloze | 1.862 / 1.859 / 1.858 / 1.866 | 24.6 / 21.1 / 24.6 / 24.6 |

Q3_K_M is within 0.057 bits per byte of bf16 on every task (largest on `arith_v1_sub2`, -0.057) and below it on several. **Q2_K is clearly worse on the arithmetic tasks** (`arith_v1_add2` +0.305; the others of the five arithmetic tasks +0.09, +0.15, +0.22, +0.20) and flat or lower elsewhere (the largest drop is `milu_Bengali_cloze`, -0.094; on a weakly trained model a lower loss is more likely quantization noise than a better model). Accuracies stay at chance for every format, so the accuracy columns say nothing about the formats. The files are in `mini_local/` with the same two changes as `mini/` (CPU architecture replaced by its type, internal-only HellaSwag results left out), listed in `mini_local/redactions.json`.

## 4. Export checks (`run.log`, `export_report.json`, `a3.json`)
- A1 as trained: FAIL (Granite cannot hold the router bias, max 0.331 at `blocks.7`; `--drop-router-bias`). A1 with the router bias zeroed: PASS (4096/4096 same top-1, 4.58e-05).
- Head bias folded into `lm_head.weight` (`head_fold_v.safetensors`): `h . v` mean 0.99904, std 0.03096; on 53,566 held-out ids the extra cost against G5 with its bias is 0.00399 nats per token (bias dropped: 4.0728), top-1 0.9763 (dropped 0.0081). The fit ran on the CPU.
- A3 (llama.cpp bf16 GGUF against G5 with the folded head, 16 prompts): **PASS**, same top-1 16/16, max log-probability difference 0.0363 (limit 0.05). On the local smaller-fit test it was 0.0589, a narrow fail; the limit was never calibrated on a trained checkpoint and was not changed.

## 5. Logit softcap 15 (TSAI's second note on #1294)
**Where the cap is.** Training applies `15 * tanh(z / 15)` to the head logits in the loss (`fused_kas_ce`, default `softcap=15`; V4's `EXP_SOFTCAP`); G5's reference `LanguageModel` and `KASHead` have none, and the exported weights carry no head logic. **Our export does not apply it, and in stock llama.cpp it cannot:** in b11669 the final logit softcap is applied only by the gemma2, gemma3, gemma3n, gemma4, grok, dflash and muse-glimmer graphs; the granite-moe and ernie4-5-moe graph builders have none, even with the metadata key set. So a GGUF run returns uncapped logits.

**What it costs.** `measure_gguf_gap.py --softcap 15` scores three cases against the native model on the same held-out ids: no cap anywhere (section 2); the harness applies the cap to the logits of both sides; and the native model capped (as TSAI's training and eval have it) against the GGUF as the runtime returns it. This ran locally on the CPU on the folded bf16 GGUF of the local run and the six formats quantized from it with the same commands (`gap_softcap_local.json`; its uncapped column reproduces section 2 within 0.0005 bpb, an independent check). Native bits per byte: 1.9507 uncapped, 1.9354 capped.

| Format | Gap, no cap | Gap, harness caps both | Gap, runtime without cap | Top-1 vs native | KL no cap | KL harness | KL without cap |
|---|---|---|---|---|---|---|---|
| bf16 | -0.0002 | +0.0001 | +0.0151 | 96.8% | 0.00784 | 0.00426 | 0.09048 |
| Q8_0 | -0.0002 | +0.0001 | +0.0151 | 96.5% | 0.00794 | 0.00433 | 0.09062 |
| Q6_K | -0.0017 | -0.0014 | +0.0136 | 96.3% | 0.00818 | 0.00451 | 0.09088 |
| Q5_K_M | -0.0019 | -0.0011 | +0.0134 | 95.4% | 0.00961 | 0.00569 | 0.08904 |
| Q4_K_M | +0.0016 | +0.0023 | +0.0169 | 95.3% | 0.01241 | 0.00825 | 0.09118 |
| Q3_K_M | -0.0059 | -0.0049 | +0.0094 | 94.4% | 0.01709 | 0.01197 | 0.09659 |
| Q2_K | -0.0115 | -0.0077 | +0.0039 | 90.6% | 0.04442 | 0.0342 | 0.10529 |

bf16 per language (bits per byte):

| Language | Native | Native capped | Gap, no cap | Gap, harness caps both | Gap, runtime without cap |
|---|---|---|---|---|---|
| bn | 2.1553 | 2.1224 | -0.0041 | -0.0029 | +0.0288 |
| en | 1.6795 | 1.8901 | +0.0086 | +0.0106 | -0.2021 |
| gu | 2.0877 | 2.0601 | -0.0024 | -0.0030 | +0.0252 |
| hi | 1.9079 | 1.8733 | +0.0036 | +0.0033 | +0.0383 |
| kn | 1.8955 | 1.8733 | -0.0023 | -0.0020 | +0.0200 |
| ml | 1.9306 | 1.9043 | -0.0020 | -0.0016 | +0.0242 |
| mr | 1.8401 | 1.8124 | -0.0002 | -0.0001 | +0.0275 |
| pa | 2.3074 | 2.2692 | -0.0015 | -0.0016 | +0.0367 |
| ta | 1.7387 | 1.7040 | +0.0005 | +0.0006 | +0.0352 |
| te | 1.9903 | 1.9684 | +0.0007 | +0.0014 | +0.0225 |

How to read it: if the native side is capped and the runtime is not, the pooled gap is +0.0151 bpb (above 0.01) and the KL is 21 times the harness-capped KL; per language it runs from -0.202 to +0.038, so the bits per byte of a GGUF would not match ours. With the cap applied to the returned logits by the harness the pooled gap is +0.0001. English is +0.0106 in that case, just above 0.01. The top-1 token never changes (the cap is monotone), so greedy decoding is unaffected; scoring and sampling at a temperature are.

What this means for the runtimes: scoring through `llama-cpp-python` (as `measure_gguf_gap.py` and Team 9's `minibench_gguf.py` do) can apply the cap to the returned rows, one line (`row = 15 * tanh(row / 15)`); `minibench_gguf.py` does not do this today (it reads the raw rows), so if the team's eval caps the native logits, as TSAI says, the GGUF side needs the same to compare like with like. `llama-server`'s `/completion` returns probabilities, not logits, so a caller cannot cap them. Serving with temperature in stock llama.cpp or Ollama would sample from the uncapped distribution; a small change to the granite-moe graph and a metadata key would fix it (the gemma3 graph has the pattern), but that is a patched llama.cpp, not the stock one; I have not tried it. The dry run 2 checkpoint was trained without the cap (the G5 code at its commit has none), so for it the capped numbers are a what-if that shows the size of the effect; the production checkpoint will be trained with it.

## Limits
- The fold's fit and every score use text from the same ten files (disjoint documents; 30% of the ids fit, 70% score); text from another source may fit worse. English is the closest to the limit for bf16 (+0.0087 bpb, 89.6% top-1).
- One run per format and one seed: the speed numbers carry no spread, and the three smallest formats are within 2% of each other (627.7 to 634.4 tokens/s).
- The quality evidence is agreement with the native model on held-out text. It is not accuracy: no benchmark here separates the formats on this early checkpoint.
- W8A16 (vLLM) is not run here: **needs GPU run** (CUDA, separate run).
- The Kaggle bf16 GGUF (`11f46281…`) is a different file from the one of the local CPU run (`7cea4b14…`); I did not investigate why, and the measured gaps agree (pooled bf16 gap -0.0002 here, -0.0002 locally).

## Files
`chain_summary.md`, `runs.csv`, `scores.json`, `gap.json`, `manifest_2026-12-03.json` and `a3.json` are the files the Kaggle run wrote; `gap_softcap_local.json` is the local CPU run of section 5. `head_fold_v.json` is the fitted direction `v` of the fold (the export writes it as `head_fold_v.safetensors`, sha256 in the file; the repository guard does not take safetensors files); `check_gguf_logits.py --fold-v` reads either. `export_report.json` has the local input path replaced by `<inputs>`. `mini/` is described in section 3 and `mini_local/` in section 3b. `run.log` is selected console lines (machine line, local paths, install and progress output omitted). `pytest.log` is the CPU test output. `SHA256SUMS` lists the files (without itself).
