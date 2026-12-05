# T12 R1: keep the head bias in the GGUF (fold), native against the bf16 GGUF (3 Dec 2026)

Author: SomaKorada07 (Team 12, Quantization). Hardware type: CPU only. Checkpoint: dry run 2 (`dryrun2-1234`, step 1,221), `model.safetensors` sha256 `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9`.

TSAI asked on #1294 (after Team 9's #1296 found the GGUF 0.73 bpb from the native model): fix the export so the head bias is kept, show native against the bf16 GGUF within 0.01 bpb, then measure each quantized format against that. This folder is the first two parts. The quantized formats come next, on the folded export.

## What the fix is
The KAS head computes `logits = W h + b` (`b` = `head.unigram`, one value per token). Granite MoE Shared and llama.cpp have no output bias. `export_hf.py --fold-head-bias --fold-texts <dir>` fits one direction `v` with `h . v` about 1 over G5's final normalized hidden states on calibration text, and writes `lm_head.weight = W + b v^T` (fp32 sum, cast to bf16 once). No bias tensor and no new tensor: stock llama.cpp loads it. The fit is an approximation: it is exact only if `h` has a constant direction. Here it has one (`h . v` mean 0.99904, std 0.03096 on 24,690 calibration rows). The router bias is still dropped (Granite cannot hold it); its cost is inside the gap below.

## Result: native against the GGUF, bits per byte
Same held-out token ids, same windows, G5 in fp32 with its bias against each bf16 GGUF through `llama-cpp-python` 0.3.36 (`scripts/measure_gguf_gap.py`). 53,566 held-out tokens, 454,013 bytes, 10 languages, never used for the fit.

| | bits per byte | Gap to native | Top-1 agreement with native | Mean KL (nats) |
|---|---|---|---|---|
| Native | 1.9507 | | | |
| **Folded bf16 GGUF** (this export) | 1.9505 | **-0.0002** | 96.8% | 0.00784 |
| Packaged bf16 GGUF, head bias dropped (the one #1296 measured) | 2.6443 | +0.6936 | 0.8% | 3.64739 |

Per language:

| Language | Native bpb | Folded gap | Folded top-1 | Dropped gap |
|---|---|---|---|---|
| bn | 2.1553 | -0.0041 | 99.9% | +0.5037 |
| en | 1.6795 | +0.0086 | 89.7% | +0.8382 |
| gu | 2.0877 | -0.0024 | 97.3% | +0.9191 |
| hi | 1.9079 | +0.0036 | 99.9% | +0.9324 |
| kn | 1.8955 | -0.0023 | 98.4% | +0.6327 |
| ml | 1.9306 | -0.0020 | 96.5% | +0.6197 |
| mr | 1.8401 | -0.0002 | 99.6% | +0.7798 |
| pa | 2.3074 | -0.0015 | 98.6% | +0.6524 |
| ta | 1.7387 | +0.0005 | 93.6% | +0.5053 |
| te | 1.9903 | +0.0007 | 94.9% | +0.6957 |

The folded GGUF is within 0.01 bpb of native on the pooled text and on every language; the largest gap is en at +0.0086, which is close to the limit, and that language has the lowest top-1 agreement (89.7%). The dropped GGUF is +0.50 to +0.93 per language, the same loss as #1254 (+0.49 to +0.96) and #1296 (+0.73).

## Checks on the export (`run.log`, `export_report_fold.json`, `a3_fold.json`)
- A1 with the router bias zeroed: PASS (4096/4096 same top-1, 9.2e-05). A1 tests the unfolded wiring; the fold is applied after it. A1 as trained fails because Granite cannot hold the router bias, as before.
- On G5's own fp32 forward pass, 53,566 held-out ids: the fold costs 0.00399 nats per token against G5 with its bias (bias dropped: 4.0728), top-1 0.9763 (dropped 0.0081).
- **A3 (llama.cpp bf16 GGUF against G5 with the folded head): FAIL by a small margin**: same top-1 on 16/16 prompts, max log-probability difference 0.0589 against the 0.05 limit (without the fold the same test gave 0.0132). The limit was never calibrated on a trained checkpoint, and the folded head has a larger logit scale; I report it as measured and did not change the limit.

## Limits
- The fit and the scores use text from the same ten files (disjoint documents; 30% of the ids fit, 70% score). Text from another source may fit worse. English, the closest to the limit, is the one to watch.
- 8,000 ids per language here; the tool's default is 20,000.
- Measured on CPU with `llama-cpp-python`, not on the GPU run of #1294. The GGUF is the same file either way; the speed numbers are not taken from this run.
- The packaged dropped GGUF (`era-v5-dryrun2-BF16.gguf`) carries the Ollama packaging (remapped vocabulary); the ids are fed directly, so only the weights matter.
- Only bf16 is measured here. The quantized formats against this baseline are the next step.

## Commands
```bash
python teams/12-quantization/scripts/export_hf.py --checkpoint <inputs>/model.safetensors --out <hf> --tokenizer <inputs>/tokenizer.json --verify 8 \
    --drop-router-bias --fold-head-bias --fold-texts <texts> --fold-tokens 8000
python teams/12-quantization/scripts/quantize_eval.py --checkpoint <inputs>/model.safetensors --tokenizer <inputs>/tokenizer.json --name dryrun2-fold \
    --formats bf16 --limit 4 --work <work> --ngl 0 --drop-router-bias --fold-head-bias --fold-texts <texts> --fold-tokens 8000 --no-record
python teams/12-quantization/scripts/measure_gguf_gap.py --checkpoint <inputs>/model.safetensors --tokenizer <inputs>/tokenizer.json --texts <texts> \
    --gguf folded_bf16=<folded bf16 gguf> --gguf dropped_bf16=<packaged bf16 gguf> --tokens 8000 --window 512 --out gap_fold.json
```
CPU tests: `python -m pytest teams/12-quantization/scripts/test_export_hf.py test_quantize_eval.py test_measure_gguf_gap.py` (`pytest.log`).

## Files
`gap_fold.json` is the output of `measure_gguf_gap.py`; its `ggufs` field had the local paths and is replaced by file names and sha256 (the script now writes it that way). `export_report_fold.json` is the parts of the export report that matter, without the local checkpoint path. `a3_fold.json` is the A3 result as written. `run.log` is selected console lines (machine line, local paths and progress omitted). `SHA256SUMS` lists the files (without itself).
