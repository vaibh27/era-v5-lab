# Design Task 4 · Telugu tokenizer experiments

## Design 4 answer

Unit set A: p1536 subword BPE. Unit set B (Hybrid128): the same 131,072 entries, with 128 late Telugu merges replaced by 101 whole Telugu words and 27 longer merges. At 71.7M parameters, 100M targets and seeds 1010 and 2026, B is 0.00094 bpb lower (0.17%), less than B's own seed spread (0.00172). Inconclusive: no reason from this test to change p1536. A Telugu-only 32K vocabulary (Vemana) is 0.0073 bpb worse (1.29%) at 33.6M parameters, not at equal size. This test cannot tell the effect inside V5's multilingual mix, at V5's depth and context, or past 100M targets. All runs used float16 autocast on Kaggle T4 GPUs.

## Setup

Both comparisons train from random initialization on public FineWeb-2 Telugu text. The transformer body has 12 layers, width 384, six attention heads and a 256-token context. Seeds are 1010 and 2026. Each model makes one pass over its prepared stream. Training runs on Kaggle T4 GPUs with float16 autocast and a gradient scaler, which skipped 5 to 8 updates per run. Held-out bits per byte (BPB) uses the same 600 documents and 4,211,771 UTF-8 bytes within each comparison.

See the objectives for [experiment 1](exp1/OBJECTIVE.txt) and [experiment 2](exp2/OBJECTIVE.txt).

Scored held-out tokens per arm come from `python3 count_eval_tokens.py /path/to/eval.json`, which prints the file's sha256 and, for each arm, the sum of its stored segment ids (BOS is input only).

## 0. Small pilot: why Hybrid128 went forward

The Hybrid128 entries were chosen on 4,614 FineWeb-2 Telugu training-split documents (revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, `tel_Telu/train/000_00000.parquet`): 14 row groups (4, 13, 31, 67, 120, 235, 400, 610, 805, 1030, 1250, 1500, 1750, 1900) plus a 700-document fit slice. The choice of 128 entries, rather than 16, 32 or 64, then used compression on a separate 1,193-document corpus from the FineWeb-2 test split, which contains the 300 pilot documents below. The 600 Kaggle held-out documents match none of the fit documents, the 1,193-document corpus or the pilot documents by sha256.

Before the Kaggle runs, a small MLX model (8,494,016 parameters, context 96, 128 training documents per seed) scored three candidates against frozen p1536 on 300 held-out documents. Lower is better.

| Arm | BPB seed 1010 | BPB seed 2026 | Mean | Mean vs frozen |
|---|---:|---:|---:|---:|
| Frozen p1536 | 1.28557 | 1.28690 | 1.28623 | |
| Hybrid16 | 1.28154 | 1.27285 | 1.27720 | -0.00904 |
| Hybrid128 | 1.27694 | 1.26948 | **1.27321** | **-0.01302** |
| Telugu32 | 1.28099 | **1.26794** | 1.27447 | -0.01177 |

Hybrid128 had the lowest mean BPB, so it went to Kaggle. Telugu32 was lower on seed 2026 alone and was not taken forward. The choice of 128 entries used the tokenization of these 300 documents, so this pilot score is exploratory. Files: [pilot/](pilot/) holds the per-seed results (`neural-<arm>-<seed>.json`), the paired summaries with 95% intervals (`neural-summary-<arm>.json`), and the two scripts. Each run was `benchmark.py <tokenizer.json> <seed> --test neural-test.json --train-docs 128 --test-docs 300 --output neural-<arm>-<seed>.json`, then `neural_summary.py <arm>`. The inputs are pinned FineWeb-2 rows and are not committed; the result files record their hashes (`input_sha256` `6f28f5ea…`, `test_sha256` `23a37cea…`). To rerun, `benchmark.py` expects `inputs.json` (1,000 training rows) and the frozen p1536 `tokenizer.json` in this experiment folder, and `neural_summary.py` expects `neural-test.json` (the 300 test documents) beside it in `pilot/`.

## 1. Frozen p1536 vs Hybrid128

1. Download the [frozen p1536 tokenizer](../../../03-tokenizer/release/README.md#1-get-it). Run `python3 exp1/rebuild_tokenizers.py /path/to/tokenizer.json /path/to/tokenizer-assets`. This checks the released tokenizer hash and reconstructs the exact Hybrid128 and Telugu32 assets. Telugu32 is required by the preparation notebook, but was only an auxiliary pilot arm.
2. Run [01_prepare_dataset.ipynb](exp1/01_prepare_dataset.ipynb) on CPU with internet access, with the three tokenizer JSONs attached as an input. It reads pinned public FineWeb-2 rows and produces the prepared token streams, evaluation segments and manifest.
3. Attach that notebook's output to [04_train_frozen_hybrid_100m_two_gpus.ipynb](exp1/04_train_frozen_hybrid_100m_two_gpus.ipynb) and select GPU T4 x2. It runs both tokenizers for seed 1010, then both for seed 2026.

[Full results](exp1/frozen-vs-hybrid128.json). Both arms use a 131,072-entry vocabulary and 71,682,816 model parameters. The 100M-target budget covers 110,041 complete training documents (884.8 MB) for frozen p1536 and 110,381 (887.8 MB) for Hybrid128, so the two arms do not see exactly the same text. Hybrid128 lowered BPB by 0.02% on seed 1010 and 0.31% on seed 2026, a 0.17% mean. With two seeds and that spread, the result is inconclusive.

Scored held-out tokens: frozen p1536 474,959 and Hybrid128 472,895 over 2,695 segments. Evaluation file `eval.json` (notebook 01 output) sha256 `70c17f04077216a05b071ec9d09fe5722d1b6dd02f6935e0eba8e61d40038833`.

## 2. Hybrid128 vs Vemana tokenizer

1. Attach the original CPU preparation output to [05_prepare_matched_vemana.ipynb](exp2/05_prepare_matched_vemana.ipynb) and enable internet. It validates the source manifest and downloads the pinned Vemana tokenizer from Hugging Face. It keeps the same 110,381 complete training documents for both arms and validates the original Hybrid128 token IDs.
2. Attach the matched-data output to [06_train_matched_vemana.ipynb](exp2/06_train_matched_vemana.ipynb) and select GPU T4 x2. Both models use the same raw input documents, 887,825,453 bytes in the same order. The native vocabularies produce different token counts, parameter counts and numbers of optimizer updates. Hybrid128 has 71.7M parameters and Vemana 33.6M, so this is not a comparison at equal model size. The experiment uses Vemana's tokenizer with a randomly initialized model.
3. Both arms are scored with common text boundaries that fit both tokenizers. The held-out bytes match experiment 1, but some segment boundaries differ, so compare BPB within each experiment.

[Full results](exp2/hybrid128-vs-vemana.json). The JSON files record per-seed scores, throughput, training seconds, peak allocated GPU memory, skipped updates and input fingerprints.

- Training bytes per second: Hybrid128 77.1k to 78.5k, Vemana 146.5k to 147.7k.
- Vemana's 33.6M parameters and 75.8M training targets are below the brief's floors of 49M parameters and 100M targets.
- Scored held-out tokens: Hybrid128 472,918 and Vemana 350,228 (25.9% fewer) over 2,711 shared segments. These counts and the sha256 `98df9f8eed96320394089a1ae1f4a277660898753c6f53638e79bcbe8e21dbb5` come from rebuilding the shared `eval.json` locally with notebook 05's own code from the experiment 1 file. Run `count_eval_tokens.py` on the notebook 05 output to confirm against the Kaggle copy.
- The Vemana tokenizer is Apache-2.0 on its model card at revision `ee3b5196f60a0a17da65b97db575f9a48ae97f13`. The card lists FineWeb-2 as training data, so its vocabulary may have seen this test split.

## 3. Refreshing 32 Telugu entries

[Continuation experiment and results](exp3/README.md). The refresh saved tokens on later politics articles and increased BPB on both seeds.
