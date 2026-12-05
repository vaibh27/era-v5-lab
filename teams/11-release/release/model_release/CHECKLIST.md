# Model release checklist

**Date:** 3 Dec 2026
**Owner of this file:** Release

A model folder goes out only when `model_release.py` passes all five items. The program reads the folder that Quantization's `export_hf.py` writes.

| Item | Passes when | Owner team |
|---|---|---|
| Model card | `README.md` has the metadata header with a licence, languages, pipeline tag and tags. No open place is left | Release, TSAI |
| Tokenizer files | Four files match the hashes in `teams/03-tokenizer/release/SHA256SUMS` | Tokenizer |
| Chat template | `chat_template.jinja` and `tokenizer_config.json` both hold Post-training's template | Post-training |
| Safetensors export | Every tensor fits its shape, with no gap. The index, `config.json` and the largest token id agree | Quantization |
| Checksums | Every file is in `SHA256SUMS` with its right hash. No pickle file goes out | Release |

## Steps

1. Quantization exports the model: `export_hf.py --checkpoint <run> --out <folder> --tokenizer tokenizer.json`.
2. Release puts the approved card in the folder as `README.md`.
3. Release runs `model_release.py <folder> --assemble`. It adds the frozen settings, the template and `SHA256SUMS`.
4. TSAI approves the folder, and uploads it.

## What the program does not check

- It does not load the model. Quantization's `--verify` compares the export with the model.
- It does not judge the text of the card. TSAI approves it.
- It does not check GGUF files. Quantization's packager checks them.

## What it found on 3 Dec 2026

Release exported a small model with random weights on a CPU. The safetensors item passes. The export writes its own `tokenizer_config.json`, with no chat template. It also writes its own `generation_config.json`, with one end token. The frozen file has two. `--assemble` puts the frozen files in their place, and then every item passes except the model card.

## Open

| What | Owner |
|---|---|
| The open places of the model card, the licence and the model name | TSAI, and the teams that the card names |
| May `export_hf.py` copy the frozen settings, so that the export is right on its own? | Quantization |
| Should a base model without post-training ship the chat template? | TSAI, Post-training |
