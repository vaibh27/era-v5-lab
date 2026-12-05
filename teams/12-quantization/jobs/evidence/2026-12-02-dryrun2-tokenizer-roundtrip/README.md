# Dry run 2, real checkpoint: the tokenizer round trip on the bf16 GGUF (2 Dec 2026)

Team 12 (Quantization). #1227 listed this as not run (`tokenizer_roundtrip` was null because the job's commands do not pass `--roundtrip`). This is that check, run once on the real checkpoint's GGUF, with the repository's own tool. Every number below is read from the files in this folder.

## What was run
```bash
python teams/12-quantization/scripts/quantize_eval.py --checkpoint ./inputs/dryrun2-1234/model.safetensors --tokenizer ./inputs/tokenizer.json \
  --spec ./inputs/dryrun2-1234/manifest.json --eval teams/12-quantization/prompts/eval_own_20.json --work ./work --formats bf16 --roundtrip --no-a3 \
  --no-record --scores-out ./rt/scores_rt.json --llama-bin ./work/llama.cpp-b11669/build/bin --verify 16 --drop-router-bias --drop-head-bias
```
The Granite export, bf16 only, so the flow stops after the bf16 GGUF; `--roundtrip` then runs `teams/12-quantization/tokenizer/gguf_roundtrip.py` on that GGUF, which streams Team 3's held-out text from Hugging Face at pinned dataset commits (no benchmark text) and compares llama.cpp's token ids with those of `tokenizer.json`. `--no-record` keeps the run out of `runs.csv`. The run exited 0 in about 5.5 minutes (log in `run.log`).

- **GGUF:** `dryrun2-1234-10e2f017-bf16.gguf`, sha256 `ca5c0ef353ea6ba7ffdca9f0a2b26266d708833f7a5de2606c95d6d28811ce86`. It **equals** the bf16 GGUF of run 1 in #1220 (`granite/prompts/summary.json`, `gguf_sha256` for bf16), so the check is on the same file that was scored.
- **Tokenizer:** `tokenizer.json` sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (frozen p1536). Weights: `model.safetensors` sha256 `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9`.
- **llama.cpp:** b11669 (`620d222`); pre-tokenizer set by name, `granite-embed-multi-97m`, as in `tokenizer/convert_frozen.py`.

## Result (`gguf_roundtrip_dryrun2-1234-10e2f017.md`, `.json`)
| | This run |
|---|---|
| Lines tested | 20,400 (22 sets: English and 11 Indic scripts, 5 other languages, ZWJ/ZWNJ, NFD, old-style chillu, Python) |
| Raw pass: lines with different ids | **3,075**, of which 3,074 on lines the normalizer changes and 1 on a line it does not (set `rus_Cyrl`) |
| Normalized pass (llama.cpp on the normalized text) | 1 of 20,400 lines differ; 0 differ from HF's own pipeline |
| GGUF decode errors | 0 |
| Special tokens | 356/356 exact |
| Whole vocabulary (131,072 ids) | text equal for all 131,072; own-text tokenization gives HF's ids for 129,575 of 129,581 whole-text tokens; **6 tokens differ** (all-capital words with an accented capital ending in an ASCII capital) |
| Script verdict (exit code) | **1**: differences the dropped normalizer does not explain, on lines or in the whole-vocabulary check: read the report |

## Same as the committed report for the frozen tokenizer
`teams/12-quantization/results/gguf_roundtrip_p1536.md` (the frozen p1536 tokenizer) gives the same headline numbers: 3,075 of 20,400 lines with different ids (3,074 on lines the normalizer changes, 1 on lines it does not), 0 decode errors; specials 356/356 exact; 6 bad ids of 131,072 in the whole-vocabulary check. **Identical.** So the real checkpoint's GGUF introduces no difference beyond the ones already recorded for this tokenizer. Those differences are: the GGUF format has no normalizer (so the serving app must normalize before llama.cpp), one `rus_Cyrl` test line, and 6 vocabulary tokens that llama.cpp's `granite-embed-multi-97m` pre-tokenizer splits differently. The script's own gate (same ids on every line and every vocabulary token) is **not met**, as it already was for p1536; this PR does not change that.

## Limits
- One GGUF (the Granite export, bf16). The ERNIE export has the same tokenizer but its GGUF was not round-tripped separately.
- The `llama-tokenize` column is "not run" (the optional second tool); the check uses llama-cpp-python 0.3.36.
- This is the tokenizer round trip only. The Ollama smoke test and a KV-cache run on the real GGUFs are **not** done.
- `scores_rt.json` is this run's score file; its bf16 20-item score (0.0) is the same as in #1220. The round-trip files hold counts, line indices, ids and hashes only, never line text (the JSON has no non-ASCII character).
- The hardware is "one 64 GB laptop"; the paths in the logs are rewritten to `.` and `<repo>`.
