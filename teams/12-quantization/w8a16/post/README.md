# W8A16 run of dryrun2-1234: log, model file shas, and the two result numbers

The procedure of `../kaggle_cells_w8a16_run.md` was run on one local GPU (1 GPU, 22 GB, a GPU of compute capability 8.0 or higher, which `experts_int8` requires) instead of Kaggle. Both runs (bf16 baseline and W8A16 = vLLM `experts_int8`) completed with exit code 0, and Team 9's `minibench_compare.py` produced `compare.json`.

Software: vLLM 0.33.0, torch 2.14.0+cu130, Python 3.12 (uv venvs). Settings: `--dtype bfloat16 --profile quick --batch 4`, `max_model_len` 2048, `enforce_eager`. Both runs on the same GPU.

## The two result numbers (W8A16 minus bf16)

| Number | Value |
|---|---|
| Held-out bits per byte delta (`heldout_bpb_delta["val/bpb"]`) | **+0.000282** (0.0002823984) |
| Largest task gold-text bits per byte delta | **+0.01282** on `arith_v1_sub2`, 95% interval [-0.00400, +0.04129] (the interval includes 0) |

The 20-item task with the largest delta has a 95% interval that includes 0.

For the reader: the largest task difference comes from a 20-item task and is not distinguishable from zero. The README of the procedure puts the scoring-path noise floor at 0.0022 bits per byte on a task and 0.00001 on the held-out text, so the held-out delta (0.00028) is above that floor but very small, and `arith_v1_sub2` is above the floor with an interval too wide to call.

Per-task gold-text bits per byte delta (W8A16 minus bf16), from `compare.json`; accuracy deltas are one or two items (this checkpoint is at chance on the multiple-choice tasks):

| Task | gold bpb delta | 95% interval | accuracy delta (points) |
|---|---|---|---|
| arc_challenge_cloze | +0.00043 | [-0.00091, +0.00156] | 0.0 |
| arc_easy_cloze | -0.00008 | [-0.00081, +0.00069] | 0.0 |
| arith_v1_add2 | -0.00024 | [-0.00408, +0.00419] | 0.0 |
| arith_v1_add2_deva | +0.00092 | [-0.00111, +0.00297] | 0.0 |
| arith_v1_add3 | -0.00523 | [-0.01340, +0.00052] | +5.0 |
| arith_v1_mul2x1 | +0.00318 | [-0.00024, +0.00694] | 0.0 |
| arith_v1_sub2 | +0.01282 | [-0.00400, +0.04129] | 0.0 |
| hellaswag_cloze | +0.00003 | [-0.00076, +0.00104] | 0.0 |
| humaneval_gold | +0.00034 | [-0.00011, +0.00079] | gold text only |
| mbpp_gold | -0.00009 | [-0.00069, +0.00059] | gold text only |
| milu_Bengali_cloze | +0.00080 | [-0.00025, +0.00165] | 0.0 |
| milu_Hindi_cloze | -0.00015 | [-0.00131, +0.00126] | 0.0 |
| milu_Tamil_cloze | -0.00067 | [-0.00125, -0.00020] | 0.0 |
| milu_Telugu_cloze | -0.00038 | [-0.00078, +0.00009] | 0.0 |
| mmlu_cloze | -0.00000 | [-0.00064, +0.00067] | 0.0 |

## Model file shas

Inputs (the dryrun2-1234 run folder):

| File | sha256 |
|---|---|
| `checkpoint.pt` | `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac` |
| `manifest.json` | `b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124` |

The Hugging Face export made by `export_hf.py ... --verify 8 --drop-router-bias --drop-head-bias`:

| File | sha256 |
|---|---|
| `model.safetensors` | `cb545b17793fd721eefc554afda20dc325e886a40dd54d87d353b6ab33c3b129` |
| `config.json` | `994ec70c333222c0458cd74241d649a940a29130db21438d23028b8a15987c85` |
| `generation_config.json` | `bebc41cc75ef5f8459421c8a19332b15bcea064c7df775e6ee08845fb5d4ec72` |
| `tokenizer_config.json` | `55fa5e3e34e26e7f5908b86d454859926aa2d10d1a3599b6a013eafc60384c9f` |
| `tokenizer.json` | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` |

All seven match the values expected in the procedure. Export check: `A1` (router bias as in the checkpoint) fails as documented, because Granite cannot hold the router bias; `A1 with router_bias zeroed` passes (max logit difference 2.67e-05, same top-1 on 512/512 positions).

## Gated dataset
The gated set is `ai4bharat/MILU` at revision `846d7016558b` (Hindi, Telugu, Tamil, Bengali test files). It was fetched with the Hugging Face read token of an account that accepted its terms (token used only for the staging step, see `gated_set_log.txt`; the two runs then read the staged cache offline).

## Files in this folder
| File | What |
|---|---|
| `vllm_bf16.json` | sidecar of the bf16 baseline (`quantization: none`, `dtype: bfloat16`, vLLM 0.33.0) |
| `vllm_W8A16.json` | sidecar of the W8A16 run (`quantization: experts_int8`, `dtype: bfloat16`, vLLM 0.33.0) |
| `compare.json` | Team 9's paired comparison (item by item, 95% intervals) of the two sidecars |
| `gated_set_log.txt` | which gated set was used, how access was obtained, and the dataset staging output (revisions of all six datasets) |
| `console_bf16.txt` | last 30 lines of the bf16 console |
| `console_W8A16.txt` | last 30 lines of the W8A16 console; shows "Using TRITON Int8 MoE backend", i.e. the quantized path was taken |

Redactions in the consoles: the GPU name is replaced by "1 GPU, 22 GB" and local paths are replaced by `<work>`, `<lab>` or `<path>`.

## Notes on the log
- **The `ValueError: Tokenizer not available when skip_tokenizer_init=True` in both consoles is a vLLM WARNING, not a failure.** `minibench_vllm.py` starts vLLM with `skip_tokenizer_init=True` and passes token ids made with the frozen tokenizer; vLLM's chat-template warmup ("Chat template warmup failed") finds no tokenizer, logs it and continues. Both runs end with `wrote out/vllm_*.json: ..., 15 tasks, 1 GPU, 22 GB`.
- **One environment deviation:** the first bf16 attempt stopped in vLLM's FlashInfer top-k sampler warmup, which tried to JIT-compile and did not find `ninja`. Both runs were then made with `VLLM_USE_FLASHINFER_SAMPLER=0` (and the venv `bin` on `PATH`). This only affects token sampling, which this evaluation does not use (it scores prompt log-probabilities), and it was the same for both runs.
- The local `era-v5-lab` checkout (commit `bd7da834`, which already contains the `w8a16` folder) was used instead of cloning; the checkpoint and manifest were read from local files instead of signed links. Runs used `HF_HUB_OFFLINE=1` from the dataset cache staged beforehand.
- The sidecar JSON files were pretty-printed (formatting only; content equal to what the run wrote).
