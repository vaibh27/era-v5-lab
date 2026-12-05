# Gap table

> dry run 2 step 1,221 (8.4M real tokens): scores near chance are expected

weights sha256 `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9` (stages/strip.json)
guards: RELAXED: --drop-head-bias (the GGUF is not the checkpoint as trained; every gap is against the bf16 GGUF of the same export)
own 20 items (G12 own, through llama-server; NOT eval-mini): `<run-checkout>/teams/12-quantization/prompts/eval_own_20.json` sha256 `5d4fec16221c3d2d`; score = fraction correct, gap = format minus bf16 GGUF, from each q/<format>/scores.json

| format | size GB | bpw | n | score | gap | mcq gap | numeric gap | tok/s | A1 as trained | A1 router_bias zeroed | A3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 0.61 | 16.0 | 20 | 0.0 | +0.0 | +0.0 | +0.0 | 134.1 | True | None | True |
| Q8_0 | 0.32 | 8.58 | 20 | 0.0 | +0.0 | +0.0 | +0.0 | 237.4 | True | None | True |
| Q6_K | 0.27 | 7.09 | 20 | 0.0 | +0.0 | +0.0 | +0.0 | 256.9 | True | None | True |
| Q4_K_M | 0.22 | 5.69 | 20 | 0.0 | +0.0 | +0.0 | +0.0 | 279.1 | True | None | True |

## Team 9 mini-benchmark v1

| Format | Profile | Pooled bpb | Change from bf16 |
|---|---|---:|---:|
| bf16 | quick | 2.7406 | +0.0000 |
| Q8_0 | quick | 2.7403 | -0.0002 |
| Q6_K | quick | 2.7411 | +0.0005 |
| Q4_K_M | quick | 2.7420 | +0.0014 |

Per-slice bpb and paired item score intervals are in `gap.json`. Diagnostic, not cleared for contamination: arc_challenge_cloze, arc_easy_cloze, hellaswag_cloze, humaneval_gold, mbpp_gold (`minibench/diagnostic/` in metrics.jsonl).

Native weights to bf16 GGUF (pooled bpb, bf16 GGUF minus native): +0.7256

Full copy (Team 9 scorer, score_full.v1.json): not scored (needs a store input)
Watcher: no watcher score given (--watcher-json): not compared

Commands:
- bf16: `python <run-checkout>/teams/12-quantization/scripts/quantize_eval.py --checkpoint <work>/out/loop/weights/model.safetensors --tokenizer <lab>/step0-dr2/inputs/tokenizer_p1536.json --eval <run-checkout>/teams/12-quantization/prompts/eval_own_20.json --formats bf16 --work <work>/work --runs-csv <work>/out/loop/runs.csv --scores-out <work>/out/loop/q/bf16/scores.json --verify 16 --name loop --spec <work>/out/loop/weights/manifest.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --drop-head-bias --target ernie4_5_moe --llama-bin <llama.cpp-b11669-bin> --no-record`
- Q8_0: `python <run-checkout>/teams/12-quantization/scripts/quantize_eval.py --checkpoint <work>/out/loop/weights/model.safetensors --tokenizer <lab>/step0-dr2/inputs/tokenizer_p1536.json --eval <run-checkout>/teams/12-quantization/prompts/eval_own_20.json --formats Q8_0 --work <work>/work --runs-csv <work>/out/loop/runs.csv --scores-out <work>/out/loop/q/Q8_0/scores.json --verify 16 --name loop --spec <work>/out/loop/weights/manifest.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --drop-head-bias --target ernie4_5_moe --llama-bin <llama.cpp-b11669-bin> --no-record`
- Q6_K: `python <run-checkout>/teams/12-quantization/scripts/quantize_eval.py --checkpoint <work>/out/loop/weights/model.safetensors --tokenizer <lab>/step0-dr2/inputs/tokenizer_p1536.json --eval <run-checkout>/teams/12-quantization/prompts/eval_own_20.json --formats Q6_K --work <work>/work --runs-csv <work>/out/loop/runs.csv --scores-out <work>/out/loop/q/Q6_K/scores.json --verify 16 --name loop --spec <work>/out/loop/weights/manifest.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --drop-head-bias --target ernie4_5_moe --llama-bin <llama.cpp-b11669-bin> --no-record`
- Q4_K_M: `python <run-checkout>/teams/12-quantization/scripts/quantize_eval.py --checkpoint <work>/out/loop/weights/model.safetensors --tokenizer <lab>/step0-dr2/inputs/tokenizer_p1536.json --eval <run-checkout>/teams/12-quantization/prompts/eval_own_20.json --formats Q4_K_M --work <work>/work --runs-csv <work>/out/loop/runs.csv --scores-out <work>/out/loop/q/Q4_K_M/scores.json --verify 16 --name loop --spec <work>/out/loop/weights/manifest.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --drop-head-bias --target ernie4_5_moe --llama-bin <llama.cpp-b11669-bin> --no-record`
