# Deletion Tuning quantization tests: run log (3 Dec 2026)

Team 12 (Quantization). TSAI's production-readiness task: run the Deletion Tuning quantization tests and post the logs. The tests are `teams/12-quantization/dt_quant/test_dt_on_quantized.py` (the only test file that combines DT with quantization; Team 10's `dt/tests` do not touch quantization).

## Command and result
```bash
python -m pytest teams/12-quantization/dt_quant/test_dt_on_quantized.py -v -p no:cacheprovider
```
Run from the repository root at `main` `9b6d18290689`, on the CPU, with no download: toy Qwen3 models, and `gguf-py` for the reference quantizers. **22 passed, 1 warning in 18.67s** (0 failed, 0 skipped: every optional dependency was installed so that no test skips). Full log: `pytest.log`; versions: `versions.txt`.

| What the tests check | Tests |
|---|---|
| Block quantizers against `gguf-py` (Q8_0, Q4_0), error ordering, zero blocks, block-multiple check | 4 |
| The packed masked layer: quantized weight times the hard mask, llama.cpp block sizes, bake and regulariser on packed layers, gradients through the packed path equal the plain path | 6 |
| Memory accounting (toy model; DT state counted only for DT arms) | 2 |
| Every arm end to end on a toy Qwen3, determinism of the DT arm, arm-name rules, the prior at the real eta, zeroed weights and the threshold, half-precision refusal on quantized arms | 6 |
| Statistics and the Team 10 note: paired bootstrap, every number in the note comes from the results, coverage lists none and all-zero parameters, the gradient-coverage section | 4 |

## Notes
- The one warning is in the test itself (`test_bake_and_regulariser_work_on_packed_layers`, line 76: `float()` of a tensor that requires grad; PyTorch advises `.detach()`); it changes no result.
- Paths in the log are rewritten to `<repo>`, and the platform line is omitted.

## Limits
- These are CPU unit tests on toy models. They do not re-run Deletion Tuning on a real quantized model; the real-model results are in the earlier results-only PR (#193).
- One run, one environment (see `versions.txt`).
