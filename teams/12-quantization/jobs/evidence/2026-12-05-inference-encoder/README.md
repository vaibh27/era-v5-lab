# Inference encoder for p1536 and the classed GGUF round trip (Team 12 with Team 3, plan of 5 Dec)

Author: SomaKorada07 (Team 12). Hardware: CPU only. Agreed plan: Team 3's choice, ids from the encoder only, no llama.cpp text-in patch.

## What was run
- `tokenizer/encoder_check.py` on the frozen p1536 `teams/03-tokenizer/release/tokenizer.json` (sha256 `e6b93a93…a64b`), a bf16 GGUF of dry run 2 converted with pre-tokenizer `granite-embed-multi-97m`, llama.cpp b11669, the 20,400 held-out test lines of `gguf_roundtrip.py` (22 sets, pinned commits) and a llama-server of the same build on that GGUF. Report: `results/encoder_check_p1536.md` and `.json`. Log: `check.log` (exit 0, verdict pass).
- `tokenizer/test_encoder.py`: 7 CPU tests, `pytest.log` (7 passed).

## Results
| Check | Result |
|---|---|
| Encoder ids = training shards' ids (`encode_batch_fast`, `add_special_tokens=False`) | 20,400 of 20,400 lines (1,574,043 tokens) |
| `decode(ids)` = normalized line | 20,400 of 20,400 |
| llama.cpp detokenize of the encoder's ids = encoder decode | 20,400 of 20,400 |
| llama-server: `/detokenize` of ids; `/completion` with an id prompt | 0 of 440 lines differ; 13-id prompt evaluated 13 tokens |
| Text into llama.cpp (not the serving path): lines with other ids | 3,075 of 20,400: normalizer 3,074, case rule 1 (rus_Cyrl), both 0, **unexplained 0** |
| Vocabulary tokens llama.cpp cuts differently | 6 of 129,581, all case rule: 25312, 30697, 38207, 38969, 55750, 109524 (Team 3's ids) |

A difference is "explained" when a simulation (tokenizer.json with no normalizer and with llama.cpp's split pattern) gives exactly llama.cpp's ids. It does on every differing line and token.

Correction to the plan: the plan said llama.cpp applies NFC only. The simulation has no normalization at all, not even NFC, and still reproduces llama.cpp's ids on all 593 NFD lines the normalizer changes. So llama.cpp applies no normalization here; the conclusion (send ids) is unchanged.

## Rerun
```bash
python teams/12-quantization/tokenizer/encoder_check.py --gguf <p1536 GGUF> --llama-cpp <llama.cpp b11669> \
    --work <gguf_roundtrip.py --work> --out teams/12-quantization/results [--server http://127.0.0.1:8093]
python -m pytest teams/12-quantization/tokenizer/test_encoder.py -v
```
Versions: Python 3.12.13, tokenizers 0.22.2, llama-cpp-python 0.3.36, llama.cpp b11669.

## Files
`check.log`, `pytest.log`, `SHA256SUMS` (covers this folder and the two report files in `results/`).
