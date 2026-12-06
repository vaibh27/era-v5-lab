# Production encoder checks on p1536: closure item 1

**Result: PASS.** Tokenizer `release/tokenizer.json` sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; dictionary = the production byte table of that file. tokenizers 0.23.3, Python 3.13.18, CPU.

| check | result | detail |
|---|---|---|
| R round trip (text, byte table, re-encode) | PASS | 24/24 cases |
| D determinism (repeats, batch, fresh process 1 vs 4 threads) | PASS | id stream sha256 c041400fd8e5a775… repeats True, batch True, 1 thread True, 4 threads True |
| S1 356 specials, ids = release/special_slots.json | PASS | 356 specials, 356 rows compared |
| S2 eos 130822 = <|endoftext|> | PASS | '<&#124;endoftext&#124;>' |
| S3 each special string alone -> its one id; table row = its UTF-8 | PASS | 356/356 |
| S4 no special id inside ordinary fixture text | PASS | none |
| S5 look-alikes never give a G10 marker or eos | PASS | 9 strings, none gives a G10 marker or eos |
| N1 NOTE: literal baseline-special strings in text | NOTE | encode to a special id: <think>=128512, </think>=128601, <tool_call>=130174. Not G10 markers. A writer that rejects interior special ids drops a document containing them; encode ordinary text with the tokenizer's encode_special_tokens=True, or escape it upstream (G1/G2). |
| S6 ids 0..131071 all have a non-empty table row | PASS | 131072/131072 rows |
| S7 encoder adds no bos/eos (writer appends one eos per doc) | PASS | add_special_tokens=True gives 13 ids = without: True |

Fixture for G1/G2 (expected ids and decoded bytes, 24 cases): `fixture_p1536.json`.

KE2's top-1M dictionary (457fea39) and encoder v2 (f88045b1) are not public yet. When they are, swap `Encoder` and rerun: the same checks apply.
