# Production encoder checks on p1536 at corpus scale: closure item 1

**Result: PASS.** Same encoder and byte table as `results_p1536.md` (24 fixture cases), here on real documents. Tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, tokenizers 0.23.3, CPU.

- sample-1pct (TSAI, zip sha256 `59fa869f…`): 11,200 docs, 10,322,352 tokens, 18.2 s.
- sample v0 held-out (private; counts only): 14,459 docs, 58,423,619 bytes, 12,504,547 tokens, id stream sha256 `4a089e28217c3ddc9b010a36075ae0227bcde87faeda049d9ee9a02f85f00c16`.

| check | result | detail |
|---|---|---|
| C1a every doc ends in one eos, no special id inside | PASS | 11,200 docs: 0 without eos, 0 with a special id inside |
| C1b encode(decode(ids)) == shard ids | PASS | 11,200/11,200 docs, 10,322,352 tokens |
| C1c byte table == decode as UTF-8 | PASS | 11,200/11,200 docs |
| C2a decode(encode(x)) == normalizer(x) | PASS | 14,459/14,459 docs |
| C2b byte table == normalizer(x) as UTF-8 | PASS | 14,459/14,459 docs |
| C2c special ids inside ordinary text | PASS | 0 of 14,459 docs |
| N2 NOTE: docs the normalizer changes (decode(encode(x)) != x for them) | NOTE | 419 of 14,459 (2.90%): NFC and p1536's chillu/nukta joins; the round trip is defined against normalizer(x) |
| C3 determinism: encode_batch == encode; fresh process 1 vs 4 threads | PASS | id stream sha256 4a089e28217c3ddc…; encode True, 1 thread True, 4 threads True |
