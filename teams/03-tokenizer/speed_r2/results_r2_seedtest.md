# T03 R2: p1536 encoding speed, one core, 2 MB per lane

Tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (release/tokenizer.json). One CPU. Tokenizer.encode per document, add_special_tokens=False, RAYON_NUM_THREADS=1, 1 warm-up, median of 5.

Text: public text at pinned commits (public_lanes.py), NOT sample v0.

| lane | packs | docs | bytes | tokens | bytes/token | MB/s | tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| code | CPython 3.12.8 Lib/*.py | 31 | 2,000,000 | 458,745 | 4.36 | 1.552 | 355,966 |
| math | GSM8K train | 3848 | 2,000,000 | 599,647 | 3.335 | 1.449 | 434,345 |
| English | NLTK Gutenberg | 828 | 2,000,000 | 472,037 | 4.237 | 1.494 | 352,707 |
| science | PubMed 20k RCT abstracts | 1097 | 2,000,000 | 447,307 | 4.471 | 1.618 | 361,860 |
| Indic | UD treebanks hi ta te or ml mr gu bn | 929 | 2,000,000 | 216,258 | 9.248 | 2.509 | 271,277 |

Chunk sha256 per lane (documents joined with a NUL byte) is in the JSON, so the same text can be rebuilt.
