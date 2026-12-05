# T03 R2: p1536 encoding speed, one core, 2 MB per lane

Tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (release/tokenizer.json). tokenizers 0.23.3, Python 3.13.18, one core of a server CPU (x86_64, Linux). Tokenizer.encode per document, add_special_tokens=False, RAYON_NUM_THREADS=1, 1 warm-up, median of 5.

Text: public text at pinned commits (public_lanes.py), NOT sample v0.

| lane | packs | docs | bytes | tokens | bytes/token | MB/s | tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| code | CPython 3.12.8 Lib/*.py | 31 | 2,000,000 | 458,745 | 4.36 | 1.219 | 279,646 |
| math | GSM8K train | 3848 | 2,000,000 | 599,647 | 3.335 | 1.604 | 481,022 |
| English | NLTK Gutenberg | 828 | 2,000,000 | 472,037 | 4.237 | 1.655 | 390,551 |
| science | PubMed 20k RCT abstracts | 1097 | 2,000,000 | 447,307 | 4.471 | 1.918 | 429,070 |
| Indic | UD treebanks hi ta te or ml mr gu bn | 929 | 2,000,000 | 216,258 | 9.248 | 2.648 | 286,303 |

Chunk sha256 per lane (documents joined with a NUL byte) is in the JSON, so the same text can be rebuilt.
