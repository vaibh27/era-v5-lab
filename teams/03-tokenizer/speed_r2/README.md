# T03 R2: p1536 encoding speed per core, 2 MB per lane

Task (TSAI, 3 Dec): encode speed of the production tokenizer on one CPU core, on a 2 MB chunk per lane (code, math,
English, science, Indic), in MB/s and tokens/s.

Tokenizer: `teams/03-tokenizer/release/tokenizer.json`, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`
(the same file `v5/data/tokenizer_p1536.py` checks as `P1536_SHA256`). The script refuses any other file.

## Result (public text, NOT sample v0)

tokenizers 0.23.3, Python 3.13, one core of a server CPU (x86_64, Linux) (`RAYON_NUM_THREADS=1`),
`Tokenizer.encode(doc, add_special_tokens=False)` per document, 1 warm-up pass, median of 5 passes.

| lane | text | docs | bytes | tokens | bytes/token | MB/s | tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| code | CPython 3.12.8 Lib/*.py | 31 | 2,000,000 | 458,745 | 4.36 | 1.219 | 279,646 |
| math | GSM8K train | 3848 | 2,000,000 | 599,647 | 3.335 | 1.604 | 481,022 |
| English | NLTK Gutenberg | 828 | 2,000,000 | 472,037 | 4.237 | 1.655 | 390,551 |
| science | PubMed 20k RCT abstracts | 1097 | 2,000,000 | 447,307 | 4.471 | 1.918 | 429,070 |
| Indic | UD treebanks hi ta te or ml mr gu bn | 929 | 2,000,000 | 216,258 | 9.248 | 2.648 | 286,303 |

Full numbers (min/max seconds, chunk sha256 per lane, hardware): `results_r2.json`, `results_r2.md`.

What it says: one core encodes about 1.2 to 2.6 MB/s, or 280k to 480k tokens/s. Indic is the fastest in MB/s (about
9 bytes per token, so far fewer merges per byte) and code the slowest. tokens/s is the number to plan a tokenizing job
with: at about 300k tokens/s per core, 1B tokens is about 1 hour on 1 core.

Caveats:
- The tokenizer sample v0 is not at hand (the signed links expired), so the five lanes come from public text fetched
  at pinned commits and checked by sha256 (`public_lanes.py`, `public_lanes_sha256.json`). The lane mix is close to the
  sample's packs (code-python, math-finemath, en-fineweb-edu, sci-finepdfs, ind-*-fw2) but is not the same text.
- Indic by bytes: Devanagari (Hindi + Marathi) 77%, Tamil 10%, Telugu 5%, Odia 5%, Malayalam 2.5%, Gujarati 1%,
  Bengali 0.2%. No Kannada, Punjabi or Assamese (no usable public treebank text); the sample has all 11 + Sanskrit.
- Code documents are whole files (60 to 230 KB each), so the code lane has few, long documents.
- Speed depends on the CPU. Rerun on the job host for its own numbers; the text is the same byte for byte.

## Second machine (same text)

One CPU. The five chunk sha256 values match `results_r2.json`, and the token counts match, so this is the same 2 MB per lane.

| lane | MB/s, published | MB/s, this run | tokens/s, this run |
|---|---:|---:|---:|
| code | 1.219 | 1.552 | 355,966 |
| math | 1.604 | 1.449 | 434,345 |
| English | 1.655 | 1.494 | 352,707 |
| science | 1.918 | 1.618 | 361,860 |
| Indic | 2.648 | 2.509 | 271,277 |

Full numbers: `results_r2_seedtest.json`, `results_r2_seedtest.md`. Indic is still the fastest in MB/s. Code is 3rd of the 5 lanes (1.552 MB/s, between English at 1.494 and science at 1.618). tokens/s stays in the same band (about 270k to 430k), so the one-hour-per-core figure for 1B tokens still holds.

## Rerun

```
pip install tokenizers pyarrow pytest
# public lanes (needs raw.githubusercontent.com):
python teams/03-tokenizer/speed_r2/bench_lanes.py --public /tmp/r2_public \
    --tokenizer teams/03-tokenizer/release/tokenizer.json --out teams/03-tokenizer/speed_r2/results_r2
# or on the tokenizer sample v0, when it is at hand (writes the same table from the sample's packs):
python teams/03-tokenizer/speed_r2/bench_lanes.py --sample <sample v0 dir> \
    --tokenizer teams/03-tokenizer/release/tokenizer.json --out teams/03-tokenizer/speed_r2/results_r2_sample_v0
```

## CPU test

```
$ python -m pytest -q teams/03-tokenizer/speed_r2/test_bench_lanes.py
.....                                                                    [100%]
5 passed in 0.76s
```

The test needs no download: it checks the 2 MB cut (exact size, never splits a UTF-8 character), the chunk sha, that
`release/tokenizer.json` is the production file, MB/s and tokens/s on every lane with small built-in texts, and that
every public file is pinned by sha256.
