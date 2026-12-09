# Validating the indic3 release (dictionary, plain byte table, encoder v2)

How to check a released `indic3_share/` with Team 3's three existing scripts in this folder: `dict_checks.py`,
`encoder_checks.py` and `corpus_checks.py`. The scripts print `[PASS]`, `[FAIL]` or `[NOTE]` per check and end with
`RESULT: PASS` or `RESULT: FAIL (n failed, …)`.

## Pins

These are the values in `dict_checks.py` on main (`VERSION`, `DICT_SHA`, `ENCODER_SHA`, `BYTE_TABLE_SHA`,
`GOLDEN_IDS_SHA`). The scripts check against them. Do not edit them to make a check pass.

| item | pin |
|---|---|
| dictionary version | `v5p-top1m-indic3-forced6-2026-12-06` |
| dictionary_sha256 (MANIFEST digest) | `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584` |
| V / head-padded / EOS | 1,287,967 / 1,288,064 / 130,822 |
| forced rows | 1,131,072..1,131,083 |
| encoder v2 binary | `f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44` |
| byte_table_lengths.u8 | `41559201fd0e91da9af44db4d5db00f737c4a5cc7e70eecbf099a2f0f2817fbd` |
| byte_table_bytes.bin | `fec73056a9c9f24f6d32f2d68570772af90bc113dffea8092b929eb95b7c5670` |
| byte_table_offsets.u32 | `b3c8fc191bf43b953654e89b0789f3db1b1bfa0fff9c598a27eccaee5ff18b6a` |
| golden ids (golden_in.jsonl, EOS off) | `5aeabfd2528340985b087838253fea76e52a5a604ecb9406e18255fb4e628b98` |

## Inputs

- **`indic3_share/`**: `dictionary/` (MANIFEST.json, SHA256SUMS, tables/, golden/), `byte_table/`,
  `supertok_enc_v2_linux_x86_64`, `BUNDLE_SHA256SUMS.txt`.
- **sample-1pct** (for the corpus checks). Check the zip against `59fa869f4faade1ada4f6e119d62fb08cf53bc6a871e8f6127ec69385666b928`
  (the value in #1478), then unzip it.

Environment: `pip install tokenizers numpy pyarrow pytest`.

Before running the scripts, check the files themselves:

```bash
cd <indic3_share> && shasum -a 256 -c BUNDLE_SHA256SUMS.txt
cd dictionary && shasum -a 256 -c SHA256SUMS
```

## 1. dict_checks.py: dictionary and byte table (D1–D10)

```bash
python teams/03-tokenizer/encoder_checks/dict_checks.py \
    --package <indic3_share>/dictionary --byte-table <indic3_share>/byte_table \
    --encoder-bin <indic3_share>/supertok_enc_v2_linux_x86_64 --golden <indic3_share>/dictionary/golden \
    --out <out>/results_dict
```

This runs D1 (MANIFEST digest recomputed, version and encoder pins, every listed file), D2 (V and EOS), D3 (rows
0..131,071 are p1536), D5/D9 (the byte table matches its pins and units_bytes.pkl), D6, D7 (the 12 forced rows),
D8 (extra Indic rows per script) and D10 (duplicate counts). Without `--encoder-cmd`, E1/E3/E4 run on the Python
`ReferenceEncoder`, and E5/E6 are notes.

## 2. dict_checks.py with encoder v2 (E1, E3, E4, E5)

Add the encoder's `serve` command (see the module docstring) and its EOS:

```bash
    --encoder-cmd "<bin> serve unit <indic3_share>/dictionary/tokenizer_p1536.json <indic3_share>/dictionary/tables 4 130822 text check" \
    --eos 130822 [--sample-1pct <sample-1pct>]
```

The binary is Linux x86_64. On another host, run it in a container, for example
`docker run --rm -i --platform linux/amd64 -v <indic3_share>:/indic3:ro debian:bookworm-slim /indic3/supertok_enc_v2_linux_x86_64 serve unit /indic3/dictionary/tokenizer_p1536.json /indic3/dictionary/tables 4 130822 text check`.
With `--sample-1pct`, E1/E3/E4 also run on every pack of sample-1pct.

The share's `golden/` has no `golden_serve_check_in.jsonl`, so E6 prints a note. Without `--duplicates`, D10 checks
the counts (85,488 duplicate ids, 1,202,479 distinct) but does not compare the list.

## 3. encoder_checks.py: p1536 base layer (ids 0..131,071)

```bash
python teams/03-tokenizer/encoder_checks/encoder_checks.py --out <out>/results_p1536 --fixture <out>/fixture_p1536.json
```

R (round trip, 24 cases), D (determinism) and S1–S7 (356 specials, EOS 130,822, no BOS/EOS added). Pass `--out` and
`--fixture`, otherwise it rewrites the committed `results_p1536.*` and `fixture_p1536.json`.

## 4. corpus_checks.py: sample-1pct shards (C1)

```bash
python teams/03-tokenizer/encoder_checks/corpus_checks.py --sample-1pct <sample-1pct> --out <out>/results_corpus
```

C1: all 11,200 documents re-encode to their shard ids, each ends in one EOS, and the byte table agrees.
`--heldout <sample v0>` adds C2/C3; sample v0 is private. `corpus_checks.py` uses the p1536 encoder only. The
encoder v2 corpus check is step 2 with `--sample-1pct`.

## Unit tests (no data)

```bash
python -m pytest -q teams/03-tokenizer/encoder_checks/
```
