# G1 final dictionary (indic3) readiness audit

**Integration status · GAP.** The final dictionary in #1510 (`v5p-top1m-indic3-forced6-2026-12-06`) changes three values the G1 shard writer and verifier were built for in #1445 and #1505: the vocabulary size, the position of the forced rows, and the file that decodes an id. G1's writer and verifier still encode and decode through a Hugging Face `tokenizer.json`. That file cannot decode every id the encoder writes. **Production verification · BLOCKED.** The dictionary archive, the encoder binary and the byte table are released only after the licence check.

The review read #1510 at `87c55bbb` and G1's code at upstream `b69440c9`. The G1 code and Team 2's stage file it cites are identical at upstream `4aa9d604`, the base of this branch. The encoder was not run, because its tables are not public. Every claim about the encoder below comes from its source in #1510, and each one links to the line. [#1510](https://github.com/theschoolofai/era-v5-lab/pull/1510) · [#1440](https://github.com/theschoolofai/era-v5-lab/pull/1440) · [#1445](https://github.com/theschoolofai/era-v5-lab/pull/1445) · [#1505](https://github.com/theschoolofai/era-v5-lab/pull/1505)

## What changed since #1440

| Value | #1445 / #1505 (5 and 6 Dec) | Final dictionary (#1510) |
| --- | --- | --- |
| Vocabulary size | 1,131,084 | **1,287,967**. The head pads it to 1,288,064; shards must not use the padding ids |
| Forced rows | the last 12 ids | **1,131,072 to 1,131,083**, followed by 156,883 extra Indic rows (1,131,084 to 1,287,966) |
| Encoder | `tokenizers` on a `tokenizer.json` | `supertok_enc` (Rust) with its tables, `serve` mode for the pipeline |
| Decoder | `tokenizers` on the same `tokenizer.json` | the byte table: one byte string per id, all 1,287,967 ids |
| Identity | `tokenizer_sha256` | `dictionary_sha256` `12940dda…` (the manifest's hash), plus the encoder's own sha256, which is outside that hash |

Ids 0 to 131,071 are p1536 unchanged. EOS is 130,822 and the reserved block 130,725 to 131,071 does not move.

## Requirements

| Requirement | Status | Evidence |
| --- | --- | --- |
| Package identity | **PASS.** All 14 files in #1510's `SHA256SUMS` match `MANIFEST.json`. `dictionary_sha256` reproduces as the sha256 of `json.dumps(body, sort_keys=True, separators=(",", ":"))`, where `body` is the manifest without `dictionary_sha256` and `built_with_encoder_sha256`. **GAP:** the formula lives in `tokenize_stage`, which is in neither #1510 nor the repository. | [Manifest writer](https://github.com/theschoolofai/era-v5-lab/blob/87c55bbbf0cb0b28d917c79ba2e556fbb8052616/teams/04-ke2/dictionary_recipe/package/make_dictionary_manifest.py#L14) |
| Vocabulary bound | **GAP.** The writer and verifier take `--vocab-size` as a setting, so 1,287,967 needs no code change, but the tests run at 1,131,084. The writer also requires the tokenizer's entry count to equal `--vocab-size`. The exported `tokenizer.json` has 1,202,479 entries, so the writer would stop at the start. | [Writer vocab check](../shards/shard_writer.py#L139) · [#1505 tests](../shards/tests/test_vocab_1131084.py) |
| Forced rows | **GAP.** `--forced-rows N` means the last N ids. With the final dictionary, `forced_row_problems` would check ids 1,287,955 to 1,287,966 (Indic rows) and skip 1,131,072 to 1,131,083. `make_spec` has no way to place forced rows below the highest ids. | [Spec check](../shards/verify_shards.py#L108) · [Forced-row check](../shards/verify_shards.py#L145) |
| Encoder | **GAP, as in #1440.** The writer calls `encode_batch_fast` on a `tokenizer.json`. The final dictionary is encoded only by `supertok_enc`: forced rows first, then atoms, 300 merge rounds, then each unit to its row. The exported `tokenizer.json` gives its new pieces no merges, so `tokenizers` cannot reproduce the encoder's ids. **BLOCKED** on the binary and tables. | [Writer encode](../shards/shard_writer.py#L252) · [Encoder](https://github.com/theschoolofai/era-v5-lab/blob/87c55bbbf0cb0b28d917c79ba2e556fbb8052616/teams/04-ke2/dictionary_recipe/encoder/src/unit.rs#L317) |
| Decoder | **GAP.** The writer's round trip and the verifier's strict check decode with `tokenizers`. See "Duplicate rows" below: the exported `tokenizer.json` has no entry for many ids the encoder writes, so those ids decode to nothing. The byte table has every id. | [Writer round trip](../shards/shard_writer.py#L274) · [Verifier round trip](../shards/verify_shards.py#L320) |
| Reserved ids | **PASS by reading, test missing.** Our verifier refuses 130,725 to 131,071 inside a document. The atom regex splits strings such as `<|endoftext|>` before any p1536 fallback, so the encoder should never write a reserved id. #1510's serve test feeds such text in but does not assert this. | [Golden serve input](https://github.com/theschoolofai/era-v5-lab/blob/87c55bbbf0cb0b28d917c79ba2e556fbb8052616/teams/04-ke2/dictionary_recipe/encoder/tests/golden_serve.py#L10) |
| Round trip in the encoder | **GAP.** `serve … check` returns a round-trip flag per document, which can replace the writer's `tokenizers` decode. No golden test covers that mode. | [Serve check mode](https://github.com/theschoolofai/era-v5-lab/blob/87c55bbbf0cb0b28d917c79ba2e556fbb8052616/teams/04-ke2/dictionary_recipe/encoder/src/main.rs#L110) |
| Header and provenance | **OPEN.** Header slots 3 to 10 hold `tokenizer_sha256` today. Proposed: `dictionary_sha256` in the header, and the encoder sha256 next to it in each part manifest. Needs TSAI's confirmation. | [Header slots](../shards/verify_shards.py#L53) · [Part manifest](../shards/provenance.py#L528) |

## Duplicate rows

A `tokenizer.json` maps a string to one id. In the final dictionary, 85,488 ids repeat the bytes of a lower id. The learned units were chosen from KE2's own build, and many of them are strings p1536 already has. The export keeps the lower id of each repeated string and lists the others in `duplicate_rows.tsv`.

The encoder writes the higher id. It numbers atoms and merged units internally and maps each unit to its row through `rowpos`. The build sets `rowpos` only for the top-1M units, the forced rows and the Indic rows, all at 131,072 and above. A p1536 id comes out only through the fallback, for an atom that is not a row and cannot be split into rows. [Rows of units](https://github.com/theschoolofai/era-v5-lab/blob/87c55bbbf0cb0b28d917c79ba2e556fbb8052616/teams/04-ke2/dictionary_recipe/builder/dump_tables_indic3.py#L56) · [Unit to row](https://github.com/theschoolofai/era-v5-lab/blob/87c55bbbf0cb0b28d917c79ba2e556fbb8052616/teams/04-ke2/dictionary_recipe/encoder/src/unit.rs#L223) · [Fallback](https://github.com/theschoolofai/era-v5-lab/blob/87c55bbbf0cb0b28d917c79ba2e556fbb8052616/teams/04-ke2/dictionary_recipe/encoder/src/unit.rs#L342)

| Count from `duplicate_rows.tsv` | Ids |
| --- | ---: |
| All repeated ids | 85,488 |
| Learned rows that repeat a p1536 id | 73,796 |
| Learned rows that repeat a lower learned row | 1,389 |
| Extra Indic rows that repeat a p1536 id, a learned row or a lower Indic row | 5,682 + 2,740 + 1,877 = 10,299 |
| Forced rows that repeat a learned row | 4 |
| Of the first 1,000 learned rows (131,072 to 132,071) | 786 |

Examples: 131,072 is `<` (also p1536 id 27), 131,074 is `>` (29), 131,075 is a newline (199) and 131,076 is `def` (1,315). The four forced rows without an entry are 1,131,072 `<EMAIL>`, 1,131,075 `<NAME>`, 1,131,078 ` <EMAIL>` and 1,131,081 ` <NAME>`. The export maps those strings to the learned rows 915,243, 432,763, 511,208 and 431,678. The encoder should never write those rows, because it matches the forced strings first.

`tokenizers` gives no error for an id without an entry: `decode` leaves it out, so the text comes back shorter without any error (checked with `tokenizers` 0.23.3 on a small vocabulary with a gap in its ids). `get_vocab_size` counts entries, not the highest id plus one.

So decode shard ids with the byte table only. The exported `tokenizer.json` serves the loaders that read its format, and it decodes only the ids it holds.

## Execution path for the final dictionary

1. The worker runs Team 2's stages. The shards stage starts one `supertok_enc serve unit <tokenizer_p1536.json> <tables> <threads> 130822 text check` per writer. Its stage file names the dictionary package and the encoder.
2. The writer checks the package against `MANIFEST.json` and `dictionary_sha256`, and records the encoder's sha256.
3. The writer sends documents in batches and reads back ids, `n_bytes_nfc`, `n_bytes_raw` and the round-trip flag. A document whose flag is 0 is left out with a reason.
4. Each id must be below 1,287,967 and outside 130,725 to 131,071. Each document ends with one EOS (130,822). Each forced row's bytes must equal its placeholder in the byte table.
5. The strict verifier decodes with the byte table and re-encodes the first and last document of each shard with the encoder.

## Proposed ownership

| Team | Handoff |
| --- | --- |
| **G1 Data A** | Writer: encode through `supertok_enc serve`, round trip from its `check` flag, `n_bytes` from `n_bytes_nfc`. Spec: vocabulary 1,287,967 and an explicit forced-row range instead of "the last N". Verifier: decode through the byte table and re-encode through the encoder. Provenance: `dictionary_sha256` and the encoder sha256. Tests on a small synthetic package that has repeated rows and forced rows below the last id. |
| **G2 Data B** | Add the dictionary package and encoder arguments to the shards stage. [No-F2 stage](../../02-data-b/pipeline/stages_fw2_part_nof2.json) |
| **G4 KE2 / TSAI** | Release the archive, encoder binary and byte table after the licence check. Put the digest formula in the README. State that the byte table is the decoder for shard ids. Add golden tests for reserved ids and for `serve … check`. Confirm the header digest. [#1510](https://github.com/theschoolofai/era-v5-lab/pull/1510) |
| **G7 Infrastructure** | Put the encoder binary and the tables on the worker image, or download them at boot with a hash check. |

## Evidence

**274 passed, 0 skipped** across G1's shard suites at upstream `b69440c9`. They cover today's p1536 path and #1505's checks at 1,131,084. None of them yet covers the final dictionary: that is the G1 work above.

| Suite | Passed | Skipped |
| --- | ---: | ---: |
| G1 shard runner, provenance, writer and verifier | 260 | 0 |
| G1 vocabulary 1,131,084 with 12 forced rows (#1505) | 14 | 0 |

Run from the repository root in Bash with Python 3.12.15, NumPy 2.4.3, PyArrow 23.0.1, tokenizers 0.23.3 and Torch 2.14.1.

```bash
export HF_HUB_OFFLINE=1
python -m pytest -q -rs -p no:cacheprovider \
  teams/01-data-a/shards/tests/test_run_shards.py \
  teams/01-data-a/shards/tests/test_{streaming_provenance,shard_provenance,shard_writer,verify_shards}.py
python -m pytest -q -rs -p no:cacheprovider \
  teams/01-data-a/shards/tests/test_vocab_1131084.py
```

Package hashes, rehashed from #1510 at `87c55bbb`:

| File | SHA-256 |
| --- | --- |
| `docs/MANIFEST.json` | `04d13221be104b5aa9f96743081d819bc84529ff811c5b501443c9a885aa8e2c` |
| `docs/spec.json` | `473ed9fdfd9bc3ccd5c32797d71bdaf49b4161ba62d299d4d3b54465ceda6d2b` |
| `golden/golden_in.jsonl` | `b0af9f42711ff109b5931a98c3d5acffa5c178843ebd20af4e9b58a1738435cf` |
| `golden/golden_ids.sha256` | `9290212047c007c2aabb1f4268d35095ea4aafdb10bbdb29d07afb655a2e9b5b` |
| `dictionary_sha256`, recomputed from `MANIFEST.json` | `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584` |

```bash
python3 - <<'EOF'
import hashlib, json
m = json.load(open("teams/04-ke2/dictionary_recipe/docs/MANIFEST.json"))
body = {k: v for k, v in m.items() if k not in ("dictionary_sha256", "built_with_encoder_sha256")}
print(hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == m["dictionary_sha256"])
EOF
```
