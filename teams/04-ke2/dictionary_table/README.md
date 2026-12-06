# KE2's byte table for the final dictionary (T04, 6 Dec 2026)

The final dictionary is `v5p-top1m-indic3-forced6-2026-12-06` (TSAI's draft #1510): `dictionary_sha256` `12940dda…`,
1,287,967 rows (the head pads to 1,288,064), EOS 130,822. Team 4 said it would add the build command for KE2's byte table
the day the file is public. #1510's README says: "Team 4's table builder and Team 5's head and embedding read this table",
meaning the plain byte table that #1510's `package/export_byte_table.py` writes from the package, with no pickle, whose
sha256 #1510 publishes in `docs/byte_table.sha256`. The files wait for the licence check: this folder is the command, tested
on stand-ins of the same layout and files until then.

| File | What it is |
|---|---|
| `build_dictionary_table.py` | Checks the plain byte table (and, if given, the package), then writes KE2's byte table (`ke2.tables.ByteTable`, one row per id) and a record of the checks |
| `make_stand_in_dictionary.py` | A stand-in with #1510's layout and files: the package, the plain byte table and `duplicate_rows.tsv` (not the real dictionary) |
| `stand_in_check.py` | The builder at full size (1,287,967 rows) on two stand-ins, with its time and peak memory |
| `../tests/test_build_dictionary_table.py` | 19 CPU tests |
| `../tests/data/manifest_1510_indic3.json` | #1510's `docs/MANIFEST.json` of the real dictionary (sha256 `04d13221…`, as in #1510's `SHA256SUMS`) |
| `../tests/data/byte_table_1510_indic3.sha256` | #1510's `docs/byte_table.sha256`: the sha256 of the real plain byte table's three files |
| `results/` | The stand-in check and the test log |

## On the real files, the day they are public

```
python teams/04-ke2/dictionary_table/build_dictionary_table.py \
    --byte-table <folder with byte_table_lengths.u8, byte_table_bytes.bin, byte_table_offsets.u32> \
    --duplicate-rows <#1510's docs/duplicate_rows.tsv> --out <folder> [--dictionary <unpacked package>]
```

It refuses a byte table whose files are not the ones #1510 publishes (`41559201…`, `fec73056…`, `b3c8fc19…`, 1,287,967
rows), and a package whose `dictionary_sha256` is not `12940dda…`. With both inputs, every row must be the same in both.

## What it checks

Before anything is written (a failure stops it and names the file or row):
- **B1** the three files of the plain byte table have #1510's sha256, and V is 1,287,967. **B2** the offsets agree with the
  lengths and the bytes. Read with numpy only.
- **B3** (with `--dictionary`) the byte table and the package's `units_bytes.pkl` give the same rows.
- **P1** (with `--dictionary`) `MANIFEST.json`'s `dictionary_sha256` is the sha256 of its body: the manifest without
  `dictionary_sha256` and `built_with_encoder_sha256`, as JSON with sorted keys and no spaces. The module that defines it
  (`tokenize_stage`) is not published (#1510: TO CONFIRM); this rule gives `12940dda…` from #1510's own manifest, and a
  test pins it. **P2** every file the manifest lists has its bytes and sha256. **P3** `tokenizer_p1536.json` is the frozen
  p1536 (`e6b93a93…`). **P4** `meta.json` matches the manifest, and `inv.u32` is the identity. **P5** `units_bytes.pkl` is
  read with an unpickler that refuses every class and function, so the file cannot run code.
- **R1** every row is 1 to 32 bytes (the KAS head's `MAX_POS`). **R2** the forced rows (1,131,072 to 1,131,083) are the 12
  placeholders' UTF-8, in order.
- **D1** (with `--duplicate-rows`) the rows that repeat an earlier row's bytes are exactly the file's (85,488 on the final
  dictionary; #1510's file has sha256 `adf36a81…`).

Reported, not refused, because the production head reads these bytes and the table follows them byte for byte:
- **N1** rows 0 to 131,071 against KE2's frozen p1536 table (`results/tables/p1536-s0/raw_table_P32.npz`, content sha256
  `21072027…`, the table of the bf16 codes and of dry run 2): equal, or each difference counted, special tokens apart.
- **N2** the repeated rows: how many repeat a p1536 row, how many a dictionary row, and the forced rows among them (each
  shares its KAS code with the row it repeats).
- **N3** the EOS row: whether it is `<|endoftext|>`, and how many other ids share it.

## What it writes

- `raw_table_P32.npz`: `bytes` uint8 (V, 32) and `lengths` int16 (V,), one row per id and no padding (the head pads to
  1,288,064). It is a `ByteTable` of kind `raw` whose `tokenizer_sha256` field holds the `dictionary_sha256`:
  `ByteTable.load(path, tokenizer_sha256="12940dda…")` takes it, and refuses it for the p1536 tokenizer. It is loaded back
  and compared row by row after it is written. Without `--dictionary`, a byte table with #1510's sha256 is bound to the final
  dictionary's `dictionary_sha256`, since #1510 publishes the two together.
- `dictionary_table.json`: the inputs and their sha256, the layout, the checks, N1 to N3, the row-length counts, and the
  table's content sha256 and file sha256.

## What #1510 already shows about the real dictionary

- **The special tokens are their text, as in KE2's frozen table, and EOS has its own row.** #1510's `check_exports.py` ran
  KE2's own `raw_bytes_for_id` (and Team 5's `raw_token_bytes`) on all 1,202,479 distinct ids, all 131,072 p1536 ids among
  them: 0 mismatches. And in #1510's `docs/duplicate_rows.tsv`, no row repeats EOS's bytes. N1 and N3 will show the same on
  the real files.
- **85,488 rows repeat an earlier row's bytes** (counted from #1510's `docs/duplicate_rows.tsv`; "by design" in #1510): 79,478
  repeat a p1536 row and 6,010 an earlier dictionary row; 75,185 of them are units, 10,299 extra rows, and 4 forced rows:
  `<EMAIL>` (1,131,072) repeats unit 915,243, `<NAME>` (1,131,075) unit 432,763, `" <EMAIL>"` (1,131,078) unit 511,208 and
  `" <NAME>"` (1,131,081) unit 431,678. A repeated row gets the same KAS code as the row it repeats.

## The stand-in check (`results/stand_in_check.json`)

Two stand-ins of the final layout: 131,072 p1536 rows, 1,000,000 units (25 of them repeat a p1536 row), the 12 forced
rows, 156,883 extra rows; each with its package, its plain byte table and its `duplicate_rows.tsv`. Each is built from both
inputs with the duplicate list (B1 to B3, P1 to P5, R1, R2 and D1, against the stand-in's own sha256).

| Stand-in | Layout = the final dictionary's | p1536 rows = the frozen table | EOS row | Build |
|---|---|---|---|---|
| plain | yes: units 131,072 to 1,131,071, forced 1,131,072 to 1,131,083, extra 1,131,084 to 1,287,966; head 1,288,064 | 131,072 of 131,072 | `<|endoftext|>`, its own | 4.9 s, 332 MiB peak memory |
| special tokens as one zero byte | yes | 130,716; the 356 others are the special tokens | one zero byte, shared with 356 other ids | 4.9 s, 331 MiB peak memory |

The second stand-in shows what the report would say if a dictionary wrote its special tokens as a zero byte; #1510's check
shows the final dictionary does not.

## The tests (`results/test_dictionary_table_cpu.log`)

19 tests: the digest rule gives #1510's `12940dda…` from #1510's manifest, and the byte-table pins are #1510's
`byte_table.sha256` line for line; the plain byte table, the package, and both together give one table, bound to the
dictionary and refused for p1536; the same input gives the same table; the final pins refuse any other dictionary or byte
table; a changed byte in the byte table (B1), a byte table that disagrees with the package (B3), and offsets that disagree
with the lengths (B2) are refused; the repeated rows are checked against `duplicate_rows.tsv` (D1); a changed, missing or
mismatched package file is refused before anything is written; `meta.json`, `inv.u32` and the tokenizer must match; a pickle
that names a function, or is not a list, is refused, and an old-protocol pickle gives the same table; a row over 32 bytes,
an empty row and a wrong forced row are refused by id; special tokens as a zero byte are reported, not refused.

Thirteen deliberate breaks of `build_dictionary_table.py` were each caught: the unhashed keys hashed too (1 test fails);
package files not checked against the manifest (1); every pickle class allowed (1); rows of 0 or 33 bytes allowed (2); the
forced rows looked for one id late (8); the table padded to the head's rows (7); the table bound to p1536 instead of the
dictionary (7); the differences from the frozen table not counted (1); `inv.u32` not checked (1); the byte table's sha256 not
checked (2); the offsets not checked (1); the two inputs not compared (1); the duplicate list not compared (1).

## Open

1. **Team 3's D5 check** (`teams/03-tokenizer/encoder_checks/dict_checks.py`) reads this table's `bytes` and `lengths`,
   but expects 1,131,084 rows and a TSV dictionary; the final dictionary has 1,287,967 rows.
2. **Four forced rows share their bytes, and so their KAS code, with a learned unit** (above). The encoder writes the forced
   id for those texts; the head cannot tell the pair apart. For TSAI to note; nothing in this builder changes it.

## Commands (from the lab root)

```
python -B -m pytest -p no:cacheprovider -q teams/04-ke2/tests/test_build_dictionary_table.py
python -B teams/04-ke2/dictionary_table/stand_in_check.py --json teams/04-ke2/dictionary_table/results/stand_in_check.json
```

They need numpy and pytest; the stand-ins need `teams/03-tokenizer/release/tokenizer.json` and KE2's committed frozen table.
