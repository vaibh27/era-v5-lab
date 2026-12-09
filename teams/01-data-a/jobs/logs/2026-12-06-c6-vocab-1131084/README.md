# T01 Capstone 6 follow-up: the shard writer and verifier at 1,131,084 ids, with the 12 forced rows (6 Dec 2026)

G1's follow-up for the production data run: prepare #1445's writer and verifier checks for 1,131,084 ids, including the 12
forced placeholder rows.

> **Superseded for the final dictionary by #1522 and #1530 (7 Dec).** On indic3 (#1510) the vocabulary is 1,287,967 ids, and
> the 12 forced rows are ids 1,131,072 to 1,131,083 with Indic rows after them, not the last 12 ids. This job's
> `--forced-rows 12` alone (the last N ids) is now refused. The writer and verifier take the whole range: `--forced-rows 12
> --forced-start 1131072 --forced-placeholders <the dictionary's spec.json or MANIFEST.json>`. Each row must decode to its
> listed string. The run records the range, and `verify()` compares it with the summary. Until the byte-table and encoder
> path lands, the shards stage does not run on the real indic3 export (pipeline README, `stages.shards.forced_rows`). The
> rest of this record is as it was on 6 Dec.

## The production layout

As TSAI gave it (lab G, 6 Dec 03:27; the same layout as Team 9's `test_val_bpb_vocab1m.py`):

| Ids | Rows |
|---|---|
| 0 to 131,071 | p1536, unchanged: the reserved block 130,725 to 131,071, and the EOS 130,822 |
| 131,072 to 1,131,071 | the dictionary's 1,000,000 units |
| 1,131,072 to 1,131,083 | the 12 forced rows: `<EMAIL>`, `<PHONE>`, `<ADDRESS>`, `<NAME>`, `<ID>`, `<SECRET>`, then the same six with one leading space |

A forced row is the placeholder text of masked data. It must be an ordinary id: a document that holds one is written, not
left out.

## What changed

| File | Change |
|---|---|
| `shards/verify_shards.py` | `ShardSpec.forced_rows` and `--forced-rows N`: the last N ids are forced rows. `make_spec` refuses forced rows that are not above the EOS and the reserved block, so `--special-end` is needed. `forced_row_problems(tok, spec)` checks each row: it must not be marked special, must decode to text, and that text must encode back to the row alone. `verify()` reports those problems. `spec_argv` passes the option on. |
| `shards/shard_writer.py` | `load_tokenizer` refuses a tokenizer whose forced rows fail `forced_row_problems`, before anything is written. |
| `shards/run_shards.py` | Records `forced_rows` in the settings. A summary from before this reads as 0 (`OLD_SETTINGS`), so a rerun into it with another count is refused. |
| `pipeline/run_pipeline.py` | Passes a stage's `forced_rows` to `make_spec`. |
| `shards/tests/test_vocab_1131084.py` | 14 tests at the production layout (below). |

The production shards stage gets `--vocab-size 1131084 --eos-id 130822 --special-start 130725 --special-end 131072
--forced-rows 12`, with the released tokenizer's sha256. The values become pins once TSAI releases the files. (Superseded:
see the note at the top, #1522 and #1530.)

## Why the check

If the release marks the forced rows special, the writer would leave out every document with masked data as "special".
Nothing would fail; the documents would just be missing. In the test, with the rows marked special and no
`--forced-rows`, 4 of 5 documents are left out. With `--forced-rows 12`, the writer stops before writing anything and
names the row.

## Evidence

The tests build our own tokenizer in that layout with the Rust `tokenizers` library. KE2's dictionary and encoder are not
released yet. In it:
- ordinary words carry their leading space and are joined back with no separator, so text round-trips exactly;
- the forced rows are added tokens, matched leftmost and never merged with a neighbour, as TSAI's encoder rule says.

The tests check that:
- the stand-in has 1,131,084 ids, the EOS at 130,822, and the 12 forced rows in order, with no problems;
- documents that use every forced row, both forms, are written. The exact ids include 70,000 and 131,072, the last unit
  1,131,071, and the forced rows up to 1,131,083. `verify_shards.verify()` and its command line find 0 problems;
- forced rows marked special stop the writer and the verifier. Without the check, the masked documents are left out;
- `forced_row_problems` names a row that is special, decodes to nothing, or does not encode back to itself;
- `make_spec` refuses forced rows that overlap the reserved block or the EOS, and negative or bool counts;
- `write_payload` takes 1,131,083 and refuses 1,131,084;
- `run_shards.py` records `forced_rows: 12`, writes every document, and verifies. A rerun into a summary from before
  forced rows is refused.

```
python -m pytest teams/01-data-a/shards/tests/test_vocab_1131084.py -q
```

Windows laptop, CPU, Python 3.12.7: 14 passed in 41 s. The Linux suites are in the PR text.

## Next, once TSAI releases the dictionary and the Rust encoder

With G6, run one real part through:
1. the shards stage with the released tokenizer's values and sha256;
2. strict `verify_shards.py`;
3. `part_invariants.py --store` and `s3_readback.py --store` (#1445);
4. G6's training loader.

How the encoder's ids reach the writer is G4's stage contract (#1440). This follow-up adds none.
