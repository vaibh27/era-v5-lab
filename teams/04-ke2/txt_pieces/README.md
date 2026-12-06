# Checks for the .txt converter's byte-range pieces (T04, 5 Dec 2026)

TSAI's ruling of 5 Dec fixes what a document is in IndicCorpV2's `.txt` files, for the converter of byte-range pieces
(due 18:00 IST). This folder is not that converter. It holds the rules the converter has to keep, written as code, the tests
a converter's output can be compared with, and a check of every real piece boundary of the eight IndicCorpV2 `.txt` packs.
TSAI approved the first version in #1462 and ruled on its four open points; this version follows the rulings (see the
section on them below).

| File | What it is |
|---|---|
| `txt_pieces.py` | The rules as code (standard library only): pieces, which piece owns which line, the documents of a piece with `doc_id` and place, and `expected_documents()`, the documents a converter's parts must hold |
| `real_boundaries.py` | Every piece boundary of the 10 IndicCorpV2 `.txt` files in `teams/02-data-b/supply/source_list_v1_files.csv`, read by HTTP range requests (counts and offsets only, no text kept) |
| `../tests/test_txt_pieces.py` | 13 CPU tests, no network, no data file |
| `results/` | The run on the real files and the test log |

## The rules

From TSAI's ruling (5 Dec):

1. A document is one non-empty line. Blank lines are dropped. A line of spaces only is not empty, so it is kept (TSAI
   ruling on #1462).
2. `doc_id` is the first 16 hex of the sha256 of the text, the week-1 rule, as `teams/02-data-b/pipeline/hub_to_part_v1.py`
   computes it.
3. The stable place goes in the part manifest as meta. **The line key is `stream_offset`: the byte offset where the line
   starts in the pack's whole stream** (TSAI ruling on #1462), the files laid end to end in source-list order (for `hi`:
   `hi-1.txt`, `hi-2.txt`, `hi-3.txt`). Beside it, for reading: the piece id (`<file>:<n>`), the file, and the byte offset
   in that file. An offset in one file repeats from file to file; the stream offset does not.

What pieces need, so that the ruling holds whatever the piece size:

4. **A piece `[s, e)` owns every line whose first byte is in `[s, e)`.** It skips the line that runs into it from before
   `s` and reads past `e` to finish its own last line. A line starts after a newline byte (`0a`), and `0a` is never inside a
   multibyte UTF-8 character, so no document is ever cut inside a character, wherever the piece was cut.
5. **The files of one pack are read as one stream** (TSAI ruling on #1462). `hi-1.txt`, `hi-2.txt` and `hi-3.txt` are one
   file cut by byte count (T04 task 3, #1444). The last piece of `hi-1.txt` reads into `hi-2.txt` to finish its line, and the first piece of
   `hi-2.txt` skips that line.
6. **A line that is not valid UTF-8 stops the piece**, with the file and the byte in the message ("a failed check stops
   the step", briefing of 5 Dec, section 4). Nothing is replaced with U+FFFD. A line over 16 MiB stops it too.

Pieces are 128,000,000 bytes: "at most 128 MB" (briefing, section 4) whether MB means 10^6 or 2^20 bytes.

## The real files (`results/real_boundaries_indiccorpv2.json`)

ai4bharat/IndicCorpV2 at revision `2d7285e6`. Every file's size was checked against the source list, then every boundary
between two 128 MB pieces was read.

| Pack | Files | Pieces | Boundaries | Inside a line | Inside a character | Longest line over a boundary |
|---|---:|---:|---:|---:|---:|---:|
| ind-hi-indiccorp | 3 | 627 | 624 | 623 | 369 | 257,501 B |
| ind-pa-indiccorp | 1 | 75 | 74 | 74 | 40 | 17,940 B |
| ind-ne-indiccorp | 1 | 116 | 115 | 115 | 75 | 33,749 B |
| ind-as-indiccorp | 1 | 10 | 9 | 9 | 8 | 2,215 B |
| ind-gom-indiccorp | 1 | 5 | 4 | 4 | 2 | 1,902 B |
| ind-mai-indiccorp | 1 | 2 | 1 | 1 | 1 | 2,930 B |
| ind-doi-indiccorp, ind-brx-indiccorp | 1 each | 1 each | 0 | 0 | 0 | |
| **Total** | **10** | **837** | **827** | **826** | **495** | |

- **826 of the 827 boundaries fall inside a line, and 495 inside a character.** Read under rule 4, every line over a
  boundary decodes as UTF-8 when read whole (0 failures), and the next piece's first line starts right after it.
- **Lines are long in places:** one of 257,501 bytes runs over a boundary in `hi`, against 17,592 in TSAI's 1 MB sample. A
  converter must read to the newline, not a fixed number of bytes past the cut.
- **The two joints of `hi`:**

| Joint | Bytes at the cut | Joined (rule 5) | Each file on its own |
|---|---|---|---|
| `hi-1.txt` / `hi-2.txt` | `e0 a4 aa` / `e0 a4 b0` (between प and र, inside a word) | one line of 2,728 bytes, valid UTF-8 | two documents of 927 and 1,801 bytes, both valid UTF-8: the line is split and nothing fails |
| `hi-2.txt` / `hi-3.txt` | `20 e0 a4` / `b9 e0 a5` (inside ह) | one line of 3,034 bytes, valid UTF-8 | `hi-2.txt` ends in an incomplete character, `hi-3.txt` starts with a continuation byte: both lines fail to decode |

`hi-1.txt` and `hi-2.txt` do not end with a newline, and `hi-3.txt` does not start on a character. Every other file starts on
a character and ends with a newline.

## The tests (`results/test_txt_pieces_cpu.log`)

13 tests, none skipped: a document is a non-empty line; the `doc_id` rule; every piece size from 1 to 69 bytes (and more)
gives the same documents in the same order with the same places; the place points at the line; the line key is the byte
offset in the whole stream, the same for every piece size and wherever the files were cut; a pack cut into files at every
byte, inside characters and lines, reads back whole when joined; the two joint shapes read apart (a silent split, and a stop
that names the file and byte); a piece cut inside a character starts at the next line; invalid UTF-8 and an over-long line
stop the piece; the plan covers each file with pieces of at most 128 MB.

Six deliberate breaks of `txt_pieces.py` were each caught (a piece that does not skip the line running into it: 7 tests
fail; a piece that also takes the line starting at its end: 3; joining ignored: 5; lines of spaces dropped: 2; the line key
taken as the offset in the file: 3; the line key taken as the offset in the file when files are read apart: 1).

## For whoever writes the converter

`expected_documents(files, piece_bytes)` gives, for any pack given as bytes, the rows its parts must hold: `doc_id`,
`text`, `stream_offset` (the line key), piece, file and offset, in order. Feed your converter the same bytes and compare
row for row. The tests' files are good inputs.

## TSAI's rulings on #1462 (5 Dec)

| Open point in #1462 | TSAI's ruling | Where it is here |
|---|---|---|
| Joining `hi-1/2/3`: read apart, the line at the `hi-1`/`hi-2` joint becomes two documents with no error, and the line at the `hi-2`/`hi-3` joint cannot decode | Read `hi-1`, `hi-2` and `hi-3` as one stream | Rule 5; `join=True` is the default |
| "Line number counted over the whole file": a piece cannot know its line number without reading every piece before it | Use the byte offset in the whole stream as the line key | Rule 3; `stream_offset` in every row, and its own test |
| The download check for a piece: the source list has one sha256 per whole file (`hi-1.txt` is `9c9dfed0…`), which a worker that fetches 128 MB of a 26.7 GB file cannot check | Record a hash per piece after download | The converter's step: these checks read only the bytes around boundaries and download no piece. A hash of the piece's own bytes `[s, e)` does not depend on how far past `e` the worker read to finish its last line |
| Lines of spaces only | Keep them (do not drop) | Rule 1; already so in #1462 |

## Commands (from the lab root)

```
python -B -m pytest -p no:cacheprovider -q teams/04-ke2/tests/test_txt_pieces.py
python -B teams/04-ke2/txt_pieces/real_boundaries.py --json teams/04-ke2/txt_pieces/results/real_boundaries_indiccorpv2.json
```

The first needs only Python 3.10 or newer and pytest. The second reads 22 MB in 1,356 range requests and took 173 s here.
