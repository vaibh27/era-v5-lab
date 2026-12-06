# The .txt converter and its checks (T04, 5 and 6 Dec 2026)

TSAI's ruling of 5 Dec fixes what a document is in IndicCorpV2's `.txt` files. #1462 wrote the rules as code, with tests
and a check of every real piece boundary of the eight IndicCorpV2 `.txt` packs; TSAI approved it and ruled on its four open
points, and #1489 follows the rulings. On 6 Dec TSAI gave the converter to Team 4, to be built on `txt_pieces.py`:
`txt_to_part.py` is that converter. It is stream_v1's first stage for a `.txt` piece, as
`teams/02-data-b/pipeline/hub_to_part_v1.py` is for a parquet Hub file.

| File | What it is |
|---|---|
| `txt_to_part.py` | The converter: one byte-range piece of a `.txt` pack to one part with the week-1 columns, and its `part-claim-v1` with the piece's hash. It checks its own output by a round trip before it writes the claim |
| `stages_txt_part_nof2.json` | stream_v1 stages for a `.txt` piece: part (`txt_to_part.py`), then Team 1's clean and shards, as in Team 2's `stages_fw2_part_nof2.json` |
| `txt_pieces.py` | The rules as code (standard library only): pieces, which piece owns which line, the documents of a piece with `doc_id` and place, and `expected_documents()` |
| `sample_check.py` | The converter on a small public sample, with the byte-for-byte round trip (network) |
| `stream_check.py` | Two real 128 MB pieces through stream_v1 with Team 1's clean and shards stages, and #1502's pin check (network, Team 1's environment) |
| `real_boundaries.py` | Every piece boundary of the 10 IndicCorpV2 `.txt` files in `teams/02-data-b/supply/source_list_v1_files.csv`, by HTTP range requests (#1462) |
| `../tests/test_txt_to_part.py` | 29 CPU tests of the converter (a server on 127.0.0.1, no other network) |
| `../tests/test_txt_pieces.py` | 13 CPU tests of the rules |
| `results/` | The logs and results of the checks below |

Three small changes outside this folder carry the piece's sha256 on (TSAI on #1511), each with a test:
`teams/01-data-a/pipeline/clean_job.py` keeps a claim's `piece_sha256` in the claim it records,
`teams/01-data-a/shards/provenance.py` copies it into the part manifest's `clean.claim`, and
`teams/02-data-b/pipeline/stream_v1.py` `done_record()` puts it in the done marker.

## The converter (`txt_to_part.py`)

```
python -I teams/04-ke2/txt_pieces/txt_to_part.py --part ind-hi-indiccorp--data__hi-1.txt--p00208 --out <folder> [--in <folder>]
python -I teams/04-ke2/txt_pieces/txt_to_part.py --list-parts ind-hi-indiccorp
```

- **The part id names the piece:** `<pack>--<Hub path with / as __>--p<5 digits>`. Piece n of a file is its bytes
  `[n x 128,000,000, (n + 1) x 128,000,000)`, the last piece ending at the file's end. `--list-parts` prints a pack's ids
  (627 for `ind-hi-indiccorp`, 837 for the eight packs). stream_v1 takes these ids as they are: each is a file name, and its
  pack is the text before `--` (a test runs stream_v1's `check_part_ids`, `_pack_of` and `check_worker_class` on the 627).
- **Bytes.** The pack's files, with their sizes, sha256 and pinned URLs, come from
  `teams/02-data-b/supply/source_list_v1_files.csv`, in its order (`hi-1`, `hi-2`, `hi-3`), read as one stream. The piece's
  own bytes come in one HTTP range request, continued from where it stopped after a short body, a dropped connection, a 429
  or a 5xx. An answer that is not 206 with the asked `Content-Range` and the file's size stops it, so a server that would
  send the whole 26.66 GB file is refused. The byte before the piece and the rest of its last line (which can be in the next
  file: the last piece of `hi-1` reads into `hi-2`) come by 64 KiB range requests. A file that is whole in `--in` (stream_v1
  downloaded it and checked its sha256) is read from there instead.
- **The part:** `train/<pack>/part-<file stem>-p<5 digits>.parquet`, with `hub_to_part_v1.py`'s seven string columns:
  `doc_id` (the week-1 rule), `pack_id`, `source` (`ai4bharat/IndicCorpV2 | hin_Deva`), `lang_label` (IndicCorpV2's own
  name for the file's language: `hin_Deva`, `pan_Guru`, `asm_Beng`, `npi_Deva`, `mai_Deva`, `gom_Deva`, `doi_Deva`,
  `brx_Deva`), `url` (null: a line has none), `text` (the line, byte for byte) and `meta` (JSON: `stream_offset`, the line
  key; `piece`; `file`; `offset` in the file; `repeats`).
- **One row per distinct line of a piece.** IndicCorpV2 repeats some short lines word for word: 12 of the 48,992 non-empty
  lines of `hi-1` piece 208, 79 of the 169,406 of `hi-2` piece 0, 9 of the 6,167 of `dg.txt` (each in its own piece).
  Under the week-1 rule the copies have one `doc_id`, and Team 1's `clean_job.py` refuses a part with a `doc_id` twice
  ("invalid text or duplicate doc_id": the first run here stopped on it). So the first copy is the row, and the later
  copies' stream offsets are its `repeats`: every line keeps its place, and the round trip stays exact. Copies in
  different pieces stay separate rows; dedup across parts is Team 1's step. TSAI kept this on #1511 ("exact repeats would
  be removed at dedup anyway"); the claim counts the repeats (`repeated_lines`), and a test checks the count against the
  lines themselves.
- **The claim:** `claim.json`, the `part-claim-v1` that `clean_job.py --claim` reads (part, sha256, bytes, rows; a test
  runs Team 1's own `claimed()` on it), plus **`piece_sha256`, the hash of the piece's own bytes `[s, e)` as downloaded**
  (TSAI ruling 3 on #1462), and `piece`: its range, the same hash, `owned` (the stream bytes its rows come from: from the
  first line start at or after `s` to the first at or after `e`) with their sha256, the counts of lines, blank lines,
  non-empty lines, rows and repeated lines, and the code's sha256.
- **The piece's sha256 after the part stage** (TSAI on #1511): `clean_job.py` keeps `piece_sha256` in the claim it
  records, the shards stage's `provenance.py` copies it into the part manifest (`parts/<split>/<pack>/<part>.json`,
  `clean.claim.piece_sha256`; it copied only the claim's five fields before), and stream_v1's `done_record()` puts it in
  the done marker (`piece_sha256`), so the hash can be checked after download. A claim without it (a parquet Hub file's)
  is recorded as before and gives no such key. A claim or part manifest that has the key must give 64 lowercase hex: null,
  a number, a list or an object is refused at each of the three steps (Data A's review), and `done_record()` checks the
  types before it compares the part manifests.
- **A round trip on every piece.** Before the claim is written, the part is read back: each row's `doc_id` must be its
  text's and appear once, and each text put at each of its places, with newline bytes everywhere else, must give the owned
  bytes exactly. Otherwise the part file is deleted and the stage fails with no claim. A line that is not valid UTF-8, or
  over 16 MiB, stops it the same way.
- **The same bytes each time:** a piece converted twice gives the same part and claim, so a worker killed and started
  again writes the same part (a test, and the stream check below).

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
   file cut by byte count (T04 task 3, #1444). The last piece of `hi-1.txt` reads into `hi-2.txt` to finish its line, and
   the first piece of `hi-2.txt` skips that line.
6. **A line that is not valid UTF-8 stops the piece**, with the file and the byte in the message ("a failed check stops
   the step", briefing of 5 Dec, section 4). Nothing is replaced with U+FFFD. A line over 16 MiB stops it too.

Pieces are 128,000,000 bytes: "at most 128 MB" (briefing, section 4) whether MB means 10^6 or 2^20 bytes.

## The checks of the converter

### Tests (`results/test_txt_cpu.log`)

42 CPU tests pass, none skipped: the converter's 29 and the rules' 13 (#1462, #1489). The converter's tests build a pack
with IndicCorpV2's shapes (one text cut into `hi-1`, `hi-2`, `hi-3` inside a line and inside a character; Devanagari,
Gurmukhi and 4-byte characters; a blank line after every line; a line of spaces only) and check:
- the part ids, and stream_v1's checks on the 627 real ones;
- the parts hold `expected_documents()` row for row, at six piece sizes;
- all the parts rebuild every file byte for byte, and the pieces' owned bytes tile the stream, at four piece sizes;
- a line repeated in a piece is one row with its repeats, at four piece sizes; and the repeats are counted: at five piece
  sizes, each piece's `repeated_lines` equals the count made from the lines themselves and the offsets in `meta.repeats`;
- the claim, the piece hash (`piece_sha256` and `piece.sha256`); Team 1's `claimed()` takes the claim and keeps
  `piece_sha256`; the same piece gives the same bytes;
- the last piece of `hi-1` reads into `hi-2`, and the first piece of `hi-2` skips that line;
- invalid UTF-8, and a document lost on the way, stop the part and leave no file;
- against a server on 127.0.0.1 that answers 503 once, closes once without an answer and cuts a body short, the range
  requests give the same parts as a local copy; a server that ignores Range, or names another file size, stops the download.

Thirteen deliberate breaks of `txt_to_part.py` were each caught: the line key taken as the offset in the file (21 tests
fail); the files read apart (24); the piece hash taken over the wrong bytes (1); the file's url on every row (24); no
read-back round trip (1); a network error not retried (1); a 5xx not retried (1); a short body not continued (1); a
whole-file answer accepted (1); `piece_sha256` left out of the claim (2); the wrong language label (6); repeats not
recorded (6); a repeated line written twice (6).

The three changes outside this folder have a test each: `teams/01-data-a/pipeline/tests/test_clean_job.py` (a claim with
`piece_sha256` keeps it in the recorded claim, one without is recorded as before, a malformed one, null, a list, an
object or a number, is refused),
`teams/01-data-a/shards/tests/test_streaming_provenance.py` (the part manifest's `clean.claim` keeps it, also after the
shards stage; a malformed one, null, a list, an object or a number, stops the part) and `teams/02-data-b/pipeline/test_stream_v1.py` (`DoneRecord`: the part
manifest's `piece_sha256` goes into the done marker; a malformed one, null, a list, an object or a number, or the key in
one part manifest and not in another, fails the part with no `TypeError`; a parquet part gets none).
Their runs from the same commit: `test_clean_job.py` 135 passed (`results/test_clean_job_cpu.log`; left out are the 4 tests that force the `fork` start method, which the machine used here does not have: they fail the same way without these changes), `test_streaming_provenance.py` 60 passed (`results/test_streaming_provenance_cpu.log`), and `test_stream_v1.py` 196 passed on Linux (`results/test_stream_v1_cpu.log`).

### A small public sample, with the byte-for-byte round trip (`results/sample_check_indiccorpv2.json`)

`sample_check.py` converts from HTTP range requests at the pinned URLs, as a worker would:

| Sample | Pieces | Result |
|---|---|---|
| `ind-doi-indiccorp`, the whole pack: `data/dg.txt`, 1,417,459 bytes, at 65,536-byte pieces | 22 (21 boundaries) | 6,158 rows from 6,167 non-empty lines (9 repeated in their piece); 6,175 blank lines dropped. **The rows rebuild the file: sha256 `19c26b1f…`, the source list's.** The rows are `expected_documents()` of the file downloaded whole, one row per distinct line of a piece; every line is at its `stream_offset`; the pieces' owned bytes tile the file; each piece hash is the sha256 of the file's bytes `[s, e)` |
| `ind-hi-indiccorp`, the `hi-1`/`hi-2` joint, at 1,000,000-byte pieces | `hi-1` piece 26661, `hi-2` piece 0 | The rows of both rebuild their owned bytes (stream offsets 26,661,001,391 to 26,662,097,408), equal to the same bytes fetched again. The line over the joint is one document of 2,728 bytes, in `hi-1`'s part, as #1462 measured; `hi-2`'s part starts after it |
| the `hi-2`/`hi-3` joint, the same way | `hi-2` piece 26661, `hi-3` piece 0 | The same, with the line of 3,034 bytes over the joint that cuts ह |

The converter made 78 range requests (6,870,702 bytes) for the four checks; 48.9 s.

### Two real 128 MB pieces through stream_v1 with Team 1's stages, and #1502's pin check (`results/stream_check_hi_joint.json`)

`stream_check.py` queues the two pieces at the `hi-1`/`hi-2` joint at the production piece size, each queue line with
`"files": []`, its `first_shard` from its place in the whole pack (as make-queue numbers a pack's files), and the pack's
lane and lane cap from #1406's caps file (`indic-hi`, 12.4), as `make-queue --lanes` (#1471) writes them. It runs
`stages_txt_part_nof2.json`: part (`txt_to_part.py`), clean (cleaner v1.3 with the run of record's config), shards
(`run_shards.py --no-f2`, the p1536 tokenizer), then `done_record()` with `pins_v1.json`, the upload with its read-back,
and the done marker.

| | `hi-1` piece 208 | `hi-2` piece 0 |
|---|---:|---:|
| bytes `[s, e)` of the file | 26,624,000,000 to 26,661,096,882 | 0 to 128,000,000 |
| owned stream bytes | 26,624,000,502 to 26,661,098,684 | 26,661,098,684 to 26,789,097,371 |
| non-empty lines, rows (repeated) | 48,992, 48,980 (12) | 169,406, 169,327 (79) |
| clean: rows in, rows out (dropped) | 48,980, 48,477 (503) | 169,327, 167,588 (1,739) |
| shard, documents, tokens | `013312`, 48,477, 4,126,828 | `013376`, 167,588, 14,250,554 |
| done marker pins | cleaner `5136c82d…`, tokenizer `e6b93a93…`: `pins_v1.json`'s | the same |
| part the clean job recorded = a second conversion | yes (`f6b3e579…`) | yes (`8b0b9b1b…`) |
| piece sha256 in the part manifest (`clean.claim`) and the done marker | yes, both (`53e05121…`) | yes, both (`8b121fda…`) |
| second conversion: seconds (download included), peak memory | 6.2 s, 315 MiB | 16.7 s, 796 MiB |

- **#1502's pin check passes on the converter's output.** Both parts have a done marker, which `done_record()` writes only
  when every manifest records `pins_v1.json`'s cleaner and tokenizer. Their `cleaning_pipeline_sha256` is `f6648e94…`, the
  same as Team 2's real FineWeb-2 part in `stream_v1.md`.
- The two pieces' owned bytes meet at stream offset 26,661,098,684: the line over the joint is in `hi-1`'s part, not in
  `hi-2`'s.
- 16 files uploaded and read back for each part, the `.dump.md` left out (skip list); nothing left in the work folder.
- **How it ran:** on a CPU machine, from a checkout of the commit with LF line endings (in a CRLF checkout, `clean.py`'s
  sha256 is not the pin), in Team 1's environment (`teams/01-data-a/jobs/2026-11-19-first-training/
  requirements_pipeline.txt`: Python 3.12, pyarrow 23.0.1, numpy 2.4.3, pandas 2.3.3, tokenizers 0.23.3, tree-sitter
  0.26.0, torch 2.13.0). `stream_v1.py run` locks its claims with `fcntl`, which exists only on POSIX systems and not on
  the machine used here, so `--mode steps` made `run()`'s per-part calls in its order, without the claims:
  `check_upload_allow`, `check_worker_class`, `script_commit_of`, `expected_pins`, then for each part `download` (no
  file), `input_sha256s`, `run_stages`, `done_record`, `upload_verified` and the done marker. On a Linux worker,
  `--mode run` (the default) runs `stream_v1.py run` itself.

## The queue line for a piece (proposal, TSAI on #1511)

One queue line per piece, as `make-queue` writes one per file. The line `stream_check.py` ran for `hi-1` piece 208:

```json
{"part": "ind-hi-indiccorp--data__hi-1.txt--p00208", "worker": "shared", "files": [], "first_shard": 13312, "max_shards": 64, "lane": "indic-hi", "lane_cap_b": 12.4}
```

- `part`: the piece's part id. The store guard reads its pack from the text before `--`.
- `worker`: the pack's worker class in `teams/02-data-b/supply/source_list_v1.csv`.
- `files`: empty. stream_v1 downloads nothing for a piece: the part stage fetches the piece's bytes by range requests and
  hashes them. (A pack small enough to be one piece, such as `dg.txt`, could list its file instead; `txt_to_part.py` then
  reads it from `{in}`.)
- `first_shard`, `max_shards`: the piece's place in the whole pack after the split times the pack's block, as TSAI's note
  on #1422 asks for `--split-bytes`: `hi` has 627 pieces, so the block is 64 (`pack_block()`), and piece 208 of `hi-1` is
  place 208, so 13,312; `hi-2` piece 0 is place 209, so 13,376. The 627 pieces use 40,128 shard numbers.
- `lane`, `lane_cap_b`: the pack's lane and cap in #1406's caps file, as `make-queue --lanes` writes them (#1471).

`stream_check.queue_lines()` writes these lines with stream_v1's own `assign_first_shards()` and `add_lanes()`;
`check_part_ids()` and `check_worker_class()` take them as they are. A `make-queue --split-bytes` would write one such line
per id that `txt_to_part.py --list-parts <pack>` prints.

## TSAI's answers on #1511 (6 Dec)

| Open point | TSAI's answer | Where it is here |
|---|---|---|
| Repeated lines | Keep one row per distinct line, the later offsets in `meta.repeats`; add a test that the repeats are counted | The converter, as before; `test_the_repeats_are_counted` |
| Where the piece hash goes after the part stage | Into the part manifest and the done marker | `piece_sha256` in the claim, kept by `clean_job.py`, copied into the part manifest by `provenance.py`, put in the done marker by `stream_v1.py`; checked on the two real pieces |
| Queue lines for pieces | Propose the shape in this PR, with one example line | The section above |
| The other seven IndicCorpV2 packs | Stay unqueued for now | Nothing queued. They convert the same way (the `dg.txt` sample); cleaner v1.3 knows only `ind-hi-indiccorp` of them (#1450 adds the others) |

## The real files (`results/real_boundaries_indiccorpv2.json`, #1462)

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

The rules' 13 tests (`results/test_txt_pieces_cpu.log`, #1489): a document is a non-empty line; the `doc_id` rule; every
piece size from 1 to 69 bytes (and more) gives the same documents in the same order with the same places; the place points
at the line; the line key is the byte offset in the whole stream, the same for every piece size and wherever the files
were cut; a pack cut into files at every byte reads back whole when joined; the two joint shapes read apart (a silent split,
and a stop that names the file and byte); a piece cut inside a character starts at the next line; invalid UTF-8 and an
over-long line stop the piece; the plan covers each file with pieces of at most 128 MB. Six deliberate breaks of
`txt_pieces.py` were each caught.

## TSAI's rulings on #1462 (5 Dec)

| Open point in #1462 | TSAI's ruling | Where it is here |
|---|---|---|
| Joining `hi-1/2/3`: read apart, the line at the `hi-1`/`hi-2` joint becomes two documents with no error, and the line at the `hi-2`/`hi-3` joint cannot decode | Read `hi-1`, `hi-2` and `hi-3` as one stream | Rule 5; `join=True` in `txt_pieces.py` and always in `txt_to_part.py`; the joints in the sample and the stream check |
| "Line number counted over the whole file": a piece cannot know its line number without reading every piece before it | Use the byte offset in the whole stream as the line key | Rule 3; `stream_offset` in every row's `meta` |
| The download check for a piece: the source list has one sha256 per whole file (`hi-1.txt` is `9c9dfed0…`), which a worker that fetches 128 MB of a 26.7 GB file cannot check | Record a hash per piece after download | `piece_sha256` in the claim, the part manifest and the done marker (TSAI on #1511): the sha256 of the piece's own bytes `[s, e)` as downloaded, which does not depend on how far past `e` the worker read to finish its last line. Checked against the file on the `dg.txt` sample |
| Lines of spaces only | Keep them (do not drop) | Rule 1 |

## Commands (from the lab root)

```
python -B -m pytest -p no:cacheprovider -q teams/04-ke2/tests/test_txt_to_part.py teams/04-ke2/tests/test_txt_pieces.py
python -B teams/04-ke2/txt_pieces/sample_check.py --json teams/04-ke2/txt_pieces/results/sample_check_indiccorpv2.json
python -I teams/04-ke2/txt_pieces/stream_check.py --mode steps --work out/t04-txt \
    --json teams/04-ke2/txt_pieces/results/stream_check_hi_joint.json
python -B teams/04-ke2/txt_pieces/real_boundaries.py --json teams/04-ke2/txt_pieces/results/real_boundaries_indiccorpv2.json
python -B -m pytest -p no:cacheprovider -q teams/01-data-a/pipeline/tests/test_clean_job.py
python -B -m pytest -p no:cacheprovider -q teams/01-data-a/shards/tests/test_streaming_provenance.py
(cd teams/02-data-b/pipeline && python3 test_stream_v1.py)
```

The converter and its tests need pyarrow and pytest; the test of Team 1's `claimed()` is skipped where `clean_job.py` does
not import. The stream check needs Team 1's environment and an LF checkout of a commit, and `--work` under `./out`
(`clean_job.py` writes only there); on Linux, leave out `--mode steps`.
