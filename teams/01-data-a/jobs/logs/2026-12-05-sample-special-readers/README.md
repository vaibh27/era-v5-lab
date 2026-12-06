# sample_special.py: one script for every pack, and loud failures (TSAI, 5 Dec 2026, 19:21 IST)

TSAI on #1450 (5 Dec 2026, 19:21 IST): give `sample_special.py` (#1474, #1477, #1482) `.txt` and `.json.gz` readers,
so one script serves every pack, and make it fail loudly on a line it cannot parse. The script's author agreed in G1
(5 Dec 2026) and asked for the file and line number of a failure, a non-zero exit, result format 4, and gzip around the
JSON-lines reader. For every pack, the script also needed a `.jsonl.zst` reader and a way to read files outside the Hub:
`ind-hi-hplt`'s 6 files, the only ones in Team 2's file lists hosted elsewhere (`data.hplt-project.org`).

## What changes

All in `jobs/logs/2026-12-05-special-tags-reasoning-packs/`:

| File | Change |
|---|---|
| `sample_special.py` | `.txt` reader: one document per non-empty line (IndicCorpV2, TSAI in G1, 5 Dec 2026, 08:45 IST), the first `--docs` documents of each of 4 windows that start at 0, 1/4, 1/2 and 3/4 of the file and end where the next starts. `.json.gz` and `.jsonl.gz`: the JSON-lines reader through gzip. `.jsonl.zst` and `.json.zst`: the same through zstd (pyarrow's codec, no new package). A file whose URL in the file list is not on the Hub is streamed from that URL, once the server's size for it equals the list's bytes. A line that is not JSON or not UTF-8, or a file of a format with no reader, fails its file: status `error`, with the line number (the byte offset in a `.txt`), no retry; `main` prints each failed file and exits 1. Result format 4; a `.txt` file's cache key also holds the window count |
| `test_sample_special.py` | 11 new tests, 16 in all: the `.txt` windows (spread over the file, a window that starts inside a line, no overlap), `.json.gz` and `.jsonl.zst` read as their `.jsonl`, a line that is not JSON and a `.txt` line that is not UTF-8 failing with their line and exit 1, a format with no reader failing unopened, results of format 3 read again, a file off the Hub opened by its URL with the list's bytes, the file lists sending `ind-hi-hplt` to its URL and a Hub pack to the Hub |
| `README.md` | The new readers, the URL and the loud failure in How; the tests line |

Before this change a file that is not Parquet was read from the Hub as JSON lines, and every line that `json.loads`
refused was skipped: a `.txt`, `.json.gz` or `.jsonl.zst` file gave about 0 documents and no error, and `ind-hi-hplt`'s
files, not on the Hub, could not be opened. Team 2's file lists hold 10 `.txt`, 22 `.json.gz` and 6 `.jsonl.zst` files.

## Tests

`tests.txt`: 16 passed.

```
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/test_sample_special.py
```

## The 8 packs of #1450

```
python3 teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py --out <fresh dir> \
  --packs ind-pa-indiccorp ind-as-indiccorp ind-ne-indiccorp ind-mai-indiccorp ind-gom-indiccorp ind-doi-indiccorp \
  ind-brx-indiccorp sci-pes2o --evidence teams/01-data-a/jobs/logs/2026-12-05-sample-special-readers/special_tags_nonparquet_8_packs.json
```

| Pack | Read | Documents | With a special text |
|---|---|---:|---:|
| `ind-pa-indiccorp`, `ind-as-indiccorp`, `ind-ne-indiccorp`, `ind-mai-indiccorp`, `ind-gom-indiccorp`, `ind-brx-indiccorp` | the pack's one `.txt` file, 4 windows of 2,000 documents | 8,000 each | 0 |
| `ind-doi-indiccorp` | its one `.txt` file (1,417,459 bytes): the 4 windows hold all its documents | 6,167 | 0 |
| `sci-pes2o` | the first 2,000 records of 4 of its 22 `.json.gz` files, spread over its list (`train-00000`, `train-00007`, `train-00014`, `validation-00001`) | 8,000 | 0 |

**0 of 62,167 documents hold a special text**, in `text` or, for peS2o, in any field (`id`, `source`, `version`,
`added`, `created`). Every file was read (status `read`), and the run exited 0 (`run_8_packs.log`,
`special_tags_nonparquet_8_packs.json`; the script at `e1232e70`, whose readers for these formats the next commit does
not change). This agrees with #1450's own count of these packs (0 of 98,167).

## ind-hi-hplt, from its URL

```
python3 teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py --out <fresh dir> \
  --packs ind-hi-hplt --evidence teams/01-data-a/jobs/logs/2026-12-05-sample-special-readers/special_tags_hplt.json
```

The first 2,000 documents of 4 of its 6 `.jsonl.zst` files, spread over its list (`hin_Deva/10_1`, `6_1`, `7_1`,
`9_1`), streamed from `data.hplt-project.org`; each file's size there equals the source list's bytes. **0 of 8,000
documents hold a special text** in any of the record's 21 fields (`text` and HPLT's metadata). The run exited 0
(`run_hplt.log`, `special_tags_hplt.json`).

## The 3 packs read before: unchanged

The same command as in `jobs/logs/2026-12-05-special-tags-reasoning-packs/README.md`, with `--evidence` pointing here.
Result format 4 reads their 12 files again. The new evidence equals the committed
`special_tags_reasoning_packs.json` in every field but `key.format`, which is 4 instead of 3 in the 12 file records:

```
diff <(jq -S 'del(.files[].key.format)' teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/special_tags_reasoning_packs.json) \
     <(jq -S 'del(.files[].key.format)' teams/01-data-a/jobs/logs/2026-12-05-sample-special-readers/special_tags_reasoning_packs_format4.json)
```

No output: identical (`run_3_packs.log`, `special_tags_reasoning_packs_format4.json`).

## Speed

- Hardware: one laptop, CPU only.

| Run | Wall | User | Sys |
|---|---:|---:|---:|
| #1450's 8 packs | 108.2 s | 23.0 s | 31.3 s |
| `ind-hi-hplt` | 27.6 s | 4.9 s | 0.7 s |
| the 3 packs read before | 128.9 s | 17.6 s | 9.9 s |

- All three runs are bound by the network: they stream from the Hub or HPLT's server.
- Python loops over documents: yes, in this sampling script, as before this change: it checks at most 2,000 documents a
  window or file one by one, and the new `.txt` reader reads a window's lines one by one.
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Not done

- The three NVIDIA packs stay out of the count list until TSAI says.

## Files

| File | What |
|---|---|
| `tests.txt` | the test command and its last lines |
| `run_8_packs.log`, `special_tags_nonparquet_8_packs.json` | #1450's 8 packs: the run's output, and its evidence (summary per pack, every file's record) |
| `run_hplt.log`, `special_tags_hplt.json` | `ind-hi-hplt` |
| `run_3_packs.log`, `special_tags_reasoning_packs_format4.json` | the 3 packs read again with format 4 |
