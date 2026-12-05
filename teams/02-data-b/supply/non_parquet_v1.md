# TSAI closure item 3: source rows that are not parquet, with their largest file

TSAI closure list for 02 Data B (Fri 4 Dec 19:20 IST), item 3: "List every source row that is not parquet (jsonl,
zst, tar) with its largest file size. Due tonight 22:00 IST."

Source: the merged source list on main (`source_list_v1.csv` and its file lists, #1310, #1356, #1362): 79 rows.
**16 rows are not parquet; the other 63 are parquet only.** No row holds `.tar` files: every Hub source's folders
were listed at the pinned revision, and none has a file the source list leaves out. Nothing was downloaded.

| Lane | Pack | Worker | Format | Files | GB (all files) | Largest file | Largest GB |
|---|---|---|---|---:|---:|---|---:|
| indic | `ind-hi-indiccorp` | shared | `.txt` (plain text, one document per line) | 3 | 79.983 | `data/hi-1.txt`, `hi-2.txt`, `hi-3.txt` (equal size) | 26.661 |
| indic | `ind-hi-hplt` | shared | `.jsonl.zst` | 6 | 59.972 | `hin_Deva/8_1.jsonl.zst` | 19.341 |
| indic | `ind-ne-indiccorp` | shared | `.txt` | 1 | 14.773 | `data/ne.txt` | 14.773 |
| indic | `ind-pa-indiccorp` | shared | `.txt` | 1 | 9.481 | `data/pa.txt` | 9.481 |
| indic | `ind-as-indiccorp` | shared | `.txt` | 1 | 1.183 | `data/as.txt` | 1.183 |
| indic | `ind-gom-indiccorp` | shared | `.txt` | 1 | 0.533 | `data/gom.txt` | 0.533 |
| indic | `ind-mai-indiccorp` | shared | `.txt` | 1 | 0.198 | `data/mai.txt` | 0.198 |
| indic | `ind-brx-indiccorp` | shared | `.txt` | 1 | 0.045 | `data/bd.txt` | 0.045 |
| indic | `ind-doi-indiccorp` | shared | `.txt` | 1 | 0.001 | `data/dg.txt` | 0.001 |
| code | `code-swallow-code-v2` | shared | `.jsonl` | 150 | 953.667 | `stage5-auto-format/python/medium/train_0150.jsonl` | 7.198 |
| code | `code-opc-annealing` | shared | `.jsonl` | 191 | 26.813 | `synthetic_qa/78.jsonl` | 0.187 |
| code-adjacent | `cadj-commits` | shared | `.jsonl` | 277 | 1.580 | `data/ruby/data.jsonl` | 0.200 |
| math | `math-swallow-math-v2` | shared | `.jsonl` | 208 | 109.504 | `textbook/train-00085-Qwen3-235B-A22B-Thinking-2507-FP8.jsonl` | 0.790 |
| science | `sci-pes2o` | shared | `.json.gz` | 22 | 87.129 | `data/v2/train-00017-of-00020.json.gz` | 7.094 |
| english | `en-nemotroncc` | tsai-only | `.jsonl.zstd` | 21,138 | not read | not read | not read (average about 0.37) |
| english | `en-nemotroncc-synth` | tsai-only | `.jsonl.zstd` | 10,141 | not read | not read | not read (average about 0.37) |

The exact bytes are in `non_parquet_v1.csv` (`largest_bytes`, `bytes`); the paths of the IndicCorpV2 and swallow rows
are shortened above (the CSV has them in full).

## Notes

- **Largest files.** Six rows have a single file above 7 GB: `ind-hi-indiccorp` (26.7 GB each, three files),
  `ind-hi-hplt` (19.3 GB), `ind-ne-indiccorp` (14.8 GB), `ind-pa-indiccorp` (9.5 GB), `code-swallow-code-v2` (7.2 GB)
  and `sci-pes2o` (7.1 GB). These are the parts a worker has to hold whole on disk before it can read them, unless
  it streams them (the `.txt` files are line-based, the `.jsonl` ones too; `.zst` and `.gz` stream through a
  decompressor).
- **IndicCorpV2 `.txt`**: plain text, not JSON. `hi-1/2/3.txt` were split by bytes, which cuts one line at each of the
  two boundaries (`source_list_v1.md`, Notes).
- **Nemotron-CC (two tsai-only rows).** The format comes from the 31,279 object keys in its index
  `data-jsonl.paths.gz` (its pin, sha256 `d8201c1e…`): every key ends in `.jsonl.zstd`, split by the `select` column
  into 21,138 real and 10,141 synthetic files. **The largest file is not read**: the source list has no sizes for these
  rows, because data.commoncrawl.org refused bulk HEAD requests (`source_list_v1.md`, Notes). Common Crawl's index page
  gives 10.4 TiB for the 31,279 objects, about 0.37 GB per file on average. One S3 listing of
  `s3://commoncrawl/contrib/Nemotron/` with an AWS account gives every size, so TSAI can fill the largest file.
- **Parquet rows.** The other 63 rows (FineWeb-2, Sangraha, the starcoderdata and NVIDIA code rows, stack-v3,
  finephrase, DCLM, FineWeb-Edu, FinePDFs, MegaMath, finemath and the rest) list parquet files only.

## Command

```bash
cd teams/02-data-b/supply
python3 -I non_parquet_v1.py --index en-nemotroncc=data-jsonl.paths.gz --index en-nemotroncc-synth=data-jsonl.paths.gz \
    --check-hub
```

`data-jsonl.paths.gz` is the Nemotron-CC index as published (sha256 equal to the pin in the source list); `--fetch-index`
downloads it instead. Run on 4 Dec 2026, 20:20 IST: 210 s wall time (`--check-hub`: one request per second to the Hub
API), 4.4 s CPU. Output:

```
ind-hi-indiccorp: .txt 3, 3 files, largest 26.661 GB
ind-hi-hplt: .jsonl.zst 6, 6 files, largest 19.341 GB
ind-pa-indiccorp: .txt 1, 1 files, largest 9.481 GB
ind-as-indiccorp: .txt 1, 1 files, largest 1.183 GB
ind-ne-indiccorp: .txt 1, 1 files, largest 14.773 GB
ind-mai-indiccorp: .txt 1, 1 files, largest 0.198 GB
ind-gom-indiccorp: .txt 1, 1 files, largest 0.533 GB
ind-doi-indiccorp: .txt 1, 1 files, largest 0.001 GB
ind-brx-indiccorp: .txt 1, 1 files, largest 0.045 GB
cadj-commits: .jsonl 277, 277 files, largest 0.200 GB
en-nemotroncc: .jsonl.zstd 21138, 21138 files, largest not read (largest file not read: the source list has no sizes for this source (source_list_v1.md, Notes))
en-nemotroncc-synth: .jsonl.zstd 10141, 10141 files, largest not read (largest file not read: the source list has no sizes for this source (source_list_v1.md, Notes))
code-swallow-code-v2: .jsonl 150, 150 files, largest 7.198 GB
code-opc-annealing: .jsonl 191, 191 files, largest 0.187 GB
math-swallow-math-v2: .jsonl 208, 208 files, largest 0.790 GB
sci-pes2o: .json.gz 22, 22 files, largest 7.094 GB
wrote non_parquet_v1.csv: 16 of 79 source rows are not all parquet; Hub folders checked for left-out files: 76
```

`--check-hub` reported 0 left-out files for each of the 76 Hub rows (the other 3 rows, HPLT and Nemotron-CC, are not
on the Hub).

`python3 test_non_parquet_v1.py`: 9 tests (stubs, no network), all pass.

## Files

| File | What |
|---|---|
| `non_parquet_v1.py` | reads the source list and its file lists and writes the CSV (standard library only) |
| `test_non_parquet_v1.py` | 9 tests |
| `non_parquet_v1.csv` | one row per non-parquet source: lane, pack, status, dataset, worker, formats, files, bytes, largest file (bytes, GB, path), note |
