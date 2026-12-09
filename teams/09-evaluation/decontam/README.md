# Decontamination check (G9, fingerprints v2)

Benchmark test questions are public, so copies of them are on the web, and the web is our
training data. If the model trains on a test question, its score on that test is not true.
This folder finds benchmark text in training documents, so that the data teams can remove it.

## How it works

1. `build_fingerprints.py` reads the benchmarks in `benchmarks.toml`. It cuts each item into
   runs of words, hashes each run and writes the hashes to `../fingerprints/v2/`.
2. `decontam_check.py` cuts each document in the same way and looks up each hash.
   A document is flagged when it shares one run with a benchmark item, or when it contains
   a benchmark canary string. The report gives the item and the character offset of the match.

Run lengths:

| Text | Run | Why |
|---|---|---|
| Prose (questions, answers, solutions) | 13 words | Used by GPT-3 and lm-evaluation-harness. Long enough that a match is not by chance. |
| Code (patches, pasted code in issues) | 20 tokens | One code line is 4 to 6 tokens (`import numpy as np`). At 13, shared imports and tracebacks gave false hits. |
| Short prose (8 to 12 words) | the whole text | A short question has no 13-word run. The whole text is stored, unless another item of the benchmark has the same text (then it is a template). |

## For the data teams (G1, G2, G10)

```
pip install pyarrow pytest
python teams/09-evaluation/decontam/decontam_check.py /path/to/shard.parquet > flagged.jsonl   # columns doc_id, text
python teams/09-evaluation/decontam/decontam_check.py docs.jsonl --id-field id --text-field text
python teams/09-evaluation/decontam/decontam_check.py shard.parquet --tags code      # quick run: code benchmarks only
```

The default set is v2 (`../fingerprints/v2/`). Use `--fingerprints teams/09-evaluation/fingerprints/v1` only to repeat an old v1 result.

One output line per flagged document (the script never prints document text):

```
{"doc_id": "35eb8b91a98d3a41", "flagged": true, "n_items": 3,
 "hits": [{"item": "mmlu:test:5817", "grams": 32, "item_grams": 210, "coverage": 0.152, "offset": 1111191}]}
```

- `grams`: the number of different runs of the item that the document contains.
- `coverage`: `grams / item_grams`. A value near 1.0 means a full copy of the item.
- A canary hit has `"canary": "<string>"` in place of `grams`.
- For a diagnosis label, write for example `mmlu:test:5817 at offset 1111191` (disease F2).

The first stderr line gives the `set_sha256` and the scope. Only the **full set** (no `--benchmarks`,
no `--tags`, no `--exclude`) is the formal check before a shard goes into training. Give the `set_sha256` in your report.
`--exclude` is only for a protected set itself (see "Protected sets" below).
The script checks the sha256 of every file before it starts. It needs about 1.1 GB of memory.
Build and run on Linux (cluster, Colab, Kaggle). On Windows, `../fingerprints/.gitattributes` makes Git keep the
fingerprint files byte for byte. Without it, Git with `core.autocrlf=true` checks them out as CRLF, and every sha256 check fails.

## Canary scan (lab canary)

Every file that holds eval items carries the **lab canary**, a plain-text line (not a special token,
TSAI ruling of 29 Oct: a special token never comes out of normal tokenization, so leaked text would not contain it):

```
ERA V5 LAB EVALUATION DATA. IT MUST NEVER APPEAR IN TRAINING DATA. canary GUID era-v5-lab:eval:<GUID>
```

`<GUID>` is the last part of `_ID_PARTS` in `lab_canary.py`. The full string is never written out whole in this repo
(code or docs): if the repo is crawled into training data, it must not carry the canary, and our own scans must not flag it.

The string is defined once, in `lab_canary.py` (`LAB_CANARY`, `LAB_CANARY_LINE`, `stamp()`). Do not change it:
files stamped with the old string would no longer be found. It is ASCII, so JSON written with
`ensure_ascii=True` keeps it unchanged.

Where it is written:

| File | Writer | Where |
|---|---|---|
| `harness_code_indic/runs/eval_mini_v0_items.json` (gitignored) | `make_eval_mini_items.py` | top-level `"canary"` and in every item, so one copied item is found too |
| `harness_code_indic/runs/<model>/<tag>/samples_<n>.jsonl` (gitignored, `--log-samples`) | `run_lm_eval.py` | `"canary"` in every sample line |

A new script that writes eval items should call `lab_canary.stamp()` on each record (JSON) or write
`lab_canary.MARKDOWN_LINE` (Markdown). Score files (`results/*.json`, `compare_*.md`) and `eval_mini_v0_spec.json`
hold no item text and are not stamped (a change to the spec would also change the `spec_sha256` in the results).

`canary_scan.py` looks for the lab canary and for every benchmark canary in the fingerprint set
(benchmarks with canaries in `MANIFEST.json`: GPQA, HLE). It does not load the fingerprints, so it needs little memory
and runs in seconds. A match is exact; one occurrence is a leak. A `--fingerprints` folder without `MANIFEST.json` is an
error (use `--lab-only` to look for the lab canary alone), so a wrong path cannot quietly drop the GPQA and HLE canaries.
A `.jsonl` line without the `--text-field` (for example `samples_<n>.jsonl`) is scanned whole, as raw text.

```
python teams/09-evaluation/decontam/canary_scan.py shard.parquet          # columns doc_id, text
python teams/09-evaluation/decontam/canary_scan.py docs.jsonl --id-field id --text-field text
python teams/09-evaluation/decontam/canary_scan.py some/folder             # see the suffix list below
```

A file given by name is always read. In a folder it reads `.parquet .jsonl .json .txt .md` and the text files a job
leaves (`.log .out .err .csv .tsv .yaml .yml`), so a scan of a job's `out/` covers the watcher's scorer logs. It counts
the other files in the folder by suffix and prints that count just before the summary, for example
`not scanned: 2 folder files with other suffixes (.bin 1, .lock 1)`, so a skip is never silent. These files do not
change the exit code.

One output line per occurrence, with only the canary, the document ID and the character offset (never document text):

```
{"canary": "era-v5-lab:eval:<GUID>", "doc_id": "35eb8b91a98d3a41", "offset": 1204}
```

The summary goes to stderr, always as the last line (`docs N with_canary N hits N`). Exit code 1 means a canary was found; else 2 means a file
could not be read (it is named on stderr and skipped, the scan goes on); else 0. A pipeline can stop on any non-zero code. `decontam_check.py` also flags the lab canary (item `era-v5-lab:canary`), so the full
check covers it too.

## Training shards (`decode_shard.py`)

Data A's training shards ([shard format v1](../../01-data-a/shards/shard_format_v1.md)) hold token IDs, not text, and
`.docs.parquet` has IDs and counts only. `decode_shard.py` turns each shard back into a `doc_id, text` Parquet that
`decontam_check.py` and `canary_scan.py` read as it is. Use this one script for every shard check (task 2 and the
rotators' R1), so all shards are decoded the same way.

```bash
python teams/09-evaluation/decontam/decode_shard.py <shards folder or .bin> --tokenizer <p1536>/tokenizer.json --out <dir>
python teams/09-evaluation/decontam/decontam_check.py <dir>/<shard_id>.text.parquet    # full set
python teams/09-evaluation/decontam/canary_scan.py <dir>/<shard_id>.text.parquet
```

- **Tokenizer:** only a frozen `tokenizer.json` is accepted, and it must be the one the shard's manifest names:
  - **p1536** (sha256 `e6b93a93…25a64b`), frozen at Gate 3 (TSAI notice, 15 Nov; #414). **The first training shards use
    it.** Download it from the link in that notice.
  - **C3** (sha256 `15468e66…02ddc3`, G3 #340), the earlier freeze. Data A's sample shard (#373) and earlier work use it;
    G3 shares it on Kaggle.
  - The two have the same vocab (131,072), EOS (`<|endoftext|>` 130822) and 356 special tokens. Neither file is in the
    repo (8 MB).
- **Final dictionary (main-run shards):** shards that Team 1's `shard_writer.py` writes in dictionary mode (indic3,
  `v5p-top1m-indic3-forced6-2026-12-06`) hold ids up to 1,287,966, which no `tokenizer.json` decodes. Decode them
  through the dictionary's plain byte table, with three flags given together (no default):

  ```bash
  python teams/09-evaluation/decontam/decode_shard.py <shards> --tokenizer <archive>/dictionary/tokenizer_p1536.json \
      --out <dir> --byte-table <archive>/byte_table \
      --byte-table-sha256 5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb \
      --dictionary-sha256 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584
  ```

  - `--byte-table-sha256` is the table's pin: the sha256 of its `byte_table.sha256`, which lists the three table files
    by sha256 and gives the row count V. `--dictionary-sha256` is the dictionary's sha256: each shard's manifest
    `dictionary_sha256` and its `.bin` header stamp (slots 3-10) must be this one. The two are different hashes.
  - `--tokenizer` stays the frozen p1536 file (the archive ships it): the manifest's `tokenizer_sha256` names it, and its
    special ids stay the special ids. The ids above 131,071 are ordinary; every id must be below V.
  - A document is the table bytes of its ids (minus the final EOS) read as UTF-8; invalid UTF-8 fails the shard. When
    `.docs.parquet` has `n_bytes`, each document's byte count must equal it.
  - A shard that names a dictionary is refused without the flags, and a shard that names none is refused with them.
  - Checked on the real indic3 table: all 131,072 p1536 rows are the p1536 tokenizer's bytes, and a synthetic shard
    with ids from every range decodes and passes `check_shards.py` (set v3.2). A full-size synthetic shard (67M tokens,
    781 MiB of text) took 44 s and 4.05 GiB. No main-run shard exists yet. Log:
    [`logs/decode_shard_dictionary_cpu.log`](logs/decode_shard_dictionary_cpu.log).
- **Checks before decoding** (the rules `shard_writer.py` asserts, so a shard with a bad structure is refused even when its
  manifest hashes match):
  - header (magic 20261025, version 2); file size = the manifest's `payload_bytes`;
  - `.idx.npy` starts at 0, rises, ends at the token count;
  - `.docs.parquet`: one row per document, `doc_id` unique and not null, `n_tokens` equal to each document's length in
    the index (so doc_ids cannot attach to the wrong text);
  - manifest: `schema_version`, `token_dtype`, `shard_id` and the file names (the last part of each `*_uri`, which may
    be a full store path as in the template) match the files; payload, index and docs sha256, doc and token counts, EOS id
    and tokenizer sha256 match;
  - every token id is below the vocab size (131,072); every document ends with EOS 130822 and holds no special id,
    EOS included. Special ids are the same set the writer refuses: the tokenizer's special tokens (9 of them below
    130,725, e.g. 36 and 129994) plus 130,725 and above.
- **On failure:** the shard is reported and skipped, any old output for it is removed, and nothing new is written. Other
  shards still run; the exit code is 1 if any shard failed. A shard with a file missing (e.g. an incomplete download)
  fails. A `.bin` with none of the shard files next to it (e.g. a model file) is listed and ignored.
- **Which shard:** the printed summary and the output's columns give `payload_sha256`, `dataset_version` and `split`, so
  a result can be tied to the exact shard bytes in the run's shard list.
- **Text:** each document is its tokens minus the final EOS, decoded with the shard's tokenizer, so it is the
  tokenizer-normalized text the model trains on. `--check-text <run_clean.py *_clean.parquet>` (one shard per run)
  compares every decoded document with the normalized source text (round trip).
- **Output holds document text:** keep it local; never commit or paste it. Reports give IDs, items, coverage and offsets.
- **Tested** on Data A's sample shard, rebuilt with the two commands in
  [`../../01-data-a/shards/sample/README.md`](../../01-data-a/shards/sample/README.md). The rebuilt `.bin` and `.idx.npy`
  match the published sha256. The rebuilt `.docs.parquet` holds the same rows but is not byte-identical (Parquet output
  depends on the writer version), so the test used the manifest the rebuild wrote; against the committed manifest the
  decoder refuses it on `sample_metadata_sha256`, as it should. Result: 271 documents decoded, 271/271 round-trip;
  `decontam_check.py` 0 of 271 flagged (set `2826a3b8…`, full set); `canary_scan.py` 0 hits. Decoding took 0.4 s for
  262,032 tokens on a laptop CPU; a full-size shard (67M tokens) took about 33 s and 1.8 GB of memory. Corrupted copies
  of that shard (an EOS or an id ≥ 131,072 inside a document, rows shifted, two documents merged, a renamed shard, a
  broken or missing manifest) are all refused.
- **Tested with p1536:** a shard written by `shard_writer.py` from the same cleaned part with the p1536 tokenizer (the
  writer still pins C3, so it was run with `--any-tokenizer` and the shard is marked `dataset_version: test`): 263
  documents decoded, 263/263 round-trip; `decontam_check.py` 0 of 263 flagged; `canary_scan.py` 0 hits. Decoding the
  p1536 shard with C3, or the C3 shard with p1536, is refused on `tokenizer_sha256`.
- **Tests:** `pytest teams/09-evaluation/decontam/tests/test_decode_shard.py -q` (toy shards, no tokenizer file needed).
  Set `ERA_SHARD`, `ERA_TOKENIZER` (the shard's frozen tokenizer; the old name `ERA_C3_TOKENIZER` also works) and
  optionally `ERA_SHARD_CLEAN` to also test a real shard. Final dictionary:
  `pytest teams/09-evaluation/decontam/tests/test_decode_shard_byte_table.py -q` (a toy byte table, no real file); set
  `ERA_BYTE_TABLE`, `ERA_BYTE_TABLE_SHA256`, `ERA_DICTIONARY_SHA256` and `ERA_TOKENIZER` to also test the real table.

## Many shards in one command (`fetch_shards.py`, `check_shards.py`)

Two steps. Only the first one uses the network, so the second can run as a TSAI job (no network, reads only its
inputs, writes only to `./out/`: JOB_REQUEST.md rule 1).

```bash
# 1. download (network): manifest first, then each file checked against the sha256 in the manifest
python teams/09-evaluation/decontam/fetch_shards.py shard_links.tsv --out <shards>
# 2. check (no network): on a job host use --work ./out
python teams/09-evaluation/decontam/check_shards.py <shards> --tokenizer <p1536>/tokenizer.json --work <dir> \
    --compare teams/09-evaluation/results/decontam_shards.md
# final-dictionary shards: the same three flags as decode_shard.py, and the pinned set v3.2
python teams/09-evaluation/decontam/check_shards.py <shards> --tokenizer <archive>/dictionary/tokenizer_p1536.json \
    --work <dir> --fingerprints teams/09-evaluation/fingerprints/v32 --expect-set-sha256 <v32 pin> \
    --byte-table <archive>/byte_table --byte-table-sha256 <table pin> --dictionary-sha256 <dictionary sha256>
```

`check_shards.py` runs the chain above on every shard in the folder: `decode_shard.py` → `decontam_check.py` (full
set) and `canary_scan.py`. It calls the three scripts unchanged, so the result is the same as running them by hand.

- **Speed:** all steps share one pool of `--jobs` worker processes (default: the number of cores, at most one per
  2.5 GB of memory). The biggest shards start first. A decoded shard is cut into parts of about `--part-tokens`
  tokens (default 16M, whole documents), and `decontam_check.py` runs on each part in its own process. Each document is
  checked alone, so the parts give the same result as one run; the flagged count is the sum over the parts.
- **Final dictionary:** the three byte table flags are passed on to `decode_shard.py`; the table is checked against its
  pin once before any shard, and each result records `dictionary_sha256` and `byte_table_sha256`.
- **Resume:** each shard's result goes to `<work>/results/<shard_id>.json` only when all steps finish. A second run
  skips those shards, unless the tokenizer, the dictionary or byte table, the fingerprint set (set_sha256), the check code (code_sha256: the
  runner, the three scripts, the modules they import and the tokenizers version) or the manifest's payload changed
  (`--force` checks them again). A shard with a file missing fails and is named. A result with another set_sha256
  than the set of the run fails the run.
- **One run per work folder:** a lock on `<work>` stops a second run on the same folder at once, so it cannot delete
  the first run's files. The operating system releases the lock when a run ends, also after a crash. Use a local
  `--work` folder: the lock is not reliable on a network drive.
- **Decoded text:** deleted after each shard, and in `<work>/text` at the start and at the end of each run (also text
  that a step of a crashed run wrote late). `--keep-text` keeps it until the next run on the folder.
- **Compare:** `--compare <markdown>` checks payload_sha256, docs and tokens against the first table row of each shard
  (rows with or without a `#` column).
- **Output:** a table in the format of `results/decontam_shards.md`, plus the set_sha256, the canary count and the
  tokenizer sha256. Exit code 0 only when every shard passed, with 0 flagged, 0 canary hits and no mismatch. The
  decoded text is deleted after the checks (`--keep-text` keeps it). Never commit `<work>`.
- **Tested** on 7 of the 41 sample-v0 shards (`code-cpp-train-000000`, `code-go-train-000000`,
  `code-rust-train-000001`, `ind-gu-fw2-train-000000`, `ind-hi-sangraha-v-train-000000`,
  `ind-kn-sangraha-v-train-000000`, `ind-mr-sangraha-v-train-000000`; 181,994,759 tokens): all 7 match
  `results/decontam_shards.md` on payload_sha256, docs and tokens, 0 flagged, 0 canary hits. Laptop CPU (14 cores,
  24 GB), `--jobs 10`: 98 s. With 3 shards at a time, in name order and with no parts: 219 s. The biggest single
  process used about 1.8 GB.
- **Tests:** `pytest teams/09-evaluation/decontam/tests/test_check_shards.py -q` (no shard, tokenizer or network
  needed). One test runs the real `decontam_check.py` and `canary_scan.py` on a small set built in the test: a
  benchmark text and the lab canary planted in documents of different parts are flagged with their doc_id, and
  nothing else (as check 3 of `results/decontam_shards.md`).

## Training text as JSONL (`check_jsonl.py`)

Use this when the training text is staged as JSONL and not as token shards. An example is
`train_week2.py --train-data ./inputs/train.jsonl`, with one JSON object per line: `"text"` and an optional `"id"`.
`check_shards.py` reads only shard folders, so it cannot check such a file.

```bash
# no network, no tokenizer: on a job host use --work ./out
python -I teams/09-evaluation/decontam/check_jsonl.py ./inputs/train.jsonl --work <dir>
```

`check_jsonl.py` runs `decontam_check.py` (full set) and `canary_scan.py` on each file, with the scripts unchanged.

- **Speed:** the file is cut into parts of whole lines, copied as they are. By default a part is the total size of
  the files divided by `--jobs`, at most 64 MB, so a small file still uses every worker (`--part-bytes` sets a fixed
  size). `decontam_check.py` runs on each part in its own process, in one pool of `--jobs` worker processes (default
  as in `check_shards.py`). Each document is checked alone, so the parts give the same result as one run on the file.
- **Document IDs:** `--id-field` (default `id`, as `train_week2.py`) and `--text-field` (default `text`). A line
  without an ID is named `<file name>:<line index>` (0-based, blank lines counted), the same name that the two
  scripts give when they read the whole file.
- **Pass rule:** exit code 0 only when every file has 0 flagged and 0 canary hits. Do not use the exit code of
  `decontam_check.py` alone: it is 0 also when it flags documents. Run the two scripts with `python`, not
  `python -I`: under `-I` they cannot import their own modules. `check_jsonl.py` itself works under `-I`.
- **Text copies:** the parts are copies of the training text in `<work>/text`. They are deleted after each file,
  and at the start and the end of each run. One run at a time can use a `--work` folder. Never commit `<work>`.
- **Output:** `<work>/results/<file name>.json` (sha256 of the file, bytes, docs, flagged doc IDs, canary hits, no
  text), a markdown table, the set_sha256 and the canary count.
- **Tested** on a 604 MB file of 124,844 documents of 6 sample-v0 packs (text before F2, so it has real hits), with a
  GSM8K test item planted in one document and in one line without an ID, and the lab canary in a third. Laptop CPU
  (14 cores, 24 GB), `--jobs 10`, 10 parts: 53 s, against 315 s for one `decontam_check.py` on the whole file. Both
  flag the same 188 doc IDs, which include the two planted items (`train.jsonl:90000` for the line without an ID).
  The canary is found in its document. No text is left in `<work>/text`.
  A 100 MB file (about the size of dry run 2's training text), `--jobs 10`: 7 s with the default part size (10
  parts), against 23 s with fixed 64 MB parts (2 parts, so only 2 workers busy). Same flagged IDs.
- **Tests:** `pytest teams/09-evaluation/decontam/tests/test_check_jsonl.py -q` (no tokenizer or network needed):
  the cut into parts (whole lines, `\r` inside a line, a last line without a newline, lines longer than one read),
  planted leaks through the parts with the real scripts, the same flagged IDs as one run on the file, a bad line,
  text left by a stopped run, the work-folder lock, `python -I`, the default part size, a file with no documents,
  invalid UTF-8, many files with few workers, and more than 9,999 parts.

## Normalize

Before the cut into runs, the text of an item and of a document is normalized, so that
`Janet’s DUCKS, lay 16-eggs!` and `janet's ducks lay 16 eggs` give the same words. The build and
the check must use the same normalizer, or the hashes do not match and the check finds nothing.

Each set names its normalizer in `MANIFEST.json` (`normalize_id`, also in each benchmark
`MANIFEST.json`). `decontam_check.py` reads that ID and uses the same normalizer. An unknown ID,
or a set with two normalizers, is refused. The normalizers are in `normalize.py`:

| ID | Set | What it does |
|---|---|---|
| `g9-v1` | v1 | Words are runs of Unicode letters, marks and numbers. Each word: NFKC, then lower case. |
| `spec-v1` | none | The spec v1 normalize function of Team 1 (`g1-spec-v1`). Words as in `g9-v1`, then NFC, a short list of compatibility folds and `casefold()`. No NFKC, so Indic digits and superscripts stay. ZWJ and ZWNJ stay. |
| `g9-v2` | v2 | The `spec-v1` words, then ZWJ (U+200D) and ZWNJ (U+200C) removed from each word. Only the match key changes: the training text keeps ZWJ and ZWNJ. See "Why g9-v2" below. |

`g1_spec_v1_normalize.py` is a byte-for-byte copy of `teams/01-data-a/spec_v1/tools/normalize.py` (commit `c7a3da375efdbecb14188465f4d830a8ff34bdc5`, PR #194). Do not edit it. A test checks its sha256 against `G1_SPEC_V1_SHA256` in `normalize.py`. A new Team 1 version means new words, so it needs new fingerprints.

`build_fingerprints.py` takes the normalizer of the version (`fpset.SET_NORMALIZE`): v2 is built with `g9-v2`.

```
python build_fingerprints.py --data-dir ~/bench-cache          # v2, g9-v2
```

### Why g9-v2, not spec-v1 as is

Training text goes through spec v1, so the match key starts from the spec v1 words. spec v1 keeps ZWJ and ZWNJ
inside words (TSAI, PR #194), which is right for the training text. For matching it is a problem:

- Benchmark items often have them: 1,723 FLORES-200 items and 3,700 MILU items.
- The web text that we train on almost never has them: 23 of the 19,000 documents of the 38 sample packs
  (19 in ind-hi-indiccorp, 3 in cadj-notebooks, 1 in ind-or-fw2). The Bengali, Hindi, Marathi, Malayalam and
  Sanskrit FineWeb-2 packs have none. Malayalam uses the atomic chillu letters.

So with `spec-v1` as is, an item that is copied without its joiners has other words, and it is not found.
Recall test: each FLORES-200 and MILU item with a fingerprint, put into a clean document, changed in one way
(items missed, FLORES-200 / MILU):

| Change in the copy | `spec-v1` | `g9-v2` | `g9-v1` (v1) |
|---|---|---|---|
| none | 0 / 0 | 0 / 0 | 0 / 0 |
| ZWJ and ZWNJ removed | 1,110 / 861 | 73 / 15 | 952 / 627 |
| a ZWNJ replaced by a zero-width space | 963 / 811 | 0 / 0 | 0 / 0 |
| a ZWNJ added after a Devanagari virama | 5,289 / 14,179 | 0 / 0 | 5,289 / 14,174 |
| a ZWNJ replaced by a space | 963 / 811 | 842 / 580 | 0 / 0 |

`g9-v1` splits words at ZWJ and ZWNJ, so it finds the last case. `g9-v2` keeps the spec v1 words whole, so it does
not. That case is the only one where `g9-v2` is not the best.

False hits: on the 38 sample packs, `spec-v1` and `g9-v2` flag the same 20 documents with the same top item.
Only 23 of these documents have a joiner, so this test covers few documents with joiners.

The 19 benchmarks of v2 built with `g9-v2` are byte for byte the set that these numbers were measured on.

## The fingerprint set (v3), Lab 5

**set_sha256 (v3): `db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`**, normalizer `g9-v2`
(the same as v2, so v2 and v3 scores are directly comparable). Changed from `876f3b86…` when the MATH licence
text was corrected in `benchmarks.toml` and MATH was rebuilt: the licence string is copied into
`math/MANIFEST.json`, so the set hash moves even though no hash, item or id changed. **A result that quotes
`876f3b86…` does not need re-running**, every fingerprint hash, item and id is identical, so no score can differ;
only the manifest text changed. Re-quote the new `set_sha256` if the old one is being cited, and nothing else.

v3 exists to close the gap recorded in `results/known_failures.md`: **12 benchmarks were scored or reported with no
fingerprint at all**, including four of the six tasks the watcher scores on every tenth checkpoint.

| | v2 | v3 |
|---|---|---|
| Benchmarks | 20 | **35** |
| Items | 133,285 | **195,406** |
| Hashes (13-word / 20-token runs) | 8,940,301 | **12,807,619** |
| Size on disk | 149 MB | 205 MB |
| Largest file | 4.00 MB | 4.00 MB (guard is 5 MB) |

Added (revision and file sha256 pinned in `benchmarks.toml`, read 28 Nov 2026):

| Set | Items | Hashes | Items with no n-gram |
|---|---:|---:|---:|
| ARC-Challenge | 1,172 | 13,812 | 64 |
| ARC-Easy | 2,376 | 21,068 | 176 |
| MMLU-Pro | 12,032 | 1,900,073 | 0 |
| Belebele (hi/te/ta) | 2,700 | 232,747 | 0 |
| MuSR | 756 | 572,565 | 0 |
| BBH (date_understanding) | 250 | 9,153 | 0 |
| TruthfulQA (MC1/MC2) | 817 | 1,719 | 218 |
| HumanEval | 164 | 11,464 | 0 |
| HumanEval+ | 164 | 11,408 | 0 |
| MBPP | 500 | 7,504 | 2 |
| MBPP+ | 378 | 4,424 | 2 |
| **MATH** (added for lead 8, #931) | 5,000 | 638,110 | 0 |
| **INCLUDE** (added 30 Nov, #1039) | 2,792 | 33,348 | 78 |
| **IndicSentiment** (added 30 Nov, #1039/#1043) | 13,000 | 294,625 | 1,027 |
| **IndicXParaphrase** (added 30 Nov, #1039/#1043) | 20,020 | 115,298 | 700 |

**HellaSwag is NOT in v3, deliberately.** wikiHow, Inc. filed a DMCA takedown on 2026-09-14 naming
`github.com/rowanz/hellaswag`, which now returns HTTP 451. The dataset card says MIT, but that grant covers the
authors' release, not the wikiHow article text about 45k of the 70k contexts are taken from. The row is
`status = "skip"` with the reason recorded, so the decision is in the repo and not only in chat. **Do not fingerprint
or redistribute it, and ask TSAI before quoting HellaSwag numbers in a release.** It remains the one benchmark in
`known_failures.md`'s list of 12 that v3 does not close.

**MATH was added after the lead-8 list (#931)** asked for it. It matters beyond coverage: Team 1's reply #914 reports
that `zwhe99/DeepMath-103K` contains MATH test items, and with MATH in the set that is now checkable. Measured
(a 32 GB Apple-silicon laptop, macOS 26.6.2, final, 29 Nov):

- **302 of the first 3,000 rows** in DeepMath's `train-0000-9` are flagged by the MATH fingerprint, against
  **2 of 3,000** in `train-0000-0`.
- That shard holds **10,302 rows**, so 302 is **10.1 % of the 3,000 sampled** and **at least 2.9 % of the shard**
  (302 of 10,302). It cannot be less: those 302 rows are in the shard, so the shard's true rate is 2.9 % or higher.
  The whole-shard scan was not run, so the upper bound is unknown.

The exact-copy count is measured independently by Team 10 and is **2,118 exact copies of MATH test items, all of
them in shard 9 and none in the other nine** (G10, PR #183 in the Team 10 lead's fork; that is the G10 licence PR,
not upstream `theschoolofai#183`, which is a tokenizer PR from 1 Nov). The two numbers measure different things, 2,118 is exact
text copies over every row of every shard, 302 is the fingerprint flagging a sample of one shard, so they should not
be quoted as the same finding. This README does not claim the fingerprint "matches" the 2,118.

### Measured on v3

All measurements below were run on a 32 GB Apple-silicon laptop, macOS 26.6.2 (25G83), Python 3.12.9,
and are **final** except where a row says otherwise.

- **Recall**, real item text checked back (50 sampled per set): ARC-Challenge **94%**, MMLU-Pro / HumanEval / MBPP /
  BBH **100%**. Final.
- **False hits on a real pack**, `cadj-stackexchange` (500 documents): **identical between v2 and v3**, 1 document
  (0.20%), the same `swe_bench_live` hit, same offset, same coverage. **v3 adds no false hits on this pack.** Final.
- `pytest teams/09-evaluation/decontam/tests -q`: **199 passed, 2 skipped**, Python 3.12.9 / pytest 9.2.0 with
  `numpy`, `pyarrow` and `tokenizers` installed. The two skips need an optional input, not a dependency:
  `test_decode_shard.py` skips when `tokenizers` is missing, and `test_decontam.py` skips unless `ERA_CLEAN_DOCS`
  points at a Parquet pack. **The count depends on the environment**: without `tokenizers` this folder collects
  **145** tests and reports 144 passed instead of 199, so quote 199 only with the install line above. Final.
- The 38-pack false-hit baseline is now **measured on v3 and v2 on the same 19,000 documents**, see the next
  section. Final.
- **Known limitation, inherited:** items under 8 words have no n-gram. That is why 218 of TruthfulQA's 817 and 176
  of ARC-Easy's 2,376 are uncovered, the items are short questions, under the 8-word floor. It is
  the documented `short_min` behaviour, not a template fault, but it means v3 does not fully cover those two sets.
  1,939 items across v3 are in this class.

### False hits on the 38 sample packs, v2 against v3, same 19,000 documents

Sample: 500 documents drawn at random (seed `20261129`) from `Part_1` of each of the 38 packs, **19,000 documents**
in total, from 1,198,843 rows. `decontam_check.py --min-hits 1` (the default), full set, no `--exclude`. Run on
a 32 GB Apple-silicon laptop, macOS 26.6.2, Python 3.12.9, 29 Nov 2026. **Final.**

Source packs: Aneesha's raw week-2 packs (`Cap1-packs`), the same 38 packs the v2 baseline used.

| | v2 (`2826a3b8…`) | v3 (`3f14c40a…`) |
|---|---:|---:|
| Documents flagged | **29 (0.15 %)** | **34 (0.18 %)** |
| By benchmark | `heldout_g5_v1` 9, `milu` 6, `swe_bench_live` 5, `hle` 3, `swe_bench_pro` 3, `mmlu` 2, `terminal_bench_2` 1, `livecodebench` 1 | the same, **plus** `math` 4, `humanevalplus` 1 |

**The `mmlu_pro` hits do not add a document.** v3 reports 2 `mmlu_pro` hits, and both are on documents v2 already
flagged (`1db3b268f4876f17` on `mmlu`, `bec4011905bc0eff` on `milu` + `mmlu`). They appear in the v3 benchmark list
because the column counts benchmark hits, not documents. So the whole 5-document increase is `math` (4) plus
`humanevalplus` (1).

**Every document v2 flags, v3 also flags, 0 regressions.** The 5 that v3 adds are all shared *idiom*, not shared
*problem*, and all sit in code or LaTeX scaffolding:

| Pack | Item | Coverage | What the shared text actually is |
|---|---|---:|---|
| `code-python` | `humanevalplus:test:HumanEval/39` | 7.8 % (10 grams) | a **Miller–Rabin primality test** in a CTF write-up. HumanEval/39 is `prime_fib`; the shared n-grams are the standard modular-exponentiation loop |
| `code-cpp` | `math:test:1308`, `math:test:1490` | 2.0 % | C++ camera-matrix accessors; the shared runs are `for(int i = 0; i < 3; ++i)`-style loops |
| `math-finemath` | `math:test:3528` | 1.0 % | LaTeX scaffolding |
| `math-megamath` | `math:test:1940` | 1.3 % | LaTeX scaffolding |
| `cadj-stackexchange` | `math:test:1640`, `math:test:3623` | 1.0 % | LaTeX scaffolding |

At `--min-hits 1` a hit means "shares one 13-word run", which catches boilerplate. This is a finding for the F2
gate definition, not a v3 defect, v3 is strictly more sensitive than v2 at the same threshold.

> **Proposal, not a change.** I suggest a gate could read the `coverage` column rather than the boolean, because
> 0.01 coverage on a 103-gram MATH item is one shared LaTeX line. **I am not asking for it and I am not
> implementing it:** TSAI's #985 condition is "0 flagged", and this README does not reinterpret a ruling. It is
> recorded as an observation for whoever defines the gate.

The earlier v2 figure in this README (**20 flagged of 19,000, 0.11 %**) was measured on the 4–13 Nov sample, which
is no longer available. The paired numbers above supersede it; they are on identical documents, so the difference
is attributable to the set and not to the sample.

### False hits on the 38 packs, v2 vs v3 vs v3.1, same 19,000 documents

The same sample the v2/v3 comparison used: 500 documents at random (seed `20261129`) from `Part_1` of each of the
38 packs, 19,000 in total. Full set, `--min-hits 1`. Same laptop, 1 Dec 2026. Final.

| | v2 `2826a3b8` | v3 `db85c9a0` | **v3.1 `454e129c`** |
|---|---:|---:|---:|
| Documents flagged | 29 (0.15 %) | 34 (0.18 %) | **34 (0.18 %)** |
| `math` | - | 4 | 4 |
| `mmlu_pro` | - | 2 | 2 |
| `humanevalplus` | - | 1 | 1 |
| everything else | identical | identical | identical |

**v3.1 adds no false hits over v3.** The per-benchmark breakdown is byte for byte the same, because IndicQA does not
appear in any of these 38 English, code, math and Indic packs. So adopting v3.1 costs nothing on this sample and buys
the Assamese coverage v3 lacks.

**Every document v2 flags, v3 and v3.1 also flag.** Both newer sets are strict supersets on this sample, which is what
a refresh should be.

### Which jobs pin a version, and which follow the default

Adding v3 must not change what an existing job checks. `fpset.VERSION` is the newest set (**v3**);
`fpset.DEFAULT_VERSION` is what the checkers use when `--fingerprints` is not given and stays **v2**.

| Reader | Version it uses | Why |
|---|---|---|
| `decontam_check.py` without `--fingerprints` | **v2** (`DEFAULT_SET`) | a shard check whose report quotes `2826a3b8…` must keep quoting it |
| `canary_scan.py` without `--fingerprints` | **v2** | same |
| `check_jsonl.py`, `check_shards.py` without `--fingerprints` | **v2** | the corpus-v1 F2 step must not switch sets mid-run |
| `Fingerprints()` with `--fingerprints <folder>` | whatever is given | explicit opt-in to v3 |
| the registry-consistency tests | **v3** (`LATEST_SET`) | those check the newest set against `benchmarks.toml` |

The corpus-v1 F2 step therefore stays on v2 until someone passes `--fingerprints .../v3` deliberately. A test
(`test_v2_still_ships_and_resolves_to_g9_v2`) asserts v2 still ships, keeps its `set_sha256` and stays the default.

### Pins and the production set (v3.2)

`fpset.PINS` holds the `set_sha256` of every shipped set. `fpset.PRODUCTION_VERSION` is **v32**
(`6d579bdf…`), the set for the F2 step of production training. `../fingerprints/V32_FROZEN.md` has the pin, the
freeze rule and how to use it.

| Tool | What it does with the pin |
|---|---|
| `verify_fpset.py [--version V \| --set DIR] [--expect-set-sha256 SHA]` | checks every file of a set against the pin without a load, one JSON line, exit 0 or 1 (v3.2: 0.15 s) |
| `decontam_check.py`, `canary_scan.py`, `check_shards.py`, `check_jsonl.py` `--expect-set-sha256 SHA` | refuse a set with another `set_sha256` before they read a document (exit 2) |
| `check_shards.py`, `check_jsonl.py` `--expect-set-sha256 SHA` | also check every file of the set (`verify_set`, +0.15 s) before the first decode, so a changed file stops the run at once, also when every shard is already done |
| `canary_scan.py --expect-set-sha256 SHA` | also checks every file of the set (`verify_set`, +0.15 s), because `canaries.txt` and the manifests decide which canaries it loads |
| `Fingerprints(folder, expect_sha256=SHA)` | refuses another set (with `verify=False`, only `SHA256SUMS` and `MANIFEST.json` are compared with the pin) |

The pin must be the full sha256 (64 hex characters, capitals accepted). A short pin such as `6d579bdf` is a usage error
(exit 2). The tests are in `tests/test_pin.py`.

## The fingerprint set (v2)

**set_sha256 (v2): `2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`**, normalizer `g9-v2`.
149 MB in 143 files, every file below 4 MB. Two builds give the same `set_sha256`.

Changes from v1:

| | v1 | v2 |
|---|---|---|
| Normalizer | `g9-v1` | `g9-v2` (spec v1 words, see "Normalize") |
| Benchmarks | 17 | 19: + Terminal-Bench 2 (89 tasks) and BFCL v3 (4,441 items, PR #184) |
| Protected sets | none | G5 held-out set v1 (1,059 documents, PR #191) |
| Items / hashes | 127,696 / 8,406,653 | 133,285 / 8,940,301 |

The hash counts of the other benchmarks change a little with the normalizer (for example MILU 2,300,558 to
2,292,927, FLORES-200 160,356 to 158,493).

## Protected sets

A protected set is text that must never be in training data but is not a benchmark. v2 has one:
`heldout_g5_v1`, the G5 held-out set v1 (`teams/05-architecture/heldout_v1/data/heldout_v1.jsonl`, sha256
`21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb`, tags `protected`, `heldout`). TSAI decided
(2 Nov) that Team 9 adds it to fingerprints v2. The full check flags a training document that copies a held-out document.

To check the held-out file itself against the benchmarks, leave its own entry out, or every document matches itself:

```
python teams/09-evaluation/decontam/decontam_check.py teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --id-field id --exclude heldout_g5_v1
```

Result on v2: `docs 1059 flagged 0 (0.00%)`, scope `full set except heldout_g5_v1`.

Some held-out documents contain text that is on many other web pages. Without a fix, the held-out entry flagged
22 of the 19,000 sample-pack documents, all through such text: a GMAT Club timer (13), a CC BY licence line (4),
Home Assistant code (2), and Springer notes and a book-series text (3). `boilerplate/scoped/heldout_g5_v1.txt`
holds these 5 passages, cut from the held-out documents. It applies only to `heldout_g5_v1` (key `boilerplate`
in `benchmarks.toml`), so the other benchmarks do not change. With it:

- sample-pack documents flagged by the held-out entry: 22 to 0
- held-out documents found by their own entry: 1,059 of 1,059, each with full coverage

## The fingerprint set (v1)

v1 stays in `../fingerprints/v1/` for old results. It was built from the registry of its own commit: on the
current registry, a rebuild gives another `set_sha256`, because `not_covered.json` holds the `reason` of rows
that are now active.

`../fingerprints/v1/`: `MANIFEST.json` (rules, benchmark revisions, item counts, `set_sha256`,
the list of benchmarks not covered and why), `not_covered.json`, `SHA256SUMS`, and one folder for each benchmark
(`MANIFEST.json`, shards `n<run length>-<NNN>.tsv`, `canaries.txt`). A shard line is
`<item_ref> TAB <hash> <hash> ...`. Every file is below 4 MB (the repo limit is 5 MB).
The set is 141 MB in 126 files. **set_sha256 (v1): `11e290a44d1467875fdf8bebc55eab21f0a6367f411aab98a4a027a546fd372e`**

The top `MANIFEST.json` holds `set_sha256`, so it cannot be in `SHA256SUMS`. The check compares its parts
with files that are in `SHA256SUMS`: the benchmark list with the folders, the summary of each benchmark
(tags, counts) with the benchmark's own `MANIFEST.json`, and `not_covered` with `not_covered.json`.

Hashes are 8 bytes. With 8.4 million hashes, the chance that a clean document of 1,000 words
matches by accident is about 1 in 2 billion. With 6 bytes it would be 1 in 36,000.

| Benchmark | Tags | Items | Hashes |
|---|---|---|---|
| MMLU | english, knowledge | 14,042 | 1,237,715 |
| GSM8K | english, math | 1,319 | 161,315 |
| AIME 2024 / 2025 (problems and solutions) | english, math | 30 + 30 | 26,489 |
| GPQA (extended, includes Diamond) | english, reasoning | 546 | 123,133 |
| HLE | english, reasoning | 2,500 | 987,424 |
| SWE-bench Verified / Live / Pro | code, agentic | 500 + 1,272 + 731 | 2,435,152 |
| LiveCodeBench (release_v6, problem statements) | code | 1,055 | 273,462 |
| Codeforces (test, statements and editorials) | code | 468 | 263,466 |
| GAIA (validation + test questions) | english, agentic | 466 | 19,014 |
| MILU (11 languages) | indic, english, knowledge | 79,608 | 2,300,558 |
| FLORES-200 (dev + devtest, 10 pack languages + English) | indic, english, translation | 22,099 | 160,356 |
| IN22-Gen / IN22-Conv (English + 22 Indian languages) | indic, english, translation | 1,024 + 1,503 | 344,407 |
| LongBench v2 (question and choices only) | english, long_context | 503 | 74,162 |
| **Total: 17 benchmarks** | | **127,696** | **8,406,653** |

The benchmark list is `../benchmarks_v1.md` (licences, item counts, and the Admin decisions of 25 Oct).
GSM8K, FLORES-200 and IN22 are on that list as "Decontamination only" (team decision, 25 Oct). Their licences
(MIT, CC-BY-SA-4.0, CC-BY-4.0) are on the accepted list. AIME, LiveCodeBench and Codeforces are "Internal only"
in `benchmarks_v1.md`, like GAIA: the repo has their hashes and item IDs only, never their text. Benchmarks that are not built yet are in
`benchmarks.toml` as `planned` or `skip`, each with the reason. `python build_fingerprints.py --list` prints them.

Some item counts here are larger than in `benchmarks_v1.md`, because we fingerprint more than the harness runs.
A leak of any public item of a benchmark is a leak:

| Benchmark | benchmarks_v1.md (evaluation) | Fingerprints |
|---|---|---|
| HLE | 2,158 (text-only, Admin decision) | 2,500: the questions with images also have text that can leak |
| GPQA | 198 (Diamond) | 546 (extended, includes Diamond) |
| GAIA | 165 (validation) | 466 (validation + test questions) |
| SWE-bench Live | 300 (Lite) | 1,272 |


## Results

Tests: `pytest teams/09-evaluation/decontam/tests -q` gives 90 passed and 1 skipped (without `ERA_CLEAN_DOCS`).

**v2 false hits.** All 38 sample packs, 19,000 documents: **20 flagged (0.11%)**, the same 20 documents as v1
below. The two new benchmarks and the held-out set add none.

The rest of this section is for v1.

**False hits (limit 1% on all documents).** All 38 sample packs, 19,000 documents (English, code,
math, science and the 10 Indic languages): **20 flagged (0.11%)**. The 339 documents labelled `clean` in the en-nemotroncc-synth diagnosis: 0.
The 20 flagged documents are generated Go protobuf code that matches SWE-bench Pro (3), MILU questions that are also
in Indian exam pages (8, some can be real copies), a public Jefferson passage that MMLU quotes (1),
an MMLU option pattern (2), one HLE item in two documents (2), SWE-bench Live (2), and two common math
definitions (a perfect square, the distance between two points) that two LiveCodeBench problems also use (2).

**Known leaks (recall).** For each benchmark, 200 items put into clean documents:

| Benchmark | Full item found | 30-word part found |
|---|---|---|
| GSM8K, GPQA, SWE-bench Verified and Pro, GAIA | 100% | 99% to 100% |
| AIME 2024 and 2025 (30 items each), LiveCodeBench, Codeforces | 100% | 96% to 100% |
| HLE, SWE-bench Live | 99% to 99.5% | 99.4% to 100% |
| MMLU (question only, no options) | 89.5% | 100% |
| LongBench v2 (question only) | 89% | 100% |
| MILU (question only) | 77.5% | 100% |
| FLORES-200, IN22-Gen (one sentence) | 98% to 98.5% | 100% |
| IN22-Conv (one conversation turn) | 55.5% | no turn is longer than 30 words |

## How the false hits were removed (measured on the 19,000 documents)

| Step | Flagged |
|---|---|
| 13-word runs only | 385 (2.03%) |
| + boilerplate: runs mostly inside a licence text or lorem ipsum are not written (`boilerplate/`) | 109 |
| + code runs of 20 tokens, GitHub issues split into prose and code | 16 |
| + short texts (more items found, 2 more flagged) | 18 (0.09%) |
| + AIME, LiveCodeBench and Codeforces (27 Oct) | 20 (0.11%) |

Runs of numbers only (`1 2 3 ... 13`) and of single letters (`a b c ...`) are also not written.

## Contest-id check (Codeforces pools, `contest_id_check.py`)

The n-gram check finds copied text, not a reworded problem. Div. 1 and Div. 2 of one Codeforces round have
neighbouring contest ids, so a reworded copy of a benchmark problem sits in a contest next to a benchmark contest.
`contest_id_check.py` lists the pool rows whose contest is a benchmark contest (distance 0), the next round (1), or
within `--window` ids (default 3). It reads ids only and prints ids and counts only.

```
python teams/09-evaluation/decontam/contest_id_check.py --benchmark <open-r1/codeforces test parquet> --pool rows.jsonl \
    --out report.json --drop drop_ids.txt
```

The benchmark has 468 problems in 64 contests (ids 1993 to 2067). The contest id of a pool row is its `contest_id`
field, or the number in its `id` (`1990/A`, `cf_1990_B`, `1990A`). Rows without a readable contest id are counted in
the report. A hit is a reason to look, not proof of copying: ids next to each other are different problems unless the
round was split into Div. 1 and Div. 2.

## Add a benchmark

1. Add a table to `benchmarks.toml`: source, pinned `revision`, `files` with `sha256`, and the
   templates (`texts`, `code`, `mixed`). The comment at the top lists all keys.
2. `python build_fingerprints.py --data-dir ~/bench-cache --only <id>` rebuilds only that benchmark.
3. Run the tests, then measure false hits on the sample packs.

The build and the tests need Python 3.11 or later (`tomllib`). The check needs only `pyarrow`.
Code is needed only for a new source type, file format or text filter (`registry.py`).
Gated sets need accepted terms on Hugging Face and a token in `HF_TOKEN` or `~/.cache/huggingface/token`.

## Known limits

- **BFCL v3.** 728 of the 4,441 items (16%) have no fingerprint: 606 of them are below 8 words, 409 of these in
  `live_irrelevance`. A copy of only such a question is not found.
- **ZWNJ replaced by a space.** `g9-v2` does not find this change (see "Why g9-v2").
- **Very short items.** A text of fewer than 8 words is not found: a question without its choices,
  or a short conversation turn (282 of the 1,503 IN22-Conv turns are below 8 words in every language).
- **Paraphrase and translation.** A reworded or translated item is not found. n-gram matching finds copies only.
- **Shared public text.** Some items quote famous texts (Jefferson) or exam templates. A document with only these parts is flagged.
- **Speed.** Plain Python, about 225 documents per second on one core. Good for sample packs, slow for full shards.

## Next

- The other GitHub-based rows of `benchmarks_v1.md` (tau2, WebArena, OSWorld, IndicGenBench, Aider Polyglot).
- HELMET: a reader for each of its source datasets with fixed items.
- Source rule for SWE-bench (flag code files from the patched repositories), after a decision by G1 and TSAI.
