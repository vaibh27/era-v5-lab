# Special-token text in a sample of the reasoning-trace packs (TSAI, 5 Dec)

TSAI on #1472: "Sample v0 has no reasoning-trace packs, so run count_special.py on a sample of OPC annealing, Swallow and
the NVIDIA code and math packs before they are downloaded, and post the numbers." (Team 3's #1470: the literal text
`<think>`, `</think>` and `<tool_call>` encodes to special ids, which `verify_shards` refuses inside a document.)

**Partial evidence.** The three accessible packs are measured. The three NVIDIA packs are not in the count list (TSAI holds
access to the gated repos and will say when they can be counted); production encoder coverage is pending. No cleaner or
writer policy changes until TSAI rules.

**Rule for new packs (TSAI, 5 Dec):** before a pack is downloaded or tokenized, whoever opens the PR that adds it runs
this script on it and posts the count in that PR; Team 1 reviews the counts. A pack with the think or tool-call tags in
more than 0.1% of its documents goes to TSAI before the run.

For B2, `--file-list` accepts a reviewed file-list CSV and
`--all-parquet-fields` counts nested and other text fields alongside `text`.
Format 5 adds `docs_with_think_or_tool_call` to each file and the pack summary.
It counts each affected document once even if multiple relevant tags occur.
The checked-in format 4 samples below are records of the original runs.

## Result

Four files a pack, spread over Team 2's file list at the pinned revision; the first 2,000 documents of each, streamed
from the Hub (no file downloaded whole); every one of the release tokenizer's 356 special added tokens checked.

**Literal count** (every document read; a document counts once if any field holds the literal text of a special token):

| Pack | Documents read | Any field | Converter field `text` |
|---|---:|---:|---|
| `code-opc-annealing` | 8,000 | 0 | nonempty 8,000; **0** with a special text |
| `math-swallow-math-v2` | 8,000 | 0 | nonempty 8,000 (the only field); **0** |
| `code-swallow-code-v2` | 8,000 | 8,000 | nonempty 7,998, empty 2 (null 0, missing 0); **0** |
| `code-nemotron-code-v2`, `code-nemotron-cc-code`, `math-nemotron-cc-math` | - | not in the count list | gated; access held by TSAI |

Swallow code's 8,000 are all in fields that are not the code: `Qwen3-14B_evaluation` (8,000: `<think>` in all,
`</think>` in 7,983), a grader model's review with its thinking, and `old_text` (1: `<|endoftext|>`). `text`,
`improved_code` and `improved_text` hold 0. Per field and per file, the counts of nonempty, empty (whitespace only), null
and missing values are in the JSON (`fields`).

**Encoding check** (a separate, smaller measurement: the first 20 affected documents of each file, 80 for Swallow code
and none for the other two packs, which have no affected document): each field holding a tag is encoded as the shard
writer encodes (`add_special_tokens=False`, special tokens split). 80 of 80 give special ids, all in
`Qwen3-14B_evaluation`: 128512 (`<think>`) and 128601 (`</think>`). The literal count above is not an encoding count:
for the other affected documents the ids are not computed.

## Converter mapping (TSAI ruling on #1474)

Swallow code: the converter takes `text` only, never `Qwen3-14B_evaluation`. A record whose `text` is empty, null or
missing (2 of 8,000 in this sample, both empty) is dropped; it does not fall back to `improved_code`, `improved_text` or
grader metadata. Any other field enters the shard text only after TSAI approves it in a PR and this count is repeated for
that field (`--field PACK=FIELD`). The mapping is to be confirmed with the B2 owner in the converter's PR.

## Pending

- The three NVIDIA packs (`GATED` in the script): out of the default list. TSAI holds access to the gated repos and
  will tell Team 1 when the count can run; then the same command with `--packs` and the three ids. Our account got 403
  on all 12 sampled files (run 5, `run.log`) and has not accepted the NVIDIA data agreement.
- Production encoder coverage: this checks the release `tokenizer.json` with the `tokenizers` library on a sample; the
  production shard writer's own encode over full packs is not measured here.

## How

`sample_special.py` (this folder): the files come from `teams/02-data-b/supply/source_list_v1_files*.csv` (hub id,
pinned revision, path), four a pack, evenly spread over its list. JSON lines: the first 2,000 lines, every field read
(nested values joined); `.json.gz` and `.jsonl.gz` the same, through gzip, and `.jsonl.zst` and `.json.zst` through zstd
(pyarrow's codec). Parquet: row groups until 2,000 documents, the `text` column. A file whose URL in the file list is not
on the Hub (`ind-hi-hplt`'s, on `data.hplt-project.org`) is streamed from that URL, once the server's size for it equals
the list's bytes. `.txt` (IndicCorpV2: one document per non-empty line, TSAI in G1, 5 Dec 2026, 08:45 IST): the first 2,000
documents of each of 4 windows that start at 0, 1/4, 1/2 and 3/4 of the file and end where the next one starts, so a
pack of one large file is read across it, and no document twice. A line a reader cannot parse (not JSON, or not UTF-8),
or a file of a format with no reader, fails its file loudly (TSAI on #1450, 5 Dec 2026,
19:21 IST): status `error` with the line number (the byte offset in a `.txt`), no retry, and the run exits 1. A per-file
result is reused on a rerun only if it was read with the same result format (4), revision, tokenizer sha256, `--docs`
and `--encode-max` (and window count, for a `.txt`); refusals and errors are always tried again (a network error once
more within the run). `--evidence` writes the complete JSON below directly
(no timings, no Hub request ids), so the same inputs give the same file. Counts, field names and ids only: no text.

    python -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/test_sample_special.py
    python teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py --out <fresh dir> --plan
    python teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py --out <fresh dir> \
      --field code-swallow-code-v2=text \
      --evidence teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/special_tags_reasoning_packs.json

`test_sample_special.py`: 16 CPU tests with a local stand-in for the Hub (literal and field counts, the capped encoding
check, cache reuse only on a matching key, refusals retried and the evidence byte-identical on a rerun, Parquet nulls;
`.txt` windows spread over the file, a window that starts inside a line, windows that do not overlap, `.json.gz` and
`.jsonl.zst` read as their `.jsonl`, a line that is not JSON and a `.txt` line that is not UTF-8 failing with their
line and exit 1, a format with no reader failing unopened, results of format 3 read again, a file off the Hub opened by
its URL with the list's bytes, and the file lists sending `ind-hi-hplt` to its URL and a Hub pack to the Hub).
`special_tags_reasoning_packs.json`: summary per pack, then every file's record; regenerated with the command above
from run 5's per-file results after the NVIDIA packs left the default list (all 12 reused by the cache, none read
again; the three packs' records are unchanged). `run.log`: run 5's output, the run that read the files (it also shows
the 12 NVIDIA refusals). Run on a
Windows laptop, CPU, logged in to the Hub; about 2 minutes. Tokenizer: `teams/03-tokenizer/release/tokenizer.json`,
sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`. Sample v0's count (10 documents, end-of-text
and pad tags only) is in `jobs/logs/2026-12-05-special-tags-sample-v0/` (#1472).
