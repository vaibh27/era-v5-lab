# Evidence for cleaner v1.4's cards and the 11 non-parquet packs

This folder holds the runs and checks behind cleaner v1.4's cards (`U+202F`, `DA-F1-007` narrowed, the C1 repair)
and the 11 non-parquet packs in the cleaner's family table and the shards pack table. The cleaner, its cards, the 11
rows and the code lexers are on main (#1557, #1558, #1577), and main's `spec_v1_4/sheets/specv1_4_cards.md` cites
`c1_repair/` for medicines 370 and 371. #1557 carried this branch's `spec_v1_4/` and shards pack table to main unchanged
(head `733c7399`, the tree of `ac61202b`; `clean.py` `82346075…`). No file outside this folder changes.

Main now pins cleaner v1.5 (#1590, #1605), and no run here is on v1.5: each count is for the cleaner its section names.

## The cleaners

| Cleaner | `clean.py` sha256 |
|---|---|
| v1.3, main's `spec_v1_3/clean.py` | `5136c82d…` |
| v1.4 with the `U+202F` cards | `d6ffe4b6…` |
| v1.4 with the `U+202F` cards and `DA-F1-007` narrowed | `f9c44091…` |
| v1.4 with the C1 repair cards as well, the build #1557 carried to main | `82346075…` |
| main's v1.4: `82346075…` with TSAI's still broken rule (#1557) and 27 more packs (#1558) | `5589d8f4…` |

## What each folder shows

| Folder | What it shows | Cleaners | Ran on |
|---|---|---|---|
| `logs/`, `samples/`, `scripts/run_new_packs.sh`, `scripts/make_new_parts.py` | the 11 packs through clean, shards and verify | `82346075` | `acd84cdc`, the C1 cards in the working tree |
| `special_tags/`, `scripts/count_special_new_packs.py` | special-token text in the 11 packs | none | 5 Dec 2026, 18:19 IST |
| `scripts/compare_v13_v14.sh` | the v1.3 run of sample v0 whose settings the next four folders reuse | v1.3 | main `1e0e03ed`, `cd5e9e35`'s changes in the working tree |
| `u202f/` | the `U+202F` cards on sample v0 | v1.3 against `d6ffe4b6` | `e39e9d4a`, the cards in the working tree |
| `f1_007/` | `DA-F1-007` narrowed | harm test: v1.3, `f9c44091`; sample v0: `d6ffe4b6` against `f9c44091` | `a400d8da`, the narrowing in the working tree |
| `c1_repair/` | the C1 repair cards | harm test: v1.3, `82346075`; sample v0: `f9c44091` against `82346075` | `acd84cdc`, the cards in the working tree |
| `v14_main/` | main's cleaner v1.4 | harm test: v1.3, `5589d8f4`; sample v0: `82346075` against `5589d8f4` | `cd5b9a36`, this branch's merge of main `d5eb73a6` |

The run records (`00_env.txt`, `tests.txt`) name some commits by earlier SHAs of the same trees: `e7b3e989` is
`cd5e9e35`, `578f0c2e` is `61eae214`, `0a9428e7` is `81d8cc54`, `4097c012` is `e39e9d4a`, `090325e2` is `a400d8da`
and `49eb9285` is `acd84cdc`.

The run scripts are the record of their runs, at the commits above. The sample v0 runs are a chain:
`scripts/compare_v13_v14.sh` first, then `u202f/run_u202f.sh`, `f1_007/run_f1_007.sh`, `c1_repair/run_c1.sh` and
`v14_main/run_v14_main.sh`, each starting from the folders the ones before it made. On today's tree they stop at their
pin checks: `run_new_packs.sh` checks `spec_v1_4/clean.py` for `82346075…` and `compare_v13_v14.sh` for v1.4's first
build (`d6e8ee75…`).

## The 11 packs through clean, shards and verify

The 11 packs are IndicCorpV2 pa, ne, as, mai, gom, doi and brx (indic); code-swallow-code-v2 and code-opc-annealing
(code); math-swallow-math-v2 (math); sci-pes2o (science, the cleaner's `sci` family). They are the rows of
`teams/02-data-b/supply/non_parquet_v1.csv` (#1402) that cleaner v1.3 did not know (TSAI in G1, 5 Dec 2026, 08:45 IST).

**Checked on the source files.** The first 64 KB of 14 source files (one per pack, one per subset of opc-annealing and
swallow-math-v2), fetched at the source list's pinned revisions (`samples/raw_sha256.txt`, `samples/inspect.txt`):
Gurmukhi is 98.7% of pa's letters and Bengali 99.9% of as's; Devanagari is 91.3% to 99.7% of ne, mai, gom, doi and brx's,
the rest mostly Latin. swallow-code-v2's records say `"language": "Python"`. opc-annealing's subsets hold python, java,
cpp, c# and more. Every swallow-math-v2 and peS2o record has English function words.

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>
```

End to end from a cold start, one laptop (CPU, Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1, tokenizers 0.23.1;
`logs/00_env.txt`), with cleaner v1.4 `82346075`:

1. The run of record `corpus-v1-stream-v13`, built as #1405 built it, with `pipeline/clean.json`'s settings and cleaner
   v1.4 in place of v1.3 (`logs/05_settings.txt`): the input manifest and expected inventory are byte-identical to the
   committed `inputs/`; `prepare_run.py` refuses on the local H3 model (not the LaBSE pin; H3 is not run), so the
   committed `pack_metadata.json` is used; `run_pipeline.py` writes `cfg/clean.json` with the v1.4 pin
   (`logs/05_cleaner.txt`).
2. `scripts/make_new_parts.py`: one raw part per pack from the fetched bytes, in sample v0's columns, with its
   part-claim-v1 file. An IndicCorp document is one non-empty line (TSAI in G1, 5 Dec 2026, 08:45 IST); a `.jsonl` or
   `.json.gz` document is a record's `text`. A test input only, not the converter.
3. Each part through the stages of `teams/02-data-b/pipeline/stages_team1_template.json` without F2 (#1392):
   `clean_job.py --claim`, `run_shards.py --no-f2 --first-shard 0 --max-shards 64`, then `verify_shards.py --final` without
   `--allow-no-header-sha`. Neither `run_shards.py` nor `verify_shards.py` is given `--pack-table`, as in the template,
   so both read `shards/pack_table.json`.

Each of the 11 parts passes all three stages (`logs/10_status.txt`), in 93 s end to end (`logs/11_wall.txt`). Per part,
from `logs/parts/<part>/job_summary.json` (the clean stage) and `logs/parts/<part>/shards_summary.json` (the shard
stage). Tokens are the part's `tokens` in `shards_summary.json`: the token ids written to its shard by the release
tokenizer (`e6b93a93…`), each document's text and one EOS (id 130822), in one shard per part with no document left out.
The seconds and peak RSS are the clean job's own (`wall_seconds`, `peak_rss_mib`; one worker).

| Pack | Documents in, out | Fixed | Dropped | Tokens in the shard | Clean job (s) | Clean peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `code-opc-annealing` | 171, 171 | 0 | 0 | 48,208 | 0.83 | 133 |
| `code-swallow-code-v2` | 1, 1 | 0 | 0 | 1,982 | 0.58 | 131 |
| `ind-as-indiccorp` | 99, 99 | 0 | 0 | 7,862 | 0.58 | 133 |
| `ind-brx-indiccorp` | 113, 113 | 0 | 0 | 11,550 | 0.58 | 120 |
| `ind-doi-indiccorp` | 309, 309 | 0 | 0 | 10,670 | 0.68 | 116 |
| `ind-gom-indiccorp` | 190, 190 | 0 | 0 | 8,624 | 0.56 | 133 |
| `ind-mai-indiccorp` | 138, 138 | 0 | 0 | 10,292 | 0.56 | 134 |
| `ind-ne-indiccorp` | 113, 113 | 0 | 0 | 8,452 | 0.54 | 121 |
| `ind-pa-indiccorp` | 87, 87 | 0 | 0 | 8,875 | 0.55 | 137 |
| `math-swallow-math-v2` | 31, 31 | 0 | 0 | 39,544 | 0.57 | 126 |
| `sci-pes2o` | 120, 120 | 2 | 0 | 33,965 | 0.58 | 137 |

code-opc-annealing had the `java` lexer in this run (TSAI in G1, 5 Dec 2026, 10:49 IST); main gives it `python` (#1577).
The lexer shapes only the MinHash signature files, not the cleaned text or the shards.

## Special-token text in the 11 packs

TSAI's rule after Team 3's #1470 (G1, 5 Dec 2026, 17:19 IST): before a pack is downloaded or tokenized, count the
documents that hold the literal text of any of the release tokenizer's 356 special added tokens, and post the number in
the PR; a pack with the think or tool-call tags in more than 0.1% of its documents goes to TSAI before the run. Such text
encodes to a special id, and `verify_shards.py` refuses a special id inside a document.

#1474 counted 3 of the 11 (8,000 documents each, from 4 files spread over Team 2's file list). The other 8 are counted
here, on a sample streamed from the Hub at the pinned revisions of `teams/02-data-b/supply/source_list_v1_files*.csv`:

```
python3 -I teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/count_special_new_packs.py <out dir>
```

| Pack | Read | Documents | With a special text | With a think or tool-call tag |
|---|---|---:|---:|---:|
| `ind-pa-indiccorp`, `ind-as-indiccorp`, `ind-ne-indiccorp`, `ind-mai-indiccorp`, `ind-gom-indiccorp`, `ind-brx-indiccorp` | 4 windows of the pack's `.txt` file, at 0, 1/4, 1/2 and 3/4 of it: the first 2,000 documents that start in each | 8,000 each | 0 | 0 |
| `ind-doi-indiccorp` | the whole file (1,417,459 bytes) | 6,167 (all) | 0 | 0 |
| `sci-pes2o` | the first 2,000 records of each of its 22 `.json.gz` files | 44,000 | 0 | 0 |
| `code-opc-annealing`, `math-swallow-math-v2`, `code-swallow-code-v2` | #1474 | 8,000 each | 0 in `text` | 0 in `text` |

**No pack is near 0.1%: none of the 122,167 documents read holds a special text in its document text.** An IndicCorpV2
document is one non-empty line (TSAI in G1, 5 Dec 2026, 08:45 IST). A peS2o document is its record's `text`; its other
fields (`id`, `source`, `version`, `added`, `created`) hold none either. code-swallow-code-v2's tags are in its
`Qwen3-14B_evaluation` field, and its converter takes `text` only (TSAI in G1, 5 Dec 2026, 17:49 IST), as
`make_new_parts.py` does. `special_tags/summary.json` gives each pack's reads, bytes read and whether its windows
overlap (none do); `special_tags/run.log` gives each read.

**Positive controls.** A count of 0 means something only if the same code finds the tags where they are. Both pass
(`special_tags/control.json`):

```
python3 -I teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/count_special_new_packs.py <out dir> --self-check --sample-v0 <sample v0 dir>
```

- Five known strings, through both readers (`.txt` lines and `.json.gz` records): 3 hold a special text and 2 a think or
  tool-call tag, with the ids #1470 and #1472 give (`<think>` 128512, `</think>` 128601, `<tool_call>` 130174, `<|pad|>`
  130726, `<|endoftext|>` 130822). Plain text and `< think >` do not match.
- Tokenizer sample v0's 86 files (1,444,766 documents): 10 documents with a special text, 9 in code-python and 1 in
  cadj-notebooks, `<|endoftext|>` in all 10 and `<|pad|>` in 2, as #1472 found.

Tokenizer: `teams/03-tokenizer/release/tokenizer.json`, sha256 `e6b93a93a60520d7…`, as in #1472 and #1474.

## The v1.3 run of sample v0

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/compare_v13_v14.sh <sample v0 dir> <log dir>
```

The 86 parts of tokenizer sample v0 (48 train, 38 held-out; 1,444,766 documents) hard-linked into `build_inventory.py`'s
layout, one input manifest (`c3de2a55…`), then main's `clean_job.py` with `pipeline/clean.json`'s settings of the time
(4 workers, MinHash on) and cleaner v1.3. The script also ran v1.4's first build (`d6e8ee75…`) and compared the two.
Its own outputs (the two configs, the two job summaries and its logs) are not in this PR. `u202f/`, `f1_007/`,
`c1_repair/` and `v14_main/` reuse this run's settings (its config, checked against its `config_sha256`) apart from the
cleaner, its pin and the output folder, and the v1.3 run's counts are in `u202f/logs/compare_u202f.json` (`runs.v13`).

## The v1.4 cards: `U+202F` to a plain space (#1463)

TSAI's answer on #1463 (question 3): `U+202F` becomes a plain space on the English, math and science packs.
`spec_v1_4/sheets/specv1_4_cards.md` holds three cards: `DA-A1-007` (the four English packs), `DA-A1-008` (math-finemath,
math-megamath) and `DA-A1-009` (sci-finepdfs). The builder reads them after the spec v1.3 sheet and puts each in front of
its family's first rule, the order #1463's checks used. No card runs on the 11 packs or on a code, code-adjacent or Indic
pack.

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/u202f/run_u202f.sh <log dir>
```

It runs main's `clean_job.py` with v1.4 (`d6ffe4b6`) on the 86 parts of sample v0, with the settings of the v1.3 run
above. Then `compare_u202f.py` checks the two outputs: each run's cleaned parts against its manifest, then each part
with pyarrow on whole columns. The clean job ran once (`u202f/logs/02_clean_v14.log`); `u202f/logs/03_compare.log` is
`compare_u202f.py` as committed, on its output.

| | v1.3 (`5136c82d`) | v1.4 with the cards (`d6ffe4b6`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,276 | 1,444,766, 1,410,276 |
| Drop, fix, keep | 34,490, 373,764, 1,036,512 | 34,490, 373,808, 1,036,468 |
| Wall, peak RSS | 2,141 s, 748 MiB | 1,784 s, 891 MiB |

| Pack | Documents the card fixes | Output documents that differ | `U+202F` in the output, v1.3 to v1.4 | ZWNJ, ZWJ in both |
|---|---:|---:|---|---|
| en-dclm | 34 | 34 | 365 to 0 | 35, 35 |
| math-finemath | 11 | 7 | 45 to 0 | 7, 22 |
| sci-finepdfs | 16 | 16 | 40 to 0 | 5, 14 |
| the other 35 packs | 0 | 0 | unchanged | unchanged |

In math-finemath, 7 of the 11 documents still hold a `U+202F` after v1.3, so 7 output documents differ. All 11 checks
pass (`u202f/logs/compare_u202f.json`):
- The same 951 output files, and each run's cleaned parts match its manifest.
- Every part has the same rows in the same order, and every column but `text` is the same. On the 7 English, math and
  science packs v1.4's text is v1.3's with `U+202F` mapped to `U+0020`, and no `U+202F` is left; on the other 31 packs
  it is v1.3's.
- ZWNJ and ZWJ counts are unchanged in every pack.
- 683 other files are byte-identical, every MinHash signature file among them. The rest: 5 records of the run; 149 part
  reports and MinHash JSON that differ only in their seconds; the reports, audit files and MinHash JSON of the 5 parts
  whose text changed (15); the reports of 13 other parts of the 7 packs, which differ only in their seconds and the
  cards' counts, with no fix or drop.
- `rule_counts.csv`: every v1.3 row is unchanged; v1.4 adds the cards' rows (`DA-A1-007` 34 fixes, `DA-A1-008` 11,
  `DA-A1-009` 16).

Last lines of `compare_u202f.py`'s output:

```
en-dclm: 34 documents differ; U+202F 365 -> 0; ZWNJ 35 -> 35; ZWJ 35 -> 35
math-finemath: 7 documents differ; U+202F 45 -> 0; ZWNJ 7 -> 7; ZWJ 22 -> 22
sci-finepdfs: 16 documents differ; U+202F 40 -> 0; ZWNJ 5 -> 5; ZWJ 14 -> 14
files: 951 {'identical': 683, 'of a part whose text differs': 15, 'record of the run': 5, 'cleaned part, identical': 81, 'cleaned part, text differs': 5, 'part JSON, seconds only': 149, "part report, seconds and the cards' counts (no fix or drop)": 13}
rule_counts.csv rows only in v1.3: 0 only in v1.4: 3
v13 5136c82d in 1444766 out 1410276 {'drop': 34490, 'fix': 373764, 'keep': 1036512}
v14 d6ffe4b6 in 1444766 out 1410276 {'drop': 34490, 'fix': 373808, 'keep': 1036468}
seconds 70.1
```

## `DA-F1-007` narrowed: TSAI's option A (#1449)

TSAI's choice on #1449 (comment 7458903718, 6 Dec 2026, 19:50 IST): option A, keep example and placeholder domains;
role mailboxes, `.gov` and `.mil` stay redacted. #1449's v1.4 preflight (`0138c809`) finds the narrowed card on 25 of
the 19,000 sample documents and on 3 gold documents, as here.

**The card.** Medicine 366 of `spec_v1_4/sheets/specv1_4_cards.md` is v1.3's card with a keep list: an address at
`example.com`, `example.org`, `example.net` or a name under them, under the reserved top-level domains `.example`,
`.test`, `.invalid` and `.localhost` (RFC 2606, RFC 6761), or at GitHub's `users.noreply.github.com` is kept. The
matcher, the file endings and `<EMAIL>` are v1.3's. The builder leaves the sheet's medicine 366 out and runs the card in
its place, last on every pack (`REPLACED` in `spec_v1_4/build/build_clean.py`).

**Narrower than option A as counted on #1449.** `test.com`, `domain.com` and `email.com` are written as placeholders
too, but anyone can register a name there and `email.com` is a webmail service, so the card masks an address there. On
the 19,000 sample documents this changes nothing: none holds such an address, and the card changes 25 of them, #1449's
count for option A. Sample v0's input holds 91 such addresses in 47 documents (`email.com` 39, `test.com` 34,
`domain.com` 18; cadj-commits 31 documents, the code packs 9, en-nemotroncc-synth 3, cadj-stackexchange 2, the math packs
2; `f1_007/logs/look_alikes.json`). The card masks each that reaches it, as v1.3 does; a rule before it can mask or drop
some first.

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/f1_007/run_f1_007.sh <sample packs dir> <log dir>
```

1. `harm_v1_4.py`: the loop of `spec_v1_3/scripts/run_current_harm.py` on the 38 sample packs, once with cleaner v1.3
   and once with v1.4: main's harm engines, unchanged: Team 1's `harmtest/harm_test.py` (sha256 `4dcc04bf…`) with Team
   1's gold on the non-Indic packs, and Team 2's `teams/02-data-b/tools/harm_test_indic.py` (`22d3064a…`) with Team 2's
   gold on the Indic and code-adjacent packs, where Team 1's engine runs too and a fail in either counts. They run each
   rule of a pack alone and `clean()` on its gold documents.
2. Main's `clean_job.py` runs v1.4 on the 86 parts of sample v0, with the settings of the v1.3 run above, as
   `u202f/run_u202f.sh` did.
3. `compare_f1_007.py` checks that output against `run_u202f.sh`'s, v1.4 before the narrowing.
4. `count_look_alikes.py` counts the addresses at the three look-alikes in the sample packs and in sample v0's input.

It ran once (`f1_007/logs/00_env.txt`); step 4 was added after the other three ran, and ran on its own with the same
command (`f1_007/logs/06_look_alikes.log`).

**Harm test** (`f1_007/logs/harm_v1_4.json`; 33 packs with a gold set, 4,768 gold documents):

| | v1.3 (`5136c82d`) | v1.4 (`f9c44091`) |
|---|---|---|
| Packs PASS, FAIL, ERROR | 28, 5, 0 | 29, 4, 0 |
| Gold documents `DA-F1-007` alone changes | 4 | 3 |
| ind-bn-fw2: gold documents `clean()` changes or drops | 3 of 227, FAIL | 2 of 227, PASS |

ind-bn-fw2 is the only pack whose record differs: its document `c1a6de14a0de428a` held only a FineWeb placeholder.
`DA-F1-007` still masks cadj-commits 1 of 413 (a role mailbox; the pack passes) and en-nemotroncc 2 of 129 (two
organisations' contact addresses, on no role list), which are under TSAI's gold waiver (#1449); en-nemotroncc fails with
both cleaners, and `DA-F1-007` is its one rule that does not pass alone. The other FAIL packs, math-finemath,
sci-finepdfs and ind-te-sangraha-v, fail on the same documents and rules with both cleaners.

**The full-sample comparison** (`f1_007/logs/compare_f1_007.json`):

| | v1.4 before the narrowing (`d6ffe4b6`) | v1.4 narrowed (`f9c44091`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,276 | 1,444,766, 1,410,276 |
| Drop, fix, keep | 34,490, 373,808, 1,036,468 | 34,490, 370,447, 1,039,829 |
| Documents `DA-F1-007` fixes | 7,528 | 3,484 |
| Wall, peak RSS | 1,784 s, 891 MiB | 1,887 s, 897 MiB |

4,078 output documents in 25 packs differ, by 9,400 kept addresses: 8,933 FineWeb placeholders (sci-finepdfs 6,383,
en-fineweb-edu 1,818, the ten Indic FineWeb-2 packs 728, cadj-commits 3, math-megamath 1); 411 other addresses at
`example.com`, `.org` or `.net` or under `.example` (cadj-commits 304, the code packs 60, the English packs 27, 20 in 10
other packs); 37 GitHub no-reply addresses and 19 under `.test`, `.invalid` or `.localhost`, all in cadj-commits. All 12
checks pass:
- The same 951 output files, and each run's cleaned parts match its manifest.
- Every part has the same rows in the same order, and every column but `text` is the same. In the 38 parts whose text
  differs, masking the kept addresses again with the card's own pattern gives the earlier text exactly, and in every pack
  the earlier `<EMAIL>` count is the narrowed one plus the addresses kept.
- `U+202F`, ZWNJ and ZWJ counts are unchanged in every pack.
- 522 other files are byte-identical. The rest: 5 records of the run; 96 part reports and MinHash JSON that differ only
  in their seconds; the reports, audit files, MinHash JSON and signature files of the 38 parts whose text changed (242).
- `rule_counts.csv` differs only in `DA-F1-007`'s row.
- The same input manifest, Python and packages, and the narrowed run's cleaner is `spec_v1_4/clean.py`.

Last lines of `compare_f1_007.py`'s output:

```
all packs: 4078 documents differ; addresses kept 9400 {'example': 411, 'fineweb': 8933, 'noreply': 37, 'reserved': 19}
files: 951 {'of a part whose text differs': 242, 'identical': 522, 'record of the run': 5, 'cleaned part, text differs': 38, 'cleaned part, identical': 48, 'part JSON, seconds only': 96}
rule_counts.csv rows only before: ['DA-F1-007,1444766,1410276,1402748,7528,0,0,34490'] only after: ['DA-F1-007,1444766,1410276,1406792,3484,0,0,34490']
before d6ffe4b6 in 1444766 out 1410276 {'drop': 34490, 'fix': 373808, 'keep': 1036468}
after f9c44091 in 1444766 out 1410276 {'drop': 34490, 'fix': 370447, 'keep': 1039829}
seconds 91.8
```

## The C1 repair: TSAI's option 1, protected (#1463)

TSAI's choice on #1463 (comment 7459798936, 6 Dec 2026, 20:52 IST): for C1 controls, option 1, repair whole sequences
like ftfy, and protect repaired sequences from later passes; option 2 risks changing legitimate multilingual text.

**The cards.** Medicines 370 (`DA-A3-003`, the four English packs) and 371 (`DA-A3-004`, math-finemath and
math-megamath) of `spec_v1_4/sheets/specv1_4_cards.md` are #1463's C1RP at `27764dff` (`c1_repair_option1.py`, with the
readings, sequences and checks of its `candidate_rules.py`). Three passes read the text as cp1252, then Greek
(`iso8859_7`), then Thai (`cp874`). A sequence is a UTF-8 lead byte and its continuation bytes as the reading shows them,
a C1 control standing for its own byte. It is repaired only if it holds a C1 control, decodes as strict UTF-8 and gives
no control character or unassigned code point. A later pass reads only the text between earlier repairs. The builder's
`FIRST` puts both cards in front of the other cards of their family, so on the English and math packs the repair runs
first, then the `U+202F` card, then v1.3's rules. No card runs on the 11 packs or on a science, code, code-adjacent or
Indic pack. A C1 control the card cannot repair is left as in v1.3.

**On main: TSAI's still broken rule (R021).** #1557 (`4939ffa6`) adds to both cards: a document that is still broken
after the repair (it still holds a C1 control, or `Ã` or `Â` followed by a C1 control or `U+00A0`) is not repaired, and
v1.3's action stands. TSAI's ruling on #1463 (comment 7476128494): a document still broken after the C1 repair keeps
the v1.3 drop. The comparison below is for `82346075`, before the rule. #1463's v1.4 check against `5589d8f4`
(`7b7ebfee`) finds R021's document (`fb9ef791d9f8f1ae`) dropped, as in v1.3.

**Not idempotent in general.** A second run can read a first run's repairs, which the passes of one run do not: in `Ã`,
`U+009D`, `U+0081`, the cp1252 pass repairs `Ý` and leaves `U+0081`, and a second run's cp874 pass reads the two as one
sequence. On sample v0, a second run of the card changes no document (below).

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/c1_repair/run_c1.sh <sample packs dir> <#1463's c1_repair_option1.py> <log dir>
```

1. `f1_007/harm_v1_4.py` on the 38 sample packs, once with cleaner v1.3 and once with v1.4; then each pack's result
   against `f1_007/logs/harm_v1_4.json`.
2. Main's `clean_job.py` runs v1.4 on the 86 parts of sample v0, with the settings of the v1.3 run above, as
   `f1_007/run_f1_007.sh` did.
3. `compare_c1.py` checks that output against `run_f1_007.sh`'s (v1.4 before the cards, `f9c44091`, read from commit
   `bc1e3301`), with #1463's C1RP as the reference.

It ran once (`c1_repair/logs/00_env.txt`). The cards' prose was edited after; `clean.py` builds the same
(`823460752b192dec…`).

**Harm test** (`c1_repair/logs/harm_v1_4.json`): each of the 38 packs has the same result as in `f1_007/`, with both
cleaners: v1.3 28 PASS, 5 FAIL; v1.4 29 PASS, 4 FAIL; no ERROR. No gold document holds a C1 control. Team 2's engine on
its 25 packs, with v1.4 (`82346075`): 18 Indic packs PASS, ind-te-sangraha-v FAIL (`DB-C6-001`, as with v1.3), and
cadj-commits PASS; ind-ml-fw2, ind-or-fw2, ind-ta-sangraha-s, cadj-notebooks and cadj-stackexchange have no gold set.
With v1.3 it fails ind-bn-fw2 too (`DA-F1-007`, above). On main's cleaner (`5589d8f4`) each pack's result is the same
(below).

**The full-sample comparison** (`c1_repair/logs/compare_c1.json`):

| | v1.4 before the cards (`f9c44091`) | v1.4 with them (`82346075`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,276 | 1,444,766, 1,410,277 |
| Drop, fix, keep | 34,490, 370,447, 1,039,829 | 34,489, 370,565, 1,039,712 |
| Wall, peak RSS | 1,887 s, 897 MiB | 1,915 s, 831 MiB |

| Pack | Documents with a C1 control | Repaired | Repairs | Sequences left | Output documents that differ | Action before, after |
|---|---:|---:|---|---:|---:|---|
| en-dclm | 221 | 92 | 618 (cp1252) | 45 | 87 | drop, drop 8; drop, fix 1; fix, fix 212 |
| en-nemotroncc | 28 | 1 | 3 (cp1252) | 0 | 1 | drop, drop 1; fix, fix 27 |
| en-nemotroncc-synth | 7 | 0 | 0 | 0 | 0 | fix, fix 7 |
| math-finemath | 261 | 172 | 7,805 (Greek 5,895, Thai 1,433, cp1252 477) | 8 | 160 | drop, drop 23; fix, fix 91; keep, fix 117; keep, keep 30 |
| en-fineweb-edu, math-megamath | 0 | | | | | |
| 12 other packs (cadj-commits, cadj-notebooks, 6 code, 4 Indic) | 57 | no card | | | 0 | |

A repaired document's output is the same when a later rule drops it anyway or ends on the same text. The one en-dclm
document the earlier cleaner dropped and the new one keeps is `DA-A3-002`'s (the English mojibake rule: 17 drops before,
16 after). All 12 checks pass:
- The cards' packs are the cleaner's `SCOPE` for them.
- The same 951 output files, the same cleaned parts in both manifests, and each run's parts match its manifest.
- In every part, the documents without a C1 control are the earlier run's rows, in order. On the English and math packs
  each document with a C1 control is the earlier cleaner's output on C1RP's output, the card's output is C1RP's, and a
  second run of the card changes none of them. On every other pack the text is the earlier run's.
- ZWNJ counts are unchanged in every pack; ZWJ changes only in math-finemath, by 5 joiners the repair restores in 3
  documents (22 to 27).
- 671 other files are byte-identical. The rest: 5 records of the run; 151 part reports and MinHash JSON that differ only
  in their seconds; 12 reports of English and math parts that differ only in their seconds and the cards' counts, with no
  fix or drop; 26 files of the 4 parts whose rows differ (two en-dclm parts, one en-nemotroncc, one math-finemath).
- `rule_counts.csv`: v1.4 adds the cards' rows (`DA-A3-003` 93 fixes, `DA-A3-004` 172). 22 other rows differ because
  their input changed: `DA-A2-008` (English control characters) fixes 217, not 305; `DA-A3-002` 417 and 16 drops, not
  420 and 17; math's `DA-A1-005` 665, not 663, and `DA-D3-005` 450, not 449; the other 18 by the one document that
  `DA-A3-002` no longer drops.
- The same input manifest, Python and packages, and the earlier cleaner is the earlier run's.

Last lines of `compare_c1.py`'s output:

```
en-dclm: C1 documents 221 {'documents': 221, 'repaired_documents': 92, 'documents_differ': 87, 'zwj_restored': 0} repairs {'cp1252': 618} left 45 {'action drop -> drop': 8, 'action drop -> fix': 1, 'action fix -> fix': 212} ZWJ 35 -> 35
en-nemotroncc: C1 documents 28 {'documents': 28, 'repaired_documents': 1, 'documents_differ': 1, 'zwj_restored': 0} repairs {'cp1252': 3} left 0 {'action drop -> drop': 1, 'action fix -> fix': 27} ZWJ 658 -> 658
en-nemotroncc-synth: C1 documents 7 {'documents': 7, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {'action fix -> fix': 7} ZWJ 220 -> 220
ind-hi-indiccorp: C1 documents 19 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 11171 -> 11171
ind-mr-sangraha-v: C1 documents 3 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 1 -> 1
ind-ta-sangraha-v: C1 documents 1 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 0 -> 0
ind-te-sangraha-v: C1 documents 1 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 0 -> 0
math-finemath: C1 documents 261 {'documents': 261, 'repaired_documents': 172, 'documents_differ': 160, 'zwj_restored': 5} repairs {'cp1252': 477, 'cp874': 1433, 'iso8859_7': 5895} left 8 {'action drop -> drop': 23, 'action fix -> fix': 91, 'action keep -> fix': 117, 'action keep -> keep': 30} ZWJ 22 -> 27
files: 951 {'identical': 671, 'of a part whose rows differ': 26, 'record of the run': 5, 'cleaned part, identical': 82, 'part JSON, seconds only': 151, "part report, seconds and the cards' counts (no fix or drop)": 12, 'cleaned part, rows differ': 4}
rule_counts.csv rows only in the earlier run: 22 only in the new: 24
earlier f9c44091 in 1444766 out 1410276 {'drop': 34490, 'fix': 370447, 'keep': 1039829}
new 82346075 in 1444766 out 1410277 {'drop': 34489, 'fix': 370565, 'keep': 1039712}
seconds 91.3
```

## Main's cleaner v1.4 (`5589d8f4`) on sample v0

Main's `spec_v1_4/clean.py` (`5589d8f4…`, #1557, #1558) is `82346075…` with TSAI's still broken rule in `DA-A3-003` and
`DA-A3-004` (#1557) and #1558's rows for 27 packs, none of them a pack of sample v0. Its harm test and full-sample clean
job ran once, on `cd5b9a36`, this branch's merge of main `d5eb73a6` (`v14_main/logs/00_env.txt`):

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/v14_main/run_v14_main.sh <sample packs dir> <log dir>
```

1. `f1_007/harm_v1_4.py` on the 38 sample packs, once with cleaner v1.3 and once with v1.4; then each pack's result
   against `c1_repair/logs/harm_v1_4.json` (`82346075`).
2. Main's `clean_job.py` runs v1.4 on the 86 parts of sample v0, with the settings of `run_c1.sh`'s run (4 workers,
   `"minhash": true`) apart from the cleaner, its pin and the output folder.
3. Its job summary against `run_c1.sh`'s: documents, actions, wall and peak RSS, and each part's output sha256.

**Harm test** (`v14_main/logs/harm_v1_4.json`): main's harm engines, unchanged: Team 1's `harmtest/harm_test.py`
(sha256 `4dcc04bf…`) and Team 2's `teams/02-data-b/tools/harm_test_indic.py` (`22d3064a…`). Each of the 38 packs has
the same result as with `82346075`, with both cleaners: v1.3 28 PASS, 5 FAIL; v1.4 29 PASS, 4 FAIL; no ERROR. Team 2's
engine gives the verdict above: 18 Indic packs PASS, ind-te-sangraha-v FAIL (`DB-C6-001`), cadj-commits PASS.

**The full-sample clean job** (`v14_main/logs/04_against_c1.txt`):

| | v1.4 with the C1 cards (`82346075`) | main's v1.4 (`5589d8f4`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,277 | 1,444,766, 1,410,276 |
| Drop, fix, keep | 34,489, 370,565, 1,039,712 | 34,490, 370,561, 1,039,715 |
| Wall, peak RSS | 1,915 s, 831 MiB | 1,959 s, 788 MiB |

83 of the 86 cleaned parts are byte-identical. The other 3 are parts of the cards' packs, where the still broken rule
is the only change between the two cleaners:
- en-dclm `part-00000`: drop 865 to 866, fix 6,561 to 6,560. #1463's v1.4 check (`7b7ebfee`) finds R021's document
  (`fb9ef791d9f8f1ae`) dropped, as in v1.3.
- en-dclm `part-00001`: the same action counts (drop 276, fix 2,185, keep 12,661); its output sha256 differs.
- math-finemath `part-00000`: fix 8,304 to 8,301, keep 18,209 to 18,212.

This run compares counts and each part's output sha256; it does not check which documents changed.

The two runs' `clean_job.py` differ too: this run's is main's at `d5eb73a6` (sha256 `a8930a2a…`, with #1511's change);
`run_c1.sh`'s run had `09ef7970…`.

```
run_c1.sh: cleaner 82346075 runner 09ef7970 manifest c3de2a55 workers 4 in 1444766 out 1410277 {'drop': 34489, 'fix': 370565, 'keep': 1039712} errors 0 parts 86 wall 1915.4 s, peak RSS 830.6 MiB
this run: cleaner 5589d8f4 runner a8930a2a manifest c3de2a55 workers 4 in 1444766 out 1410276 {'drop': 34490, 'fix': 370561, 'keep': 1039715} errors 0 parts 86 wall 1959.2 s, peak RSS 787.6 MiB
83 of 86 cleaned parts byte-identical; parts that differ: 3
  train/en-dclm/part-00000.parquet actions before {'drop': 865, 'fix': 6561, 'keep': 38819} now {'drop': 866, 'fix': 6560, 'keep': 38819}
  train/en-dclm/part-00001.parquet actions before {'drop': 276, 'fix': 2185, 'keep': 12661} now {'drop': 276, 'fix': 2185, 'keep': 12661}
  train/math-finemath/part-00000.parquet actions before {'drop': 2609, 'fix': 8304, 'keep': 18209} now {'drop': 2609, 'fix': 8301, 'keep': 18212}
end to end: 1983 s wall
```

## Speed

- Hardware: one laptop, CPU only.
- The 11-pack run: 93 s end to end. The special-token count: 31.4 s wall for its 47 reads, 4 at a time, bound by the
  network; the positive controls 11.3 s, most of it the recount of sample v0's 1,444,766 documents.
- The full-sample clean job, 1,444,766 documents on 4 workers: 2,141 s with v1.3, 1,784 s with the `U+202F` cards
  (`d6ffe4b6`), 1,887 s with `DA-F1-007` narrowed (`f9c44091`), 1,915 s with the C1 cards (`82346075`) and 1,959 s
  with main's v1.4 (`5589d8f4`, peak RSS 788 MiB). `compare_u202f.py`: 70 s. `run_f1_007.sh`: 2,001 s end to end (the
  harm test of both cleaners 21.8 s, the clean job, `compare_f1_007.py` 92 s), then `count_look_alikes.py` 7.7 s.
  `run_c1.sh`: 2,031 s end to end (the harm test 22.5 s, the clean job, `compare_c1.py` 92 s). `run_v14_main.sh`:
  1,983 s end to end (the harm test 22.6 s, the clean job, the comparison of the two job summaries), from a cold start
  (a new shell, new output folders), each step through `tee` to `v14_main/logs/`.
- Static audit: the speed rule's three `grep` patterns on this folder's 17 `.py` and `.sh` files, from the repository
  root:

  ```
  git ls-files 'teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/*.py' 'teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/*.sh' | xargs grep -nE '\.item\(\)|\.cpu\(\)|\.tolist\(\)|\.numpy\(\)|nonzero|torch\.unique|masked_select|synchronize|empty_cache'
  git ls-files 'teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/*.py' 'teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/*.sh' | xargs grep -nE 'for .* in range\(.*(expert|n_exp|num_exp|seq|T\b|tok|batch|B\b)'
  git ls-files 'teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/*.py' 'teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/*.sh' | xargs grep -nE 'for .* in .*(experts|tokens)'
  ```

  Two hits, none on a device (nothing here uses one) and none in a loop over documents:
  `scripts/count_special_new_packs.py:159`, `pc.indices_nonzero(hit)` (pyarrow on the CPU, once per read, 47 reads), and
  `scripts/count_special_new_packs.py:279`, the tokenizer's added tokens read into a dict once per run (356 tags).
- No Python loops: yes. Nothing here is pipeline code: the cleaner, `clean_job.py` and the shard stages are main's.
  `compare_u202f.py` compares whole columns with pyarrow and loops only over parts, files and JSON fields.
  `compare_f1_007.py` does the same, and loops over documents only where the text differs (4,078 of 1,410,276), because
  the card's pattern needs a lookbehind, which Arrow's RE2 lacks. `compare_c1.py` does the same, and takes one at a time
  only the documents with a C1 control on the English and math packs (517 of 1,444,766), as the cleaner takes them.
  `count_look_alikes.py` picks documents with one Arrow regex call and loops over those (47). `harm_v1_4.py` is
  `run_current_harm.py`'s loop: the harm engines run one gold document at a time. `make_new_parts.py` (a test input)
  loops over the sampled documents. `count_special_new_packs.py` matches a read's documents in one Arrow regex call; it
  loops over files, the 356 tags and at most 30 matching documents a read. `run_v14_main.sh` compares two job summaries
  and loops over their 86 parts. The shell scripts loop over parts, packs and files.
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Tests

This folder's tests (`u202f/`, `f1_007/`, `c1_repair/`) check the comparison scripts on small inputs they write, and
load `spec_v1_4/clean.py` from the repository where they need the cleaner:

```
python3 -m pytest teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/u202f teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/f1_007 teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/c1_repair -q -p no:cacheprovider
```

`tests.txt` gives each run. With the folder trimmed to its evidence (7 Dec 2026, 22:46 IST, main's cleaner v1.4
`5589d8f4…`): 32 passed in 2.89 s; no test reads a file the trim removes. The run before, on `cd5b9a36`, ran them with
`spec_v1_4/tests` and the suites `tests.txt` names: 1 failed, 1,060 passed; this folder's tests all pass, and the
failure is main's own v1.3 pin test (`spec_v1_3/tests/test_clean_v1_3.py`), which this folder does not touch.

## Not done

- No run here is on cleaner v1.5, main's pin since #1590 and #1605: its harm test and full-sample clean job are not
  here.
- The `v14_main/` comparison checks counts and each part's output sha256, not which documents changed.

## Files

| File | What |
|---|---|
| `scripts/run_new_packs.sh`, `scripts/make_new_parts.py`, `logs/`, `samples/` | the 11-pack run and its test input: each step's output (`logs/`, with `/usr/bin/time -l`), each part's three stages (`10_status.txt`), clean job summary and shards summary (`logs/parts/<part>/`), and the sha256 of each fetched 64 KB and what it holds (`samples/`) |
| `scripts/count_special_new_packs.py`, `special_tags/` | the special-token count (`summary.json`, `run.log`) and its positive controls (`control.json`, `control.log`) |
| `scripts/compare_v13_v14.sh` | the v1.3 run of sample v0 that the next four folders reuse |
| `u202f/run_u202f.sh`, `u202f/compare_u202f.py`, `u202f/test_compare_u202f.py`, `u202f/logs/` | the `U+202F` cards against v1.3 (`compare_u202f.json` holds every check and count) |
| `f1_007/run_f1_007.sh`, `f1_007/harm_v1_4.py`, `f1_007/compare_f1_007.py`, `f1_007/count_look_alikes.py`, their tests, `f1_007/logs/` | `DA-F1-007` narrowed: the harm test of v1.3 and v1.4 (`harm_v1_4.json`), the full-sample comparison with v1.4 before it (`compare_f1_007.json`), the look-alike count (`look_alikes.json`), and each step's output |
| `c1_repair/run_c1.sh`, `c1_repair/compare_c1.py`, `c1_repair/test_compare_c1.py`, `c1_repair/logs/` | the C1 repair cards: the harm test of v1.3 and v1.4 (`harm_v1_4.json`, against `f1_007/`'s), the full-sample comparison with v1.4 before them (`compare_c1.json`), and each step's output |
| `v14_main/run_v14_main.sh`, `v14_main/logs/` | main's cleaner v1.4 (`5589d8f4`): the harm test of v1.3 and v1.4 (`harm_v1_4.json`, against `c1_repair/`'s), the full-sample clean job and its comparison with `run_c1.sh`'s run (`04_against_c1.txt`), and each step's output |
| `tests.txt` | the test commands and their last lines |

No Parquet, token or signature file is committed.
