# Count the Indic text once: a count sidecar per shard (design 3, item 3)

**Answer.** One pass over the corpus-v1 Indic train shards counts everything #1041, #1061 and #1126 count, and writes
a sidecar next to each shard: ids and counts only, 17 MB for 1,310,700 documents. `cap_shards.py` (#1041) reading the
sidecars gives the same three output files, byte for byte, in 1.9 CPU seconds instead of 811. The full sidecar build
costs 937 CPU seconds against 2,058 for the three separate counts, so it is 2.2 times less CPU. #1126's saving is not
shown: it counts letters after NFC, and the sidecar has no NFC letter columns yet (see the proposal below). Against the
two counts that can use the sidecar today (#1041 and #1061, 1,808.5 CPU seconds), the build is 1.9 times less.
#1061 and #1126 still read their own text today; the switch for them is proposed below and is not made here.

Item 3 of #1157: "one count pass writes a sidecar per shard (doc_id, script_mix, letters per script) that the other
two read". Scope agreed with the Data B lead (3 Dec): the sidecar plus #1041 reading it, then a proposal for #1061 and
#1126.

## What changed

| File | Change |
|---|---|
| `waste/count_sidecar_v1.py` | New. One pass per Indic train shard; writes `<shard_id>.count.parquet`. Columns: `doc_id`, `n_tokens`, `latin_tokens`, `script_mix`, `contains`, `seg_tokens`, `letters`, `latin_letters`, and one column per script of `audit/lang_id.py`'s `SCRIPT_RANGES`. No text. |
| `romanised/cap_shards.py` | The per-document count moves into `count_doc()`, used by both paths. New `--sidecar-dir`: each document's label, tokens and segment tokens come from the sidecar. The default path is unchanged. |
| `waste/test_count_sidecar_v1.py` | New, 7 tests on tiny shards (below). |

A sidecar is refused (the run stops) when it is missing, or when any of these differ from the run's own:
- the shard's `payload_sha256` and `sample_metadata_sha256`;
- the tokenizer sha256;
- the thresholds file's sha256;
- `cap_shards.code_sha256()`: `count_doc`, `classify`, `segment_tokens` and `doc_detector.py`;
- the manifest's doc and token counts.

A stale sidecar cannot give old labels silently.

## Input

TSAI's corpus-v1 Indic train shards: 22 shards, 21 staged packs, 1,310,700 documents, 713,181,479 tokens with EOS.
Every `.bin`, `.idx.npy` and `.docs.parquet` matched its manifest's sha256. Tokenizer p1536, `e6b93a93…`.
Thresholds `codemix_thresholds_v1.json`, `485044ff…`, as in #1041.

The whole Indic train set was run, not a 1% sample: the byte-equality check is then on every document.

## Results

Laptop CPU, one process. Seconds are CPU seconds (user + system).

| Run | CPU s | Wall s | Peak RSS | tokens/s/core |
|---|---:|---:|---:|---:|
| `cap_shards.py`, today: decode and count the text | 811.2 | 819.2 | 746 MiB | 879,000 |
| `count_sidecar_v1.py`: decode once, count everything | 937.1 | 955.9 | 2,393 MiB | 761,000 |
| `cap_shards.py --sidecar-dir`: read the counts | 1.9 | 2.1 | 388 MiB | 379,000,000 |

Sidecar pass by stage:

| Stage | CPU s | tokens/s/core |
|---|---:|---:|
| read (check against the manifest, decode) | 53.5 | 13,330,399 |
| mix (`script_mix` and segment tokens, `cap_shards.count_doc`) | 745.5 | 956,655 |
| letters (all 9 scripts, Latin, all letters) | 135.6 | 5,260,425 |
| write | 2.0 | 362,584,257 |

**Same output.** `cap_shards.py` with and without `--sidecar-dir`:

| File | sha256 (both runs) |
|---|---|
| `codemix_share_v1.csv` | `e98b1de4e24c0b74…` |
| `romanised_token_share_v3.csv` | `e142b3b0b28f68cb…` |
| `script_mix_labels.csv` | `015e6e18baf89fc0…` |

Both runs: 35,158 documents not native, 0 dropped by the cap.

**One count against three.** This compares each script's counting function on the same decoded corpus-v1 text. It
excludes the reading of each script's own input.

| Count | CPU s | tokens/s/core |
|---|---:|---:|
| #1041 `cap_shards.count_doc` (script_mix) | 745.5 | 956,655 |
| #1061 `lang_id.letter_counts` + `latin_share` | 1,063.0 | 670,898 |
| #1126 `indic_quality.letter_stats` (NFC) | 249.9 | 2,853,475 |
| **three counts** | **2,058.4** | |
| sidecar `letter_columns`, all scripts at once | 136.5 | 5,223,656 |
| **one pass** (`count_doc` + `letter_columns`) | **882.0** | |

The counting alone is 2.3 times less. The full build (937.1 CPU s: read, mix, letters and write) is 2.2 times less
than the three counts. #1126 (249.9 s) cannot use the sidecar until it has NFC letter columns, so its saving is not
shown; against #1041 + #1061 (1,808.5 s), the build is 1.9 times less. Every later reader then pays about 2 CPU
seconds, not a recount.

At the 533.3B unique Indic tokens of `supply/supply_v1.md`, extrapolating at the same rates:
- three counts: about 428 core-hours;
- the full sidecar build: about 195 core-hours.

These are extrapolations from corpus-v1, not measured at that size.

The decode needs no Python loop over tokens. Each chunk of about 4M tokens of whole documents is one gather over the
token bytes. It gives the same text as `cap_shards`' per-document join on all 3,377 sample-1pct Indic documents, and
it bounds the memory per gather.

## Proposal for #1061 and #1126 (not done here)

Both read raw pack parquet today (`lang_label_check.py`, `indic_quality.py --parquet-dir`), not the shards.
Switching them to the sidecar means switching them to the cleaned shard text. That changes their inputs as well as
saving the count, so it is the lead's and TSAI's call.

1. **#1061 (`lang_label_check.py`).** Its letter counts equal the sidecar's columns, as the `Letters` test shows:
   - own script = `<Script>`;
   - all letters = `letters`;
   - the Latin share = `latin_letters / letters`.

   It can read the sidecar once it reads shards. Its language-ID and marker-word votes still need the text.
2. **#1126 (`indic_quality.py`).** It counts letters after NFC, and the shard text is not all NFC:
   - In 216 of 3,377 sample-1pct Indic documents, the NFC counts differ from the raw counts. The cause is the Bengali
     letters U+09DC, U+09DD and U+09DF, which NFC splits into a letter plus a nukta.
   - Team 9 found the same for `ind-hi-indiccorp` in corpus-v1 (#1051).

   The sidecar needs NFC letter columns before #1126 can use it. The cost of the NFC step is not measured yet.

## Not checked

- #1061 and #1126 were not run against the sidecar. Only their counting functions were timed.
- The sidecar's peak RSS (2.3 GiB) comes from holding one shard's decoded text in memory. It was not cut further.
- One machine type only. No Linux timing.

## Tests

`python3 -I test_count_sidecar_v1.py` (from `waste/`): 7 tests, 0.5 s.
- **Letters:** `letter_columns` equals `lang_id.letter_counts` and `latin_share` for every script, and the script
  columns do not overlap.
- **Decode:** the chunked decode gives the same text as the per-document join, at chunk sizes of 1, 7, 100 and all
  tokens.
- **Sidecar:**
  - one sidecar per Indic train shard, and no `text` column;
  - `script_mix` equals `cap_shards.classify`;
  - `cap_shards.py`'s three output files are byte-identical with and without `--sidecar-dir`;
  - a stale sidecar (other thresholds) or a missing one is refused.

The existing suites still pass: `romanised/test_cap_shards.py` (18 tests) and `waste/test_indic_path_v1.py` (4 tests).

## Commands

From `teams/02-data-b/waste/`, with `S` = the corpus-v1 shards folder, `T` = the p1536 `tokenizer.json`,
`SHA=e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` and
`TH=../romanised/codemix_thresholds_v1.json`:

```bash
python3 -I count_sidecar_v1.py --shards-dir $S --tokenizer $T --tokenizer-sha256 $SHA --thresholds $TH --out-dir sidecars
python3 -I ../romanised/cap_shards.py --shards-dir $S --tokenizer $T --tokenizer-sha256 $SHA --thresholds $TH --out-dir out_text
python3 -I ../romanised/cap_shards.py --shards-dir $S --sidecar-dir sidecars --tokenizer-sha256 $SHA --thresholds $TH --out-dir out_side
for f in out_text/*; do cmp "$f" "out_side/$(basename "$f")" && echo "identical $(basename "$f")"; done
```
