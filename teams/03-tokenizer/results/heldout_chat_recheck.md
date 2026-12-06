# Held-out set and chat-template recheck on the production tokenizer (T03 closure item 2)

**Question.** Does the production tokenizer p1536 (`e6b93a93…a64b`) still hold on the held-out set and the chat template,
and what are the held-out ids under p1536 (the old held-out runs used C3 / v0 ids)?

**Answer: yes, 0 failures.** Every one of the 1,059 `heldout_v1` documents round-trips through p1536 by both decoders,
no plain text makes a special id, and the new p1536 ids are deterministic (sha256 `e13ea07b…`). The per-slice counts
equal Team 9's p1536 numbers field for field. The three copies of the chat template are byte-identical and the R3 chat
round trip passes 39/39.

| | |
|---|---|
| Tokenizer | p1536, `release/tokenizer.json`, sha256 `e6b93a93a60520d7…` (= `release/SHA256SUMS`), vocab 131,072 |
| Held-out | Team 5's `heldout_v1.jsonl`, sha256 `21c6e4b2df8dae9d…` (= `heldout_v1/data/SHA256SUMS`), 1,059 docs, 15 slices; ids, order and `text_sha256` checked against `heldout_v1_sources.jsonl` |
| Byte table | production `v5.data.tokenizer_p1536.token_bytes` (era-v5-review-team-03) |
| Run | 5 Dec 2026, CPU, hosted notebook; tokenizers 0.23.3 |
| Script | `harness/heldout_recheck.py` |
| Result | **PASS** |

## Held-out set under p1536

Raw bytes are the UTF-8 bytes of the stored NFC text (the bits-per-byte denominator, TheAdmin 28 Nov); normalized
bytes are after p1536's own normalizer. Bytes per token = raw bytes / tokens.

| Slice | Docs | Raw bytes | Normalized bytes | Docs changed by normalizer | Tokens | Bytes per token | Failing docs |
|---|---|---|---|---|---|---|---|
| as | 20 | 253,230 | 249,282 | 20 | 30,229 | 8.3771 | 0 |
| bn | 27 | 265,042 | 259,303 | 27 | 30,311 | 8.7441 | 0 |
| code | 338 | 250,262 | 250,262 | 0 | 64,445 | 3.8833 | 0 |
| en | 140 | 247,056 | 247,056 | 0 | 52,871 | 4.6728 | 0 |
| gu | 31 | 250,826 | 250,826 | 0 | 31,388 | 7.9911 | 0 |
| hi | 34 | 255,134 | 255,134 | 0 | 29,410 | 8.6751 | 0 |
| kn | 38 | 250,459 | 250,459 | 0 | 28,243 | 8.8680 | 0 |
| math | 55 | 259,449 | 259,449 | 0 | 71,444 | 3.6315 | 0 |
| ml | 30 | 251,018 | 251,018 | 0 | 24,389 | 10.2923 | 0 |
| mr | 38 | 250,524 | 250,524 | 0 | 26,912 | 9.3090 | 0 |
| or | 53 | 225,421 | 225,421 | 0 | 24,704 | 9.1249 | 0 |
| pa | 27 | 254,686 | 251,575 | 27 | 32,329 | 7.8779 | 0 |
| sci | 170 | 250,710 | 250,710 | 0 | 49,611 | 5.0535 | 0 |
| ta | 37 | 256,545 | 256,545 | 0 | 24,353 | 10.5344 | 0 |
| te | 21 | 255,189 | 255,189 | 0 | 28,403 | 8.9846 | 0 |
| **total** | **1,059** | **3,775,551** | **3,762,753** | **74** | **549,042** | **6.8766** | **0** |

| Check | Result |
|---|---|
| Every document: `tokenizers` decode == normalized text | PASS (1,059/1,059) |
| Every document: production `token_bytes` decode == normalized text | PASS (1,059/1,059) |
| No special id in plain text (the 356 ids of `release/special_slots.json`) | PASS (0 in 549,042 tokens) |
| Every id < 131,072 | PASS |
| Determinism: one-by-one and batch encodes give the same ids | PASS, sha256 `e13ea07bd88fb157cfd3d4bd8912fcecb0eb9e726500242cfbd8416d14924958` |
| Same as Team 9's p1536 rows (`teams/09-evaluation/results/metric_v1/tokenizer_units.json`): docs, raw bytes, normalized bytes, docs changed by the normalizer, tokens, round-trip failures | PASS: identical on all 15 slices; same held-out and tokenizer sha256 |

**The normalizer changes 74 documents, all in three slices:** Assamese and Bengali (20 + 27: the Bengali-script nukta
join) and Punjabi (27: the Gurmukhi nukta join). It changes no Malayalam document (no old-style chillu in this set).
For those 74, `decode(encode(text))` is the normalized text, as the frozen tokenizer defines it; bits per byte still
divides by the stored NFC bytes (3,775,551), not the normalized ones (3,762,753).

## New held-out ids

| | |
|---|---|
| Format | uint32 little-endian, documents in file order, no BOS/EOS; offsets file lists `[doc id, start, length]` per document |
| Tokens | 549,042 |
| sha256 of the ids file | `e13ea07bd88fb157cfd3d4bd8912fcecb0eb9e726500242cfbd8416d14924958` |
| sha256 of the offsets (compact JSON) | `dc29a40ab906dcab…` |

The ids file (about 2 MB) is not committed: the command below rebuilds it byte for byte, and the sha256 above pins it.
Any held-out ids made with C3 (`15468e66…`) or v0, for example in the week-2 and dry-run-1 jobs, are not valid for p1536
and should be rebuilt from this file or this command.

## Chat-template recheck

| Check | Result |
|---|---|
| Chat template copies byte-identical: `release/tokenizer_config.json` (embedded), Team 10's `chat-format/chat_template.jinja`, Team 12's `tokenizer/chat_template.jinja` | PASS, all `b50f38045320…` (Team 12 updated its copy on 1 Dec) |
| R3 chat round trip (`harness/chat_roundtrip.py`: render → encode → decode by `tokenizers` and `token_bytes` → parse; 39 cases incl. 28 Indic forms and OpenAI requests) | PASS, 39/39 |

## Command

```bash
pip install tokenizers jinja2 numpy
PYTHONPATH=<era-v5-review-team-03> python teams/03-tokenizer/harness/heldout_recheck.py --out-dir <dir> --json <file>
```

The script reads every expected value from its owner's file (both SHA256SUMS, `special_slots.json`, Team 9's
`tokenizer_units.json`, the template copies), so re-running it after any change to the tokenizer, the held-out set or a
template rechecks the new files.
