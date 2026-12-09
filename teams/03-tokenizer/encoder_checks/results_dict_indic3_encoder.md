# Checks on encoder v2 with the final dictionary (Lab 6, Team 3)

**Result: PASS** on the package below. Pinned: `v5p-top1m-indic3-forced6-2026-12-06`, dictionary_sha256 `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584`, encoder v2 `f88045b1…1b44`. Package dictionary_sha256 `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584`; p1536 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; tokenizers 0.23.3, CPU.

| check | result | detail |
|---|---|---|
| D1 dictionary_sha256 == manifest_digest(MANIFEST), recomputed | PASS | 12940ddad79d98e0… |
| D1 dictionary_sha256 and version are the pins | PASS | 12940ddad79d98e0…, v5p-top1m-indic3-forced6-2026-12-06 |
| D1 built with encoder v2 | PASS | f88045b1…1b44 |
| D1 every file MANIFEST lists has its sha256 and size | PASS | 13 files, 0 differ |
| D2 vocab_size == meta V == rows == 1,287,967; EOS 130,822 | PASS | MANIFEST 1,287,967, meta 1,287,967, rows 1,287,967, EOS 130822; the head pads to 1,288,064 |
| D3 rows 0..131,071 are p1536's (EOS and the 356 specials did not move) | PASS | 0 rows differ; 356 specials |
| D6 every row above 131,071 is 1 to 32 bytes (KAS MAX_POS) | PASS | longest 32 bytes; 0 rows empty or longer |
| D7 rows 1,131,072..1,131,083 are the 12 forced strings, in order | PASS | rows, MANIFEST and meta.json match |
| D8 rows 1,131,084.. are the extra Indic rows, per script as variant_rule.json | PASS | 156,883 rows; Devanagari 40,000/40,000, Bengali/Assamese 20,000/20,000, Gurmukhi 13,742/13,742, Gujarati 13,606/13,606, Odia 15,022/15,022, Tamil 13,517/13,517, Telugu 14,607/14,607, Kannada 14,506/14,506, Malayalam 11,883/11,883 |
| D10 duplicate rows computed from the rows == duplicate_rows.tsv | PASS | 85,488 computed, 85,488 listed |
| D10 duplicate_rows.tsv sha256 == the pin | PASS | adf36a81e97edbc4… |
| D10 85,488 duplicate ids, 1,202,479 distinct row strings (TSAI) | PASS | 85,488 duplicate ids, 1,202,479 distinct |
| D9 plain byte table: files consistent, sha256 == the pins | PASS | byte_table_lengths.u8 41559201fd0e…; byte_table_bytes.bin fec73056a9c9…; byte_table_offsets.u32 b3c8fc191bf4… |
| D5 plain byte table row == units_bytes.pkl row | PASS | 1,287,967 vs 1,287,967 rows, 0 differ |
| D1 encoder binary sha256 == encoder v2's | PASS | f88045b1…1b44 |
| E1 round trip: bytes(encode(x)) == normalizer(x); ids < V; no special id | PASS | 61 docs in 2 packs: 0 round-trip, 0 out-of-range, 0 special |
| E1 encoder v2's own counts: n_bytes_nfc == normalizer(x) bytes; its round-trip flag | PASS | 0 byte counts differ, 0 docs flagged |
| E4 each forced string is its one forced id, in order; no other forced id | PASS | 55 forced strings in the text; 0 docs wrong |
| E3 determinism: encode_batch == encode == fresh process | PASS | id stream sha256 ad78198ad09be759… |
| N2 NOTE: p1536 tokens / tokens | NOTE | 1.066x overall (briefing: about 1.67x) |
| E5 golden ids: sha256 of the ids of golden_in.jsonl == golden_ids.sha256 | PASS | 18 docs, 5aeabfd252834098… (want 5aeabfd252834098…) |
| E6 serve check: every round-trip flag 1; ids sha256 == golden_serve_check.json | PASS | 20 docs, 357 ids, flags 20/20 are 1, efdf967d96099255… (want efdf967d96099255…) |

| pack | docs | p1536 tokens | tokens | p1536 / tokens |
|---|---:|---:|---:|---:|
| fixture | 23 | 360 | 234 | 1.538 |
| golden | 38 | 4,332 | 4,166 | 1.04 |
