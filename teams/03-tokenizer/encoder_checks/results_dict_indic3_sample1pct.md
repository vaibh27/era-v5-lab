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
| E1 round trip: bytes(encode(x)) == normalizer(x); ids < V; no special id | PASS | 11,261 docs in 38 packs: 0 round-trip, 0 out-of-range, 0 special |
| E1 encoder v2's own counts: n_bytes_nfc == normalizer(x) bytes; its round-trip flag | PASS | 0 byte counts differ, 0 docs flagged |
| E4 each forced string is its one forced id, in order; no other forced id | PASS | 622 forced strings in the text; 0 docs wrong |
| E3 determinism: encode_batch == encode == fresh process | PASS | id stream sha256 edeed1a1074d6c63… |
| N2 NOTE: p1536 tokens / tokens | NOTE | 1.615x overall (briefing: about 1.67x) |
| E5 golden ids: sha256 of the ids of golden_in.jsonl == golden_ids.sha256 | PASS | 18 docs, 5aeabfd252834098… (want 5aeabfd252834098…) |
| E6 serve check: every round-trip flag 1; ids sha256 == golden_serve_check.json | PASS | 20 docs, 357 ids, flags 20/20 are 1, efdf967d96099255… (want efdf967d96099255…) |

| pack | docs | p1536 tokens | tokens | p1536 / tokens |
|---|---:|---:|---:|---:|
| fixture | 23 | 360 | 234 | 1.538 |
| cadj-commits | 753 | 329,763 | 188,609 | 1.748 |
| cadj-notebooks | 157 | 340,879 | 195,625 | 1.743 |
| cadj-stackexchange | 416 | 361,859 | 214,360 | 1.688 |
| code-cpp | 550 | 957,943 | 612,167 | 1.565 |
| code-go | 769 | 742,584 | 432,462 | 1.717 |
| code-java | 848 | 814,265 | 501,877 | 1.622 |
| code-js-ts | 1,179 | 910,201 | 555,933 | 1.637 |
| code-python | 733 | 830,757 | 523,416 | 1.587 |
| code-rust | 587 | 841,098 | 462,689 | 1.818 |
| en-dclm | 606 | 749,977 | 447,700 | 1.675 |
| en-fineweb-edu | 718 | 729,898 | 432,051 | 1.689 |
| ind-bn-fw2 | 108 | 55,803 | 37,840 | 1.475 |
| ind-bn-sangraha-v | 100 | 74,411 | 54,526 | 1.365 |
| ind-gu-fw2 | 231 | 174,118 | 125,028 | 1.393 |
| ind-hi-fw2 | 139 | 81,472 | 51,386 | 1.585 |
| ind-hi-hplt | 86 | 79,027 | 50,709 | 1.558 |
| ind-hi-indiccorp | 1,111 | 98,626 | 62,878 | 1.569 |
| ind-hi-sangraha-s | 75 | 43,246 | 28,669 | 1.508 |
| ind-hi-sangraha-v | 146 | 77,100 | 50,304 | 1.533 |
| ind-kn-fw2 | 78 | 45,378 | 34,316 | 1.322 |
| ind-kn-sangraha-s | 53 | 42,277 | 33,738 | 1.253 |
| ind-kn-sangraha-v | 87 | 56,048 | 44,417 | 1.262 |
| ind-ml-fw2 | 191 | 153,873 | 114,485 | 1.344 |
| ind-mr-fw2 | 115 | 76,166 | 55,720 | 1.367 |
| ind-mr-sangraha-v | 123 | 64,279 | 47,635 | 1.349 |
| ind-or-fw2 | 340 | 158,212 | 112,974 | 1.4 |
| ind-sa-fw2 | 60 | 246,181 | 153,327 | 1.606 |
| ind-ta-fw2 | 69 | 54,887 | 41,453 | 1.324 |
| ind-ta-sangraha-s | 44 | 44,996 | 33,875 | 1.328 |
| ind-ta-sangraha-v | 69 | 41,128 | 31,608 | 1.301 |
| ind-te-fw2 | 56 | 48,308 | 35,170 | 1.374 |
| ind-te-sangraha-s | 45 | 123,149 | 100,021 | 1.231 |
| ind-te-sangraha-v | 87 | 86,743 | 67,323 | 1.288 |
| math-finemath | 270 | 313,591 | 171,259 | 1.831 |
| math-megamath | 143 | 162,021 | 94,441 | 1.716 |
| sci-finepdfs | 58 | 300,888 | 184,582 | 1.63 |
| golden | 38 | 4,332 | 4,166 | 1.04 |
