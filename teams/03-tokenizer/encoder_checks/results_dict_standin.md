# Checks on encoder v2 with the final dictionary (Lab 6, Team 3)

**Result: PASS** on a stand-in package (ours, not KE2’s) and the reference encoder. Pinned: `v5p-top1m-indic3-forced6-2026-12-06`, dictionary_sha256 `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584`, encoder v2 `f88045b1…1b44`. Package dictionary_sha256 `7b7b72101b3fa68a68e165f818ec9d4cb38d397d7ba30645eee44895008f2444`; p1536 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; tokenizers 0.23.3, CPU.

| check | result | detail |
|---|---|---|
| D1 dictionary_sha256 == manifest_digest(MANIFEST), recomputed | PASS | 7b7b72101b3fa68a… |
| D1 dictionary_sha256 and version are the pins | NOTE | 7b7b72101b3fa68a…, Team 3 stand-in (ours, not KE2's) |
| D1 every file MANIFEST lists has its sha256 and size | PASS | 2 files, 0 differ |
| D2 vocab_size == meta V == rows == 1,287,967; EOS 130,822 | PASS | MANIFEST 1,287,967, meta 1,287,967, rows 1,287,967, EOS 130822; the head pads to 1,288,064 |
| D3 rows 0..131,071 are p1536's (EOS and the 356 specials did not move) | PASS | 0 rows differ; 356 specials |
| D6 every row above 131,071 is 1 to 32 bytes (KAS MAX_POS) | PASS | longest 32 bytes; 0 rows empty or longer |
| D7 rows 1,131,072..1,131,083 are the 12 forced strings, in order | PASS | rows, MANIFEST and meta.json match |
| D8 rows 1,131,084.. are the extra Indic rows, per script as variant_rule.json | PASS | 156,883 rows; Devanagari 40,000/40,000, Bengali/Assamese 20,000/20,000, Gurmukhi 13,742/13,742, Gujarati 13,606/13,606, Odia 15,022/15,022, Tamil 13,517/13,517, Telugu 14,607/14,607, Kannada 14,506/14,506, Malayalam 11,883/11,883 |
| D10 duplicate rows computed from the rows == duplicate_rows.tsv | PASS | 399 computed, 399 listed |
| D10 duplicate_rows.tsv sha256 == the pin | NOTE | 88e0d130d8ea6f0b… |
| D10 85,488 duplicate ids, 1,202,479 distinct row strings (TSAI) | NOTE | 399 duplicate ids, 1,287,568 distinct |
| D9 plain byte table: files consistent, sha256 == the pins | NOTE | byte_table_lengths.u8 409918217f25…; byte_table_bytes.bin 66bfa5b98464…; byte_table_offsets.u32 98ae18eecb75… |
| D5 plain byte table row == units_bytes.pkl row | PASS | 1,287,967 vs 1,287,967 rows, 0 differ |
| E1 round trip: bytes(encode(x)) == normalizer(x); ids < V; no special id | PASS | 11,261 docs in 38 packs: 0 round-trip, 0 out-of-range, 0 special |
| E4 each forced string is its one forced id, in order; no other forced id | PASS | 622 forced strings in the text; 0 docs wrong |
| E3 determinism: encode_batch == encode == fresh process | PASS | id stream sha256 b2c5b2386c48511a… |
| N2 NOTE: p1536 tokens / tokens | NOTE | 2.009x overall (briefing: about 1.67x) |
| E5 NOTE: golden ids | NOTE | runs with encoder v2 only (--encoder-cmd and --golden) |
| E6 NOTE: serve check golden | NOTE | runs with encoder v2 only (--encoder-cmd ... check and --golden) |

The stand-in has the final layout (1,287,967 rows) with our own rows: learned = the 1,000,000 most frequent joined 2- and 3-token runs of p1536 in sample-1pct of at most 32 bytes; TSAI's 12 forced rows; extra Indic rows per script as variant_rule.json, from the next most frequent runs of each script and topped up with short strings of that script's letters (sample-1pct has no Punjabi pack). It is built from the documents it is tested on, so the ratios below are in-sample and say nothing about KE2's dictionary.

| pack | docs | p1536 tokens | tokens | p1536 / tokens |
|---|---:|---:|---:|---:|
| fixture | 23 | 360 | 219 | 1.644 |
| cadj-commits | 753 | 329,763 | 154,020 | 2.141 |
| cadj-notebooks | 157 | 340,879 | 157,292 | 2.167 |
| cadj-stackexchange | 416 | 361,859 | 184,443 | 1.962 |
| code-cpp | 550 | 957,943 | 425,847 | 2.25 |
| code-go | 769 | 742,584 | 335,945 | 2.21 |
| code-java | 848 | 814,265 | 365,008 | 2.231 |
| code-js-ts | 1,179 | 910,201 | 421,108 | 2.161 |
| code-python | 733 | 830,757 | 392,943 | 2.114 |
| code-rust | 587 | 841,098 | 368,278 | 2.284 |
| en-dclm | 606 | 749,977 | 431,711 | 1.737 |
| en-fineweb-edu | 718 | 729,898 | 421,060 | 1.733 |
| ind-bn-fw2 | 108 | 55,803 | 30,771 | 1.813 |
| ind-bn-sangraha-v | 100 | 74,411 | 41,627 | 1.788 |
| ind-gu-fw2 | 231 | 174,118 | 97,572 | 1.785 |
| ind-hi-fw2 | 139 | 81,472 | 42,843 | 1.902 |
| ind-hi-hplt | 86 | 79,027 | 41,418 | 1.908 |
| ind-hi-indiccorp | 1,111 | 98,626 | 53,115 | 1.857 |
| ind-hi-sangraha-s | 75 | 43,246 | 22,148 | 1.953 |
| ind-hi-sangraha-v | 146 | 77,100 | 40,915 | 1.884 |
| ind-kn-fw2 | 78 | 45,378 | 28,152 | 1.612 |
| ind-kn-sangraha-s | 53 | 42,277 | 23,855 | 1.772 |
| ind-kn-sangraha-v | 87 | 56,048 | 34,790 | 1.611 |
| ind-ml-fw2 | 191 | 153,873 | 96,892 | 1.588 |
| ind-mr-fw2 | 115 | 76,166 | 47,423 | 1.606 |
| ind-mr-sangraha-v | 123 | 64,279 | 39,496 | 1.627 |
| ind-or-fw2 | 340 | 158,212 | 90,683 | 1.745 |
| ind-sa-fw2 | 60 | 246,181 | 116,651 | 2.11 |
| ind-ta-fw2 | 69 | 54,887 | 35,256 | 1.557 |
| ind-ta-sangraha-s | 44 | 44,996 | 25,987 | 1.731 |
| ind-ta-sangraha-v | 69 | 41,128 | 26,001 | 1.582 |
| ind-te-fw2 | 56 | 48,308 | 28,354 | 1.704 |
| ind-te-sangraha-s | 45 | 123,149 | 62,563 | 1.968 |
| ind-te-sangraha-v | 87 | 86,743 | 52,091 | 1.665 |
| math-finemath | 270 | 313,591 | 151,581 | 2.069 |
| math-megamath | 143 | 162,021 | 81,986 | 1.976 |
| sci-finepdfs | 58 | 300,888 | 160,907 | 1.87 |
| golden | 38 | 4,332 | 4,160 | 1.041 |
