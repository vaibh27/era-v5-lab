# Checks on the encoder with the production dictionary (Lab 6, Team 3)

**Result: PASS** on a stand-in dictionary (ours, not KE2’s) and the reference encoder. Dictionary sha256 `54d41fd9f88a0641668d820b7d11d92631067231338d24642bffc024b6e0d304`; p1536 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; tokenizers 0.23.3, CPU.

| check | result | detail |
|---|---|---|
| D1 dictionary sha256 starts with 457fea39 | NOTE | 54d41fd9f88a0641… (stand-in, not KE2's) |
| D2 ids 131,072.. contiguous; rows == 1,131,084 | PASS | 1,000,000 units + 12 placeholders + 131,072 = 1,131,084 rows |
| D3 specials and EOS: no unit uses a special or non-base id; EOS row unchanged | PASS | 356 special ids in p1536, 0 units use one |
| D4 every unit >= 2 base ids; no repeated group | PASS | 0 short, 0 repeated |
| D6 every row is at most 32 bytes (KAS MAX_POS) | PASS | longest 32 bytes; 0 rows longer |
| N2 NOTE: placeholder rows | NOTE | 1131072 '<EMAIL>', 1131073 '<PHONE>', 1131074 '<ADDRESS>', 1131075 '<SECRET>', 1131076 'EXAMPLE_SECRET', 1131077 'EXAMPLE_PASSWORD', 1131078 'EXAMPLE_KEY', 1131079 'AUTHOR', 1131080 'user@example.com', 1131081 '<NAME>', 1131082 '<KEY>', 1131083 '<PASSWORD>' |
| D5 byte table row == p1536 / join of base bytes / placeholder text | PASS | 1,131,084 rows, 0 broken |
| E1 round trip: bytes(encode(x)) == normalizer(x); ids < rows; no special id | PASS | 11,223 docs in 37 packs: 0 round-trip, 0 out-of-range, 0 special |
| E2 units expanded == p1536 ids | PASS | 11,223/11,223 docs |
| E3 determinism: encode_batch == encode == fresh process | PASS | id stream sha256 0c0a98d14132dde6… |
| N3 NOTE: p1536 tokens / tokens | NOTE | 1.969x overall (briefing: about 1.67x with KE2's dictionary) |

The stand-in is the 1,000,000 most frequent 2- and 3-grams of p1536 ids in sample-1pct of at most 32 bytes (`--build-stand-in`, same sha256 on every build) plus cleaner v1.3's 12 mask strings. It is built from the same documents it is tested on, so the ratios below are in-sample and say nothing about KE2's dictionary. What this run shows: the checks run at the production size (1,131,084 rows) in about a minute on CPU.

| pack | docs | p1536 tokens | tokens | p1536 / tokens |
|---|---:|---:|---:|---:|
| fixture | 23 | 360 | 260 | 1.385 |
| cadj-commits | 753 | 329,763 | 153,149 | 2.153 |
| cadj-notebooks | 157 | 340,879 | 156,970 | 2.172 |
| cadj-stackexchange | 416 | 361,859 | 184,460 | 1.962 |
| code-cpp | 550 | 957,943 | 424,491 | 2.257 |
| code-go | 769 | 742,584 | 334,371 | 2.221 |
| code-java | 848 | 814,265 | 363,475 | 2.24 |
| code-js-ts | 1,179 | 910,201 | 419,596 | 2.169 |
| code-python | 733 | 830,757 | 392,036 | 2.119 |
| code-rust | 587 | 841,098 | 368,093 | 2.285 |
| en-dclm | 606 | 749,977 | 435,150 | 1.723 |
| en-fineweb-edu | 718 | 729,898 | 424,220 | 1.721 |
| ind-bn-fw2 | 108 | 55,803 | 36,218 | 1.541 |
| ind-bn-sangraha-v | 100 | 74,411 | 49,127 | 1.515 |
| ind-gu-fw2 | 231 | 174,118 | 108,814 | 1.6 |
| ind-hi-fw2 | 139 | 81,472 | 46,064 | 1.769 |
| ind-hi-hplt | 86 | 79,027 | 44,581 | 1.773 |
| ind-hi-indiccorp | 1,111 | 98,626 | 57,268 | 1.722 |
| ind-hi-sangraha-s | 75 | 43,246 | 23,867 | 1.812 |
| ind-hi-sangraha-v | 146 | 77,100 | 44,179 | 1.745 |
| ind-kn-fw2 | 78 | 45,378 | 31,806 | 1.427 |
| ind-kn-sangraha-s | 53 | 42,277 | 26,951 | 1.569 |
| ind-kn-sangraha-v | 87 | 56,048 | 39,207 | 1.43 |
| ind-ml-fw2 | 191 | 153,873 | 106,585 | 1.444 |
| ind-mr-fw2 | 115 | 76,166 | 50,786 | 1.5 |
| ind-mr-sangraha-v | 123 | 64,279 | 42,372 | 1.517 |
| ind-or-fw2 | 340 | 158,212 | 101,991 | 1.551 |
| ind-sa-fw2 | 60 | 246,181 | 122,949 | 2.002 |
| ind-ta-fw2 | 69 | 54,887 | 39,192 | 1.4 |
| ind-ta-sangraha-s | 44 | 44,996 | 28,841 | 1.56 |
| ind-ta-sangraha-v | 69 | 41,128 | 29,067 | 1.415 |
| ind-te-fw2 | 56 | 48,308 | 30,881 | 1.564 |
| ind-te-sangraha-s | 45 | 123,149 | 67,192 | 1.833 |
| ind-te-sangraha-v | 87 | 86,743 | 56,494 | 1.535 |
| math-finemath | 270 | 313,591 | 152,204 | 2.06 |
| math-megamath | 143 | 162,021 | 82,593 | 1.962 |
| sci-finepdfs | 58 | 300,888 | 161,650 | 1.861 |
