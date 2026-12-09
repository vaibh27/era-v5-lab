# Team 3: validation of the released indic3 dictionary, plain byte table and encoder v2

**Result: PASS.** 0 failed, 0 blocked. The held-out C2/C3 checks were NOT RUN: the input (sample v0) is private and
was not provided, and these checks cover only p1536 (see section 6).

Release under test: `indic3_share/`, which unpacks `indic3_dictionary_encoder_bytetable.tar`. CPU only, run on
9 Dec 2026 from a review branch at `6ed977c8` (upstream main). macOS arm64 with Python 3.9.6,
tokenizers 0.22.2, numpy 2.0.2 and pyarrow 21.0.0. Encoder v2 ran unchanged in a `debian:bookworm-slim` linux/amd64
container (Docker 29.8.1).

## 1. Branch

The work was done on a review branch. It was fast-forwarded to `upstream/main` `6ed977c8` (theschoolofai). The
fork's `origin/main` was stale, at #435. Nothing was committed to `main`.

## 2. Existing validation architecture

| script | origin | what it checks | encoder |
|---|---|---|---|
| `encoder_checks.py` | #1470 | R round trip on 24 fixture cases; D determinism; S1–S7 special tokens (356 specials, EOS 130,822, no BOS/EOS added) | p1536 `release/tokenizer.json` only (ids 0..131,071) |
| `corpus_checks.py` | #1478 | C1 every sample-1pct shard re-encodes to its own ids; C2 held-out raw text round-trips to `normalizer(x)`; C3 corpus-scale determinism | p1536 only. It never calls encoder v2. |
| `dict_checks.py` | #1509, #1581, #1707, #1722 | D1–D10 on the dictionary package and byte table; E1/E3/E4 round trip, determinism and forced rows; E5 golden ids; E6 serve check | encoder v2 through `--encoder-cmd`, which runs the binary's `serve` mode via Team 1's `supertok_serve.ServeWorker`. Without it, a Python `ReferenceEncoder` stands in for E1/E3/E4 only. |
| `run_indic3_validation.sh` | this branch | runs all of the above in the release order and prints PASS/FAIL/BLOCKED per step | runs the binary natively on Linux x86_64, otherwise through Docker linux/amd64 |

For indic3, the corpus-level check of encoder v2 is `dict_checks.py --sample-1pct`, not `corpus_checks.py`.

## 3. Artifact availability

| artifact | source | status |
|---|---|---|
| `dictionary/` (MANIFEST.json, SHA256SUMS, spec.json, tokenizer_p1536.json, 10 tables, golden/) | indic3_share | present |
| `byte_table/` (lengths.u8, bytes.bin, offsets.u32, byte_table.sha256) | indic3_share | present |
| `supertok_enc_v2_linux_x86_64` | indic3_share | present (ELF x86-64) |
| `BUNDLE_SHA256SUMS.txt` | indic3_share | present |
| `docs/duplicate_rows.tsv`, `docs/byte_table.sha256` | #1510 (open PR, head `d41713dc`) | taken from the PR; not in the share |
| `golden/golden_serve_check.json`, `golden/golden_serve_check_in.jsonl` | #1510 | taken from the PR; not in the share |
| `sample-1pct-p1536-v1.zip` | TSAI | present; sha256 `59fa869f…b928` == the #1478 pin; 80 shards; its own SHA256SUMS all OK |
| sample v0 `heldout/*/*.parquet` | TSAI (private) | **not available** |

The golden input and id files in the share are byte-identical to #1510's: `b0af9f42…` and `9290212…`.

## 4. Checksum verification (each at its own level)

| level | list | status | detail |
|---|---|---|---|
| bundle | `BUNDLE_SHA256SUMS.txt` | PASS | 21/21 files |
| dictionary files | `dictionary/SHA256SUMS` | PASS | 14/14 files; the list is identical to #1510 `docs/SHA256SUMS` |
| dictionary digest | MANIFEST `dictionary_sha256` | PASS | `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584` == pin, and == `manifest_digest(MANIFEST)` recomputed (D1) |
| MANIFEST file list | MANIFEST `files` | PASS | 13 files, sha256 and size each (D1) |
| plain byte table | #1510 `docs/byte_table.sha256` | PASS | 3/3: lengths `41559201…`, bytes `fec73056…`, offsets `b3c8fc19…`; the share's own list is identical |
| encoder binary | pin | PASS | `f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44`; MANIFEST `built_with_encoder_sha256` is the same |
| duplicate rows | pin | PASS | `adf36a81…` |

Note: `tables/unit_index.bin` is covered by the bundle list only. Neither MANIFEST nor `dictionary/SHA256SUMS` lists
it, and #1510's own lists leave it out as well. This is not a failure, but the dictionary digest does not cover it.

## 5. Dictionary validation: PASS

From `dict_checks.py`, D1–D10:

| check | result | detail |
|---|---|---|
| D1 digest, version, built-with encoder, every MANIFEST file | PASS | `v5p-top1m-indic3-forced6-2026-12-06`; 13 files, 0 differ |
| D2 V == meta == rows == 1,287,967; EOS 130,822 | PASS | the head pads to 1,288,064 |
| D3 rows 0..131,071 == p1536 | PASS | 0 differ; 356 specials |
| D6 rows above 131,071 are 1..32 bytes | PASS | longest 32 |
| D7 rows 1,131,072..1,131,083 == the 12 forced strings | PASS | rows, MANIFEST and meta.json agree |
| D8 extra Indic rows per script == variant_rule.json | PASS | 156,883 rows (Devanagari 40,000, Bengali/Assamese 20,000, Gurmukhi 13,742, Gujarati 13,606, Odia 15,022, Tamil 13,517, Telugu 14,607, Kannada 14,506, Malayalam 11,883) |
| D9 plain byte table consistent, sha256 == pins | PASS | |
| D5 byte table row == units_bytes.pkl row | PASS | 1,287,967 rows, 0 differ |
| D10 duplicate_rows.tsv == computed; sha256; counts | PASS | 85,488 duplicate ids, 1,202,479 distinct |

## 6. Encoder validation: PASS

| check | result | detail |
|---|---|---|
| binary sha256 == pin | PASS | `f88045b1…1b44` |
| `encoder_checks.py` (p1536 base layer) | PASS | 0 failed, 1 note (N1: literal `<think>` etc. in text encode to baseline special ids, as in #1470) |
| E1 round trip, encoder v2, fixture + golden (61 docs) | PASS | 0 round-trip, 0 out-of-range, 0 special; encoder v2's own `n_bytes_nfc` and round-trip flag agree |
| E4 forced strings | PASS | 55 forced strings, 0 docs wrong |
| E3 determinism (encode, encode_batch, fresh process) | PASS | id stream `ad78198ad09be7594f665d713a563e18d0fd10eabdbcf22f7bfb40817714540f` |
| E5 golden ids (golden_in.jsonl, EOS off) | PASS | 18 docs, `5aeabfd2…` == golden_ids.sha256 |
| E6 serve check (`check` mode) | PASS | 20 docs, 357 ids, 20/20 flags 1, `efdf967d…` == golden_serve_check.json |

## 7. Corpus validation: PASS (held-out NOT RUN)

| check | result | detail |
|---|---|---|
| C1a every doc ends in one EOS, no special inside (p1536 shards) | PASS | 11,200 docs |
| C1b encode(decode(ids)) == shard ids | PASS | 11,200/11,200 docs, 10,322,352 tokens |
| C1c byte table == decode | PASS | 11,200/11,200 |
| encoder v2 E1 on sample-1pct, per pack | PASS | 11,261 docs in 38 packs: 0 round-trip, 0 out-of-range, 0 special; own counts and flags agree |
| encoder v2 E4 on sample-1pct | PASS | 622 forced strings, 0 docs wrong |
| encoder v2 E3 on sample-1pct | PASS | id stream `edeed1a1074d6c636265addfdcc74b921462617cc8bf34fd689f71039bc1b2eb` |
| N2 p1536 tokens / encoder v2 tokens | NOTE | 1.615× (briefing: about 1.67×) |
| C2/C3 held-out raw text, p1536 | NOT RUN | sample v0 is private and was not provided; #1478 already passed these for p1536, and they do not exercise encoder v2 |

## 8. Cross-validation

- **Encoder uses the expected dictionary.** E5/E6 reproduce #1510's golden id hashes with these tables, and MANIFEST
  `built_with_encoder_sha256` == the binary's sha256.
- **Shard ids decode through the plain byte table.** C1c (p1536 shards), D5 (byte table == units_bytes.pkl on every
  row) and E1's byte-table decode == `normalizer(x)` on 11,261 docs.
- **Ids stay within the vocabulary.** Every id < V = 1,287,967 on all docs (E1), and the head pads to 1,288,064.
- **Manifests, checksums and artifacts agree.** See section 4.
- **The runs reproduce the published results.** The id-stream sha256s (`ad78198a…`, `edeed1a1…`) equal those committed
  in `results_dict_indic3_encoder.md` (#1707) and `results_dict_indic3_sample1pct.md` (#1722).

## 9. Bugs found and fixes

No bugs were found in the validation scripts. None was modified, and no pin or assertion was changed. Unit tests:
`pytest teams/03-tokenizer/encoder_checks/` gives 38 passed.

Findings that are not failures:
1. `tables/unit_index.bin` is not covered by the dictionary digest (section 4).
2. The share leaves out `duplicate_rows.tsv` and the serve-check golden files. They come from #1510, which is still open.
3. `corpus_checks.py` cannot run against encoder v2. Its indic3 counterpart is `dict_checks.py --sample-1pct`.

## 10. Reproduce

See [README_indic3_validation.md](README_indic3_validation.md). In short:

```
bash teams/03-tokenizer/encoder_checks/run_indic3_validation.sh <indic3_share> <#1510 dictionary_recipe> <sample-1pct> <out>
```

Runner output for this report:

```
[PASS] 1 artifacts present
[PASS] 2 bundle: 21 files OK
[PASS] 3a dictionary/SHA256SUMS: 14 files OK
[PASS] 3b MANIFEST dictionary_sha256 == pin
[PASS] 3c plain byte table == #1510 docs/byte_table.sha256 (3 files)
[PASS] 3d dict_checks D1-D10 (reference encoder for E1/E3/E4): RESULT: PASS (0 failed, 3 notes), 3 s
[PASS] 4a encoder binary sha256 == pin
[PASS] 4b dict_checks with encoder v2 (E1, E3, E4, E5, E6): RESULT: PASS (0 failed, 1 notes), 6 s
[PASS] 4c encoder_checks.py (p1536 base layer, ids 0..131071): RESULT: PASS (0 failed, 1 notes)
[PASS] 5a corpus_checks C1 on sample-1pct: RESULT: PASS (0 failed, 0 notes)
[PASS] 5b encoder v2 on sample-1pct (per pack E1/E3/E4): RESULT: PASS (0 failed, 1 notes), 71 s
SUMMARY: 0 failed, 0 blocked
```

## 11. Modified files

New files only:
- `teams/03-tokenizer/encoder_checks/run_indic3_validation.sh`
- `teams/03-tokenizer/encoder_checks/README_indic3_validation.md`
- `teams/03-tokenizer/encoder_checks/results_indic3_release_validation.md` (this file)

## 12. Remaining blockers and next steps

- **Held-out C2/C3:** not required for indic3 sign-off. Run it if TSAI provides sample v0 (README, step 4).
- **#1510:** once it merges, point `<recipe>` at `teams/04-ke2/dictionary_recipe` on main instead of the PR head.
- **`unit_index.bin`:** KE2 could add it to MANIFEST and SHA256SUMS so the dictionary digest covers it.
- **Native Linux x86_64 run:** encoder v2 ran under emulation here. A run on Linux x86_64 would confirm the same
  hashes; it needs no Docker.
