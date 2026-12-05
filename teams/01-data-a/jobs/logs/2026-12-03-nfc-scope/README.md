# Which packs the cleaner brings to Unicode NFC (3 Dec 2026)

A check for the open NFC line in [`lab5_evidence.md`](../../../lab5_evidence.md) ("broader NFC owner/version/scope needs a
ruling"). It reads the approved cleaner and runs it on made-up strings. It reads no corpus text, changes no rule and
moves no pin.

- Cleaner: `spec_v1_1/clean.py`, sha256 `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10` (the approved pin).
- Packs: the 38 rows of `shards/pack_table.json`, sha256 `586828dd…`; a pack's `language` is used as the probe's `lang_label`.
- Main at the time of the run: `8d8c6683`.

## Result

1. **Three rules call `unicodedata.normalize`, all with NFC, on six packs.** No rule uses NFKC, NFD or NFKD.

   | Rule | Packs |
   |---|---|
   | `DA-A5-001` | `en-dclm`, `en-fineweb-edu`, `en-nemotroncc`, `en-nemotroncc-synth` |
   | `DB-A5-009` | `ind-mr-fw2` |
   | `DB-A5-006` | `ind-mr-sangraha-v` |

2. **The other 32 packs have no NFC rule.** That includes all five Hindi packs (`ind-hi-fw2`, `ind-hi-hplt`,
   `ind-hi-indiccorp`, `ind-hi-sangraha-s`, `ind-hi-sangraha-v`), the code, code-adjacent, math and science packs, and
   every other Indic pack. Three Indic packs have an A5 rule that is not NFC: `DB-A5-001` (Bengali khanda-ta),
   `DB-A5-003` (Gujarati vowel signs and digits) and `DB-A5-007` (Sanskrit vowels and danda).
3. **The run agrees with the read.** Nine made-up strings that are not NFC go through each pack:
   - after the A5 stage, all nine are NFC on the six packs above and none is NFC on the other 32;
   - after `clean()`, `ind-hi-indiccorp` returns all nine unchanged, and both Marathi packs return all nine as NFC;
   - on 31 packs at least one probe comes back still not NFC. The seven others are the six packs above and
     `sci-finepdfs`, which drops all nine probes.
4. **Five A5 rules are deferred and run on no pack:** `DA-A5-002` (NFKC folds, TSAI 28 Nov, #915), `DB-A5-002` and
   `DB-A5-008` (overlap alternatives), `DB-A5-004` and `DB-A5-005` (not idempotent on their own diagnosis pack).

Per pack: [`nfc_scope_by_pack.csv`](nfc_scope_by_pack.csv). Per pack and probe: [`nfc_probe_results.csv`](nfc_probe_results.csv).
Totals and hashes: [`summary.json`](summary.json).

## What this explains

Team 9's bits-per-byte note ([`val_bpb/README.md`](../../../../09-evaluation/val_bpb/README.md), #1051) records two things:

- in corpus-v1 validation, 598 of 4,341 `ind-hi-indiccorp` documents have `n_bytes` different from `n_raw_bytes`;
- as an open observation, the corpus-v1 `ind-mr-sangraha-v` shard shows no difference in any of its 508 documents,
  while 53 of 127 sample-v0 documents of that pack are not NFC.

Both follow from the scope above. `ind-mr-sangraha-v` is cleaned by `DB-A5-006`, which is NFC, so its shard text is
already NFC. `ind-hi-indiccorp` has no NFC rule, so its single-character nukta letters (U+0958 to U+095F, which NFC
writes as letter + nukta) reach the shards as stored. This is a reading of the code and of made-up strings; the 598
documents themselves were not read here.

## Question for TSAI

Should stored text be NFC for every pack, or only where a pack's own diagnosis asked for it (today's state)? Team 9
measured the effect on bits per byte as about 0.0015 for `ind-hi-indiccorp`, below the ±0.002 group limit, so no
score decision depends on it. A wider NFC rule would be a cleaner change, and `clean.py` and its sheet are frozen on
main, so nothing is proposed here.

## Limits

- **Dropped probes say nothing.** A probe is a few words, often in the wrong script for the pack, so nine packs drop
  some of them before the end of `clean()` (for example `DA-D3-003` on English, `DA-D3-005` on math, `DA-C7-005` on
  science). For those rows use the `after_a5` column, and the read of the rule sources, which covers every rule.
- **Nine probes are not every non-NFC sequence.** They cover Devanagari, Bengali, Odia, Tamil, Telugu, Kannada,
  Malayalam and Latin. A rule could still change some other sequence in passing; the source scan finds no other
  `normalize` call.
- **Six packs have no rule in scope at all** and pass through unchanged, as `spec_v1_1/README_clean.md` already says:
  `cadj-notebooks`, `cadj-stackexchange`, `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`, `ind-ta-sangraha-s`.
- The tokenizer's own normalizer is not tested here.

## Run it again

From the repository root, with `spec_v1/requirements.txt` installed (the English and code rules import `ftfy` and
`tree-sitter`):

```bash
python3 -I teams/01-data-a/jobs/logs/2026-12-03-nfc-scope/nfc_scope_check.py --check
python3 -m pytest teams/01-data-a/jobs/logs/2026-12-03-nfc-scope -q
```

`--check` recomputes the three result files and fails if any differs: `check: 3 files equal`. Tests: 9 passed.
Both take under a second on an Apple M2 Pro, Python 3.13.14. Without `--check` the script rewrites the three files.
