# v3.2 is the production F2 set, pinned and frozen

Team 9, production readiness task R3: the F2 benchmark-overlap fingerprints, pinned with a sha and shared with
Team 1 (Data A).

## The pin

| | |
|---|---|
| Set | `teams/09-evaluation/fingerprints/v32/` |
| `set_sha256` | **`6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`** |
| In code | `fpset.PINS["v32"]`, `fpset.PRODUCTION_VERSION = "v32"` |
| Normalizer | `g9-v2` (Team 1's spec v1 normalize, then ZWJ and ZWNJ removed from the match key) |
| Run length | 13 words for prose, 20 tokens for code |
| Benchmarks | **39** |
| Items | 235,319 |
| N-grams | 21,688,927 (85,826 of them are whole short texts) |
| Benchmark canaries | 3 (and the lab canary) |
| Files | 303 in `SHA256SUMS`, 375,744,018 bytes |

`set_sha256` is the sha256 of `SHA256SUMS`, and `SHA256SUMS` holds the sha256 of every other file. A change to any
file in the folder changes `set_sha256`.

**Nothing under `fingerprints/v32/` changes.** This is the rule of `V3_FROZEN.md`: an addition or a fix goes into
a new version (`v33/`) with its own `set_sha256`. That new version gets its own entry in `fpset.PINS`. A consumer
moves to it only when it changes its pin.

## What v3.2 holds

v3.2 is v3 (frozen, `db85c9a0…`, 35 benchmarks) plus 4 benchmarks. Every v3 benchmark file is in v3.2 with the
same sha256 (`test_v32_holds_v3_unchanged`). Only `not_covered.json` differs: v3.1 took `indicqa` out of it, because
IndicQA is now in the set.

| Added in | Benchmark | Items | N-grams |
|---|---|---:|---:|
| v3.1 | IndicQA | 18,586 | 4,517,444 |
| v3.2 | IndicGenBench XorQA-IN | 5,907 | 519,991 |
| v3.2 | IndicGenBench XQuAD-IN | 11,900 | 1,316,299 |
| v3.2 | IndicGenBench CrossSum-IN | 3,520 | 2,527,574 |

## How to use the pin (Team 1 and every other consumer)

Pin the `set_sha256`, not the folder name. Three ways:

1. **Check the folder before a run.** `verify_fpset.py` reads every file and compares it with the pin. It does
   not load the hashes, so it takes less than a second.

   ```
   python teams/09-evaluation/decontam/verify_fpset.py
   ```

   Output (one JSON line, exit 0):

   ```
   {"result": "PASS", ..., "pinned_set_sha256": "6d579bdf...", "version": "v32", "benchmarks": 39, "items": 235319, ...}
   ```

   With a wrong copy, the result is `FAIL`, with the reason, and the exit code is 1.

2. **Pass the pin to Team 9's checkers.** `decontam_check.py`, `canary_scan.py`, `check_shards.py` and
   `check_jsonl.py` take `--expect-set-sha256`. They refuse a set with another `set_sha256` before they read a
   document (exit 2). `check_shards.py` and `check_jsonl.py` pass the pin on to each `decontam_check.py` and
   `canary_scan.py` process. With a pin, `check_shards.py` and `check_jsonl.py` check every file of the set
   before the first shard is decoded, and `canary_scan.py` also checks every file of the set, because
   `canaries.txt` and the manifests decide which canaries it loads. The pin must be the full sha256 (64 hex
   characters, capitals accepted).

   ```
   python teams/09-evaluation/decontam/check_shards.py <shards> --tokenizer <tokenizer.json> --work <work> \
       --fingerprints teams/09-evaluation/fingerprints/v32 \
       --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c
   ```

3. **In Python**, `Fingerprints(folder, expect_sha256=PINS["v32"])` refuses another set (with
   `verify=False`, only `SHA256SUMS` and `MANIFEST.json` are compared with the pin).
   `fpset.verify_set(folder, expect_sha256=...)` is the check without the load.

Team 1's own pin (`SET` and `SET_SHA256` in `spec_v1/f2_rule.py` and `pipeline/run_f2_v3.py`) is Team 1's code. This
PR does not change it. To move F2 to v3.2, set `SET = "v32"` and `SET_SHA256` to the value above.

## Answers to Team 1's three questions

1. **Is `6d579bdf…` the production set, and is it frozen?** Yes. `fpset.PRODUCTION_VERSION` is `v32`, and the
   folder does not change (see above).
2. **Is a v3.3 planned before training?** No v3.3 is built, and none is in this PR. Two candidates are known: the
   `[asy]` handling for MATH (5 measured false positives on the corpus-v1 validation shards, kept as false
   positives), and the benchmarks that `not_covered.json` lists as `planned`. If a v3.3 is built, it gets its own
   pin, and v3.2 stays as it is. A consumer on v3.2 is not changed.
3. **Will Team 9's shard checks use v3.2 on the production shards?** Yes, with
   `--fingerprints .../v32 --expect-set-sha256 6d579bdf…`, as in the command above. Both teams then check against
   the same hash, and every report quotes it. `fpset.DEFAULT_VERSION` stays `v2`, so that a rerun of an older check
   (for example the corpus-v1 shard checks that quote `2826a3b8…`) gives the same result.

## Known limits

- `not_covered.json` in v3.2 still lists `indicgenbench` as `planned`, but three of its tasks (XorQA-IN, XQuAD-IN,
  CrossSum-IN) are in v3.2, and Flores-IN is covered by `flores200`. The text is old. The coverage is not missing.
  The file is part of the frozen set, so a fix goes into v3.3.
- The pin proves that the files are the pinned files. It does not prove that the set finds every leak. The
  measured recall and false hits are in `decontam/README.md` and in Team 1's harm validation.
