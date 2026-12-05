# The 134 new second-pass changes of cleaner v1.3, traced (4 Dec 2026)

This adds to `README.md` in this folder. Its "Not covered" section says that 129 of the 134 documents were not read by hand. Each of them is now traced to the rule that changes it.

**The documents.** On the full sample, v1.3's second pass changes 429 documents that its first pass fixed. v1.2's second pass changes 295, and all 295 are among the 429. The other 134 are new with v1.3:
- v1.3's list: `logs/compare_v12_v13_9a273554_full_sample.json`;
- v1.2's list: `logs/idempotence_v12_full_sample.json`.

**The method.** `scripts/second_pass_rules.py` takes each of the 134 documents and does two things:
1. It cleans the document once with `clean()`.
2. It runs the result through the same rules one at a time, in `clean()`'s order (the pack's family, the shared F1, then the shared cards), and records every rule that changes or drops it.

The step-by-step result equals `clean()` on all 134 (`trace_mismatch: 0`).

**The result.** DA-F1-007 (e-mail) and DA-E3-005 (keys) act on none of the 134: the two cards are idempotent.

Apart from comments, the built v1.2 and v1.3 cleaners differ only in:
- the two cards;
- the code packs' key placeholder (`EXAMPLE_SECRET` → `<SECRET>` in DA-E3-003 and DA-E3-004);
- six newly registered packs;
- the unknown-pack check;
- an unused copy of the e-mail pattern.

None of the 134 documents is in a code pack or a newly registered pack. So for them, v1.2 runs the same family rules and shared F1 as v1.3, without the two cards, and changes none of them on a second pass. What sets them off is the cards' output: an earlier rule sees `<EMAIL>` or `<SECRET>` where it saw the original text.

| Rule that acts on the second pass | Documents | Packs | What it does |
|---|---|---|---|
| shared F1 (`f1_rule.py`) | 118 | sci-finepdfs 116, math-megamath 1, ind-kn-fw2 1 | adds `<ADDRESS>` in 115 (4 of them with `<PHONE>`), `<PHONE>` alone in 3 |
| DA-C2-003, repeated lines | 9 | en-dclm 5, en-nemotroncc 4 | removes a line in 1, changes other text in 8 |
| DB-C2-013 and DB-C2-015, repeated lines | 4 | ind-te-fw2 2, ind-mr-fw2 2 | removes a line |
| DA-F1-005, English F1 | 2 | en-nemotroncc, en-nemotroncc-synth | adds `<PHONE>` |
| DA-C7-005, near-empty | 1 | sci-finepdfs | drops the document |

**Agreement with the hand reading.** The 5 documents read by hand (`README.md`) agree with the trace:
- `568627afa7c92da8`, `2ad10ef43ad576e1` and `5b012fda363ac798` (sci-finepdfs): the shared F1 adds `<ADDRESS>`.
- `70b3858facfe9ffe` (ind-mr-fw2, DB-C2-015) and `7573cbd45643601d` (ind-te-fw2, DB-C2-013): the rule removes a line that masking made identical to the one before.

**What it means.** These changes appear only when cleaned text is cleaned again. The pipeline cleans once, and its output differs from v1.2 only in `<EMAIL>` and `<SECRET>` (`README.md`).

**Command.** Run from a checkout of main after #1342, with the raw parts of tokenizer sample v0 at the manifest's paths under `inputs/tokenizer_sample_v0`. `L` stands for this folder.
```
python3 -I -B L/scripts/second_pass_rules.py --compare-v13 L/logs/compare_v12_v13_9a273554_full_sample.json \
    --compare-v12 L/logs/idempotence_v12_full_sample.json --input-root inputs/tokenizer_sample_v0 \
    --clean teams/01-data-a/spec_v1_3/clean.py --sha256 5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a \
    --out L/logs/second_pass_new.json
```
Output: `logs/second_pass_new.log`, which starts `{"documents": 134, "trace_mismatch": 0, ...}`. `logs/second_pass_new.json` holds doc_ids and rule IDs only.

The run took 10.3 s wall time with a 1,166 MiB peak, on one laptop, CPU only. The script calls each rule's own per-document function, as `clean()` does.
