# Held-out guard on the file the run scores (Team 5, follow-up to #1006)

**Status, 30 Nov: built and tested; ready for review.** TSAI's review of #1006 (approved, 30 Nov):

> the leak check compares the train shards with Data A's validation shards, but the run scores on `--heldout-data` (heldout_v1), which is a different set. Please make the guard cover the file the run actually scores on.

## In short

- **Before:** with `--mixture-config`, the trainer accepted Data A's `leak_summary.json`. That summary compares the train shards with **Data A's validation shards**, not with the file the run is scored on.
- **Now:** the trainer also needs the summary to list **the sha256 of the `--heldout-data` file** (heldout_v1) with zero leaks. This is TSAI's first option. A new script writes such a summary.

## What is built

| Piece | What it does |
|---|---|
| `lab5/heldout_guard/heldout_leak_check.py` | Checks the loader's train shards against the held-out JSONL file. Train shards are keyed by **Data A's own code** (`leak_check.key_shard`, with its file-hash, header, index and EOS checks). Each held-out document is encoded with the same tokenizer and keyed the same way at two levels: **tokens** (blake2b of the token ids; every match confirmed on the two arrays) and **h1** (dedup's normalized text key). The document-id level does not apply: a JSONL file has no shard doc_id. It refuses when the tokenizer is not the shards' tokenizer. |
| Its output | `leaks.csv` (IDs only, never text) and `leak_summary.json` in Data A's layout, plus `heldout_sets: [{path, sha256, docs, tokens, empty_h1}]`. Exit 0 no leak, 1 a leak, 2 refused. |
| `harness/week2/mixture_source.py` | `check_leak_summary(..., heldout_sha256=)`: the scored file's sha256 must be in `heldout_sets`, alongside the existing checks (passed, 0 pairs, every loader shard in the train set with the same payload sha256). |
| `harness/train_week2.py` | Passes the sha256 of `--heldout-data` to that check; refuses to start otherwise. The manifest's `batch_source.leak_check` now also records `heldout_sha256` and `heldout_docs`. |

Usage:

```text
python -I teams/05-architecture/lab5/heldout_guard/heldout_leak_check.py \
    --train <folders of the loader's train shards> \
    --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
    --tokenizer <the shards' tokenizer.json> --out <folder>

python teams/05-architecture/harness/train_week2.py ... --mixture-config <config.yaml> \
    --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --leak-check <folder>/leak_summary.json
```

## Evidence

| Check | Result |
|---|---|
| `lab5/heldout_guard/test_heldout_leak_check.py` (4 tests) | No shared doc passes, and the trainer's guard accepts the summary; a planted held-out doc is found at both levels; a case and spacing variant is an h1 leak; no train shard or another tokenizer is refused |
| `tests/test_mixture_source.py` | New test: a summary without the scored file, or for another file, is refused; a covering one passes without validation shards; a leaking one is refused. The trainer refuses a validation-shards-only summary ("does not cover the held-out file this run scores") and records the file's sha256 when covered |
| Real heldout_v1, Data A's shard writer | 1,059 held-out docs (654,581 tokens), sha256 `21c6e4b2…` = heldout_v1's `SHA256SUMS`. Clean shard: exit 0. Shard with heldout_v1 line 8 planted: exit 1, one pair (`tokens+h1, line 8`). About 3 s each on a laptop CPU |
| Team 5 suite | 460 passed, 13 skipped, 0 failed |

## What this does not do

- It does not change Data A's tool. If Data A (@TEJASKUMAR-REDDY-J) prefer to add a JSONL held-out input to `leak_check.py`, the trainer reads their summary unchanged, as long as it has the `heldout_sets` entry.
- It does not replace the exact-document check used without the loader (a JSONL training file); that check is unchanged.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov, done |
| 2 | The script, the trainer check, tests | Mon 30 Nov, done |
| 3 | Run on real heldout_v1 with a planted leak; PR ready | Mon 30 Nov, done |
