# Leak check: train shards against validation shards (B4, part 3) — design

B4 asks: "Held-out parts become validation shards. Use a fixed-seed slice per pack. Check train against validation for
leaks." #952 did the first two. This is the third: a check, run on the shards themselves, that no validation document
is also in the train shards.

## What it adds to dedup

Within one run, dedup already does the matching, and more of it than this check:

| Already done | Where |
|---|---|
| H1: exact copies (match_key, NFKC, casefold, whitespace), across packs | `dedup/overlap.py` |
| H2: near-duplicates (Jaccard ≥ 0.80 prose, 0.90 math, 0.85 code) | `dedup/overlap.py` |
| H3: same text in another language, held-out only | `dedup/h3*.py` |
| rule 0: every train copy of a held-out doc is removed | `dedup/dedup.py` |
| the removals were applied, and every shard doc is a kept doc at its ledger position | ledger, `reconcile_shards.py` |

So for one run, no leak is expected by construction. The check adds two things:

1. **A check of the output, on its own.** "No leaks" today follows from a chain (dedup's matching, apply, the ledger,
   reconcile). The check reads only the shards (what training reads and what G9 evaluates) and none of those stages'
   files, so it is the B4 evidence in one number, and it runs on any copy of the shards (ours, TSAI's, G9's).
2. **Shard sets from different runs.** Dedup compares the documents of one job's input only. A D4 mix can name train
   shards from one run and validation shards from another (a new or re-cleaned pack, a synthetic lane, proxy runs over
   several releases); nothing compares those today. The check takes any two shard sets, which are the two lists a mix
   file holds, so a mix can be checked before it is used (D4).

It does not redo near-duplicates (H2, H3): dedup owns them, and they cost as much as dedup's whole overlap stage.

## Inputs: shards only

`shards/leak_check.py --train <dir> [<dir> ...] --validation <dir> [<dir> ...] --tokenizer <tokenizer.json> --out <dir>`
(a `split: all` run gives the same folder to both: each set takes the shards of its split from it). It reads each
shard's manifest, `.bin`, `.idx.npy` and `docs.parquet`, and nothing from the pipeline run. No dependency on #898: the
check makes its own keys.

It refuses (exit code 2), before any key is compared:

- a shard under `--train` or `--validation` whose manifest `split` is not `train` or `validation` (in a folder given to
  both, each shard goes to the set of its split);
- shards with more than one `tokenizer_sha256`, or a tokenizer file that is not that sha256 (tokens compare under one
  tokenizer only). `dataset_version` may differ (shards from two releases are the cross-run case) and is recorded;
- the same shard id twice (two folders);
- a shard whose files are not its manifest's: the sha256 of the `.bin`, `.idx.npy` and `docs.parquet`, the `.bin` header
  and size, the index (int64, from 0, rising, to `token_count`), `doc_count` rows, and EOS at the end of every doc.
  `verify_shards.py` checks the rest.

The summary records the **shard-list hash** of each set: sha256 of the sorted `<payload_sha256>  <shard_id>` lines, the
format G7's loader `manifest` will hash (`shard_format_v1.md`, "Dataset level").

## What counts as a leak

Each document is its tokens without the final EOS. Three keys, from strict to loose:

| Level | Key | Source | Meaning of a match |
|---|---|---|---|
| `doc_id` | the doc_id | `docs.parquet` | the same original text (doc_id is a hash of it) |
| `tokens` | blake2b-128 of the token ids (uint32 LE bytes) | `.bin` | the model trains on exactly the tokens it is evaluated on |
| `h1` | blake2b-128 of `h1_key(decode(tokens))` (`dedup/h1_sha256.py`) | decoded `.bin` | dedup's exact level, on the text the model sees |

A `tokens` match is always an `h1` match too. Each leak row says which levels matched for that pair. Every `tokens` hit
is confirmed by comparing the two token arrays; a hash collision (never expected) is counted and dropped. A doc whose
H1 key is empty (cleaning emptied it without dropping it) gets no `h1` key, as in dedup, and is counted. A match at any
level is a leak (exit code 1): dedup removes at the `h1` level, so a match there is a train copy rule 0 should have
removed.

## How it runs

1. Every shard is keyed by a worker (`--workers` processes, one shard at a time; decode in batches of 256 docs). A
   worker returns, per doc: index, doc_id, and the two 16-byte keys; a train shard's keys are compared and dropped.
2. Validation first: the parent keeps a map key -> validation docs per level (about 100 bytes a doc; validation is the
   small set). Then the train shards, in shard-id order, compared against it.
3. Validation-vs-validation matches (the same doc in two packs' held-out parts: dedup keeps both and reports them in
   `heldout_duplicates.csv`) are counted, not leaks.

Shards are read in sorted order and results gathered in that order, so the outputs do not depend on `--workers`.

**Run time.** One core keys about 1.7 million tokens a second (decode 0.17 s and H1 key 0.43 s per million tokens,
reading the `.bin` almost nothing; RAYON_NUM_THREADS=1). On full-size shards (17 sample-v0 train shards, 362 M tokens,
the largest 66.9 M, against 38 validation shards; evidence README), on a laptop with 8 cores and 16 threads (x86 CPU):

| Workers | 1 | 2 | 4 | 16 |
|---|---:|---:|---:|---:|
| Wall time | 218 s | 121 s | 77 s | 49 to 51 s |
| CPU time | 218 s | 232 s | 269 s | 438 s |

So the wall time is about the work divided by the workers, and never less than the largest shard (about 40 s for a full
2^26-token shard), since a shard is one worker's job. Workers slow each other: at 16 on this laptop every token took
twice the CPU time it took alone, so 16 workers keyed about 13 M tokens a second, not 16 × 1.7 M.

**Expected for corpus-v1, with `"workers": 16`** (the value for the job host, 32 vCPU, 64 GiB; nothing else runs after
reconcile, and 16 × 0.5 GB is well within its memory): **about 1 minute per billion tokens**, between 40 s (workers that
do not slow each other) and 75 s (the slowdown measured here), and at least about 40 s. The 38-pack rehearsal of the
full sample v0 wrote 1.13 billion train tokens, and its held-out parts are about 1% of its bytes: about 1 minute for a
corpus of that size. Corpus-v1's full raw Parquets are larger by a factor not known before `build_inventory.py` counts
them; the time scales with tokens (for example 1 to 2 hours for 100 billion). A job host core, and how its workers share
the cores, may differ from the laptop's; the stage's time in the run's record gives the real figure.

Memory: under 0.5 GB per worker (one shard, at most 2^26 tokens, 256 MiB, and one batch of decoded text), plus the
validation map in the parent (about 100 bytes a validation doc).

## Output (IDs, counts and hashes only, never text)

- `leak_summary.json`: `passed`; settings (levels, key, the H1 key's `normalize_id`, the tokenizer sha256, the check's
  code sha256); per set the shard-list hash, shards, docs, tokens and dataset versions; per shard its set,
  payload_sha256, docs and tokens; per level the leak pairs, validation docs and train docs; the empty H1 keys, the
  validation-vs-validation count and the hash collisions.
- `leaks.csv`: one row per (validation doc, train doc) pair: `levels` (e.g. `doc_id+tokens+h1`), then `shard_id`,
  `doc_index`, `doc_id` and `pack_id` of the validation doc and of the train doc, sorted.

Exit code 0: no leak. 1: a leak (the files are written). 2: refused (nothing is written).

## Pipeline

An optional stage `leak` after `reconcile` (`stages.leak: {"workers": N}`), on `<run>/shards` for both sets; it needs
`stages.reconcile` and `stages.shards.split: "all"`, and is refused otherwise. Output in `<run>/leak/` (a new reserved
folder). When configured it is where the run ends by default; a run with an inventory or `"intermediates": "drop"` may
end at reconcile or at leak. Its checks: it read every shard `shards_summary.json` lists as written, and no validation
doc is in a train shard; a leak stops the run after `leaks.csv` and `leak_summary.json` are written. A run without the
key is unchanged.

## D4 (next PR)

A mix file lists train shards (with weights and repeats) and validation shards. The check runs on those two lists, and
the mix records the two shard-list hashes and the sha256 of `leak_summary.json`, so a mix that combines runs is used
only after a passing check.

## Tests (`shards/tests/test_leak_check.py`)

Most tests write small shards directly (G6's baseline tokenizer, as the other shard tests), so a leak can be planted
without a pipeline run; one runs the real pipeline with `split: all` on a synthetic run.

- no shared docs: passes, with the shard-list hashes and counts;
- the same text in a train and a validation shard: a `doc_id+tokens+h1` leak, in `leaks.csv`, exit 1;
- texts that differ only in case or spacing, other doc_ids: an `h1` leak only;
- the same doc_id with other text: a `doc_id` leak only;
- a doc with an empty H1 key on both sides: counted, not a leak;
- the same doc in two validation shards: counted, not a leak;
- refusals: a train shard given only under `--validation`, two tokenizers, a tokenizer file that is not the shards',
  a `.bin` changed after its manifest, a shard id twice;
- the same check with 1 and 3 workers: byte-identical outputs;
- the pipeline's `split: all` shards of a synthetic run whose train and held-out parts share texts: the leaks are found.

## Evidence (smoke run)

`jobs/logs/2026-11-29-b4-leak-check/`: a `split: all` pipeline run of the smoke corpus ending with the `leak` stage finds 0
leaks at every level (38 train against 38 validation shards); one validation shard copied in as a train shard gives 95
leaks, all of its docs. Dedup's one rule-0 removal on that corpus was a near duplicate (H2, Jaccard 0.91, different H1
keys), which the exact levels would not have matched.

## Decided (open to change)

1. An `h1`-only match is a leak (exit 1), as dedup removes at that level.
2. Held-out docs that are not in a validation shard (left out as `secret`, or outside a slice) are not checked: they
   are never evaluated. With fraction 1 only the writer's left-out docs are missing.
