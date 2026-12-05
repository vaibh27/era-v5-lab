# T01: tests for the shard-number blocks of #1422 (5 Dec 2026)

TSAI's #1422 (merged 5 Dec, `3890f4fd`) gives every streamed queue part a block of shard numbers:
- each part's block (`max_shards`) is `stream_v1.SHARD_BLOCK` = 64, or a smaller power of two for a pack of more than 15,625 parts (`pack_block`);
- its `first_shard` is its position in the whole pack, over every sibling file list, times that block;
- every shards stage runs `run_shards.py --first-shard {first_shard} --max-shards {max_shards}`, filled from the queue entry;
- `shard_writer.py` takes `--max-shards`, with its existing `--index` as the first shard.

These are Team 1's tests, in one new file: `teams/01-data-a/shards/tests/test_shard_blocks.py`. Block numbers come from `SHARD_BLOCK` and the queue, not from literals. The cases that #1422's own tests cover (`test_run_shards.py`, `test_stream_v1.py`) are not repeated.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1, tokenizers 0.23.1, numpy 2.4.3). They ran on this branch, rebased on main at `3890f4fd`, with #1422 merged.

| Run | Result | Time |
|---|---|---|
| `test_shard_blocks.py` ([`run.txt`](run.txt)) | 16 passed | 4.85 s (wall 5.63 s) |
| with `test_run_shards.py` and `test_streaming_provenance.py` ([`tests.txt`](tests.txt)) | 135 passed, 2 skipped (Linux only), 0 failed | 251.5 s (wall 252.3 s) |

The first run after the rebase took 9.8 s, while Python compiled the changed files. `run.txt` comes from a later, fresh process.

## Speed

| Stage (`--durations=0`, [`run.txt`](run.txt)) | Time |
|---|---:|
| the module's one synthetic pipeline run (setup) | 1.42 s |
| a run stopped inside a block, then run again (publish; payload) | 0.34 s; 0.36 s |
| a part fills its block exactly; one more shard is refused | 0.21 s |
| two streamed workers verify and reconcile | 0.15 s |
| the last six-digit block | 0.09 s |
| a rerun with another `--max-shards` is refused | 0.07 s |
| a refused part leaves no shard of its own | 0.05 s |
| the queue fills a part's own block into the stage command | 0.05 s |
| the 6 bad-block refusals, the stage-file check and the production stage's refusal | under 0.005 s each |

The file's first version took 35.2 s, for two reasons:
- it built one synthetic run per test, at 0.9 s each;
- it wrote in forked processes with G6's 131k-vocab baseline tokenizer, at 1.3–2.7 s a run.

Now one synthetic run serves the whole module, and every run writes in this process with `test_streaming_provenance.py`'s small dictionary. The child process and the baseline tokenizer stay covered by `test_run_shards.py`.

- **No Python loops over rows, documents, tokens or pairs.** The only loops are assertion comprehensions over at most 3 docs, 6 shards, 3 stage files or 2 workers.
- **Static audit:** the grep for host-device sync calls has no hits.
- **CUDA sync check:** TODO on CUDA. These tests have no GPU code.

## The tests (16, all pass)

**Writer, on the full-chain run:**
- a part that fills its block exactly is written, and one more shard is refused. The reason names the block (`--first-shard` = `SHARD_BLOCK`). `--max-shards` counts a part's shards, not the pack's;
- a refused part leaves no shard of its own (the pack's only part, as every streamed part is);
- a run stopped inside a block, with `--first-shard 2 * SHARD_BLOCK` and `--max-shards SHARD_BLOCK`, restarts from the block. Its finished shards are kept as they are, and the settings record `max_shards` (two cases: stopped while writing a shard, and before its manifest is published);
- the last six-digit block (`--first-shard 1000000 - SHARD_BLOCK`) is written and verified;
- a rerun into the same `--out` with another `--max-shards` is refused. #1422's own test changes `--first-shard` instead.

**Bad blocks are refused before anything is written** (the edges that #1422's own tests leave out):
- `run_shards.py` refuses `--first-shard 1000000` with no `--max-shards`, and a block that ends one past 999,999;
- `shard_writer.py` refuses on its own, without `run_shards.py`'s check: `--index -1`, `--max-shards -1`, `--index 1000000`, and a block that ends one past 999,999.

**The queue and streamed parts:**
- two parts of one pack get the blocks the queue gives them (`assign_first_shards`: `(first_shard, max_shards)` = `(0, 64)` and `(64, 64)`). Two workers shard them with `--no-f2` and their entry's block. Each folder verifies, the shard ids start their blocks, and the drop-list reconcile passes without renaming;
- every stages file that runs `run_shards.py` passes `--first-shard {first_shard}` and `--max-shards {max_shards}`. The files are found by what they run, not listed;
- `run_stages` fills `{first_shard}` and `{max_shards}` from the queue entry: for a big pack, its smaller block (`pack_block(15,626)` = 32), not `SHARD_BLOCK`;
- the production shards stage (`stages_fw2_part_nof2.json`) refuses a queue entry with no `first_shard`, before its command runs.
