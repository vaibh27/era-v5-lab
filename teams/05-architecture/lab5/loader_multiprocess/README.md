# The mixture loader on several processes (Team 5, follow-up to #1006)

**Status, 30 Nov: built and tested; ready for review.** TSAI's review of #1006 (next step toward production):

> multi-process support, with a 2-process CPU test and a 2 -> 1 resume.

## In short

- **Before:** the G5 trainer built Team 6's `MixtureLoader` for rank 0 of 1 and refused `WORLD_SIZE` above 1.
- **Now:**
  - the G5 adapter builds each rank's stream from torchrun's `RANK` and `WORLD_SIZE`;
  - two real processes read disjoint rows that together make the one-process batch;
  - a 2-process checkpoint resumes on 1 process with the same batches and losses.

## What is built

| Piece | What it does |
|---|---|
| `mixture_source.data_parallel()` | `(rank, world)` from `RANK` and `WORLD_SIZE`; 1 process when unset; refuses a rank outside the world. Pure data parallelism: the DP rank is the global rank. |
| `mixture_source.rank_stream(config, batch_size, seq_len, rank, world)` | Builds `MixtureLoader(config, dp_rank, dp_world)` (#991) for one rank. `batch_size` is the **global** row count (`run.batch_size`, the same on any number of processes) and must divide by the world size. Rank r gets rows `[r::W]` of each global batch. |
| Checkpoint | Unchanged: the loader's state is the same on every rank (#1002), so rank 0's copy is saved. On resume each rank rebuilds its loader for its own rank and world and loads that state. |
| `harness/train_week2.py` | Builds its stream with `rank_stream`. Still refuses `WORLD_SIZE` above 1, with a clearer reason: its training step has no gradient all-reduce. |
| `lab5/loader_multiprocess/rank_worker.py` | One rank, started with torchrun's variables, training a small model on its rows through `rank_stream`. Loss is summed over its scored targets and divided by the global count; gradients are all-reduced over gloo. This is what the tests start, 1 or 2 at a time. |

## Evidence

`tests/test_mixture_ranks.py`: 5 passed (about 60 s on a laptop CPU). It runs Team 6's real loader on synthetic shard-v1 shards (Team 6's `write_synthetic`: 38 packs, about 0.8M tokens), 4 global rows of 64 positions.

| Test | Shows |
|---|---|
| `test_two_ranks_split_each_global_batch` | 2 processes, 4 steps: rank 0's rows are global rows 0 and 2, rank 1's are 1 and 3, every step, **exactly**. Both ranks report the same `next_batch_id` as one process. The global loss matches one process. |
| `test_two_to_one_resume_continues_the_same_batches_and_losses` | 2 processes stop after 3 steps; 1 process resumes from rank 0's state. Steps 4 to 6 have the **same batch ids and rows** as a straight 1-process run, and all 6 losses match it. |
| `test_one_to_two_resume` | The other way: 1 process for 2 steps, then 2 processes for 3 steps; each rank gets its half of the straight run's batches. |
| `test_a_batch_size_that_does_not_divide_is_refused` | 4 rows on 3 processes is refused. |
| `DataParallelTests` | `RANK` / `WORLD_SIZE` parsing and refusals. |

**Losses** match to about 1e-9 (tolerance 1e-6 relative): two ranks add the fp32 gradients in a different order. **Rows and batch ids** match exactly.

## Limits

- The G5 trainer's own step is still one process: it has no gradient all-reduce, and its eval, logging and checkpoint writes assume one writer.
- Making it multi-process is the production trainer's job (Teams 6 and 7), which can build each rank's stream with `rank_stream`. `rank_worker.py` shows the all-reduce that pairs with it.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov, done |
| 2 | Rank and world through the trainer and the adapter; the 2-process tests | Mon 30 Nov, done |
| 3 | The 2 -> 1 resume test; PR ready | Mon 30 Nov, done |
