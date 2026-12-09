# Per-stage rates of the stream worker

Measured numbers for sizing a run. The first-pack run (one FineWeb-2 Gujarati part, 1,061,595,958 tokens, cleaner with MinHash on) gave: clean 125.6k tokens/s per core (MinHash on; about 364k off), shards 214.8k tokens/s with 20 encoder threads, convert 1.87M tokens/s. The shards stage's CPU time was not recorded there, so its cost per core was unknown until the sweep below.

## Shards stage: encoder-thread scaling (8 Dec 2026)

**What ran.** The shards stage exactly as `stages_top1m.json` gives it (`run_shards.py --no-f2 --rt-check`, dictionary 12940dda, encoder f88045b1, byte table pinned, provenance R7 and the final verify), on a slice of the same Gujarati part: the first 10,500 rows, cleaned with the v1.4 run of record's `cfg/clean.json` (cleaner 1.5, MinHash off): 10,365 documents, 73.4 MB of text, 6,847,183 tokens, one shard. Each thread count ran twice, interleaved (1, 2, 4, 8, 1, 2, 4, 8), in a temporary folder that was deleted afterwards; no store was touched.

**Box.** 10 cores / 20 threads, shared with other users the whole time. The "box busy cores" column is the busy fraction of the whole box over the run times 20 (this run's own CPU included, so about 1 core of it is ours); load average was 6 to 11.6 during the runs.

| threads | run | wall s | tokens/s | CPU s (user+sys) | tokens per CPU-s | cores used (CPU/wall) | peak RSS MiB | box busy cores | load avg mean / max |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 37.1 | 184,312 | 29.2 (28.2+1.0) | 234,332 | 0.79 | 525 | 11.9 | 9.6 / 10.7 |
| 1 | 2 | 32.2 | 212,579 | 25.9 (24.8+1.1) | 264,881 | 0.80 | 532 | 5.1 | 7.6 / 8.1 |
| 2 | 1 | 31.3 | 218,690 | 27.1 (26.0+1.1) | 252,944 | 0.87 | 528 | 9.8 | 11.0 / 11.6 |
| 2 | 2 | 29.3 | 233,852 | 25.8 (24.6+1.2) | 265,189 | 0.88 | 529 | 5.3 | 6.7 / 7.0 |
| 4 | 1 | 28.4 | 240,759 | 26.2 (24.9+1.2) | 261,742 | 0.92 | 528 | 8.0 | 10.4 / 10.9 |
| 4 | 2 | 27.2 | 251,735 | 25.3 (24.3+1.1) | 270,426 | 0.93 | 518 | 5.4 | 6.2 / 6.3 |
| 8 | 1 | 22.7 | 301,107 | 25.2 (24.1+1.1) | 271,498 | 1.11 | 517 | 5.6 | 8.9 / 9.7 |
| 8 | 2 | 23.2 | 294,502 | 25.8 (24.6+1.2) | 265,086 | 1.11 | 528 | 5.5 | 6.0 / 6.2 |

Means of the two runs: 1 thread 198k tokens/s, 2 threads 226k, 4 threads 246k, 8 threads 298k; CPU 25.8 to 27.6 s at every setting.

**What it says.**
- The stage costs about **26 CPU seconds per 6.85M tokens, whatever the thread count: about 265k tokens per CPU-second (3.8 µs of CPU per token)**. Threads only move the same work to other cores. They do not add work, and they do not help much: 8 threads is 1.5 times faster than 1, and the stage keeps about one core busy (0.8 at 1 thread, 1.1 at 8). Most of the wall time is the single-threaded Python side (reading, provenance, writing, the round-trip check, the verify), not the encoder.
- For cores per worker, plan **1 core per worker for the shards stage** (encoder threads 1 to 2); more threads buy little. The run's 20 threads were mostly idle.
- Peak memory is about 0.5 GB for this slice at any thread count.

**1T tokens in 3 days = 3.86M tokens/s aggregate.** CPU needed if every core is busy all the time:

| stage | tokens per CPU-s | cores for 3.86M tokens/s |
|---|---|---|
| convert (hub_to_part) | 1.87M | 2.1 |
| clean, MinHash off | about 364k | 10.6 |
| clean, MinHash on | 125.6k | 30.7 |
| shards (this table) | about 265k | 14.6 |
| **sum, MinHash off** | | **about 27** |
| **sum, MinHash on** | | **about 47** |

Per worker (one part at a time, stages in sequence), tokens per second of wall time: with 1 encoder thread about 120k (0.53 + 2.75 + 5.05 µs per token), with 4 threads about 136k, with 8 threads about 151k. So 3.86M tokens/s is **about 26 to 32 workers of one core each** with MinHash off (about 46 to 52 with it on), plus the headroom the box load costs. Fewer, wider workers are not cheaper: a wide worker leaves its extra threads idle in every stage except a short part of the shards stage.

**Limits.** One 6.85M-token slice, so the fixed costs of a run (imports about 4 s, first read, final verify) are a share of every number; the first-pack run did 214.8k tokens/s at 20 threads on 1.06B tokens, below this table's 8-thread figure, so read the table as an upper bound for big parts until a large part is measured per thread count. The box was shared (load 6 to 11.6); the two runs per setting differ by up to 15% at 1 thread. The CPU time is user+sys of the stage process tree from `/usr/bin/time -v` (the encoder is a child that is waited for, so it is counted).

**Commands** (from the repository root, `PY` the venv's python; paths in `$..` are the unpacked final dictionary, the encoder, the plain byte table, with the pins of `stages_top1m.json`):

```bash
# slice: first 10,500 rows of the part's parquet, with a part claim (part, sha256, bytes, rows)
# clean (MinHash off, cleaner 1.5), output must sit under ./out/
$PY -I teams/01-data-a/pipeline/clean_job.py --config teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json \
    --claim $T/in/claim.json --input-root $T/in --out out/clean
# shards: the stage's command with <THREADS> = 1, 2, 4, 8 (two runs each), {first_shard} 0, {max_shards} 0
/usr/bin/time -v $PY -I teams/01-data-a/shards/run_shards.py --input out/clean \
    --manifest teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/pipeline_manifest.json \
    --dictionary $DICT_DIR --encoder $ENCODER --threads N --byte-table $BYTE_TABLE_DIR \
    --byte-table-sha256 5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb --vocab-size 1287967 --eos-id 130822 \
    --tokenizer-sha256 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584 --special-start 130725 --special-end 131072 \
    --forced-rows 12 --forced-start 1131072 --forced-placeholders $DICT_DIR/MANIFEST.json --first-shard 0 --max-shards 0 --no-f2 --rt-check \
    --dataset-version corpus-v1 --pack-table teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13/inputs/pack_metadata.json --out out/shards_tN_rK
```
Tokens come from `shards_summary.json` (`parts[...].tokens`); the table is wall, tokens and CPU as above.
