# Mixture loader: prefetch wait on corpus-v1 (v1)

**Question** (#1265, @raj-harit-v2): "Prefetch stays off by default until GPU loader wait is measured."

**Answer:** keep `runtime.prefetch: 0` as the default. Prefetch on hides `loader.next()` completely, but the prefetch
thread slows down the field split and the copy to the GPU, which run on the caller's thread at the same time. The net
gain is about 4 to 6 ms per step (under 2% of a step) here, and on a host where `loader.next()` is fast the slowdown can
outweigh it.

Measured, one cloud GPU, lab main `1e0e03ed` (clean checkout), PyTorch 2.14.1, 16 PyTorch CPU threads (the default on
that host, 32 cores). Raw result: [`runs/prefetch_wait_v1.json`](runs/prefetch_wait_v1.json).

## What was timed

`MixtureStream.next(device)` (`teams/05-architecture/harness/week2/mixture_source.py`), the call `train_week2.py`
logs as `perf/batch_fetch_ms`: `loader.next()`, then `split_fields`, then the copy of the five fields to the GPU. The
three parts are timed separately by wrapping the trainer's own functions (not copies of them); "copy" is the fetch time
minus the other two.

Between two fetches the GPU runs a fixed number of bf16 4096 x 4096 matmuls, standing in for a training step, then
synchronizes. Step lengths 0, 250 and 1,000 ms are **assumptions** (targets); the measured step medians are in the
table, and the matmul calibration ran shorter than the target on this GPU (about 220 and 855 ms).

- Data: TSAI's corpus-v1 train shards (70 shards, every `.bin` and `.idx.npy` checked against its manifest sha256
  before the run; `verify: size` during the timed run), copied to the host's local disk.
- Config: `configs/mixture/stage1_placeholder.yaml` with the Indic split `teams/02-data-b/mix/indic_share_v2.csv`
  (Team 2, `3d506002`). Every pack the shards hold is read; `mix_notes` is empty.
- Batch: the config's stage, 32 rows x 4,096 positions.
- Each setting: prefetch 0 and 1, two repeats in alternating order, 200 steps after 10 warm-up steps.

## Result

Medians in ms; two values are the two repeats.

| GPU work per step (target) | prefetch | fetch wait | wait p90 | `loader.next` | `split_fields` | copy to GPU | step | scored tokens/s |
|---|---|---|---|---|---|---|---|---|
| 0 ms | 0 | 11.9 / 11.9 | 13.8 / 13.4 | 10.40 / 10.36 | 0.39 / 0.39 | 1.08 / 1.16 | 11.9 / 11.9 | 10,820,309 / 10,840,419 |
| 0 ms | 1 | 13.6 / 13.5 | 15.1 / 15.1 | 3.07 / 3.08 | 8.18 / 8.15 | 2.27 / 2.20 | 13.6 / 13.5 | 9,586,100 / 9,602,289 |
| 250 ms | 0 | 13.5 / 16.6 | 17.3 / 21.5 | 11.84 / 14.94 | 0.48 / 0.49 | 1.12 / 1.10 | 221.5 / 225.0 | 588,368 / 578,988 |
| 250 ms | 1 | 10.9 / 11.0 | 13.6 / 13.7 | 0.13 / 0.14 | 8.17 / 8.15 | 2.57 / 2.63 | 219.4 / 219.6 | 594,337 / 593,576 |
| 1,000 ms | 0 | 19.3 / 16.5 | 28.4 / 30.7 | 17.52 / 14.22 | 0.58 / 0.62 | 1.16 / 1.33 | 859.4 / 857.5 | 151,770 / 151,924 |
| 1,000 ms | 1 | 10.5 / 10.4 | 12.3 / 12.1 | 0.21 / 0.21 | 7.54 / 7.55 | 2.56 / 2.44 | 852.6 / 852.7 | 153,097 / 153,061 |

Computed from the table (step medians, mean of the two repeats): prefetch on saves 3.8 ms per step at the 250 ms
setting (223.3 to 219.5 ms, 1.7%) and 5.8 ms at the 1,000 ms setting (858.5 to 852.7 ms, 0.7%). With no GPU work it
adds 1.7 ms.

## Findings

1. **The loader is not the bottleneck.** One 32 x 4,096 batch takes 10 to 19 ms to fetch, under 9% of the shortest
   step measured here (about 220 ms).
2. **Prefetch hides `loader.next()`:** 12 to 18 ms becomes 0.1 to 0.2 ms when the GPU step is long enough.
3. **But the caller's own work slows down while the prefetch thread runs:** `split_fields` goes from about 0.5 to about
   8 ms and the copy to the GPU from about 1.1 to about 2.5 ms. The prefetch thread starts the next build as soon as
   the caller takes a batch, so the two overlap exactly. The likely cause is CPU contention between the prefetch thread
   and PyTorch's CPU thread pool (16 threads); this run does not prove the mechanism.
4. **So the net gain depends on the host.** Gain = time of `loader.next()` hidden (12 to 18 ms here); extra time = added split
   and copy time (about 9 ms here). On a host where `loader.next()` takes less than that extra time, prefetch on is
   slower than prefetch off.

## Recommendation

- Keep `runtime.prefetch: 0` as the default (as on main today).
- If prefetch is turned on later, move `split_fields` and the copy into the prefetch thread (or start the next build
  after the caller's copy) so that nothing overlaps the caller's tensor work, and rerun this check.

## Not measured

- A real training step (this uses a matmul loop), more than one GPU or rank, and shards on a network disk.
- Other PyTorch thread counts.
- `README.md` "Left" item 3 (`data.prefetch` of the lab harness) is a different switch; this page is about the mixture
  loader's `runtime.prefetch`.

## Command

```
G6_SHARD_ROOT=<corpus-v1 train shards> python3 teams/06-performance/jobs/bench_prefetch_wait.py --repo <era-v5-lab at 1e0e03ed> \
  --config teams/06-performance/configs/mixture/stage1_placeholder.yaml --split-csv teams/02-data-b/mix/indic_share_v2.csv \
  --verify size --label "measured, one cloud GPU" --steps 200 --warmup 10 --step-ms 0,250,1000 --repeats 2 \
  --out prefetch_wait_v1.json
```

`jobs/bench_prefetch_wait.py` (sha256 `8f32abb3e0abcfa64399086669f368c1dd6d0b2c7542e6d81109e61f23c8c705`) differs from the
script that produced the JSON (`script_sha256`
`d7087abf14eacec51f12fe6f1d95e013022cab49b420c1deb161c08fdcfc6b14`, recorded at commit `80e9fc4b`) only on docstring
line 4 (`@raj-harit-v2`). The run used the script under an earlier file name, which is why the JSON's `command` field and
the script's docstring name `scripts/g6_prefetch_wait_bench.py`.

`peak_rss_mib` (about 51 GB) is the peak resident memory of the whole process (all settings in one process); it likely
counts the memory-mapped shard pages. This run does not split memory by prefetch setting.
