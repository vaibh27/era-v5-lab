# R2b on the two-part rehearsal store (TSAI, 5 Dec)

TSAI: "Test it first on the two-part rehearsal store." The store is the one of 4 Dec's closure item 3
(`jobs/logs/2026-12-04-stream-rehearsal-two-parts/`): two shared parts of sample v0, `train/en-fineweb-edu/part-00000`
and `train/ind-hi-fw2/part-00000`, streamed by `stream_v1.py` with Team 1's stages (cleaner v1.3, MinHash on, shards
with no F2), plus its control (a third part, a byte copy of the first, so there is something to drop).

## Result

| | Rehearsal (2 parts) | Control (3 parts) |
|---|---|---|
| Lanes, from the queue | web: en-fineweb-edu; indic-hi: ind-hi-fw2 | web: both en-fineweb-edu parts; indic-hi: ind-hi-fw2 |
| Documents in | 195 (web 99, indic-hi 96) | 294 (web 198, indic-hi 96) |
| `global_dedup.py`, committed config | 0 dropped | 99 dropped (H1) |
| `global_dedup_sharded.py`, this PR's config | 0 dropped, complete, every invariant true | 99 dropped (H1, all in web), complete, every invariant true |
| The two `drop_list.csv` | byte-identical, sha256 `11360cc5…` (header only, as on 4 Dec) | byte-identical, 99 rows, sha256 `073a4833…` |
| `reconcile_drop_list.py` check, then `--stamp` (R2b's list) | ok, ok: 2 parts "named now" | ok, ok: 3 parts "named now", 99 rows |
| `verify_shards.py` strict (no `--allow-no-header-sha`) | 0 problems in both shard folders | 0 problems in all three |
| R2b's summary | `same_as_single_machine_path` true, 0 unresolved text/code pairs, 1 bucket | the same; 99 exact groups |

Wall time of the script: 48 s for both stores. R2b itself: 3.7 s and 3.8 s (one worker; `global_dedup.py` 1.8 s and
1.8 s); peak memory of each job about 66 MB. A store this small exercises every step and every check, not the sizes:
the per-lane RAM, disk and time for the first 1T are estimates from the sizes measured on the full sample, not measured at scale (`r2_scale_plan.md` section 5,
`first_1t_sizing.py`).

The equivalence with more than one lane, cross-lane exact copies, near copies kept across lanes, star buckets, 21x6,
other bucket counts and workers, resume and refusals are in `tests/test_global_dedup_sharded.py` (9 tests).

## What was run

`run_r2b_rehearsal.sh <log dir>`, from the repository root, after `run_all.sh`'s steps 01 to 05 (the raw parts, the
inventory and the run of record's clean). For each store: `make_queue.py`, then the lanes added to the queue
(`*_02_lanes.txt`), `stream_v1.py run` with the 4 Dec stages, the store synced to the folder the configs read,
`global_dedup.py` (committed config), `global_dedup_sharded.py` (`jobs/2026-12-05-r2b-global-dedup-sharded/`), `cmp` of
the two drop lists, the reconcile (check, then `--stamp`, with R2b's list), `verify_shards.py` on every shard folder.
`logs/` has every step's output (`<store>_<step>.log`) and, per store, both summaries, R2b's drop list and the two
reconcile reports. Hashes and IDs only, no text.

## Differences from 4 Dec's run, and why

- **The lanes.** The script adds each queue entry's `"lane"` before streaming (`add_lanes`); nothing else in the queue
  changes. The run logged here added the lanes by hand (web, indic-hi, no caps). Since #1406 and #1471, `add_lanes`
  copies each pack's lane and `lane_cap_b` from #1406's caps table, as `make-queue --lanes` does, because the R2b
  configs now check the queue against that table (`lanes_file`); a rerun gives the same lanes, with caps 220 and 12.4.
- **The raw parts.** Rebuilt on this machine from the week-1 pack files (`make_raw.py`, 100 rows a split of each of the
  38 packs), which are not the files 4 Dec's run used: the raw sha256 differ from the committed `inputs/`, so the run of
  record's clean ran with this inventory's sha256 (the committed `run_clean.json` with only `manifest_sha256` changed),
  and the parts hold 99 and 96 documents (4 Dec: 100 and 88). The cleaner, its config and the stages are the committed
  ones.
- **Environment.** A Linux VM, CPU (4 cores), Python 3.12.16, numpy 2.4.3, pyarrow 23.0.1, the pinned scipy, pandas,
  pygments, tokenizers and the cleaner's requirements (`spec_v1/requirements.txt`). torch cannot be installed in this VM
  (no route to its wheels): `teams/06-performance/dataio/loader.py` imports it for its Loader class only, while
  `open_shard`, which the shard writer and `verify_shards.py` use, is numpy; a placeholder `torch` module let it import.
  The shards and their checks do not touch torch.
- **Commit.** The stream's done markers pin a local commit of main `7d41aa45` plus this PR's files (`00_env.txt`).

## Tests

`tests.txt`: `python3 -B -m pytest teams/01-data-a/dedup/tests teams/01-data-a/pipeline/tests/test_clean_job_minhash.py -q`
on the same tree: 458 passed, 6 skipped.
