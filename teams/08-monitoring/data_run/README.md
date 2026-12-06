# Data-run events on the dashboard (TSAI closure item 2)

TSAI's closure list for 08 (4 Dec): "Data-run events on the dashboard: parts claimed, done and failed, bytes in, tokens
out. Show it with a dry run."

The data run is Team 02's streaming pipeline, `teams/02-data-b/pipeline/stream_v1.py`. It keeps, per part of its
queue, a claim (`claims/<part>.json`), a state file (`state/<part>.json`: status, attempt, started, downloaded,
updated) and, when the part is finished, a done marker (`done/<part>.json`, with `counts.tokens` and `counts.docs`), in
its store (a local folder or `s3://`). It writes no event lines of its own, so these files are the events.

- `load_data_run.py` reads those files for every part of the queue, through stream_v1's own `open_store`, and writes
  one row per part to the ClickHouse table `data_run_parts` (`data_run_parts.sql`). Run it again at any time, for
  example every minute during the run: each load replaces the part's row (ReplacingMergeTree), so the dashboard
  shows the latest state. `--dry-run` prints the totals and loads nothing.
- `../grafana/data_run_v1.json`: a private dashboard (uid `era-v5-data-run-v1`) with parts in queue, claimed, done
  and failed, bytes in and tokens out (stat tiles), parts claimed / done / failed over time and bytes in / tokens out
  over time (cumulative), failed parts with their attempt ("failed twice" in red), a per-worker table and the parts in
  progress. Nothing goes on the public dashboard.

| Field | From |
|---|---|
| status | `done` with a done marker; `failed` when the state says failed and there is no done marker; `in_progress` when claimed (downloading, downloaded, processed, uploaded); `waiting` with no state file |
| claimed at | state `started` (the start of the latest attempt, written right after the claim) |
| bytes in | the part's raw bytes from the queue, once its download finished (state `downloaded`, or done) |
| tokens out | done marker `counts.tokens` (the shard manifests' token counts) |
| failed at, attempt | state `updated` and `attempt` (stream_v1 adds 1 per try, across runs) |
| worker | the claim's stream_v1 worker id |

No host, path, URL or error text is stored: a worker is stream_v1's worker id, and a failure keeps only its attempt
(the error is in the worker's log). A part that failed at attempt 2 or later is also the R1 alarm `data_part_failed`
(`../alarms/r1_rules.py`, #1417), and a worker that goes quiet is `worker_no_event`; the dashboard shows the same parts.

## Run

```bash
python -I teams/08-monitoring/data_run/load_data_run.py --run-id <run id> --queue <queue.jsonl> --store <store> [--dry-run]
python -m pytest teams/08-monitoring/data_run -q      # the ClickHouse panel test needs 127.0.0.1:8123, otherwise it skips
```

## Dry run (sample-1pct, 5 Dec)

TSAI's sample-1pct zip (sha256 `59fa869f…`, checked), run with stream_v1 as `stream_v1.md` gives, one queue per
worker class. Two copies of shared parts with a wrong sha256 were added to the shared queue to show failures (run twice,
so each failed twice), and one more part was left unrun (waiting).

```
$ stream_v1.py make-queue / run ... (shared: 59 parts, tsai-only: 21 parts)
done 59, failed 0, skipped (already done) 0, claimed by another worker 0
done 21, failed 0, skipped (already done) 0, claimed by another worker 0
$ stream_v1.py run ... --part-retries 0 --download-attempts 1     (twice, with fault-test-0 and fault-test-1 added)
done 0, failed 2, skipped (already done) 59, claimed by another worker 0

$ python -I teams/08-monitoring/data_run/load_data_run.py --run-id datarun-sample1pct --queue queue-shared.jsonl --store store/corpus/shared
datarun-sample1pct: 62 parts: claimed 61 (in progress 0), done 59, failed 2 (at attempt 2 or later: 2), waiting 1; bytes in 18,095,381; tokens out 4,470,255
loaded 62 rows into data_run_parts
$ python -I teams/08-monitoring/data_run/load_data_run.py --run-id datarun-sample1pct --queue queue-tsai-only.jsonl --store store/corpus/private
datarun-sample1pct: 21 parts: claimed 21 (in progress 0), done 21, failed 0 (at attempt 2 or later: 0), waiting 0; bytes in 23,510,084; tokens out 5,852,097
loaded 21 rows into data_run_parts
```

The dashboard's panels on that load (each query run on ClickHouse):

| Panel | Value |
|---|---|
| Parts in queue / claimed / done / failed | 83 / 82 / 80 / 2 |
| Bytes in | 41,605,465 |
| Tokens out | 10,322,352 (the same as stream_v1.md's rehearsal: "10,322,352 tokens checked") |
| Failed parts | fault-test-0 and fault-test-1, attempt 2, failed twice: yes |
| Per worker | one worker: 59 done, 2 failed; the other: 21 done; 1 part not claimed |

`r1_rules.py --parts store/corpus/shared/state --once --no-notify` on the same store pages `data_part_failed` for the
same two parts.
