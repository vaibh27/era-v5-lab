# R2b: the global drop list of a streamed run, sharded (TSAI, 5 Dec)

TSAI's go-ahead of 5 Dec: "go ahead with R2b now (the sharded global step, same drop list, the same reconcile and
stamp). Scope: near-duplicate removal within each lane (web, code, math, science, and each Indic language), sharded by
signature bucket, plus one cross-lane exact-hash pass. Write it so it takes the lane list and caps from the queue. Test
it first on the two-part rehearsal store."

| File | What |
|---|---|
| `global_dedup_sharded.json` | the config for the streamed run corpus-v1-stream-v13: the committed `global_dedup.json`'s store, queue, splits, bands, pack order and licence map, with R2b's `buckets`, `parts_per_job` and `workers` |
| `global_dedup_sharded_control.json` | the same for the rehearsal's control store (a byte copy of a part): only `store`, `queue` and `out` differ |

    python -I teams/01-data-a/dedup/global_dedup_sharded.py --config teams/01-data-a/jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json
    python -I teams/01-data-a/shards/reconcile_drop_list.py --parts out/corpus-v1-stream-v13-store/out \
        --drop-list out/pipeline/corpus-v1-stream-v13-global-dedup-sharded/drop_list.csv \
        --global-summary out/pipeline/corpus-v1-stream-v13-global-dedup-sharded/global_dedup_summary.json \
        --out out/pipeline/corpus-v1-stream-v13-global-dedup-sharded/reconcile.json --stamp

## The queue carries the lanes

Every queue entry needs `"lane"`; `"lane_cap_b"` (billions of tokens) is optional and the same for every entry of a
lane. The job refuses a queue without lanes, so a lane is never guessed. Lane names are free text: `web`, `code`, `math`,
`science`, `code-adjacent`, `indic-hi`, `indic-bn`, and so on; `expected_lanes` in the config pins the set.

`stream_v1.py make-queue --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv` (#1471) copies each pack's lane and
`lane_cap_b` from #1406's approved caps table into the queue. Both configs set `lanes_file` to the same table, so R2b
refuses a queued pack that is not in it or is in another lane there, a lane it does not list (a one-lane `indic`, say)
and a cap that differs from the table's (a queue made from an older table). A queue may hold only some of the table's
25 lanes (17 have packs queued today; 8 Indic lanes have cap 0). If restricted rows later get a cap of their own in a
lane, the table itself is refused (two caps for one lane) until the lane has one cap.

## Settings

- `buckets` (0: one per 20 M documents): each step-1 to step-3 job holds about one bucket. At the first 1T's 422 M
  documents that is 22 buckets and at most about 2 GB a job (`r2_scale_plan.md` section 5).
- `workers`: jobs run at once. The last step (dedup.py over the documents in pairs) runs once, in the main process.
- `bands` 21, `rows_per_band` 6 (TSAI, 5 Dec): the Linux full-sample run (#1487) gives the same drop list as 32 x 4
  with 14x fewer candidates. The rehearsal log (`jobs/logs/2026-12-05-r2b-rehearsal/`) ran at 32 x 4; the equivalence
  tests cover 21 x 6.
- `keep_work` false: step 2's key files are deleted band by band once their pairs are out.

## Scope and what it leaves out

Near duplicates are found within each lane only; a near copy in another lane stays (`not_applied` in the summary says
so). Exact copies are found across every lane, once. H3 is not applied (TSAI, 4 Dec), as in `global_dedup.py`.
