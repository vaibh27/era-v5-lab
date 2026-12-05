# Global dedup config for the streamed run corpus-v1-stream-v13 (R2 over R7)

`global_dedup.json` is the cross-part step's config for the run of record of #1382 (cleaner v1.3 `5136c82d…`, MinHash
on). Copy it into the run of record as `cfg/global_dedup.json`, next to `cfg/clean.json` and `pipeline_manifest.json`.

When every queued part is done:

```bash
# 1. the store, synced down: out/<part id>/ (shards, parts/, minhash/) and done/<part id>.json
#    to out/corpus-v1-stream-v13-store/, and the stream's queue.jsonl next to it
# 2. one drop list over every streamed part
python -I teams/01-data-a/dedup/global_dedup.py --config <run>/cfg/global_dedup.json
# 3. name it in every part manifest (R7)
python -I teams/01-data-a/shards/reconcile_drop_list.py --parts out/corpus-v1-stream-v13-store/out \
    --drop-list out/pipeline/corpus-v1-stream-v13-global-dedup/drop_list.csv \
    --global-summary out/pipeline/corpus-v1-stream-v13-global-dedup/global_dedup_summary.json --out reconcile.json --stamp
```

The job refuses a queued part that is not done or has no part manifest, an upload the queue does not list, a part name in
two uploads, and signature files that are not the ones the part manifest records.

Settings: 32 x 4 bands until the full-sample run on Linux confirms 21 x 6 (`dedup/r2_scale_plan.md`); `inputs` empty,
because the cleaned parts are deleted after upload (rule 2 is decided from the signature files' has-url bytes, the same as
from the url column; only the rare text/code pairs stay unresolved, and the summary says so); `pack_order` and
`licence_usable` as `dedup/global_dedup.json`, for all 38 packs cleaner v1.3 accepts, and no other pack is usable.

**Not applied in this run: H3.** The drop list covers H1 (exact) and H2 (near) duplicates only (TSAI's decision of
4 Dec). So corpus-v1's hi-en removal (rule 0: a train `ind-hi-fw2` or `en-fineweb-edu` document that translates a
held-out one, #860) is not applied: such documents stay in the corpus. H3 needs text and the LaBSE encoder, and this job
reads only signature files. `h3.py` is unchanged and is not run. The summary records it (`not_applied`).
