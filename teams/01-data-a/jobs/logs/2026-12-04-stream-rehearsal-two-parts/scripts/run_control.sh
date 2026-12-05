#!/usr/bin/env bash
# Known-duplicate control of the two-part stream rehearsal: the rehearsal's two raw parts plus a byte copy of
# train/en-fineweb-edu/part-00000 named train/en-fineweb-edu/part-00001, streamed (--worker-class shared) into a shared
# store of their own and synced down, then global_dedup.py, the reconcile (check, then --stamp), verify_shards.py on every
# shard folder (no --allow-no-header-sha), and check_control.py on the expected result. Needs run_all.sh's run of record
# and raw parts under out/.
#
#   bash teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts/scripts/run_control.sh <log dir>
set -euo pipefail
LOG=${1:?usage: run_control.sh <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
cd "$(git rev-parse --show-toplevel)"
L=teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts
RAW=out/corpus-v1-stream-v13-raw
CRAW=out/corpus-v1-stream-v13-control-raw
B=out/corpus-v1-stream-v13-inputs
SS=out/corpus/shared/corpus-v1-stream-v13-control
S=out/corpus-v1-stream-v13-control-store
G=out/pipeline/corpus-v1-stream-v13-control-global-dedup
TOK=(--tokenizer teams/03-tokenizer/release/tokenizer.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
     --vocab-size 131072 --eos-id 130822 --special-start 130725)
for d in out/pipeline/corpus-v1-stream-v13-clean "$RAW" "$B/pack_metadata.json"; do
    if [ ! -e "$d" ]; then echo "run_control: $d is missing; run run_all.sh first" >&2; exit 1; fi
done
for d in "$LOG" "$CRAW" out/corpus-v1-stream-v13-control-claims "$SS" "$S" out/corpus-v1-stream-v13-control-stream \
         out/corpus-v1-stream-v13-control-clean-kept "$G"; do
    if [ -e "$d" ]; then echo "run_control: $d exists; move it aside first" >&2; exit 1; fi
done
mkdir -p "$LOG"
T0=$(date +%s)
echo "git $(git rev-parse HEAD)" | tee "$LOG/c00_env.txt"
step() { local name=$1; shift; echo "== $name"; /usr/bin/time -p "$@" 2>&1 | tee "$LOG/$name.log"; }

echo "== c01_raw"
{ for p in train/en-fineweb-edu/part-00000.parquet train/ind-hi-fw2/part-00000.parquet; do
      mkdir -p "$CRAW/$(dirname "$p")"; cp "$RAW/$p" "$CRAW/$p"; done
  cp "$RAW/train/en-fineweb-edu/part-00000.parquet" "$CRAW/train/en-fineweb-edu/part-00001.parquet"
  (cd "$CRAW" && find . -name '*.parquet' | sort | xargs shasum -a 256); } | tee "$LOG/c01_raw.txt"
diff teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13-global-dedup/global_dedup.json "$L/control/global_dedup_control.json" \
    > "$LOG/c01_config_diff.txt" || true
step c02_make_queue python3 -I "$L/scripts/make_queue.py" --raw "$CRAW" --claims out/corpus-v1-stream-v13-control-claims \
    --out "$SS/queue.jsonl" --worker-class shared \
    train/en-fineweb-edu/part-00000.parquet train/ind-hi-fw2/part-00000.parquet train/en-fineweb-edu/part-00001.parquet
step c03_stream python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue "$SS/queue.jsonl" --stages "$L/control/stages_control.json" \
    --store "$SS" --worker-class shared --work out/corpus-v1-stream-v13-control-stream/w1 --idle-shutdown 0 --poll 0
echo "== c03_sync"
{ mkdir -p "$S" && cp -R "$SS"/. "$S"/ && diff -r "$SS" "$S" && echo "$S: a byte copy of the stream's store $SS"; } | tee "$LOG/c03_sync.txt"
find "$S" -type f | sort > "$LOG/c03_store_files.txt"
step c04_global_dedup python3 -I teams/01-data-a/dedup/global_dedup.py --config "$L/control/global_dedup_control.json"
# From here each step's exit is logged and the run goes on, so a refusal is recorded and every later check still runs.
status=0
soft() { local name=$1; shift; set +e; step "$name" "$@"; local rc=${PIPESTATUS[0]}; set -e
         echo "exit $rc" | tee -a "$LOG/$name.log"; [ "$rc" -eq 0 ] || status=1; }
soft c05_reconcile_check python3 -I teams/01-data-a/shards/reconcile_drop_list.py --parts "$S/out" --drop-list "$G/drop_list.csv" \
    --global-summary "$G/global_dedup_summary.json" --out "$G/reconcile_check.json"
soft c06_reconcile_stamp python3 -I teams/01-data-a/shards/reconcile_drop_list.py --parts "$S/out" --drop-list "$G/drop_list.csv" \
    --global-summary "$G/global_dedup_summary.json" --out "$G/reconcile.json" --stamp
for d in "$S"/out/*/; do
    pid=$(basename "$d")
    soft "c07_verify_shards_$pid" python3 -I teams/01-data-a/shards/verify_shards.py --out "$S/out/$pid" \
        --final "out/corpus-v1-stream-v13-control-clean-kept/$pid" "${TOK[@]}" --pack-table "$B/pack_metadata.json"
done
soft c08_check_control python3 -I "$L/scripts/check_control.py" "$G" "$S"
echo "control end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/c09_wall.txt"
cp "$G/global_dedup_summary.json" "$G/drop_list.csv" "$LOG/"
for f in reconcile_check.json reconcile.json; do [ -e "$G/$f" ] && cp "$G/$f" "$LOG/"; done
for d in "$S"/out/*/; do
    pid=$(basename "$d"); mkdir -p "$LOG/store/$pid"
    cp "$d/shards_summary.json" "$d"/*-[0-9][0-9][0-9][0-9][0-9][0-9].json "$LOG/store/$pid/"
    find "$d/parts" -name '*.parquet.json' -exec cp {} "$LOG/store/$pid/" \;
done
echo "run_control: done, exit $status"
exit $status
