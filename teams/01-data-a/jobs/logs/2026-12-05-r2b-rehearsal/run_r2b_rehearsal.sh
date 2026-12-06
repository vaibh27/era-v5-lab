#!/usr/bin/env bash
# R2b on the two-part rehearsal store and on its control (TSAI, 5 Dec: "Test it first on the two-part rehearsal store").
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-r2b-rehearsal/run_r2b_rehearsal.sh <log dir>
#
# Needs the run of record and the raw parts of the two-part rehearsal (jobs/logs/2026-12-04-stream-rehearsal-two-parts,
# run_all.sh steps 01 to 05: out/corpus-v1-stream-v13-raw, out/corpus-v1-stream-v13-inputs, out/pipeline/
# corpus-v1-stream-v13-clean). For each store it builds the stream exactly as that folder does (make_queue.py, then
# stream_v1.py with its stages), with one change: every queue entry carries its lane ("web" for en-fineweb-edu,
# "indic-hi" for ind-hi-fw2), because R2b takes the lanes from the queue. Then, on the synced store: global_dedup.py
# (the committed config) and global_dedup_sharded.py (this PR's config), the two drop lists compared byte for byte,
# reconcile_drop_list.py (check, then --stamp) with R2b's drop list, and verify_shards.py strict on every shard folder.
set -euo pipefail
LOG=${1:?usage: run_r2b_rehearsal.sh <log dir>}
mkdir -p "$LOG"; LOG=$(realpath "$LOG")
cd "$(git rev-parse --show-toplevel)"
L=teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts
J=teams/01-data-a/jobs/2026-12-05-r2b-global-dedup-sharded
RAW=out/corpus-v1-stream-v13-raw
B=out/corpus-v1-stream-v13-inputs
TOK=(--tokenizer teams/03-tokenizer/release/tokenizer.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
     --vocab-size 131072 --eos-id 130822 --special-start 130725)
for d in "$RAW" "$B/pack_metadata.json" out/pipeline/corpus-v1-stream-v13-clean; do
    [ -e "$d" ] || { echo "run_r2b_rehearsal: $d is missing; run run_all.sh steps 01 to 05 first" >&2; exit 1; }
done
{ echo "git $(git rev-parse HEAD)"
  python3 -I -c 'import platform, numpy, pyarrow; print("python", platform.python_version(), "numpy", numpy.__version__, "pyarrow", pyarrow.__version__)'
  echo "cpus $(nproc 2>/dev/null || sysctl -n hw.ncpu)"; } | tee "$LOG/00_env.txt"
add_lanes() {   # every queue entry gets its pack's lane and lane_cap_b from #1406's caps table, as make-queue --lanes
    # (#1471) writes them; R2b checks both against the same table (lanes_file). Nothing else changes
    python3 -I - "$1" <<'EOF'
import csv, json, sys
rows = {r["pack_id"]: r for r in csv.DictReader(open("teams/02-data-b/supply/source_list_v1_caps_1t.csv", newline="",
                                                      encoding="utf-8"))}
p = sys.argv[1]
es = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
for e in es:
    r = rows[e["part"].split("--")[0]]
    e["lane"] = r["lane"]
    if r["lane_cap_b"].strip():
        e["lane_cap_b"] = float(r["lane_cap_b"])
open(p, "w", encoding="utf-8").write("".join(json.dumps(e) + "\n" for e in es))
print("\n".join(f"{e['part']}: lane {e['lane']}, lane_cap_b {e.get('lane_cap_b')}" for e in es))
EOF
}
timed() { local name=$1; shift; echo "== $name"; /usr/bin/time -p "$@" > "$LOG/$name.log" 2>&1; local rc=$?; tail -3 "$LOG/$name.log"; return $rc; }

run_store() {   # <name> <stages.json> <global_dedup config> <R2b config> <raw root> <part>...
    local name=$1 stages=$2 gdc=$3 gsc=$4 raw=$5; shift 5
    local SS=out/corpus/shared/r2b-$name S G GS
    S=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["store"])' "$gsc")
    G=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["out"])' "$gdc")
    GS=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["out"])' "$gsc")
    local KEPT=$(python3 -I -c 'import json,sys; print([c for c in json.load(open(sys.argv[1]))["stages"][2]["cmd"]][-1].rsplit("/", 1)[0])' "$stages")
    for d in "$SS" "$S" "$G" "$GS" "out/r2b-$name-claims" "out/r2b-$name-stream" "$KEPT"; do
        [ -e "$d" ] && { echo "run_r2b_rehearsal: $d exists; move it aside first" >&2; exit 1; }
    done
    timed "${name}_01_make_queue" python3 -I "$L/scripts/make_queue.py" --raw "$raw" --claims "out/r2b-$name-claims" \
        --out "$SS/queue.jsonl" --worker-class shared "$@"
    add_lanes "$SS/queue.jsonl" | tee "$LOG/${name}_02_lanes.txt"
    timed "${name}_03_stream" python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue "$SS/queue.jsonl" --stages "$stages" \
        --store "$SS" --worker-class shared --work "out/r2b-$name-stream/w1" --idle-shutdown 0 --poll 0
    mkdir -p "$S" && cp -R "$SS"/. "$S"/ && diff -r "$SS" "$S" && echo "$S: a byte copy of $SS" | tee "$LOG/${name}_04_sync.txt"
    timed "${name}_05_global_dedup" python3 -I teams/01-data-a/dedup/global_dedup.py --config "$gdc"
    timed "${name}_06_global_dedup_sharded" python3 -I teams/01-data-a/dedup/global_dedup_sharded.py --config "$gsc"
    { cmp "$G/drop_list.csv" "$GS/drop_list.csv" && echo "drop_list.csv byte-identical: $(( $(wc -l < "$GS/drop_list.csv") - 1 )) rows, sha256 $(sha256sum "$GS/drop_list.csv" | cut -c1-64)"; } \
        | tee "$LOG/${name}_07_compare.txt"
    timed "${name}_08_reconcile_check" python3 -I teams/01-data-a/shards/reconcile_drop_list.py --parts "$S/out" \
        --drop-list "$GS/drop_list.csv" --global-summary "$GS/global_dedup_summary.json" --out "$GS/reconcile_check.json"
    timed "${name}_09_reconcile_stamp" python3 -I teams/01-data-a/shards/reconcile_drop_list.py --parts "$S/out" \
        --drop-list "$GS/drop_list.csv" --global-summary "$GS/global_dedup_summary.json" --out "$GS/reconcile.json" --stamp
    for d in "$S"/out/*/; do
        local pid; pid=$(basename "$d")
        timed "${name}_10_verify_shards_$pid" python3 -I teams/01-data-a/shards/verify_shards.py --out "$S/out/$pid" \
            --final "$KEPT/$pid" "${TOK[@]}" --pack-table "$B/pack_metadata.json"
    done
    mkdir -p "$LOG/$name"
    cp "$G/global_dedup_summary.json" "$LOG/$name/global_dedup_summary.json"
    cp "$GS/global_dedup_summary.json" "$LOG/$name/global_dedup_sharded_summary.json"
    cp "$GS/drop_list.csv" "$GS/reconcile_check.json" "$GS/reconcile.json" "$LOG/$name/"
}

T0=$(date +%s)
run_store rehearsal "$L/stages.json" \
    teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13-global-dedup/global_dedup.json "$J/global_dedup_sharded.json" \
    "$RAW" train/en-fineweb-edu/part-00000.parquet train/ind-hi-fw2/part-00000.parquet
CRAW=out/r2b-control-raw
[ -e "$CRAW" ] && { echo "run_r2b_rehearsal: $CRAW exists; move it aside first" >&2; exit 1; }
for p in train/en-fineweb-edu/part-00000.parquet train/ind-hi-fw2/part-00000.parquet; do
    mkdir -p "$CRAW/$(dirname "$p")"; cp "$RAW/$p" "$CRAW/$p"; done
cp "$RAW/train/en-fineweb-edu/part-00000.parquet" "$CRAW/train/en-fineweb-edu/part-00001.parquet"
run_store control "$L/control/stages_control.json" \
    "$L/control/global_dedup_control.json" "$J/global_dedup_sharded_control.json" \
    "$CRAW" train/en-fineweb-edu/part-00000.parquet train/ind-hi-fw2/part-00000.parquet train/en-fineweb-edu/part-00001.parquet
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/11_wall.txt"
echo "run_r2b_rehearsal: done"
