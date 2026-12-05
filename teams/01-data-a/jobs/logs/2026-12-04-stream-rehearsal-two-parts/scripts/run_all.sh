#!/usr/bin/env bash
# TSAI closure item 3, end to end from a cold start, with main's code and configs unchanged (no F2 step):
#   1. the run of record corpus-v1-stream-v13, as run_of_record.sh makes it (its steps 1, 2, 3 and 5; 4, 6 and 7 write
#      into the job folder and are not run);
#   2. two raw parts of one worker class (shared) streamed by stream_v1.py --worker-class shared into a local shared store
#      (out/corpus/shared/corpus-v1-stream-v13: stream_v1.py needs /corpus/shared/ in a shared store's path), then
#      synced down to out/corpus-v1-stream-v13-store, the folder the committed global dedup config reads (stages.json);
#   3. global_dedup.py with the committed config, reconcile_drop_list.py (a check, then --stamp);
#   4. verify_shards.py on every shard folder of the store, without --allow-no-header-sha.
#
#   bash teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts/scripts/run_all.sh <week-1 packs dir> <log dir>
#
# Run from anywhere in the repository; it works from the repository root, writes data under out/ and logs into <log dir>,
# and stops before writing if one of its folders exists.
set -euo pipefail
PACKS=$(realpath "${1:?usage: run_all.sh <week-1 packs dir> <log dir>}")
LOG=${2:?usage: run_all.sh <week-1 packs dir> <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
cd "$(git rev-parse --show-toplevel)"
J=teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13
F=teams/01-data-a/jobs/2026-11-19-first-training
L=teams/01-data-a/jobs/logs/2026-12-04-stream-rehearsal-two-parts
B=out/corpus-v1-stream-v13-inputs
SS=out/corpus/shared/corpus-v1-stream-v13
S=out/corpus-v1-stream-v13-store
G=out/pipeline/corpus-v1-stream-v13-global-dedup
TOK=(--tokenizer teams/03-tokenizer/release/tokenizer.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
     --vocab-size 131072 --eos-id 130822 --special-start 130725)
for d in "$LOG" out/corpus-v1-stream-v13-raw "$B" out/pipeline/corpus-v1-stream-v13-clean out/corpus-v1-stream-v13-claims "$SS" "$S" \
         out/corpus-v1-stream-v13-stream out/corpus-v1-stream-v13-clean-kept "$G"; do
    if [ -e "$d" ]; then echo "run_all: $d exists; move it aside first" >&2; exit 1; fi
done
mkdir -p "$LOG"
T0=$(date +%s)
{
    echo "git $(git rev-parse HEAD)"
    python3 -I -c 'import platform, numpy, pyarrow, tokenizers; print("python", platform.python_version(), "numpy", numpy.__version__, "pyarrow", pyarrow.__version__, "tokenizers", tokenizers.__version__)'
} | tee "$LOG/00_env.txt"

step() { local name=$1; shift; echo "== $name"; /usr/bin/time -p "$@" 2>&1 | tee "$LOG/$name.log"; }

step 01_make_raw python3 -I "$J/make_raw.py" "$PACKS" "$F/approved_inputs.json" out/corpus-v1-stream-v13-raw 100
step 02_build_inventory python3 -I "$F/build_inventory.py" --input-root out/corpus-v1-stream-v13-raw --out "$B"
# prepare_run.py also checks the offline H3 model against the LaBSE pin; where that model is not the pinned one it refuses
# before writing pack_metadata.json. Its exit is logged, not fatal: the committed inputs/ copy is used (step 04).
echo "== 03_prepare_run"
set +e
/usr/bin/time -p python3 -I teams/01-data-a/pipeline/prepare_run.py --bundle "$B" --input-root out/corpus-v1-stream-v13-raw \
    --tokenizer teams/03-tokenizer/release/tokenizer.json --run-id corpus-v1-stream-v13 2>&1 | tee "$LOG/03_prepare_run.log"
echo "exit ${PIPESTATUS[0]}" | tee -a "$LOG/03_prepare_run.log"
set -e
echo "== 04_bundle"
{ for f in input_manifest expected_inventory; do cmp "$B/$f.json" "$J/inputs/$f.json"; echo "$f.json: byte-identical to the committed inputs/$f.json"; done
  if [ ! -e "$B/pack_metadata.json" ]; then cp "$J/inputs/pack_metadata.json" "$B/pack_metadata.json" && echo "pack_metadata.json: the committed inputs/ copy"; fi
  cmp "$B/pack_metadata.json" "$J/inputs/pack_metadata.json" && echo "pack_metadata.json: byte-identical to the committed inputs/pack_metadata.json"; } | tee "$LOG/04_bundle.txt"
step 05_run_pipeline python3 -I teams/01-data-a/pipeline/run_pipeline.py --config "$J/inputs/run_clean.json"
shasum -a 256 out/pipeline/corpus-v1-stream-v13-clean/cfg/clean.json "$J/run_of_record/cfg/clean.json" | tee "$LOG/05_clean_json_sha.txt"

step 06_make_queue python3 -I "$L/scripts/make_queue.py" --raw out/corpus-v1-stream-v13-raw --claims out/corpus-v1-stream-v13-claims \
    --out "$SS/queue.jsonl" --worker-class shared train/en-fineweb-edu/part-00000.parquet train/ind-hi-fw2/part-00000.parquet
step 07_stream python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue "$SS/queue.jsonl" --stages "$L/stages.json" \
    --store "$SS" --worker-class shared --work out/corpus-v1-stream-v13-stream/w1 --idle-shutdown 0 --poll 0
echo "== 07_sync"
{ mkdir -p "$S" && cp -R "$SS"/. "$S"/ && diff -r "$SS" "$S" && echo "$S: a byte copy of the stream's store $SS"; } | tee "$LOG/07_sync.txt"
find "$S" -type f | sort > "$LOG/07_store_files.txt"

step 08_global_dedup python3 -I teams/01-data-a/dedup/global_dedup.py \
    --config teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13-global-dedup/global_dedup.json
step 09_reconcile_check python3 -I teams/01-data-a/shards/reconcile_drop_list.py --parts "$S/out" --drop-list "$G/drop_list.csv" \
    --global-summary "$G/global_dedup_summary.json" --out "$G/reconcile_check.json"
step 10_reconcile_stamp python3 -I teams/01-data-a/shards/reconcile_drop_list.py --parts "$S/out" --drop-list "$G/drop_list.csv" \
    --global-summary "$G/global_dedup_summary.json" --out "$G/reconcile.json" --stamp
for d in "$S"/out/*/; do
    pid=$(basename "$d")
    step "11_verify_shards_$pid" python3 -I teams/01-data-a/shards/verify_shards.py --out "$S/out/$pid" \
        --final "out/corpus-v1-stream-v13-clean-kept/$pid" "${TOK[@]}" --pack-table "$B/pack_metadata.json"
done
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/12_wall.txt"
cp "$G/global_dedup_summary.json" "$G/reconcile_check.json" "$G/reconcile.json" "$G/drop_list.csv" "$LOG/"
for d in "$S"/out/*/; do
    pid=$(basename "$d"); mkdir -p "$LOG/store/$pid"
    cp "$d/shards_summary.json" "$d"/*-[0-9][0-9][0-9][0-9][0-9][0-9].json "$LOG/store/$pid/"
    find "$d/parts" -name '*.parquet.json' -exec cp {} "$LOG/store/$pid/" \;
done
echo "run_all: done"
