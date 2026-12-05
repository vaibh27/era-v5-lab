#!/usr/bin/env bash
# R7 run of record for cleaner v1.3 (corpus-v1-stream-v13), and one streamed test part through it.
#
#   PY=<python> bash teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13/run_of_record.sh <week-1 packs dir> <p1536 tokenizer.json>
#
# Run from anywhere in the repository; it works from the repository root. Data goes under out/ (prepare_run.py needs its
# bundle there, and the pipeline writes its run folders there); the configs the run is made from, and JSON copies of what
# it wrote, go into this job folder. It stops before writing anything if one of its folders already exists.
set -euo pipefail

PACKS=${1:?usage: run_of_record.sh <week-1 packs dir> <p1536 tokenizer.json>}
TOKENIZER=${2:?usage: run_of_record.sh <week-1 packs dir> <p1536 tokenizer.json>}
PACKS=$(realpath "$PACKS"); TOKENIZER=$(realpath "$TOKENIZER")
PY=${PY:-python}
cd "$(git rev-parse --show-toplevel)"

JOB=teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13
FIRST=teams/01-data-a/jobs/2026-11-19-first-training
RUN_ID=corpus-v1-stream-v13
RAW=out/$RUN_ID-raw
BUNDLE=out/$RUN_ID-inputs
RUN=out/pipeline/$RUN_ID-clean          # prepare_run.py's run_clean.json: run_id <run_id>-clean, "to": "clean"
WORK=out/$RUN_ID-stream/w1              # one streaming worker's folder
PART=train/code-go/part-00000.parquet   # the streamed test part

for d in "$RAW" "$BUNDLE" "$RUN" "$WORK" "$JOB/inputs" "$JOB/run_of_record" "$JOB/streamed_part"; do
    if [ -e "$d" ]; then echo "run_of_record: $d exists; move it aside first" >&2; exit 1; fi
done

echo "== 1. raw input (100 rows a split per approved pack)"
$PY -I "$JOB/make_raw.py" "$PACKS" "$FIRST/approved_inputs.json" "$RAW" 100

echo "== 2. input inventory"
$PY -I "$FIRST/build_inventory.py" --input-root "$RAW" --out "$BUNDLE"

echo "== 3. run configs (pipeline/prepare_run.py, from the current pipeline/clean.json)"
$PY -I teams/01-data-a/pipeline/prepare_run.py --bundle "$BUNDLE" --input-root "$RAW" --tokenizer "$TOKENIZER" --run-id "$RUN_ID"

echo "== 4. the bundle and the configs into $JOB/inputs"
mkdir -p "$JOB/inputs"
for f in input_manifest expected_inventory pack_metadata run run_clean run_production; do
    cp "$BUNDLE/$f.json" "$JOB/inputs/$f.json"
done

echo "== 5. the run of record: the clean stage, from $JOB/inputs/run_clean.json"
$PY -I teams/01-data-a/pipeline/run_pipeline.py --config "$JOB/inputs/run_clean.json"

echo "== 6. one streamed part ($PART), as a worker runs it: clean, F2, shards"
mkdir -p "$WORK/raw/$(dirname "$PART")"
cp "$RAW/$PART" "$WORK/raw/$PART"
$PY -I teams/01-data-a/pipeline/clean_job.py --config "$RUN/cfg/clean.json" --input-root "$WORK/raw" --out "$WORK/00-clean" --only "$PART"
$PY -I teams/01-data-a/pipeline/f2_part.py --inputs "$WORK/00-clean" --out "$WORK/01-f2"
read -r TOK_SHA VOCAB EOS SPECIAL DATASET TABLE < <($PY -I -c '
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))["stages"]["shards"]
print(s["tokenizer_sha256"], s["vocab_size"], s["eos_id"], s["special_start"], s["dataset_version"], s["pack_table"])' "$JOB/inputs/run.json")
$PY -I teams/01-data-a/shards/run_shards.py --input "$WORK/01-f2" --manifest "$RUN/pipeline_manifest.json" \
    --tokenizer "$TOKENIZER" --tokenizer-sha256 "$TOK_SHA" --vocab-size "$VOCAB" --eos-id "$EOS" --special-start "$SPECIAL" \
    --dataset-version "$DATASET" --pack-table "$TABLE" --out "$WORK/02-shards"

echo "== 7. JSON copies into $JOB (no Parquet, token or signature files)"
mkdir -p "$JOB/run_of_record/cfg" "$JOB/streamed_part/00-clean" "$JOB/streamed_part/01-f2" "$JOB/streamed_part/02-shards/parts/train/code-go"
cp "$RUN/cfg/clean.json" "$JOB/run_of_record/cfg/clean.json"
cp "$RUN/pipeline_manifest.json" "$JOB/run_of_record/pipeline_manifest.json"
cp "$RUN/clean/job_summary.json" "$JOB/run_of_record/clean_job_summary.json"
cp "$WORK/00-clean/job_summary.json" "$JOB/streamed_part/00-clean/job_summary.json"
cp "$WORK/01-f2/f2_summary.json" "$WORK/01-f2/$PART.f2.json" "$JOB/streamed_part/01-f2/"
cp "$WORK/02-shards/"*.json "$JOB/streamed_part/02-shards/"
cp "$WORK/02-shards/parts/$PART.json" "$JOB/streamed_part/02-shards/parts/train/code-go/"

echo "== the run of record: $RUN"
sha256sum "$RUN/cfg/clean.json" "$RUN/pipeline_manifest.json"
cmp "$RUN/cfg/clean.json" "$JOB/run_of_record/cfg/clean.json"
cmp "$RUN/pipeline_manifest.json" "$JOB/run_of_record/pipeline_manifest.json"
echo "run_of_record: done; the copies in $JOB are byte-identical to the run's files"
