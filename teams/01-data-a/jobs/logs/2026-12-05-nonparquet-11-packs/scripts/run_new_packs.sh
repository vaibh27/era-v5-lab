#!/usr/bin/env bash
# The 11 non-parquet packs through Team 1's per-part stages, end to end from a cold start, with main's code unchanged:
#   1. the run of record corpus-v1-stream-v13 built as #1405 built it (run_of_record.sh steps 1, 2, 3 and 5), with
#      pipeline/clean.json's settings and cleaner v1.4 in place of v1.3 (pipeline/clean.json keeps v1.3 until the G1/G2
#      pin transition, #1502): its cfg/clean.json and pipeline_manifest.json are what the stages read;
#   2. one raw part per new pack (make_new_parts.py, from the first 64 KB of its source files) with its part-claim-v1 file;
#   3. for each part, the stages of teams/02-data-b/pipeline/stages_team1_template.json without F2 (the production run has
#      no F2 step, #1392): clean_job.py --claim, run_shards.py --no-f2 with the template's --first-shard and --max-shards
#      (block 0 of 64, #1422), then verify_shards.py --final without --allow-no-header-sha. run_shards.py and
#      verify_shards.py are given no --pack-table, as in the template, so both read shards/pack_table.json.
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>
#
# Run from anywhere in the repository; data goes under out/, logs into <log dir>; it stops if one of its folders exists.
set -euo pipefail
PACKS=$(realpath "${1:?usage: run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>}")
SAMPLES=$(realpath "${2:?usage: run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>}")
LOG=${3:?usage: run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
cd "$(git rev-parse --show-toplevel)"
J=teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13
F=teams/01-data-a/jobs/2026-11-19-first-training
L=teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs
B=out/corpus-v1-stream-v13-inputs
RUN=out/pipeline/corpus-v1-stream-v13-clean
NEW=out/np11-new
SET=out/np11-settings
V14_PIN=823460752b192dec84ad98cc1fc5afff66309edb8b7b230f1ab1e4ff86d34791
TOK=(--tokenizer teams/03-tokenizer/release/tokenizer.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
     --vocab-size 131072 --eos-id 130822 --special-start 130725)
for d in "$LOG" out/corpus-v1-stream-v13-raw "$B" "$RUN" "$NEW" "$SET"; do
    if [ -e "$d" ]; then echo "run_new_packs: $d exists; move it aside first" >&2; exit 1; fi
done
mkdir -p "$LOG"
T0=$(date +%s)
{
    echo "git $(git rev-parse HEAD)"
    git status --short | sed 's/^/  /'
    python3 -I -c 'import platform, numpy, pyarrow, tokenizers; print("python", platform.python_version(), "numpy", numpy.__version__, "pyarrow", pyarrow.__version__, "tokenizers", tokenizers.__version__)'
} | tee "$LOG/00_env.txt"
step() { local name=$1; shift; echo "== $name"; /usr/bin/time -l "$@" 2>&1 | tee "$LOG/$name.log"; }

step 01_make_raw python3 -I "$J/make_raw.py" "$PACKS" "$F/approved_inputs.json" out/corpus-v1-stream-v13-raw 100
step 02_build_inventory python3 -I "$F/build_inventory.py" --input-root out/corpus-v1-stream-v13-raw --out "$B"
echo "== 03_prepare_run"
set +e
/usr/bin/time -l python3 -I teams/01-data-a/pipeline/prepare_run.py --bundle "$B" --input-root out/corpus-v1-stream-v13-raw \
    --tokenizer teams/03-tokenizer/release/tokenizer.json --run-id corpus-v1-stream-v13 2>&1 | tee "$LOG/03_prepare_run.log"
echo "exit ${PIPESTATUS[0]}" | tee -a "$LOG/03_prepare_run.log"
set -e
echo "== 04_bundle"
{ for f in input_manifest expected_inventory; do cmp "$B/$f.json" "$J/inputs/$f.json" && echo "$f.json: byte-identical to the committed inputs/$f.json"; done
  if [ ! -e "$B/pack_metadata.json" ]; then cp "$J/inputs/pack_metadata.json" "$B/pack_metadata.json" && echo "pack_metadata.json: the committed inputs/ copy"; fi; } | tee "$LOG/04_bundle.txt"
echo "== 05_settings"
# The run of record's config with its clean stage reading pipeline/clean.json's settings with cleaner v1.4 in place of v1.3.
python3 -I - "$J/inputs/run_clean.json" "$SET" "$V14_PIN" <<'PY' | tee "$LOG/05_settings.txt"
import hashlib, json, sys
from pathlib import Path
run_clean, out, v14_pin = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
v14 = "teams/01-data-a/spec_v1_4/clean.py"
assert hashlib.sha256(Path(v14).read_bytes()).hexdigest() == v14_pin, v14
out.mkdir(parents=True)
settings = json.loads(Path("teams/01-data-a/pipeline/clean.json").read_text(encoding="utf-8"))
(out / "clean.json").write_text(json.dumps(dict(settings, clean=v14, clean_sha256=v14_pin), indent=2) + "\n", encoding="utf-8")
config = json.loads(run_clean.read_text(encoding="utf-8"))
config["stages"]["clean"]["settings"] = str(out / "clean.json")
(out / "run_clean.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
print("settings: pipeline/clean.json with clean", v14, "clean_sha256", v14_pin[:12], "->", out / "clean.json")
print("config: ", run_clean, "with stages.clean.settings ->", out / "run_clean.json")
PY
step 05_run_pipeline python3 -I teams/01-data-a/pipeline/run_pipeline.py --config "$SET/run_clean.json"
{ grep -E '"clean"|"clean_sha256"' "$RUN/cfg/clean.json"; shasum -a 256 teams/01-data-a/spec_v1_4/clean.py; } | tee "$LOG/05_cleaner.txt"

step 06_make_new_parts python3 -I "$L/scripts/make_new_parts.py" "$SAMPLES" "$NEW"
# Each part runs its three stages in order; a part whose stage fails is recorded and the next part runs.
echo "part clean shards verify" > "$LOG/10_status.txt"
for d in "$NEW"/*/; do
    pid=$(basename "$d"); c=- s=- v=-
    if step "07_clean_$pid" python3 -I teams/01-data-a/pipeline/clean_job.py --config "$RUN/cfg/clean.json" \
        --claim "$d/in/claim.json" --input-root "$d/in" --out "$d/clean"; then c=0
        if step "08_shards_$pid" python3 -I teams/01-data-a/shards/run_shards.py --input "$d/clean" \
            --manifest "$RUN/pipeline_manifest.json" --no-f2 "${TOK[@]}" --dataset-version corpus-v1 --first-shard 0 \
            --max-shards 64 --out "$d/shards"; then s=0
            if step "09_verify_$pid" python3 -I teams/01-data-a/shards/verify_shards.py --out "$d/shards" --final "$d/clean" \
                "${TOK[@]}"; then v=0; else v=failed; fi
        else s=failed; fi
    else c=failed; fi
    echo "$pid $c $s $v" >> "$LOG/10_status.txt"
done
column -t "$LOG/10_status.txt"
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/11_wall.txt"
for d in "$NEW"/*/; do
    pid=$(basename "$d"); mkdir -p "$LOG/parts/$pid"
    for f in "$d/in/claim.json" "$d/clean/job_summary.json" "$d/shards/shards_summary.json" "$d/shards"/*-train-*.json; do
        if [ -f "$f" ]; then cp "$f" "$LOG/parts/$pid/"; fi
    done
done
echo "run_new_packs: done"
