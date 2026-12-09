#!/usr/bin/env bash
# Cleaner v1.4 with DA-F1-007 narrowed (TSAI's option A, #1449) against cleaner v1.4 before it (the U+202F cards only), on
# every document of tokenizer sample v0, and the harm test of both v1.3 and v1.4 on the gold sets.
#   1. harm_v1_4.py: run_current_harm.py's loop on the sample packs, once with cleaner v1.3 and once with v1.4.
#   2. main's clean_job.py runs v1.4 with the settings of the v1.3 run that compare_v13_v14.sh made (out/np11-cfg/clean_v13.json),
#      apart from the cleaner, its pin and the output folder, as run_u202f.sh did.
#   3. compare_f1_007.py compares its output with run_u202f.sh's (out/np11-v14-u202f/clean, v1.4 before the narrowing).
#   4. count_look_alikes.py counts the addresses at test.com, domain.com and email.com in the sample packs and in sample v0's
#      input (the v1.3 run's input root), after the end-to-end wall time is taken.
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/f1_007/run_f1_007.sh <sample packs dir> <log dir>
#
# Run from anywhere in the repository after compare_v13_v14.sh and run_u202f.sh. It stops if one of its folders exists, or if
# the v1.3 config is not the one its run used (config_sha256 in its job_summary.json).
set -euo pipefail
PACKS=$(realpath "${1:?usage: run_f1_007.sh <sample packs dir> <log dir>}")
LOG=${2:?usage: run_f1_007.sh <sample packs dir> <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$(git rev-parse --show-toplevel)"
V13_CFG=out/np11-cfg/clean_v13.json
V13_OUT=out/np11-v13/clean
BEFORE=out/np11-v14-u202f/clean
CFG=out/np11-cfg-f1007
OUT=out/np11-v14-f1007
HARM=out/np11-f1007-harm
for d in "$V13_CFG" "$V13_OUT/job_summary.json" "$BEFORE/job_summary.json"; do
    if [ ! -e "$d" ]; then echo "run_f1_007: $d is missing; run compare_v13_v14.sh and run_u202f.sh first" >&2; exit 1; fi
done
for d in "$LOG" "$CFG" "$OUT" "$HARM"; do
    if [ -e "$d" ]; then echo "run_f1_007: $d exists; move it aside first" >&2; exit 1; fi
done
mkdir -p "$LOG" "$CFG"
T0=$(date +%s)
{
    echo "git $(git rev-parse HEAD)"
    git status --short | sed 's/^/  /'
    python3 -I -c 'import platform, pyarrow; print("python", platform.python_version(), "pyarrow", pyarrow.__version__)'
    shasum -a 256 teams/01-data-a/spec_v1_3/clean.py teams/01-data-a/spec_v1_4/clean.py "$V13_CFG"
} | tee "$LOG/00_env.txt"
step() { local name=$1; shift; echo "== $name"; /usr/bin/time -l "$@" 2>&1 | tee "$LOG/$name.log"; }

step 01_harm python3 -I "$HERE/harm_v1_4.py" --packs "$PACKS" --records "$HARM" --out "$LOG/harm_v1_4.json"

echo "== 02_config"
python3 -I - "$V13_CFG" "$V13_OUT/job_summary.json" "$CFG/clean_v14.json" "$OUT/clean" <<'PY' | tee "$LOG/02_config.txt"
import hashlib, json, sys
from pathlib import Path
v13_cfg, summary, dest, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
run = json.loads(summary.read_text(encoding="utf-8"))
assert hashlib.sha256(v13_cfg.read_bytes()).hexdigest() == run["config_sha256"], "the v1.3 config is not the one its run used"
clean = "teams/01-data-a/spec_v1_4/clean.py"
pin = hashlib.sha256(Path(clean).read_bytes()).hexdigest()
config = dict(json.loads(v13_cfg.read_text(encoding="utf-8")), clean=clean, clean_sha256=pin, output_root=output)
dest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
print("v1.3 run: cleaner", run["clean_sha256"][:12], "config", run["config_sha256"][:12], "manifest", run["manifest_sha256"][:12])
print("v1.4:", clean, pin[:12], "output", output)
PY

step 03_clean_v14 python3 -I teams/01-data-a/pipeline/clean_job.py --config "$CFG/clean_v14.json"
step 04_compare python3 -I "$HERE/compare_f1_007.py" "$BEFORE" "$OUT/clean" --out "$LOG/compare_f1_007.json"
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/05_wall.txt"
ROOT=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["input_root"])' "$V13_CFG")
step 06_look_alikes python3 -I "$HERE/count_look_alikes.py" sample="$PACKS" sample-v0="$ROOT" --out "$LOG/look_alikes.json"
