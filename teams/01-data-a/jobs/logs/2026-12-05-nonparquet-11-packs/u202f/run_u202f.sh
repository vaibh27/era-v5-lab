#!/usr/bin/env bash
# Cleaner v1.4 with its cards (U+202F to a plain space on the English, math and science packs) against cleaner v1.3 on every
# document of tokenizer sample v0. Main's clean_job.py runs v1.4 with the settings of the v1.3 run that compare_v13_v14.sh made
# (out/np11-cfg/clean_v13.json, output out/np11-v13/clean), apart from the cleaner, its pin and the output folder; then
# compare_u202f.py compares the two outputs.
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/u202f/run_u202f.sh <log dir>
#
# Run from anywhere in the repository after compare_v13_v14.sh. It stops if one of its folders exists, or if the v1.3 config is
# not the one its run used (config_sha256 in its job_summary.json).
set -euo pipefail
LOG=${1:?usage: run_u202f.sh <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$(git rev-parse --show-toplevel)"
V13_CFG=out/np11-cfg/clean_v13.json
V13_OUT=out/np11-v13/clean
CFG=out/np11-cfg-u202f
OUT=out/np11-v14-u202f
for d in "$V13_CFG" "$V13_OUT/job_summary.json"; do
    if [ ! -e "$d" ]; then echo "run_u202f: $d is missing; run compare_v13_v14.sh first" >&2; exit 1; fi
done
for d in "$LOG" "$CFG" "$OUT"; do
    if [ -e "$d" ]; then echo "run_u202f: $d exists; move it aside first" >&2; exit 1; fi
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

echo "== 01_config"
python3 -I - "$V13_CFG" "$V13_OUT/job_summary.json" "$CFG/clean_v14.json" "$OUT/clean" <<'PY' | tee "$LOG/01_config.txt"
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

step 02_clean_v14 python3 -I teams/01-data-a/pipeline/clean_job.py --config "$CFG/clean_v14.json"
step 03_compare python3 -I "$HERE/compare_u202f.py" "$V13_OUT" "$OUT/clean" --out "$LOG/compare_u202f.json"
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/04_wall.txt"
