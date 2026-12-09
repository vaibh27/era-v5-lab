#!/usr/bin/env bash
# Cleaner v1.4 with the C1 repair cards (DA-A3-003, DA-A3-004: #1463's C1RP, TSAI's option 1, protected) against cleaner v1.4
# before them (DA-F1-007 narrowed, clean.py f9c44091), on every document of tokenizer sample v0, and the harm test of v1.3 and
# v1.4 on the gold sets.
#   1. f1_007/harm_v1_4.py: run_current_harm.py's loop on the sample packs, once with cleaner v1.3 and once with v1.4; then
#      each pack's v1.4 result is compared with run_f1_007.sh's (f1_007/logs/harm_v1_4.json).
#   2. main's clean_job.py runs v1.4 with the settings of the v1.3 run that compare_v13_v14.sh made (out/np11-cfg/clean_v13.json),
#      apart from the cleaner, its pin and the output folder, as run_f1_007.sh did.
#   3. compare_c1.py compares its output with run_f1_007.sh's (out/np11-v14-f1007/clean), reading the input, the earlier
#      clean.py (from commit bc1e3301, where it is f9c44091) and #1463's c1_repair_option1.py.
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/c1_repair/run_c1.sh <sample packs dir> \
#       <#1463's c1_repair_option1.py> <log dir>
#
# Run from anywhere in the repository after compare_v13_v14.sh, run_u202f.sh and run_f1_007.sh. It stops if one of its folders
# exists, or if the v1.3 config is not the one its run used (config_sha256 in its job_summary.json).
set -euo pipefail
PACKS=$(realpath "${1:?usage: run_c1.sh <sample packs dir> <c1_repair_option1.py> <log dir>}")
C1RP=$(realpath "${2:?usage: run_c1.sh <sample packs dir> <c1_repair_option1.py> <log dir>}")
LOG=${3:?usage: run_c1.sh <sample packs dir> <c1_repair_option1.py> <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$(git rev-parse --show-toplevel)"
V13_CFG=out/np11-cfg/clean_v13.json
V13_OUT=out/np11-v13/clean
BEFORE=out/np11-v14-f1007/clean
BEFORE_COMMIT=bc1e3301
CFG=out/np11-cfg-c1
OUT=out/np11-v14-c1
HARM=out/np11-c1-harm
for d in "$V13_CFG" "$V13_OUT/job_summary.json" "$BEFORE/job_summary.json"; do
    if [ ! -e "$d" ]; then echo "run_c1: $d is missing; run compare_v13_v14.sh, run_u202f.sh and run_f1_007.sh first" >&2; exit 1; fi
done
for d in "$LOG" "$CFG" "$OUT" "$HARM"; do
    if [ -e "$d" ]; then echo "run_c1: $d exists; move it aside first" >&2; exit 1; fi
done
mkdir -p "$LOG" "$CFG"
git show "$BEFORE_COMMIT:teams/01-data-a/spec_v1_4/clean.py" > "$CFG/clean_before.py"
T0=$(date +%s)
{
    echo "git $(git rev-parse HEAD)"
    git status --short | sed 's/^/  /'
    python3 -I -c 'import platform, pyarrow; print("python", platform.python_version(), "pyarrow", pyarrow.__version__)'
    shasum -a 256 teams/01-data-a/spec_v1_3/clean.py teams/01-data-a/spec_v1_4/clean.py "$CFG/clean_before.py" "$V13_CFG"
    shasum -a 256 "$C1RP" "$(dirname "$C1RP")/candidate_rules.py" | sed 's|  .*/|  #1463: |'
} | tee "$LOG/00_env.txt"
step() { local name=$1; shift; echo "== $name"; /usr/bin/time -l "$@" 2>&1 | tee "$LOG/$name.log"; }

step 01_harm python3 -I "$HERE/../f1_007/harm_v1_4.py" --packs "$PACKS" --records "$HARM" --out "$LOG/harm_v1_4.json"
echo "== 01_harm_against_f1_007"
python3 -I - "$HERE/../f1_007/logs/harm_v1_4.json" "$LOG/harm_v1_4.json" <<'PY' | tee "$LOG/01_harm_against_f1_007.txt"
import json, sys
old, new = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
packs = sorted(set(old["packs"]) | set(new["packs"]))
v13 = [p for p in packs if old["packs"].get(p, {}).get("v1.3") != new["packs"].get(p, {}).get("v1.3")]
v14 = [p for p in packs if old["packs"].get(p, {}).get("v1.4") != new["packs"].get(p, {}).get("v1.4")]
print("cleaners before:", {t: c["sha256"][:8] for t, c in old["cleaners"].items()}, "now:", {t: c["sha256"][:8] for t, c in new["cleaners"].items()})
print(len(packs), "packs; v1.3 results that differ:", v13 or "none", "; v1.4 results that differ:", v14 or "none")
print("status now:", new["summary"]["status"])
sys.exit(1 if v13 or v14 else 0)
PY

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
ROOT=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["input_root"])' "$V13_CFG")
step 04_compare python3 -I -B "$HERE/compare_c1.py" "$BEFORE" "$OUT/clean" --input "$ROOT" --before-clean "$CFG/clean_before.py" \
    --c1rp "$C1RP" --out "$LOG/compare_c1.json"
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/05_wall.txt"
