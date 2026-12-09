#!/usr/bin/env bash
# Main's cleaner v1.4 (spec_v1_4/clean.py 5589d8f4, #1557 and #1558) on the merge of main d5eb73a6 (commit 10): the harm test
# of v1.3 and v1.4 on the gold sets, and the full-sample clean job, timed, on every document of tokenizer sample v0.
#   1. f1_007/harm_v1_4.py: run_current_harm.py's loop on the sample packs, once with cleaner v1.3 and once with v1.4, with
#      main's harm engines (Team 1's harmtest/harm_test.py, and on Team 2's packs teams/02-data-b/tools/harm_test_indic.py
#      too); then each pack's results against run_c1.sh's (c1_repair/logs/harm_v1_4.json, v1.4 at 82346075).
#   2. main's clean_job.py runs v1.4 with the settings of the v1.3 run that compare_v13_v14.sh made (out/np11-cfg/clean_v13.json),
#      apart from the cleaner, its pin and the output folder, as run_c1.sh did.
#   3. the run against run_c1.sh's (out/np11-v14-c1/clean, 82346075): documents in and out, actions, wall and peak RSS, and
#      each part's output sha256 and actions.
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/v14_main/run_v14_main.sh <sample packs dir> <log dir>
#
# Run from anywhere in the repository after compare_v13_v14.sh and run_c1.sh. It stops if one of its folders exists, or if the
# v1.3 config is not the one its run used (config_sha256 in its job_summary.json).
set -euo pipefail
PACKS=$(realpath "${1:?usage: run_v14_main.sh <sample packs dir> <log dir>}")
LOG=${2:?usage: run_v14_main.sh <sample packs dir> <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$(git rev-parse --show-toplevel)"
V13_CFG=out/np11-cfg/clean_v13.json
V13_OUT=out/np11-v13/clean
C1_OUT=out/np11-v14-c1/clean
CFG=out/np11-cfg-v14-main
OUT=out/np11-v14-main
HARM=out/np11-v14-main-harm
for d in "$V13_CFG" "$V13_OUT/job_summary.json" "$C1_OUT/job_summary.json"; do
    if [ ! -e "$d" ]; then echo "run_v14_main: $d is missing; run compare_v13_v14.sh and run_c1.sh first" >&2; exit 1; fi
done
for d in "$LOG" "$CFG" "$OUT" "$HARM"; do
    if [ -e "$d" ]; then echo "run_v14_main: $d exists; move it aside first" >&2; exit 1; fi
done
mkdir -p "$LOG" "$CFG"
T0=$(date +%s)
{
    echo "git $(git rev-parse HEAD)"
    git status --short | sed 's/^/  /'
    python3 -I -c 'import platform, pyarrow; print("python", platform.python_version(), "pyarrow", pyarrow.__version__)'
    shasum -a 256 teams/01-data-a/spec_v1_3/clean.py teams/01-data-a/spec_v1_4/clean.py teams/01-data-a/harmtest/harm_test.py \
        teams/02-data-b/tools/harm_test_indic.py "$V13_CFG"
} | tee "$LOG/00_env.txt"
step() { local name=$1; shift; echo "== $name"; /usr/bin/time -l "$@" 2>&1 | tee "$LOG/$name.log"; }

step 01_harm python3 -I "$HERE/../f1_007/harm_v1_4.py" --packs "$PACKS" --records "$HARM" --out "$LOG/harm_v1_4.json"
echo "== 01_harm_against_c1"
python3 -I - "$HERE/../c1_repair/logs/harm_v1_4.json" "$LOG/harm_v1_4.json" <<'PY' | tee "$LOG/01_harm_against_c1.txt"
import json, sys
old, new = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
packs = sorted(set(old["packs"]) | set(new["packs"]))
for name, run in (("before:", old), ("now:", new)):
    print("cleaners", name, {t: c["sha256"][:8] for t, c in run["cleaners"].items()},
          "engines", run["data_a_harm_sha256"][:8], run["data_b_harm_sha256"][:8])
for tag in ("v1.3", "v1.4"):
    differ = [p for p in packs if old["packs"].get(p, {}).get(tag) != new["packs"].get(p, {}).get(tag)]
    print(len(packs), "packs;", tag, "results that differ:", differ or "none")
print("status now:", new["summary"]["status"])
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
echo "== 04_against_c1"
python3 -I - "$C1_OUT" "$OUT/clean" <<'PY' | tee "$LOG/04_against_c1.txt"
import json, sys
from pathlib import Path
runs = [json.loads((Path(p) / "job_summary.json").read_text(encoding="utf-8")) for p in sys.argv[1:]]
for name, run in zip(("run_c1.sh:", "this run:"), runs):
    print(name, "cleaner", run["clean_sha256"][:8], "runner", run["runner_sha256"][:8], "manifest", run["manifest_sha256"][:8],
          "workers", run["workers"], "in", run["input_rows"], "out", run["output_rows"], dict(sorted(run["actions"].items())),
          "errors", run["errors"], "parts", run["completed_parts"], "wall", round(run["wall_seconds"], 1), "s, peak RSS",
          round(run["peak_rss_mib"], 1), "MiB")
old, new = ({p["part"]: p for p in run["parts"]} for run in runs)
assert old.keys() == new.keys(), "the two runs have different parts"
differ = sorted(k for k in old if old[k]["output_sha256"] != new[k]["output_sha256"])
print(len(old) - len(differ), "of", len(old), "cleaned parts byte-identical; parts that differ:", len(differ))
for k in differ:
    print(" ", k, "actions before", dict(sorted(old[k]["actions"].items())), "now", dict(sorted(new[k]["actions"].items())))
PY
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/05_wall.txt"
