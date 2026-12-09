#!/usr/bin/env bash
# Cleaner v1.4 against v1.3 on every document of tokenizer sample v0 (the 38 packs both cleaners know): the clean stage of
# the pipeline, main's clean_job.py unchanged, run twice on the same input manifest with the same settings
# (pipeline/clean.json) apart from the cleaner and its pin. Then every output file of the two runs is compared.
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/compare_v13_v14.sh <sample v0 dir> <log dir>
#
# <sample v0 dir> holds <pack>/Part_<k>/part-<n>.parquet (train) and <pack>/Heldout/part-<n>.parquet: the 86 parts of
# teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json. They are hard-linked into
# the layout build_inventory.py reads (out/np11-raw/<train|heldout>/<pack>/part-<n>.parquet); nothing is copied or changed.
# Run from anywhere in the repository; data goes under out/, logs into <log dir>; it stops if one of its folders exists.
set -euo pipefail
SAMPLE=$(realpath "${1:?usage: compare_v13_v14.sh <sample v0 dir> <log dir>}")
LOG=${2:?usage: compare_v13_v14.sh <sample v0 dir> <log dir>}
mkdir -p "$(dirname "$LOG")"; LOG=$(realpath "$(dirname "$LOG")")/$(basename "$LOG")
cd "$(git rev-parse --show-toplevel)"
RAW=out/np11-raw
IN=out/np11-inputs
CFG=out/np11-cfg
V13_PIN=5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a
V14_PIN=d6e8ee750d8394c2c3a3211a9b11ad34a62db57143f0d5ef5c01ded6451ab791
for d in "$LOG" "$RAW" "$IN" "$CFG" out/np11-v13 out/np11-v14; do
    if [ -e "$d" ]; then echo "compare_v13_v14: $d exists; move it aside first" >&2; exit 1; fi
done
mkdir -p "$LOG"
T0=$(date +%s)
{
    echo "git $(git rev-parse HEAD)"
    git status --short | sed 's/^/  /'
    python3 -I -c 'import platform, pyarrow; print("python", platform.python_version(), "pyarrow", pyarrow.__version__)'
} | tee "$LOG/00_env.txt"
step() { local name=$1; shift; echo "== $name"; /usr/bin/time -l "$@" 2>&1 | tee "$LOG/$name.log"; }

echo "== 01_link_raw"
for part in "$SAMPLE"/*/*/part-*.parquet; do
    pack=$(basename "$(dirname "$(dirname "$part")")"); dir=$(basename "$(dirname "$part")")
    case "$dir" in Part_*) split=train ;; Heldout) split=heldout ;; *) echo "unexpected folder $dir" >&2; exit 1 ;; esac
    mkdir -p "$RAW/$split/$pack"; ln "$part" "$RAW/$split/$pack/$(basename "$part")"
done
echo "train $(ls "$RAW"/train/*/*.parquet | wc -l | tr -d ' '), heldout $(ls "$RAW"/heldout/*/*.parquet | wc -l | tr -d ' ')" | tee "$LOG/01_link_raw.txt"

step 02_build_inventory python3 -I teams/01-data-a/jobs/2026-11-19-first-training/build_inventory.py --input-root "$RAW" --out "$IN"

echo "== 03_configs"
mkdir -p "$CFG"
python3 -I - "$IN/input_manifest.json" "$RAW" "$CFG" "$V13_PIN" "$V14_PIN" <<'PY' | tee "$LOG/03_configs.txt"
import hashlib, json, sys
from pathlib import Path
manifest, raw, cfg, v13_pin, v14_pin = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5]
settings = json.loads(Path("teams/01-data-a/pipeline/clean.json").read_text(encoding="utf-8"))
splits = [s["split"] for s in json.loads(manifest.read_text(encoding="utf-8"))["shards"]]
expected = {s: splits.count(s) for s in ("train", "heldout")}
for name, clean, pin in (("v13", "teams/01-data-a/spec_v1_3/clean.py", v13_pin), ("v14", "teams/01-data-a/spec_v1_4/clean.py", v14_pin)):
    assert hashlib.sha256(Path(clean).read_bytes()).hexdigest() == pin, (name, clean)
    c = dict(settings, clean=clean, clean_sha256=pin, input_root=raw, manifest=str(manifest),
             manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), expected_parts=expected,
             output_root=f"out/np11-{name}/clean")
    (cfg / f"clean_{name}.json").write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
    print(name, clean, pin[:12], "expected_parts", expected, "manifest", c["manifest_sha256"][:12])
PY

step 04_clean_v13 python3 -I teams/01-data-a/pipeline/clean_job.py --config "$CFG/clean_v13.json"
step 05_clean_v14 python3 -I teams/01-data-a/pipeline/clean_job.py --config "$CFG/clean_v14.json"

echo "== 06_compare"
{
    a=out/np11-v13/clean; b=out/np11-v14/clean
    (cd "$a" && find . -type f | sort) > "$LOG/06_files_v13.txt"
    (cd "$b" && find . -type f | sort) > "$LOG/06_files_v14.txt"
    echo "files: v13 $(wc -l < "$LOG/06_files_v13.txt" | tr -d ' '), v14 $(wc -l < "$LOG/06_files_v14.txt" | tr -d ' ')"
    if cmp -s "$LOG/06_files_v13.txt" "$LOG/06_files_v14.txt"; then echo "same file list: yes"; else echo "same file list: NO"; fi
    same=0; differ=0
    while read -r f; do
        if cmp -s "$a/$f" "$b/$f"; then same=$((same + 1)); else differ=$((differ + 1)); echo "differs: $f"; fi
    done < "$LOG/06_files_v13.txt"
    echo "byte-identical files: $same; files that differ: $differ"
} | tee "$LOG/06_compare.txt"
echo "end to end: $(( $(date +%s) - T0 )) s wall" | tee "$LOG/07_wall.txt"
