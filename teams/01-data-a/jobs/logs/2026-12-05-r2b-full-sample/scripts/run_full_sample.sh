#!/usr/bin/env bash
# R2b full-sample run on Linux (Kunal, 5 Dec; #1456/#1461): the sizes at scale that the sizing table estimates, and 21x6.
#
#   CLEANED=<cleaned sample v0 folder> [PY=<python>] [STORES="set-a set-b"] \
#     bash teams/01-data-a/jobs/logs/2026-12-05-r2b-full-sample/scripts/run_full_sample.sh
#
# Settings (environment, with defaults):
#   REPO     era-v5-lab checkout                             (the repository this script is in)
#   CLEANED  cleaned sample v0, with train/ and heldout/     (required: the doc-link copy; run here with train/ind-ta-sangraha-v added from v0-clean, 87 files)
#   PY       python with numpy, pyarrow, pygments, scipy      (python3)
#   BASE     run folder, relative to REPO, inside out/        (out/r2b-full)
#   SIGN_WORKERS  processes for signing                       (6)
#   WORKERS  workers of the one parallel R2b run              (8)
#   LOG      log folder                                       (<REPO>/<BASE>/logs)
#   ANY_PACKS  1 for a dry run on a few parts (the configs then do not require all 38 packs)   (0)
#   STORES   the stores to build and run, from the list below                       (set-a set-b)
#
# The stores. All parts are signed once (into <BASE>/sig); each store hard-links the signed parts it holds, minus the
# parts it leaves out. In the doc-link copy, train/ind-gu-fw2/part-00000_part1 is a byte copy of part-00000 (22,773 docs,
# from the 5 Nov clean run's inputs) and train/ind-ta-sangraha-v/part-00000 was added later from TSAI's v0-clean:
#   set-a   the doc-link manifest set (86 parts, 1,432,552 docs; as in pipeline/README.md, #599): leaves out the Tamil train part
#   set-b   set-a without the Gujarati copy (85 parts, 1,409,779 docs): the sizes without the duplicated file
#   all     every signed part, nothing left out (a dry run)
#
# Steps (a finished step is skipped when the script is run again):
#   00  environment: commit, python and library versions, platform (CPU only, architecture, OS; no machine details)
#   01  sign every cleaned part in format 3 (part_signature.py back-fill; it skips parts already signed)
#   then per store, in <BASE>/<store>/ with logs in <LOG>/<store>/:
#   02  build the store and its two queues from the signed parts (build_store.py; files hard-linked)
#   03  the configs (make_configs.py)
#   04  the runs, each under /usr/bin/time -v: global_dedup.py and R2b with one lane at 32x4 and 21x6, R2b with the real
#       lanes at 32x4 and 21x6 (1 worker), and R2b with the real lanes at 21x6 with WORKERS workers
#   05  the comparisons (cmp of drop lists) and the table (summarize.py)
# Logs go to LOG. They hold local paths: scrub them before they go into a PR.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(git -C "$HERE" rev-parse --show-toplevel)}
CLEANED=${CLEANED:?set CLEANED to the cleaned sample v0 folder (train/, heldout/)}
PY=${PY:-$(command -v python3)}
BASE=${BASE:-out/r2b-full}
SIGN_WORKERS=${SIGN_WORKERS:-6}
WORKERS=${WORKERS:-8}
ANY_PACKS=${ANY_PACKS:-0}
LOG=${LOG:-$REPO/$BASE/logs}
STORES=${STORES:-set-a set-b}
declare -A LEAVE_OUT=(
    [set-a]="train/ind-ta-sangraha-v/part-00000"
    [set-b]="train/ind-ta-sangraha-v/part-00000 train/ind-gu-fw2/part-00000_part1"
    [all]=""
)
D=teams/01-data-a/dedup
mkdir -p "$LOG"
cd "$REPO"
[ -d "$CLEANED/train" ] && [ -d "$CLEANED/heldout" ] || { echo "CLEANED=$CLEANED has no train/ and heldout/" >&2; exit 1; }
[ -x "$PY" ] || { echo "PY=$PY is not a python" >&2; exit 1; }
mkdir -p "$BASE" && echo "*" > "$BASE/.gitignore"   # out/ is not ignored at the top of the repository: keep 8 GB out of git

timed() {   # <name> <command...>: /usr/bin/time -v record in <name>.time, output in <name>.log
    local name=$1; shift
    echo "== $name  ($(date '+%H:%M:%S'))"
    /usr/bin/time -v -o "$LOG/$name.time" "$@" > "$LOG/$name.log" 2>&1
    grep -E "Elapsed|Maximum resident" "$LOG/$name.time" | sed 's/^\s*/   /'
}

# 00 environment
{
  echo "git      $(git rev-parse HEAD) ($(git status --porcelain --untracked-files=no | wc -l) tracked files changed)"
  "$PY" -I -c 'import platform, numpy, pyarrow, pygments, scipy; print("python", platform.python_version(), "numpy", numpy.__version__, "pyarrow", pyarrow.__version__, "pygments", pygments.__version__, "scipy", scipy.__version__)'
  echo "platform CPU only, $(uname -m | sed 's/^x86_64$/x86/'), $(uname -s)"
} | tee "$LOG/00_env.txt"

# 01 sign (format 3); resumable: parts whose files verify against the same cleaned part are not signed again.
# The first signing's time and memory stay in 01_sign.*; a later call (which only verifies, or signs what is new) goes to
# 01_sign_again.*
if [ ! -d "$BASE/sig" ]; then
    FREE_KB=$(df --output=avail "$REPO" | tail -1)
    [ "$FREE_KB" -gt $((10 * 1024 * 1024)) ] || { echo "less than 10 GiB free under $REPO; the signature files need ~8.4 GB" >&2; exit 1; }
fi
SIGN=01_sign; [ -f "$LOG/01_sign.time" ] && SIGN=01_sign_again
timed "$SIGN" "$PY" -I "$D/part_signature.py" --inputs "$CLEANED" --out "$BASE/sig" --workers "$SIGN_WORKERS"
tail -1 "$LOG/$SIGN.log"

one_store() {   # <store name>: steps 02 to 05 for one store
    local S=$1 SB="$BASE/$1" L="$LOG/$1" R="$BASE/$1/runs"
    [ -n "${LEAVE_OUT[$S]+set}" ] || { echo "unknown store $S (known: ${!LEAVE_OUT[*]})" >&2; exit 1; }
    mkdir -p "$L"
    echo "######## store $S  (leaves out: ${LEAVE_OUT[$S]:-nothing})"

    # 02 store and queues; the signed parts, minus those left out, must be exactly the cleaned folder's parts (and its
    # manifest's, if it has one), each with its row count
    local MAN=() EXC=()
    [ -f "$CLEANED/cleaned_manifest.json" ] && MAN=(--cleaned-manifest "$CLEANED/cleaned_manifest.json")
    [ -n "${LEAVE_OUT[$S]}" ] && EXC=(--exclude ${LEAVE_OUT[$S]})
    if [ ! -f "$SB/store/queue_lanes.jsonl" ]; then
        rm -rf "$SB/store"   # a store left half-built by a stopped run (hard links only; the signature files stay in sig/)
        "$PY" -I "$HERE/build_store.py" --repo "$REPO" --sig "$BASE/sig" --store "$SB/store" \
            --cleaned-root "$CLEANED" "${MAN[@]}" "${EXC[@]}" | tee "$L/02_build_store.txt"
    fi

    # 03 configs
    "$PY" -I "$HERE/make_configs.py" --repo "$REPO" --base "$SB" --workers "$WORKERS" \
        $([ "$ANY_PACKS" = 1 ] && echo --any-packs) > "$L/03_configs.txt"

    # 04 runs; a run whose summary says complete is not run again
    run() {   # <run name> <script>
        local name=$1 script=$2 out="$R/$1"
        if [ -f "$out/global_dedup_summary.json" ] && grep -q '"status": "complete"' "$out/global_dedup_summary.json"; then
            echo "== $S/$name: complete, skipped"; return
        fi
        timed "$S/$name" "$PY" -I "$D/$script" --config "$SB/cfg/$name.json"
    }
    for b in 32x4 21x6; do
        run "gd_$b" global_dedup.py
        run "r2b_one_lane_$b" global_dedup_sharded.py
    done
    for b in 32x4 21x6; do run "r2b_lanes_$b" global_dedup_sharded.py; done
    run "r2b_lanes_21x6_w$WORKERS" global_dedup_sharded.py

    # 05 comparisons and table
    {
      for b in 32x4 21x6; do
          if cmp -s "$R/gd_$b/drop_list.csv" "$R/r2b_one_lane_$b/drop_list.csv"; then
              echo "$S $b one lane: global_dedup.py and R2b drop lists byte-identical ($(( $(wc -l < "$R/gd_$b/drop_list.csv") - 1 )) rows, sha256 $(sha256sum "$R/gd_$b/drop_list.csv" | cut -c1-64))"
          else
              echo "$S $b one lane: global_dedup.py and R2b drop lists DIFFER"
          fi
      done
      cmp -s "$R/gd_32x4/drop_list.csv" "$R/gd_21x6/drop_list.csv" \
          && echo "$S global_dedup.py 32x4 and 21x6: drop lists byte-identical" \
          || echo "$S global_dedup.py 32x4 and 21x6: drop lists differ ($(diff <(tail -n +2 "$R/gd_32x4/drop_list.csv" | sort) <(tail -n +2 "$R/gd_21x6/drop_list.csv" | sort) | grep -c '^[<>]' || true) rows differ)"
      cmp -s "$R/r2b_lanes_21x6/drop_list.csv" "$R/r2b_lanes_21x6_w$WORKERS/drop_list.csv" \
          && echo "$S R2b real lanes 21x6: 1 worker and $WORKERS workers byte-identical" \
          || echo "$S R2b real lanes 21x6: 1 worker and $WORKERS workers DIFFER"
    } | tee "$L/05_compare.txt"
    "$PY" -I "$HERE/summarize.py" --repo "$REPO" --base "$SB" --logs "$L" | tee "$L/05_table.md"
    du -sh "$R" 2>/dev/null | tee -a "$L/05_table.md"
}

for S in $STORES; do one_store "$S"; done
du -sh "$BASE/sig"
echo "done"
