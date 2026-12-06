#!/usr/bin/env bash
# Copy the eval files and the manifest of the six D6 check runs from the Modal Volume g1-d6-proxy to the local runs folder.
# Only eval/ (h1_summary.json, h2_summary.json, h1_docs.csv, h2_docs.csv.gz) and run_manifest.json; not model.pt (370 MB each).
# Same commands as proxy/modal_app.py (docstring) and proxy/README.md step 4, the layout of the 16 earlier runs.
#
#   bash fetch_check_runs.sh                 # fetch into ~/Workspace/era-v5-data/d6-runs
#   bash fetch_check_runs.sh --dry-run       # print the modal commands, run nothing
#   DEST=/some/folder bash fetch_check_runs.sh
#
# A run whose run_manifest.json and four eval files are already in DEST is skipped (complete runs are never overwritten; a partial copy is replaced, --force). A run missing on the Volume
# (not finished yet) is reported and the others continue; the exit status is 1 if any of the six is missing at the end.
set -u
DEST="${DEST:-$HOME/Workspace/era-v5-data/d6-runs}"
VOLUME="g1-d6-proxy"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
RUNS="W1/s1234 W1/s1235 W1/s1236 B0/s1236 Sswap/s1234 Sswap/s1235"
EVAL_FILES="h1_summary.json h2_summary.json h1_docs.csv h2_docs.csv.gz"

run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
complete() { # all five files present in $DEST/$1
  [ -s "$DEST/$1/run_manifest.json" ] || return 1
  for f in $EVAL_FILES; do [ -s "$DEST/$1/eval/$f" ] || return 1; done
}

missing=0
for r in $RUNS; do
  if complete "$r"; then echo "have   $r"; continue; fi
  echo "fetch  $r"
  run mkdir -p "$DEST/$r"
  # the manifest is written last by the job, so its presence on the Volume means the run finished
  run modal volume get --force "$VOLUME" "/runs/$r/run_manifest.json" "$DEST/$r/run_manifest.json" || { echo "  not on the Volume yet: $r" >&2; missing=1; continue; }
  mkdir -p "$DEST/$r/eval"   # one file at a time: 'volume get' of the eval/ folder onto a path writes every file to that one path
  ok=1; for f in $EVAL_FILES; do run modal volume get --force "$VOLUME" "/runs/$r/eval/$f" "$DEST/$r/eval/$f" || ok=0; done
  [ "$ok" = 1 ] || { echo "  eval files missing for $r" >&2; missing=1; continue; }
done

if [ "$DRY" = 0 ]; then
  for r in $RUNS; do complete "$r" || { echo "INCOMPLETE $r" >&2; missing=1; }; done
fi
if [ "$DRY" = 1 ]; then echo "(dry run: nothing was fetched)"; exit 0; fi
[ "$missing" = 0 ] && echo "all six runs present in $DEST" || { echo "some runs are missing" >&2; exit 1; }
