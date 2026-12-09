#!/bin/bash
# run_second_pack.sh - the SECOND run, on cleaner v1.5 (the pin in teams/02-data-b/pipeline/pins_v1.json) and a NEW store: one small pack end to end on the worker box:
# download, convert (general_to_part_v1 columns of the pack's stages file), clean, tokenize (four pins, forced rows), shard, verify.
# Pack: PACK is REQUIRED (V4-PK-010: there is no default pack; a disabled historical pack is never selected silently). Run it ON the box, from the repository root of the unpacked worker bundle
# tree (or set BOX_TREE). No cloud credentials are used or needed: the store is a local folder; mac_upload_and_readback.sh moves it.
#
# env:  DICT_DIR (required: the unpacked dictionary folder, with MANIFEST.json)   ENCODER (required: supertok_enc)
#       PY (python with the pinned packages, default python3)   BOX_TREE (default .)   PACK (required)
#       RUN_ID (default ke2-first-<pack>-<UTC time>)   SCRIPT_COMMIT (40 hex; default teams/BUNDLE_COMMIT)
#       STOP_FILE (refuse to run if it exists; default $HOME/v5bench/queue/STOP)   HEADROOM_GB (default 10)
#       WAIT_MAX_S (hard limit of the run, default 21600)   VCPU (default nproc)   MAX_PARTS (default: as many as fit)
#       PILOT_LEDGER (the shared pilot ledger, default <STOP_FILE dir>/pilot_ledger.json)   SOURCE_LIST   MIN_BYTES  PICK_SMALLEST  PIECE_BYTES (passed to second_pack_queue.sh)
# The queue, its admission sidecar and the verify sample are made by teams/02-data-b/pipeline/second_pack_queue.sh (V3-PK-001); this file only calls it.
# prints on its last line:  RUN_ID=<id>   Exit: 0 ok, 2 refused (disk, pins, STOP, missing input), 3 the run did not finish, 4 verify failed.
set -euo pipefail
BOX_TREE=${BOX_TREE:-.}
cd "$BOX_TREE"
PY=${PY:-python3}
PACK=${PACK:?set PACK to the pack of this run (no default: V4-PK-010)}
STOP_FILE=${STOP_FILE:-$HOME/v5bench/queue/STOP}
HEADROOM_GB=${HEADROOM_GB:-10}
WAIT_MAX_S=${WAIT_MAX_S:-21600}
RUN_ID=${RUN_ID:-ke2-second-$PACK-$(date -u +%Y%m%dT%H%M%SZ)}
FINAL_DICT_SHA=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584
FINAL_ENC_SHA=f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44
P1536_SHA=e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
log() { echo "[$(TZ=Asia/Kolkata date '+%d %b %H:%M:%S IST')] $*"; }
refuse() { log "REFUSED: $*"; exit 2; }
# shellcheck source=second_pack_cleanup.sh
. "$(dirname "$0")/second_pack_cleanup.sh"

[ -d teams/02-data-b/pipeline ] || refuse "not a repository root (no teams/02-data-b/pipeline): cd to the bundle tree or set BOX_TREE"
[ ! -e "$STOP_FILE" ] || refuse "the STOP file $STOP_FILE exists"
: "${DICT_DIR:?set DICT_DIR (unpacked dictionary folder)}" "${ENCODER:?set ENCODER (supertok_enc)}" "${BYTE_TABLE_DIR:?set BYTE_TABLE_DIR (plain byte table folder)}"
BYTE_TABLE_SHA256=${BYTE_TABLE_SHA256:-5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb}   # byte_table_pins.json: the pair of dictionary 12940dda
[ "$(sha256sum "$BYTE_TABLE_DIR/byte_table.sha256" | cut -d' ' -f1)" = "$BYTE_TABLE_SHA256" ] || refuse "$BYTE_TABLE_DIR/byte_table.sha256 does not have the pin $BYTE_TABLE_SHA256"
[ -f "$DICT_DIR/MANIFEST.json" ] || refuse "no $DICT_DIR/MANIFEST.json"
[ -x "$ENCODER" ] || refuse "$ENCODER is not an executable file"
SCRIPT_COMMIT=${SCRIPT_COMMIT:-$(cat teams/BUNDLE_COMMIT 2>/dev/null || true)}
[[ "$SCRIPT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || refuse "SCRIPT_COMMIT is not 40 hex (set it, or teams/BUNDLE_COMMIT)"

# ---- 1. the four pins, before anything is downloaded -------------------------------------------------------------------------
GOT_ENC=$(sha256sum "$ENCODER" | cut -d' ' -f1)
[ "$GOT_ENC" = "$FINAL_ENC_SHA" ] || refuse "encoder sha256 $GOT_ENC, expected $FINAL_ENC_SHA"
"$PY" - "$DICT_DIR/MANIFEST.json" "$FINAL_DICT_SHA" "$FINAL_ENC_SHA" "$P1536_SHA" <<'PYEOF' || refuse "pins do not match (see above)"
import hashlib, json, sys
manifest, dsha, esha, tsha = sys.argv[1:5]
m = json.load(open(manifest))
if m.get("dictionary_sha256") != dsha:
    sys.exit(f"MANIFEST dictionary_sha256 {m.get('dictionary_sha256')}, expected {dsha}")
pins = json.load(open("teams/02-data-b/pipeline/pins_v1.json"))["pins"]
want = {"dictionary_sha256": dsha, "encoder_sha256": esha, "tokenizer_sha256": tsha}
bad = {k: pins.get(k) for k, v in want.items() if pins.get(k) != v}
if bad:
    sys.exit(f"pins_v1.json differs from the final values: {bad}")
clean = open("teams/01-data-a/spec_v1_5/clean.py", "rb").read()
if hashlib.sha256(clean).hexdigest() != pins["cleaner_sha256"]:
    sys.exit("spec_v1_5/clean.py is not the cleaner pinned in pins_v1.json")
print("pins ok: cleaner", pins["cleaner_sha256"][:8], "p1536", tsha[:8], "dictionary", dsha[:8], "encoder", esha[:8])
PYEOF

# ---- 2. disk check, and how many parts fit -----------------------------------------------------------------------------------
mkdir -p out
OUT_BASE=out/second_pack/$RUN_ID
STORE=$OUT_BASE/corpus/shared
WORK_ROOT=$OUT_BASE/work
mkdir -p "$OUT_BASE"; acquire_run_lease "$OUT_BASE" || refuse "another run or a pruner holds $OUT_BASE"   # V2-PK-008: the cleanup of an older failed run never touches this run
# V3-PK-001: from here on, ANY exit that is not the normal end (a refusal, a failed step, a signal) records "failed" and releases the lease
FINISHED=
on_exit() { local rc=$?; if [ -z "$FINISHED" ]; then _lease_exit_trap "$rc"; fi; }   # V4-PK-003: owner-fenced; never writes state or removes a lease that is not ours
trap on_exit EXIT
trap 'exit 143' TERM; trap 'exit 130' INT
require_headroom "$OUT_BASE" "${NEED_KB:-52428800}" || refuse "not enough free disk (see second_pack_cleanup.sh require_headroom)"
mkdir -p "$STORE" "$WORK_ROOT"
touch "$OUT_BASE/.writable" 2>/dev/null || refuse "$OUT_BASE is not writable (read-only filesystem?)"
FREE_KB=$(df -Pk "$OUT_BASE" | awk 'NR==2{print $4}')
QUEUE=$OUT_BASE/queue.jsonl
VERIFY_SAMPLE=$OUT_BASE/verify_sample.json
PILOT_LEDGER=${PILOT_LEDGER:-$(dirname "$STOP_FILE")/pilot_ledger.json}   # the ONE shared pilot ledger of every queue build and worker on this box
# the queue, its admission sidecar and the queue-bound verify sample are made together by one script; a re-run with the same RUN_ID reuses them
PACK=$PACK QUEUE=$QUEUE VERIFY_SAMPLE=$VERIFY_SAMPLE PILOT_LEDGER=$PILOT_LEDGER FREE_KB=$FREE_KB PY=$PY SOURCE_LIST=${SOURCE_LIST:-teams/02-data-b/supply/source_list_v1_files.csv} \
  bash teams/02-data-b/pipeline/second_pack_queue.sh | tee "$OUT_BASE/queue_build.log" || refuse "the queue, admission sidecar and verify sample were not made (see above)"
log "queue: $(wc -l < "$QUEUE") part(s) of $PACK, run id $RUN_ID, free before: $((FREE_KB/1024/1024)) GB"

# ---- 3. run the parts --------------------------------------------------------------------------------------------------------
export QUEUE STORE WORK_ROOT DICT_DIR ENCODER SCRIPT_COMMIT PY BYTE_TABLE_DIR BYTE_TABLE_SHA256 VERIFY_SAMPLE PILOT_LEDGER
export RELEASE_PROFILE=1; unset ALLOW_UNADMITTED   # the release path never runs an unadmitted queue (V3-PK-002)
if [ -n "${STAGES_TEMPLATE_OVERRIDE:-}" ]; then STAGES_TEMPLATE=$STAGES_TEMPLATE_OVERRIDE
elif [ -f "teams/02-data-b/pipeline/stages_packs/stages_top1m_$PACK.json" ]; then STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_packs/stages_top1m_$PACK.json
else STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_top1m_v14.json; fi   # a FineWeb-2 pack outside the table: the v1.4 template's own part stage is hub_to_part_v1
log "stages file: $STAGES_TEMPLATE"
export STAGES_TEMPLATE DATASET_VERSION=corpus-v1 DICTIONARY_SHA256=$FINAL_DICT_SHA
export PREFIX=ke2 IDLE_SHUTDOWN=${IDLE_SHUTDOWN:-60} LOG_DIR=$OUT_BASE/logs VCPU=${VCPU:-$(nproc)}
case "$STORE" in */corpus/shared*) ;; *) refuse "store $STORE has no /corpus/shared/ in its path";; esac
mkdir -p "$LOG_DIR"
# start_workers.sh starts "python3" from PATH: put the chosen interpreter first
PYDIR=$(dirname "$(command -v "$PY")"); export PATH="$PYDIR:$PATH"
bash teams/02-data-b/pipeline/start_workers.sh start 1
PID=$(cat "$LOG_DIR/ke2-w1.pid")
NPARTS=$(wc -l < "$QUEUE")
T0=$(date +%s)
while :; do
  DONE=$(ls "$STORE"/done/*.json 2>/dev/null | wc -l || true)
  [ "$DONE" -ge "$NPARTS" ] && { log "all $NPARTS part(s) have a done marker"; break; }
  if ! kill -0 "$PID" 2>/dev/null; then log "worker exited with $DONE of $NPARTS done markers"; break; fi
  touch "$OUT_BASE/.writable" 2>/dev/null || { log "filesystem not writable: stopping"; kill "$PID" 2>/dev/null || true; break; }
  [ $(( $(date +%s) - T0 )) -lt "$WAIT_MAX_S" ] || { log "hard timeout $WAIT_MAX_S s: stopping the worker"; kill "$PID" 2>/dev/null || true; break; }
  sleep 30
done
sleep 5; kill "$PID" 2>/dev/null || true
DONE=$(ls "$STORE"/done/*.json 2>/dev/null | wc -l || true)

# ---- 4. verify and the result file -------------------------------------------------------------------------------------------
rc=0
"$PY" - "$STORE" "$OUT_BASE" "$RUN_ID" "$PACK" "$SCRIPT_COMMIT" "$NPARTS" <<'PYEOF' || rc=4
import hashlib, json, os, subprocess, sys, tempfile
store, base, run_id, pack, commit, nparts = sys.argv[1:6] + [int(sys.argv[6])]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()
PINNED_CLEANER = json.load(open("teams/02-data-b/pipeline/pins_v1.json"))["pins"]["cleaner_sha256"]
problems, files, checks = [], [], []
done = sorted(f for f in os.listdir(os.path.join(store, "done")) if f.endswith(".json")) if os.path.isdir(os.path.join(store, "done")) else []
if len(done) != nparts:
    problems.append(f"{len(done)} done markers for {nparts} parts")
shard_dirs = set()
for root, _, names in os.walk(store):
    for n in sorted(names):
        p = os.path.join(root, n)
        rel = os.path.relpath(p, base)
        files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha(p)})
        if n.endswith(".idx.npy"):
            shard_dirs.add(root)
n_shards = 0
import shutil
for d in sorted(shard_dirs):
    # a shard folder also holds the summary, the pipeline record and the quality reports: check_shard_v1 wants ONE manifest in its --in,
    # so each shard's three files (<id>.json, .bin, .idx.npy) are copied to a folder of their own first
    for n in sorted(os.listdir(d)):
        if not n.endswith(".idx.npy"):
            continue
        sid = n[: -len(".idx.npy")]
        with tempfile.TemporaryDirectory(dir=base) as inp, tempfile.TemporaryDirectory(dir=base) as out:
            for ext in (".json", ".bin", ".idx.npy"):
                shutil.copy(os.path.join(d, sid + ext), inp)
            r = subprocess.run([sys.executable, "-I", "teams/02-data-b/pipeline/check_shard_v1.py", "--in", inp, "--out", out], capture_output=True, text=True)
            if r.returncode:
                problems.append(f"check_shard_v1 {sid}: {(r.stdout + r.stderr)[-300:]}")
            else:
                checks.append(json.load(open(os.path.join(out, sid + ".check.json"))))
        n_shards += 1
markers = {}
for f in done:
    m = json.load(open(os.path.join(store, "done", f)))
    markers[f] = {k: m.get(k) for k in ("pins", "counts", "script_commit", "at") if k in m}
    pins = m.get("pins", {})
    for k in ("cleaner_sha256", "dictionary_sha256", "encoder_sha256", "tokenizer_sha256"):
        if not pins.get(k):
            problems.append(f"{f}: no {k} in the done marker")
    if pins.get("cleaner_sha256") != PINNED_CLEANER:
        problems.append(f"{f}: the cleaner in the done marker is not the pinned v1.5 cleaner {PINNED_CLEANER[:8]}")
if n_shards == 0:
    problems.append("no shard written")
res = {"run_id": run_id, "pack": pack, "script_commit": commit, "parts": nparts, "done_markers": len(done), "shards": n_shards,
       "problems": problems, "shard_checks": checks, "done_markers_summary": markers, "files": files}
json.dump(res, open(os.path.join(base, "RESULT.json"), "w"), indent=1, sort_keys=True)
print(f"verify: {n_shards} shard(s), {len(files)} file(s), problems: {problems or 'none'}")
sys.exit(1 if problems else 0)
PYEOF
if [ "$DONE" -lt "$NPARTS" ]; then rc=3; fi

# ---- 5. delete this run's raw and work folders only after a clean run (rc 0); a failed or incomplete run keeps them (second_pack_cleanup.sh, PK-007) ----------------------------------------
mkdir -p "$OUT_BASE/logs_keep" && cp -f "$LOG_DIR"/*.log "$OUT_BASE/logs_keep/" 2>/dev/null || true
FINISHED=1   # cleanup_run writes the state itself
cleanup_run "$rc" "$WORK_ROOT" "$QUEUE.all" "$OUT_BASE"
log "free after: $(( $(df -Pk "$OUT_BASE" | awk 'NR==2{print $4}') /1024/1024 )) GB; store $(du -sh "$STORE" | cut -f1); exit code $rc"
"$PY" - "$OUT_BASE/RESULT.json" "$PACK" "$(( $(date +%s) - T0 ))" "$rc" <<'PYEOF' || true
import json, sys
res = json.load(open(sys.argv[1])); wall = max(int(sys.argv[3]), 1)
c = [m.get("counts", {}) for m in res["done_markers_summary"].values()]
tot = lambda k: sum(x.get(k, 0) for x in c)
print(f"ROW|{sys.argv[2]}|parts {res['parts']}|docs_in {tot('rows_raw')}|kept {tot('rows_clean')}|docs {tot('docs')}|tokens {tot('tokens')}|shards {tot('shards')}|wall_s {wall}|tok_per_s {tot('tokens') // wall}|problems {len(res['problems'])}|rc {sys.argv[4]}")
PYEOF
echo "RUN_ID=$RUN_ID"
exit $rc
