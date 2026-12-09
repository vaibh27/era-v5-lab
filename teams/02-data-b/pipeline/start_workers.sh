#!/bin/bash
# Start N stream_v1 workers on one node, each with its own --work folder and a distinct --worker-id (part claims keep them off each other's parts). KE2, 4 Dec 2026.
# usage:  start_workers.sh start N | stop | status       (run from the repository root)
# env (required for start): QUEUE STORE WORK_ROOT STAGES_TEMPLATE  VERIFY_SAMPLE (the file teams/01-data-a/pipeline/verify_sample.py plan wrote from QUEUE before the stream: the parts whose cleaned output keep_sample keeps, TSAI on #1546)  DICT_DIR  ENCODER  DATASET_VERSION  BYTE_TABLE_DIR  BYTE_TABLE_SHA256 (the plain byte table folder of the dictionary and the sha256 of its byte_table.sha256, the pair in teams/06-performance/configs/mixture/byte_table_pins.json: no defaults)   (RUN and DICTIONARY_SHA256 default to the run of record and the final indic3 dictionary sha (12940dda); an env value overrides)
# STORE must hold /corpus/shared/ (public sources, WORKER_CLASS=shared, the default) or /corpus/private/ (tsai-only, WORKER_CLASS=tsai-only) in its path: the R9 store guard refuses a queue part of the other class. make-queue --source-list takes each pack's class from source_list_v1.csv.
# env (optional):  ALLOW_UNADMITTED (a boolean: 1/true/yes pass --allow-unadmitted, 0/false/no/unset do not; anything else is refused; TEST AND SAMPLE ONLY, refused when RELEASE_PROFILE=1)  RELEASE_PROFILE (1: the production profile, passes --release-profile)  PILOT_LEDGER (the shared pilot ledger; a queue with a PILOT pack needs it, and the worker checks it is the ledger the queue was made with)  STOP_GRACE (seconds `stop` waits for a worker, default 30)  WORKER_CLASS (shared|tsai-only, default shared)  VCPU (default: nproc)  PREFIX (worker id prefix, default the host name)  LOG_DIR (default $WORK_ROOT/logs)  CLAIM_TTL  IDLE_SHUTDOWN  DRY=1 (pass --dry-run --show-commands: nothing runs)
# The encoder threads per worker are VCPU / N (at least 1). The stages file is written once per node from STAGES_TEMPLATE with the <...> values filled.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/worker_launch.sh"
cmd=${1:?usage: start_workers.sh start N | stop | status}
WORK_ROOT=${WORK_ROOT:?}
# clean_job.py writes only under ./out/ of the repository (it stops with 'output must be a named subfolder of ./out/'), so every worker folder must be below <repo>/out: WORK_ROOT=out/stream-work (repo relative) or an absolute path under <repo>/out
case "$WORK_ROOT" in out/*|"$(pwd)"/out/*) ;; *) echo "WORK_ROOT $WORK_ROOT must be below ./out of the repository (run from the repository root): clean_job.py refuses any other output folder" >&2; exit 2;; esac
LOG_DIR=${LOG_DIR:-$WORK_ROOT/logs}; mkdir -p "$LOG_DIR"
case $cmd in
  start)
    N=${2:?usage: start_workers.sh start N}
    : "${RUN:=teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record}" "${DICTIONARY_SHA256:=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584}"   # defaults: the v1.4 run of record (7 Dec 2026; the v1.3 one is Team 1, #1382: cfg/clean.json v1.3 with minhash, next to pipeline_manifest.json) and the final indic3 dictionary sha (12940dda)
: "${QUEUE:?}" "${STORE:?}" "${STAGES_TEMPLATE:?}" "${VERIFY_SAMPLE:?set VERIFY_SAMPLE (verify_sample.py plan --queue \$QUEUE --out FILE, before the stream)}" "${RUN:?}" "${DICT_DIR:?}" "${ENCODER:?}" "${DICTIONARY_SHA256:?}" "${DATASET_VERSION:?}" "${BYTE_TABLE_DIR:?set BYTE_TABLE_DIR (the plain byte table folder)}" "${BYTE_TABLE_SHA256:?set BYTE_TABLE_SHA256 (the pin of its byte_table.sha256)}"
    WORKER_CLASS=${WORKER_CLASS:-shared}
    # V3-PK-002: the bypass is a boolean, not "set or not": ALLOW_UNADMITTED=0 must not enable it
    case "$(printf %s "${ALLOW_UNADMITTED:-0}" | tr 'A-Z' 'a-z')" in
      1|true|yes) UNADMITTED_FLAG=--allow-unadmitted ;;
      0|false|no|"") UNADMITTED_FLAG= ;;
      *) echo "ALLOW_UNADMITTED=${ALLOW_UNADMITTED} is not a boolean (1/true/yes or 0/false/no)" >&2; exit 2 ;;
    esac
    case "$(printf %s "${RELEASE_PROFILE:-0}" | tr 'A-Z' 'a-z')" in
      1|true|yes) RELEASE_FLAG=--release-profile ;;
      0|false|no|"") RELEASE_FLAG= ;;
      *) echo "RELEASE_PROFILE=${RELEASE_PROFILE} is not a boolean (1/true/yes or 0/false/no)" >&2; exit 2 ;;
    esac
    [ -n "$UNADMITTED_FLAG" ] && [ -n "$RELEASE_FLAG" ] && { echo "ALLOW_UNADMITTED is refused under RELEASE_PROFILE=1" >&2; exit 2; }
    # the done markers pin the commit of the code that runs; a bundle has no .git, so teams/BUNDLE_COMMIT (written by the bundle build) is used, or SCRIPT_COMMIT (40 hex) from the environment
    [ -z "${SCRIPT_COMMIT:-}" ] && [ -f teams/BUNDLE_COMMIT ] && SCRIPT_COMMIT=$(cat teams/BUNDLE_COMMIT)
    VCPU=${VCPU:-$(nproc)}; T=$(( VCPU / N )); [ "$T" -ge 1 ] || T=1
    PREFIX=${PREFIX:-$(hostname -s)}
    STAGES=$WORK_ROOT/stages_$PREFIX.json
    [ -f "$VERIFY_SAMPLE" ] || { echo "VERIFY_SAMPLE $VERIFY_SAMPLE is not a file (make it with teams/01-data-a/pipeline/verify_sample.py plan --queue \$QUEUE --out FILE)" >&2; exit 2; }
    python3 -I teams/01-data-a/pipeline/verify_sample.py check --sample "$VERIFY_SAMPLE" --queue "$QUEUE" || { echo "VERIFY_SAMPLE is not this queue's sample: make it again with verify_sample.py plan --queue \$QUEUE" >&2; exit 2; }
    # the <...> values are filled in Python, inside the parsed JSON (str.replace), so a value holding #, &, \ or " cannot break the file
    python3 -I -c 'import json, sys
pairs = list(zip(sys.argv[3::2], sys.argv[4::2]))
def fill(x):
    if isinstance(x, str):
        for k, v in pairs:
            x = x.replace(k, v)
        return x
    if isinstance(x, list):
        return [fill(y) for y in x]
    if isinstance(x, dict):
        return {k: fill(y) for k, y in x.items()}
    return x
spec = json.load(open(sys.argv[1], encoding="utf-8"))
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(fill(spec), f, indent=1, ensure_ascii=False)' "$STAGES_TEMPLATE" "$STAGES" \
      "<VERIFY_SAMPLE>" "$VERIFY_SAMPLE" "<RUN>" "$RUN" "<DICT_DIR>" "$DICT_DIR" "<ENCODER_BINARY>" "$ENCODER" "<THREADS>" "$T" \
      "<BYTE_TABLE_DIR>" "$BYTE_TABLE_DIR" "<BYTE_TABLE_SHA256>" "$BYTE_TABLE_SHA256" "<DICTIONARY_SHA256>" "$DICTIONARY_SHA256" \
      "<corpus version, e.g. corpus-v1>" "$DATASET_VERSION"
    if grep -q '<[A-Za-z_]*>' <(python3 -c "import json,sys;print(' '.join(a for s in json.load(open(sys.argv[1]))['stages'] for a in s['cmd']))" "$STAGES"); then echo "unfilled <...> value left in $STAGES" >&2; exit 1; fi
    for i in $(seq 1 "$N"); do
      id=$PREFIX-w$i; work=$WORK_ROOT/$id; mkdir -p "$work"
      # one live process per worker id and work folder: a second one would share the claims and the folder (LD-001); stream_v1 also refuses it
      if [ -f "$LOG_DIR/$id.pid" ] && kill -0 "$(cat "$LOG_DIR/$id.pid")" 2>/dev/null; then echo "worker $id is already running (pid $(cat "$LOG_DIR/$id.pid")): not starting a second one; run '$0 stop' first" >&2; exit 2; fi
      extra=(); [ -n "${CLAIM_TTL:-}" ] && extra+=(--claim-ttl "$CLAIM_TTL"); [ -n "${IDLE_SHUTDOWN:-}" ] && extra+=(--idle-shutdown "$IDLE_SHUTDOWN"); [ "${DRY:-0}" = 1 ] && extra+=(--dry-run --show-commands)
      # V6-LD-001: a launch barrier (worker_launch.sh): the worker does nothing until its pid and start identity are durably recorded
      launch_gated "$LOG_DIR" "$id" "$LOG_DIR/$id.log" python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue "$QUEUE" --stages "$STAGES" --store "$STORE" --worker-class "$WORKER_CLASS" ${SCRIPT_COMMIT:+--script-commit "$SCRIPT_COMMIT"} ${PILOT_LEDGER:+--pilot-ledger "$PILOT_LEDGER"} ${UNADMITTED_FLAG:+$UNADMITTED_FLAG} ${RELEASE_FLAG:+$RELEASE_FLAG} --work "$work" --worker-id "$id" "${extra[@]}" || exit 3
      echo "started $id pid $LAUNCHED_PID (encoder threads $T)"
    done ;;
  stop)   # the worker ends its stage process groups on SIGTERM; whatever still lives below the worker after the grace time is killed (V2-LD-009)
    STOP_RC=0
    tree() { local p=$1 c; for c in $(pgrep -P "$p" 2>/dev/null); do echo "$c"; tree "$c"; done; }
    for f in "$LOG_DIR"/*.pid; do
      [ -f "$f" ] || continue
      p=$(cat "$f"); id=$(basename "$f" .pid)
      # V5-LD-001: a pid whose start time is not the recorded one is a reused pid, not our worker: never signal it
      want=$(cat "$f.start" 2>/dev/null || true); have=$(ps -o lstart= -p "$p" 2>/dev/null | tr -s ' ' || true)
      if [ -z "$want" ]; then echo "worker $id has no recorded start identity: not signalled (a bare pid is not an identity)" >&2; STOP_RC=4; continue; fi   # V6-LD-001: the pid file stays, so the lease stays
      if [ "$want" != "$have" ]; then echo "pid $p of $id is not the recorded worker (start time differs): not signalled"; rm -f "$f" "$f.start"; continue; fi
      if kill -0 "$p" 2>/dev/null; then
        kids=$(tree "$p"); kill "$p" 2>/dev/null
        for _ in $(seq 1 "${STOP_GRACE:-30}"); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
        kill -9 "$p" 2>/dev/null || true
        [ -n "$kids" ] && for k in $kids; do kill -9 "$k" 2>/dev/null || true; done
        # a stage runs in its own process group: end any group left behind
        [ -n "$kids" ] && for k in $kids; do kill -9 -- "-$k" 2>/dev/null || true; done
        echo "stopped $id"
      fi
      rm -f "$f" "$f.start"
    done
    exit "$STOP_RC" ;;
  status) for f in "$LOG_DIR"/*.pid; do [ -f "$f" ] && { p=$(cat "$f"); if kill -0 "$p" 2>/dev/null; then echo "$(basename "$f" .pid) pid $p RSS_MB $(( $(awk '/VmRSS/{print $2}' /proc/$p/status) / 1024 ))"; else echo "$(basename "$f" .pid) not running"; fi; } || true; done ;;
  *) echo "usage: start_workers.sh start N | stop | status" >&2; exit 2 ;;
esac
