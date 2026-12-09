# V6-LD-001: launch a worker behind a gate file. Sourced by start_workers.sh.
#   launch_gated LOG_DIR ID LOGFILE cmd args...
# The worker does nothing until the controller has durably written its pid and its start identity. If either write fails, the controller (which holds the
# handle) kills and reaps the gated child, removes the records and returns 3: no worker runs that the records do not describe. Sets LAUNCHED_PID.
launch_gated() {
  local logd=$1 id=$2 logfile=$3; shift 3
  local go="$logd/$id.go" wpid
  rm -f "$go" "$logd/$id.pid" "$logd/$id.pid.start"
  nohup bash -c 'g=$1; shift; for _ in $(seq 1 1200); do [ -f "$g" ] && break; sleep 0.1; done; [ -f "$g" ] || exit 97; exec "$@"' _ "$go" "$@" > "$logfile" 2>&1 &
  wpid=$!
  if ! { echo "$wpid" > "$logd/$id.pid.tmp" && mv "$logd/$id.pid.tmp" "$logd/$id.pid" \
         && ps -o lstart= -p "$wpid" 2>/dev/null | tr -s ' ' > "$logd/$id.pid.start.tmp" && [ -s "$logd/$id.pid.start.tmp" ] \
         && mv "$logd/$id.pid.start.tmp" "$logd/$id.pid.start" && : > "$go"; }; then
    kill -9 "$wpid" 2>/dev/null || true; wait "$wpid" 2>/dev/null || true
    rm -f "$logd/$id.pid" "$logd/$id.pid.tmp" "$logd/$id.pid.start" "$logd/$id.pid.start.tmp" "$go"
    echo "could not record the ownership of worker $id: it was stopped before it did any work" >&2
    return 3
  fi
  LAUNCHED_PID=$wpid
}
