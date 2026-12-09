# Step 5 of run_second_pack.sh as functions (PK-007, rewritten for V2-PK-008). Sourced; needs log(). Works on bash 3.2.
# Cleanup is governed by an explicit record in each run folder, never by folder order or mtime alone:
#   LEASE   "pid host epoch", written by acquire_run_lease at the start of a run, removed when the run ends. A run is ACTIVE while its LEASE
#           names a live process here (or another host: unknown, so kept). A legacy RUNNING file also means ACTIVE. An unreadable LEASE is ACTIVE.
#   STATE   "done <epoch>" or "failed <epoch> <rc>", written when the run ends. A folder with no STATE is UNKNOWN and is never touched.
# Only a run whose STATE is failed, whose retention interval has expired and that holds no live lease can be pruned, and only its work/ and
# queue.jsonl.all (the store and logs stay). The current run is never pruned. The count (KEEP_FAILED_RUNS) and the byte ceiling
# (MAX_FAILED_KB) both apply to eligible runs only: a young or active run is never deleted to meet them (a warning is logged instead).
# Fencing: the pruner takes <run>/.prune.lock (mkdir is atomic), checks the lease again under the lock, and moves work/ aside before deleting;
# acquire_run_lease writes its LEASE first and then refuses if a .prune.lock exists, so one of the two always sees the other.
#   KEEP_FAILED_RUNS (default 2)  RETENTION_SECS (default 604800 = 7 days)  MAX_FAILED_KB (default 209715200 = 200 GB)  RESERVE_KB (default 104857600 = 100 GB)
_now() { date +%s; }
_state_word() { local w; if [ -f "$1/STATE" ]; then read -r w _ < "$1/STATE" || true; fi; echo "${w:-}"; }
_state_epoch() { local w e; if [ -f "$1/STATE" ]; then read -r w e _ < "$1/STATE" || true; fi; echo "${e:-0}"; }
_write_state() {  # _write_state RUN_DIR WORD [RC]: atomic
  printf '%s %s %s\n' "$2" "$(_now)" "${3:-0}" > "$1/STATE.tmp.$$" && mv -f "$1/STATE.tmp.$$" "$1/STATE"
}

lease_live() {  # lease_live RUN_DIR -> 0 when the run may still be working (or we cannot tell)
  local d=$1 pid host
  if [ -e "$d/RUNNING" ]; then return 0; fi
  if [ ! -e "$d/LEASE" ]; then return 1; fi
  if ! read -r pid host _ < "$d/LEASE" || [ -z "$pid" ] || [ -z "$host" ]; then return 0; fi
  if [ "$host" != "$(hostname)" ]; then return 0; fi
  kill -0 "$pid" 2>/dev/null
}

_mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }
_run_lock() {  # _run_lock RUN_DIR: V4-PK-003, one run-scoped critical section for acquire, recovery, terminal state and prune checks. mkdir is atomic.
  local d=$1 i=0 holder age
  mkdir -p "$d"
  while ! mkdir "$d/.runlock" 2>/dev/null; do
    # A dead holder (same host, pid gone) or a lock that never got a pid (its creator died between mkdir and the pid write, older than 5 s) is removed by ONE
    # reaper at a time (.runlock.reap, itself reaped when older than 30 s). The reaper re-reads the holder under the reap lock, so it cannot remove a new live lock.
    holder=; read -r holder < "$d/.runlock/pid" 2>/dev/null || true
    age=$(( $(_now) - $(_mtime "$d/.runlock") ))
    if { [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; } || { [ -z "$holder" ] && [ -d "$d/.runlock" ] && [ "$age" -gt 5 ]; }; then
      if [ -d "$d/.runlock.reap" ] && [ $(( $(_now) - $(_mtime "$d/.runlock.reap") )) -gt 30 ]; then rmdir "$d/.runlock.reap" 2>/dev/null || true; fi
      if mkdir "$d/.runlock.reap" 2>/dev/null; then
        local again=; read -r again < "$d/.runlock/pid" 2>/dev/null || true
        # a pid-less lock is reaped only if it is STILL old here (it may be a fresh lock made after another reaper) and its age is known
        local again_age=0; [ -n "$again" ] || { local mt; mt=$(_mtime "$d/.runlock"); [ "$mt" -gt 0 ] && again_age=$(( $(_now) - mt )); }
        if [ "$again" = "$holder" ] && { { [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; } || { [ -z "$holder" ] && [ "$again_age" -gt 5 ]; }; }; then rm -rf "$d/.runlock"; fi
        rmdir "$d/.runlock.reap" 2>/dev/null || true
        continue
      fi
    fi
    i=$((i + 1)); [ "$i" -le "${RUN_LOCK_TRIES:-400}" ] || return 1
    sleep 0.05
  done
  printf '%s\n' "$$" > "$d/.runlock/pid"
}
_run_unlock() { rm -rf "$1/.runlock"; }

acquire_run_lease() {  # acquire_run_lease RUN_DIR [PID]: exclusive. Fails (and changes nothing) when another live owner holds LEASE or a pruner holds the folder.
  # V3-PK-006: LEASE is created with noclobber (atomic create-if-absent) and carries an owner token; only that token may release it.
  # V4-PK-003: the whole check, stale recovery and create happen under the run lock, so two recoverers cannot both succeed.
  local d=$1 pid=${2:-$$} token tmp rc=0
  mkdir -p "$d"
  token="$$.$(_now).$RANDOM$RANDOM"
  if ! _run_lock "$d"; then log "refused: $d is busy (run lock held by another process)"; return 1; fi
  if [ -e "$d/LEASE" ]; then
    if lease_live "$d"; then log "refused: $d is owned by a live run (LEASE: $(cat "$d/LEASE" 2>/dev/null)); not changed"; _run_unlock "$d"; return 1; fi
    tmp="$d/LEASE.stale.$token"
    if ! mv "$d/LEASE" "$tmp" 2>/dev/null; then log "refused: $d lease changed while recovering"; _run_unlock "$d"; return 1; fi
    log "recovered a stale lease of $d (kept as $(basename "$tmp"))"
  fi
  if ! ( set -o noclobber; printf '%s %s %s %s\n' "$pid" "$(hostname)" "$(_now)" "$token" > "$d/LEASE" ) 2>/dev/null; then
    log "refused: $d was taken by another run first"; _run_unlock "$d"; return 1
  fi
  if [ -d "$d/.prune.lock" ]; then rm -f "$d/LEASE"; log "refused: $d is being pruned by another process"; _run_unlock "$d"; return 1; fi
  RUN_LEASE_TOKEN=$token; RUN_LEASE_DIR=$d
  rm -f "$d/STATE"                                   # a run that starts again is no longer finished
  _run_unlock "$d"
  # an early failure after acquisition still records a terminal state. This replaces an EXIT trap the sourcing script set before; call acquire_run_lease
  # in the main shell (not in $(...), which would lose RUN_LEASE_TOKEN) and set your own EXIT trap after it, calling _lease_exit_trap from it.
  trap '_lease_exit_trap $?' EXIT
  return $rc
}

_lease_owned() { [ -n "${RUN_LEASE_DIR:-}" ] && [ -f "$RUN_LEASE_DIR/LEASE" ] && [ "$(awk '{print $4}' "$RUN_LEASE_DIR/LEASE" 2>/dev/null)" = "${RUN_LEASE_TOKEN:-none}" ]; }
_release_lease() { if _lease_owned; then rm -f "$RUN_LEASE_DIR/LEASE"; fi; }   # an old or losing owner never removes a new owner's lease
stop_owned_workers() {  # V5-LD-001: stop_owned_workers LOG_DIR: end and drain every worker this run started (TERM, grace, KILL of the exact recorded process and its stages);
  # return 0 only when none of the recorded pids is alive afterwards. Called on every exit after launch, BEFORE the lease is released or a terminal state is written.
  local ld=$1 f p alive=0 pids=""
  [ -d "$ld" ] || return 0
  for f in "$ld"/*.pid; do [ -f "$f" ] && pids="$pids $(cat "$f" 2>/dev/null)"; done
  LOG_DIR=$ld bash "${START_WORKERS:-teams/02-data-b/pipeline/start_workers.sh}" stop >/dev/null 2>&1 || true
  for p in $pids; do
    [ -n "$p" ] || continue
    kill -0 "$p" 2>/dev/null || continue
    # any recorded pid still alive after the stop counts, fail-safe: the lease is kept. (start_workers.sh already skipped a pid whose start time differs and removed its files,
    # so a reused pid does not reach this loop through a pid file; a pid read before the stop that was reused meanwhile only keeps the lease longer.)
    alive=1
  done
  [ "$alive" = 0 ]
}
_lease_exit_trap() {  # the process ends while it still owns the lease and wrote no terminal state: record failure, keep every recoverable output
  local rc=$1
  [ -n "${RUN_LEASE_DIR:-}" ] || return 0
  # V5-LD-001: the owned worker and its stages stop first. If one cannot be stopped the lease stays, so no later run starts beside a live worker
  if [ -n "${WORKER_LOG_DIR:-}" ] && ! stop_owned_workers "$WORKER_LOG_DIR"; then
    log "the worker of this run did not stop: the run lease is kept"
    return 0
  fi
  if _run_lock "$RUN_LEASE_DIR"; then
    if _lease_owned && [ -z "$(_state_word "$RUN_LEASE_DIR")" ]; then _write_state "$RUN_LEASE_DIR" failed "${rc:-1}"; fi
    _release_lease
    _run_unlock "$RUN_LEASE_DIR"
  fi
}

_may_mutate() {  # _may_mutate OUT_BASE: V4-PK-003, may this process delete the run's work or write its state? Only the owner of the lease.
  # With a lease token (the normal wrapper): only if LEASE still carries that token. Without one (a caller that never took a lease): only if no live run holds the folder.
  local d=${1%/}
  if [ -n "${RUN_LEASE_TOKEN:-}" ]; then RUN_LEASE_DIR=${RUN_LEASE_DIR:-$d}; _lease_owned; return; fi
  ! lease_live "$d"
}

require_headroom() {  # require_headroom DIR NEED_KB: refuse to start when free space minus RESERVE_KB cannot hold the run
  local free; free=$(df -Pk "$1" | awk 'NR==2{print $4}')
  if [ "$free" -lt $(( $2 + ${RESERVE_KB:-104857600} )) ]; then log "refused: $((free / 1024 / 1024)) GB free in $1, need $(( $2 / 1024 / 1024 )) GB plus the reserve"; return 1; fi
}

_prune_one() {  # _prune_one RUN_DIR -> 0 when pruned, 1 when skipped under the lock
  local d=$1
  if ! _run_lock "$d"; then return 1; fi
  if ! mkdir "$d/.prune.lock" 2>/dev/null; then _run_unlock "$d"; return 1; fi
  if [ -n "${CLEANUP_TEST_HOOK_AFTER_LOCK:-}" ]; then eval "$CLEANUP_TEST_HOOK_AFTER_LOCK" "$d"; fi   # test seam: a run starts between check and delete
  if lease_live "$d" || [ "$(_state_word "$d")" != failed ]; then rmdir "$d/.prune.lock"; _run_unlock "$d"; log "kept $d: it became active or is no longer failed"; return 1; fi
  mv "$d/work" "$d/work.pruning.$$" 2>/dev/null || true
  _run_unlock "$d"                                   # the folder is fenced by .prune.lock from here: an acquirer refuses; the slow delete holds no run lock
  rm -rf "$d/work.pruning.$$" "$d/queue.jsonl.all"
  rmdir "$d/.prune.lock"
  log "pruned recovery inputs of failed run $d"
}

cleanup_run() {  # cleanup_run RC WORK_ROOT QUEUE_ALL OUT_BASE
  local rc=$1 work=$2 queue_all=$3 out_base=${4%/} keep=${KEEP_FAILED_RUNS:-2} ttl=${RETENTION_SECS:-604800} maxkb=${MAX_FAILED_KB:-209715200}
  # V5-PK-007: the ownership check and the mutation are ONE critical section under the run lock. A caller with no lease token (the compatibility path)
  # passed `! lease_live` and then deleted; a run that acquired in between lost its work. Now an acquirer cannot enter until the check, the move-aside
  # and the state write are done; the slow delete of the moved-aside copy holds no lock and touches nothing the new run can see.
  if ! _run_lock "$out_base"; then log "refused: could not take the run lock of $out_base; nothing deleted, no state written"; return 1; fi
  if ! _may_mutate "$out_base"; then _run_unlock "$out_base"; log "refused: this process does not own $out_base (its lease belongs to another run); nothing deleted, no state written"; return 1; fi
  if [ "$rc" -eq 0 ]; then
    local aside="$out_base/.cleaning.$$"
    mkdir -p "$aside"
    [ -e "$work" ] && mv "$work" "$aside/work" 2>/dev/null || true
    [ -e "$queue_all" ] && mv "$queue_all" "$aside/queue_all" 2>/dev/null || true
    _write_state "$out_base" done 0; RUN_LEASE_DIR=${RUN_LEASE_DIR:-$out_base}; _release_lease
    _run_unlock "$out_base"
    rm -rf "$aside"
    return 0
  fi
  _write_state "$out_base" failed "$rc"; RUN_LEASE_DIR=${RUN_LEASE_DIR:-$out_base}; _release_lease
  _run_unlock "$out_base"
  log "exit code $rc: kept $work and $queue_all for recovery (bounded: $keep failed runs, $((maxkb / 1024 / 1024)) GB, retention ${ttl}s)"
  local runs_dir; runs_dir=$(dirname "$out_base")
  local d n=0 now total_kb=0 kb; now=$(_now)
  # failed runs with no live lease, newest failure first (by the epoch in STATE); the current run is rank 1 and is never pruned
  local list; list=$(for d in "$runs_dir"/*/; do
      d=${d%/}
      if [ "$(_state_word "$d")" = failed ] && [ -d "$d/work" ] && ! lease_live "$d"; then echo "$(_state_epoch "$d") $d"; fi
    done | sort -rn)
  local epoch
  # pass 1: oldest eligible first, to apply the byte ceiling afterwards
  local victims=() all=()
  while read -r epoch d; do
    [ -n "$d" ] || continue
    n=$((n + 1)); kb=$(du -sk "$d/work" | cut -f1); total_kb=$((total_kb + kb)); all+=("$epoch $d $kb")
    [ "$d" = "$out_base" ] && continue
    [ $((now - epoch)) -ge "$ttl" ] || continue
    if [ "$n" -gt "$keep" ]; then victims+=("$d"); fi
  done <<EOF
$list
EOF
  local v
  for v in ${victims[@]+"${victims[@]}"}; do
    _prune_one "$v" || continue
    total_kb=$((total_kb - $(printf '%s\n' "${all[@]}" | awk -v d="$v" '$2==d{print $3}')))
  done
  # byte ceiling: expired failed runs, oldest first, beyond the count budget too
  if [ "$total_kb" -gt "$maxkb" ]; then
    local i x
    for ((i=${#all[@]}-1; i>=0; i--)); do
      [ "$total_kb" -gt "$maxkb" ] || break
      set -- ${all[$i]}; epoch=$1; d=$2; kb=$3
      [ "$d" = "$out_base" ] && continue
      [ -d "$d/work" ] || continue
      [ $((now - epoch)) -ge "$ttl" ] || continue
      if _prune_one "$d"; then total_kb=$((total_kb - kb)); fi
    done
    if [ "$total_kb" -gt "$maxkb" ]; then log "WARNING: failed-run inputs hold $((total_kb / 1024 / 1024)) GB, over the ceiling; none of the rest is eligible yet (young, active or the current run)"; fi
  fi
}
