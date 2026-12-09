#!/usr/bin/env bash
# The one TSAI job for dry run 2's DT vs LoRA vs Full FT comparison, started from where Team 5's run leaves its weights.
#
# Team 5's owner (Capstone Session General, 23 Nov): the checkpoint stays on the job machine, in the store
# /shared/ckpt under run id dryrun2-1234; a later job reads it by passing that store and run id. So this chain:
#   1. run folder: Team 5's out/dryrun2-1234 as it is when it still has checkpoint.pt; otherwise rebuild it from the
#      Team 7 store (capstone/run_folder_from_store.py: Team 7 export, strict keys, probe bits, model hash == summary.json)
#   2. probe file (capstone/make_probe_file.py, Team 5's loader and loss) that origin g5_delivery requires
#   3. router bias reach (capstone/router_bias_reach.py), a report for Team 9 and the lead; a failure here never stops the job
#   4. the lead's wrapper capstone/dryrun2_dt_compare.py, unchanged, with every argument after `--` passed through
#   5. each arm's own report: router bias unchanged, im_end at turn ends and mid-reply ($WORK/arm_checks.json)
#   6. with --keep-weights-dir: held-out bits per byte of the base and every kept arm in Team 9's dtype
#      (capstone/forget_bpb_kept.py, <out>/forget/forget_*.json), the half of the forgetting verdict that needs this GPU,
#      adapter config and run folder. Report only: a failure here is logged and does not change the job's exit code
# Steps 1 and 2 run on the GPU (--device cuda) so Team 7 compares the probe bits on the device class that saved them.
#
#   G5=<lab checkout> T5_OUT=<Team 5's out/dryrun2-1234> STORE=/shared/ckpt TOKENIZER=<tokenizer_p1536.json> \
#   TABLE=<raw_table_P32.npz> HELDOUT=<heldout jsonl of the run> HELDOUT_SOURCES=<its sources jsonl> \
#   EVAL_BATCH_TOKENS=<explicit evaluate budget> WORK=<scratch dir> \
#   bash teams/10-post-training/capstone/dryrun2_job_chain.sh -- <dryrun2_dt_compare.py arguments without
#   --g5-root/--run-folder/--tokenizer/--byte-table/--probe-file/--origin>
set -euo pipefail
: "${G5:?}" "${T5_OUT:?}" "${TOKENIZER:?}" "${TABLE:?}" "${HELDOUT:?}" "${HELDOUT_SOURCES:?}" "${WORK:?}" "${EVAL_BATCH_TOKENS:?}"
STORE="${STORE:-/shared/ckpt}"; DEVICE="${DEVICE:-cuda}"; PY="${PY:-python}"
[ "${1:-}" = "--" ] && shift
C="$G5/teams/10-post-training/capstone"
export PYTHONPATH="$G5/teams/07-infrastructure${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORK"
log() { echo "[dryrun2_job_chain $(date -u +%H:%M:%SZ)] $*"; }

# 0. Team 5's code for this run (capstone/g5_source_resolver.py). The run folder records the sha256 of Team 5's sources;
#    the adapter refuses a checkout whose files differ (right: wrong code on a checkpoint is a silent error). Team 5's
#    main moves, so when $G5 differs, the resolver finds the commit in the same repository with exactly the recorded
#    files, makes a detached worktree of it under $WORK and prints one loud block; every Team 5 load below uses it, and
#    the adapter's pin is still checked against it. No match, or not a git checkout: the job stops here with the fix.
#    Our own code ($C) stays the job checkout's.
[ -f "$T5_OUT/manifest.json" ] || { log "no $T5_OUT/manifest.json"; exit 2; }
G5R="$("$PY" "$C/g5_source_resolver.py" --g5-root "$G5" --manifest "$T5_OUT/manifest.json" --work "$WORK")"
log "Team 5 code root: $G5R"

if [ -f "$T5_OUT/checkpoint.pt" ]; then
  RF="$T5_OUT"; log "run folder: $RF (Team 5's own checkpoint.pt)"
else
  RF="$WORK/dr2_run"
  if [ -f "$RF/G10_FROM_STORE.json" ]; then
    log "run folder: $RF (rebuilt earlier, reused)"
  else
    log "rebuild from store $STORE (run id from $T5_OUT/manifest.json)"
    "$PY" "$C/run_folder_from_store.py" --g5-root "$G5R" --run-folder "$T5_OUT" --store "$STORE" --tokenizer "$TOKENIZER" \
      --byte-table "$TABLE" --heldout-data "$HELDOUT" --heldout-sources "$HELDOUT_SOURCES" --device "$DEVICE" --out "$RF"
  fi
fi
PF="$WORK/probe.json"
[ -f "$PF" ] || "$PY" "$C/make_probe_file.py" --g5-root "$G5R" --run "$RF" --tokenizer "$TOKENIZER" --byte-table "$TABLE" \
  --device "$DEVICE" --out "$PF"
"$PY" "$C/router_bias_reach.py" --g5-root "$G5R" --run-folder "$RF" --tokenizer "$TOKENIZER" --byte-table "$TABLE" \
  --heldout "$HELDOUT" --windows 8 --device "$DEVICE" --out "$WORK/router_bias_reach.json" \
  || log "router_bias_reach failed (report only; the job continues)"
log "wrapper: dryrun2_dt_compare.py --run-folder $RF --probe-file $PF --origin g5_delivery $*"
KEEP=""; KEEP_ARMS="dt"; prev=""
for x in "$@"; do
  [ "$prev" = "--keep-weights-dir" ] && KEEP="$x"
  [ "$prev" = "--keep-weights-arms" ] && KEEP_ARMS="$x"
  prev="$x"
done
# the committed checkpoint a kept folder points at (empty if none); Team 7 names every commit step_<N>-e<epoch>
kept_path() {
  "$PY" - "$1" <<'PYEOF'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
print((json.loads(p.read_text()).get("path") or "") if p.is_file() else "")
PYEOF
}
if [ -n "$KEEP" ]; then  # what an earlier attempt left: step 6 measures only what this run commits
  for arm in ${KEEP_ARMS//,/ }; do
    kept_path "$KEEP/g10-dr2-$arm/latest.json" > "$WORK/kept_before_$arm" || true
  done
fi
set +e
"$PY" "$C/dryrun2_dt_compare.py" --g5-root "$G5R" --run-folder "$RF" --tokenizer "$TOKENIZER" --byte-table "$TABLE" \
  --probe-file "$PF" --origin g5_delivery --eval-batch-tokens "$EVAL_BATCH_TOKENS" "$@"
RC=$?
set -e
OUT=""; prev=""; for x in "$@"; do [ "$prev" = "--out" ] && OUT="$x"; prev="$x"; done
# 5. every arm's own report: the router bias stayed as delivered, and im_end at turn ends and mid-reply (job ADP)
"$PY" - "$OUT" "$WORK/arm_checks.json" <<'PYEOF' || RC=${RC/#0/5}
import json, sys
from pathlib import Path
out, dest = Path(sys.argv[1]), Path(sys.argv[2])
arms, bad = {}, []
for rep in sorted(out.glob("sft_*/sft_report.json")):
    r = json.loads(rep.read_text())
    rb, im = r.get("router_bias_unchanged") or {}, r.get("im_end_at_targets") or {}
    arms[rep.parent.name] = {"router_bias_unchanged": rb.get("pass"), "im_end_at_targets": im}
    if rb.get("pass") is not True:
        bad.append(rep.parent.name)
dest.write_text(json.dumps({"arms": arms, "router_bias_failed": bad}, indent=1))
print(json.dumps({"arm_checks": {a: {"router_bias_unchanged": v["router_bias_unchanged"],
                  "im_end_end_mid": [(v["im_end_at_targets"].get(k) or {}).get(f) for k in ("before", "after")
                                     for f in ("mean_logprob", "mid_logprob")]} for a, v in arms.items()}}))
sys.exit(1 if bad or not arms else 0)
PYEOF
# 6. held-out bits per byte for the base and the kept arms (forgetting verdict); never changes the exit code
if [ -n "$KEEP" ]; then
  KEPT=()
  for arm in ${KEEP_ARMS//,/ }; do
    latest="$KEEP/g10-dr2-$arm/latest.json"
    if [ ! -f "$latest" ]; then continue; fi
    now="$(kept_path "$latest" || true)"
    if [ -n "$now" ] && [ "$now" != "$(cat "$WORK/kept_before_$arm" 2>/dev/null)" ]; then
      KEPT+=(--kept "$KEEP/g10-dr2-$arm")
    else
      log "not measuring $KEEP/g10-dr2-$arm: this run committed no new checkpoint for the $arm arm"
    fi
  done
  if [ "${#KEPT[@]}" -eq 0 ] || [ ! -f "$OUT/adapter.yaml" ]; then
    log "forgetting bits per byte skipped: no kept arm folder under $KEEP, or no $OUT/adapter.yaml"
  else
    log "forgetting bits per byte: base and kept arms -> $OUT/forget"
    "$PY" "$C/forget_bpb_kept.py" --adapter-config "$OUT/adapter.yaml" --heldout "$HELDOUT" \
      --heldout-sources "$HELDOUT_SOURCES" --eval-batch-tokens "$EVAL_BATCH_TOKENS" "${KEPT[@]}" \
      --device "$DEVICE" --dtype auto --out-dir "$OUT/forget" \
      || log "forget_bpb_kept failed (report only; run it again from $OUT/adapter.yaml and the kept folders)"
  fi
fi
log "done: wrapper exit $RC, arm checks in $WORK/arm_checks.json"
exit $RC
