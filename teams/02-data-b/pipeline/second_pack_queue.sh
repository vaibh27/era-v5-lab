#!/bin/bash
# second_pack_queue.sh - the ONE command that makes a run's queue: the final bounded queue, its admission sidecar and its verify-sample plan, together (V3-PK-001).
# Run from the repository root. Steps, all or nothing (the three files are moved into place only when every step passed):
#   1. stream_v1.py make-queue   --source-list --registry --lanes [--pilot-ledger]  -> <QUEUE>.all and <QUEUE>.all.admission.json (sealed over the compiled queue)
#   2. stream_v1.py select-queue --free-kb --headroom-gb --max-parts ...            -> <QUEUE> and <QUEUE>.admission.json (a sealed subset of step 1)
#   3. verify_sample.py plan --queue <QUEUE> --out <VERIFY_SAMPLE>, then verify_sample.py check (the sample is bound to the FINAL queue)
# A re-run with the same QUEUE reuses the three files when they are all there and still match each other (same recorded identities, no new pilot reservation)
# AND the request is the one the queue was made for (V4-PK-007): PACK must be a pack of the queue, and the request fingerprint (pack, source list, registry,
# caps file, split and piece policy, MAX_PARTS, MIN_BYTES, PICK_SMALLEST) is kept in <QUEUE>.request.json. A changed request is REFUSED (exit 2) unless
# RESUME_FROZEN=1, which resumes the frozen queue on purpose, prints its pack, part count and admission digest, and keeps its original admission.
# There is no --allow-unadmitted here, and ALLOW_UNADMITTED is not read: the release path always has an admission sidecar.
# env (required): PACK  QUEUE (the final queue path)
# env (optional): RESUME_FROZEN=1 (resume an existing queue although the request changed)  PY (python3)  SOURCE_LIST (teams/02-data-b/supply/source_list_v1_files.csv)  REGISTRY (teams/02-data-b/registry/source_registry_v1.csv)
#   LANES (teams/02-data-b/supply/source_list_v1_caps_1t.csv)  SOURCES (the source list with the worker column)  ALLOCATION_CATALOG (default: the committed supply folder)
#   PILOT_LEDGER (the shared pilot ledger; needed when the pack is PILOT)  VERIFY_SAMPLE (default <QUEUE dir>/verify_sample.json)
#   FREE_KB HEADROOM_GB (default 10) MAX_PARTS MIN_BYTES PICK_SMALLEST=1  PIECE_BYTES SPLIT_BYTES
# prints on its last line:  QUEUE_ADMISSION=<digest> QUEUE=<path> VERIFY_SAMPLE=<path>      Exit 0 ok, 2 refused (nothing is left in place).
set -euo pipefail
PY=${PY:-python3}
: "${PACK:?set PACK}" "${QUEUE:?set QUEUE (the final queue path)}"
SOURCE_LIST=${SOURCE_LIST:-teams/02-data-b/supply/source_list_v1_files.csv}
REGISTRY=${REGISTRY:-teams/02-data-b/registry/source_registry_v1.csv}
LANES=${LANES:-teams/02-data-b/supply/source_list_v1_caps_1t.csv}
VERIFY_SAMPLE=${VERIFY_SAMPLE:-$(dirname "$QUEUE")/verify_sample.json}
SV="$PY -I teams/02-data-b/pipeline/stream_v1.py"
VS="$PY -I teams/01-data-a/pipeline/verify_sample.py"
refuse() { echo "REFUSED: $*" >&2; exit 2; }
request_json() {   # the canonical request of this call: what the queue is made from
  $PY -I - "$PACK" "$SOURCE_LIST" "$REGISTRY" "$LANES" "${MAX_PARTS:-}" "${MIN_BYTES:-}" "${PICK_SMALLEST:-}" "${PIECE_BYTES:-}" "${SPLIT_BYTES:-}" "${SOURCES:-}" "${ALLOCATION_CATALOG:-}" <<'PYEOF'
import hashlib, json, os, sys
keys = ["pack", "source_list", "registry", "lanes", "max_parts", "min_bytes", "pick_smallest", "piece_bytes", "split_bytes", "sources", "allocation_catalog"]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if p and os.path.isfile(p) else None
a = dict(zip(keys, sys.argv[1:]))
for k in ("source_list", "registry", "lanes", "sources"):
    a[k] = sha(a[k])
a["allocation_catalog"] = a["allocation_catalog"] or None
print(json.dumps(a, sort_keys=True, separators=(",", ":")))
PYEOF
}
queue_packs() { $PY -I -c 'import json,sys; print(",".join(sorted({json.loads(l)["pack"] for l in open(sys.argv[1]) if l.strip()})))' "$1"; }
# V5-PF-001: the footer plans of earlier runs are kept next to the shared pilot ledger (keyed by source url, bytes, sha256 and split policy), so a new run id does not read the footers again
[ -n "${PILOT_LEDGER:-}" ] && export FOOTER_PLAN_CACHE=${FOOTER_PLAN_CACHE:-$(dirname "$PILOT_LEDGER")/footer_plans.json}
[ -d teams/02-data-b/pipeline ] || refuse "not a repository root (no teams/02-data-b/pipeline)"
mkdir -p "$(dirname "$QUEUE")"
if [ -f "$QUEUE" ] && [ -f "$QUEUE.admission.json" ] && [ -f "$VERIFY_SAMPLE" ] && $VS check --sample "$VERIFY_SAMPLE" --queue "$QUEUE" >/dev/null 2>&1 \
   && $SV check-queue --queue "$QUEUE" >/dev/null 2>&1; then
  qp=$(queue_packs "$QUEUE")
  case ",$qp," in *",$PACK,"*) ;; *) refuse "PACK=$PACK is not a pack of the queue in place ($qp): use a new run id, or ask for the queue's pack";; esac
  if [ -f "$QUEUE.request.json" ]; then   # V10-LD-002: the same check the verifier and the transfer use; a request that cannot be parsed is refused here, not adopted
    $PY -I teams/02-data-b/pipeline/upload/transfer_tools.py check-request --file "$QUEUE.request.json" 2>/dev/null || refuse "the request record of the queue in place is not a valid request ($($PY -I teams/02-data-b/pipeline/upload/transfer_tools.py check-request --file "$QUEUE.request.json" 2>&1 | tail -1)). Use a new run id, or repair the record"
  fi
  now=$(request_json); old_req=$(cat "$QUEUE.request.json" 2>/dev/null || true)
  if [ -n "$old_req" ] && [ "$now" != "$old_req" ]; then
    diff_keys=$($PY -I -c 'import json,sys; a,b=json.loads(sys.argv[1]),json.loads(sys.argv[2]); print(",".join(k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)))' "$old_req" "$now")
    [ "${RESUME_FROZEN:-}" = 1 ] || refuse "the request changed since this queue was made (differs in: $diff_keys). Use a new run id, or RESUME_FROZEN=1 to resume the frozen queue ($qp, $(wc -l < "$QUEUE" | tr -d ' ') part(s))"
    echo "FROZEN RESUME: the request differs in $diff_keys; the queue keeps its original admission"
  elif [ -z "$old_req" ]; then
    # V5-PK-008: a queue with no request record cannot show that the request is unchanged, so resuming it is a deliberate act
    [ "${RESUME_FROZEN:-}" = 1 ] || refuse "this queue has no request record (made before V4-PK-007), so it cannot show that the request is unchanged. Use a new run id, or RESUME_FROZEN=1 to adopt the frozen queue ($qp, $(wc -l < "$QUEUE" | tr -d ' ') part(s))"
    echo "FROZEN RESUME: this queue has no request record; it is adopted as it is"
  fi
  echo "frozen queue: packs $qp, $(wc -l < "$QUEUE" | tr -d ' ') part(s), admission $($PY -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["digest"][:12])' "$QUEUE.admission.json")"
  echo "reusing the queue, sidecar and sample already in place"
else
  T=$QUEUE.build.$$; rm -rf "$T"; mkdir -p "$T"; trap 'rm -rf "$T"' EXIT
  args=(make-queue --source-list "$SOURCE_LIST" --registry "$REGISTRY" --lanes "$LANES" --pack "$PACK" --out "$T/queue.jsonl.all")
  [ -n "${SOURCES:-}" ] && args+=(--sources "$SOURCES")
  [ -n "${ALLOCATION_CATALOG:-}" ] && args+=(--allocation-catalog "$ALLOCATION_CATALOG")
  [ -n "${PILOT_LEDGER:-}" ] && args+=(--pilot-ledger "$PILOT_LEDGER")
  [ -n "${PIECE_BYTES:-}" ] && args+=(--piece-bytes "$PIECE_BYTES")
  [ -n "${SPLIT_BYTES:-}" ] && args+=(--split-bytes "$SPLIT_BYTES")
  $SV "${args[@]}" || refuse "make-queue refused (see above)"
  sel=(select-queue --queue "$T/queue.jsonl.all" --out "$T/queue.jsonl" --headroom-gb "${HEADROOM_GB:-10}")
  [ -n "${FREE_KB:-}" ] && sel+=(--free-kb "$FREE_KB")
  [ -n "${MAX_PARTS:-}" ] && [ "${MAX_PARTS:-0}" != 0 ] && sel+=(--max-parts "$MAX_PARTS")
  [ -n "${MIN_BYTES:-}" ] && sel+=(--min-bytes "$MIN_BYTES")
  [ -n "${PICK_SMALLEST:-}" ] && sel+=(--pick-smallest)
  $SV "${sel[@]}" || refuse "select-queue refused (see above)"
  $VS plan --queue "$T/queue.jsonl" --out "$T/verify_sample.json" || refuse "verify_sample plan refused"
  $VS check --sample "$T/verify_sample.json" --queue "$T/queue.jsonl" || refuse "verify_sample check refused"
  # the sample records the queue's sha256 (its content), so it stays valid at the final path; all three move together
  request_json > "$T/request.json"; mv -f "$T/request.json" "$QUEUE.request.json"
  mv -f "$T/queue.jsonl.all" "$QUEUE.all"; mv -f "$T/queue.jsonl.all.admission.json" "$QUEUE.all.admission.json"
  mv -f "$T/verify_sample.json" "$VERIFY_SAMPLE"; mv -f "$T/queue.jsonl.admission.json" "$QUEUE.admission.json"; mv -f "$T/queue.jsonl" "$QUEUE"
  trap - EXIT; rm -rf "$T"
  $VS check --sample "$VERIFY_SAMPLE" --queue "$QUEUE" >/dev/null || refuse "the sample does not match the queue in place"
fi
D=$($PY -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["digest"])' "$QUEUE.admission.json")
echo "QUEUE_ADMISSION=$D QUEUE=$QUEUE VERIFY_SAMPLE=$VERIFY_SAMPLE"
