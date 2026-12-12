#!/bin/bash
# mac_upload_and_readback.sh - runs on the Mac. Moves the box's artifacts and a run's store to the lab bucket with the lab-agent
# profile and reads them back.   usage:  mac_upload_and_readback.sh check | artifacts | readback <RUN_ID>
#   check      aws sts get-caller-identity and a listing of the prefix (read only)
#   artifacts  step 1: the indic3 dictionary archive, the encoder and the byte table, from the box to s3://BUCKET/PREFIX/artifacts/<sha256>/<name>
#              (+ <name>.sha256), sha256 checked before and after
#   readback   step 2: the run's store from the box (rsync) to s3://BUCKET/PREFIX/first-pack/<RUN_ID>/..., then every object is
#              downloaded again, its sha256 compared with RESULT.json, and the lab loader reads the shards (readback_check.py)
# Never overwrites a key (conditional create, If-None-Match). An existing key is skipped only when its stored SHA-256 equals the local file's. AccessDenied exits 3 and
# is never success. The pulled store is kept in $RECOVERY_DIR (default ~/runfirst_recovery) until the read-back has passed; UPLOAD_COMPLETE.json is the receipt.
# Config: runfirst.env next to this file (or $RUNFIRST_ENV); see runfirst.env.example.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1090
source "${RUNFIRST_ENV:-$HERE/runfirst.env}"
: "${BOX_HOST:?}" "${BOX_REPO:?}" "${S3_BUCKET:?}" "${S3_PREFIX:?}" "${AWS_PROFILE_NAME:?}"
LOG_DIR=${LOG_DIR:-/tmp/runfirst_logs}
mkdir -p "$LOG_DIR"
AWS=(aws --profile "$AWS_PROFILE_NAME")
SSH=(ssh -o ConnectTimeout=15 -o BatchMode=yes "$BOX_HOST")
TMP=${TMPDIR:-/tmp}/runfirst_$$
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP"
ARCHIVE_NAME=top1m-v5p-top1m-indic3-forced6-2026-12-06.tar.gz
ARCHIVE_SHA=6a97af187e332ba5f6a24a97c372bf62fc88524001cac106c6ee3d6a0de00714
ENC_SHA=f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44
DICT_SHA=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584
P1536_SHA=e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
BT_PIN=5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb   # byte_table_pins.json: the plain byte table of the dictionary 12940dda
log() { echo "[$(TZ=Asia/Kolkata date '+%d %b %H:%M:%S IST')] $*"; }
die() { log "ERROR: $*"; exit 1; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

check() {
  "${AWS[@]}" sts get-caller-identity >/dev/null || die "the $AWS_PROFILE_NAME profile does not work (aws sts get-caller-identity)"
  log "profile $AWS_PROFILE_NAME works; listing s3://$S3_BUCKET/$S3_PREFIX/ (read only)"
  "${AWS[@]}" s3 ls "s3://$S3_BUCKET/$S3_PREFIX/" || log "(nothing under the prefix yet, or no list permission)"
}

die_denied() { log "ERROR: $*"; exit 3; }
# shellcheck disable=SC1091
source "$HERE/s3_put.sh"

remote_find() {  # remote_find NAME: first match under BOX_SEARCH_DIRS on the box
  "${SSH[@]}" "for d in $BOX_SEARCH_DIRS; do find \"\$d\" -maxdepth 6 -name '$1' -type f 2>/dev/null; done | head -5"
}

artifacts() {
  check
  local dest="$TMP/artifacts"; mkdir -p "$dest"
  local archive=${BOX_DICT_ARCHIVE:-} enc=${BOX_ENCODER:-} bt=${BOX_BYTE_TABLE:-}
  [ -n "$archive" ] || archive=$(remote_find "$ARCHIVE_NAME" | head -1)
  [ -n "$bt" ] || bt=$(remote_find raw_table_indic3.npz | head -1)
  if [ -z "$enc" ]; then  # the encoder: the candidate whose sha256 is the final one
    for c in $(remote_find supertok_enc); do
      s=$("${SSH[@]}" "sha256sum '$c' | cut -d' ' -f1")
      [ "$s" = "$ENC_SHA" ] && { enc=$c; break; }
    done
  fi
  [ -n "$archive" ] && [ -n "$enc" ] && [ -n "$bt" ] || die "not found on the box: archive='$archive' encoder='$enc' byte table='$bt' (set BOX_DICT_ARCHIVE, BOX_ENCODER, BOX_BYTE_TABLE)"
  log "box files: $archive | $enc | $bt"
  # the unpacked dictionary folder on the box, for run_first_pack.sh; the paths are written for watch_box.sh
  local ddir=${BOX_DICT_DIR:-}
  if [ -z "$ddir" ]; then
    ddir=$(remote_find MANIFEST.json | grep "top1m-v5p-top1m-indic3-forced6-2026-12-06" | head -1 || true)
    ddir=${ddir%/MANIFEST.json}
  fi
  [ -n "$ddir" ] || die "no unpacked dictionary folder (top1m-v5p-top1m-indic3-forced6-2026-12-06) on the box: set BOX_DICT_DIR"
  printf "BOX_ENCODER='%s'\nBOX_DICT_DIR='%s'\n" "$enc" "$ddir" > "$LOG_DIR/box_paths.env"
  local n
  for pair in "archive:$archive:$ARCHIVE_SHA" "supertok_enc:$enc:$ENC_SHA" "byte_table:$bt:"; do
    IFS=: read -r kind remote want <<< "$pair"
    n=$(basename "$remote")
    scp -q -o ConnectTimeout=15 -o BatchMode=yes "$BOX_HOST:$remote" "$dest/$n"
    got=$(sha "$dest/$n")
    if [ -n "$want" ] && [ "$got" != "$want" ]; then die "$n: sha256 $got, expected $want"; fi
    [ "$kind" = byte_table ] && log "byte table sha256 $got (no frozen value to compare; recorded)"
    echo "$got  $n" > "$dest/$n.sha256"
    key="$S3_PREFIX/artifacts/$got/$n"
    put "$dest/$n" "$key"; put "$dest/$n.sha256" "$key.sha256"
    # read back and compare
    "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$key" "$TMP/rb_$n"
    [ "$(sha "$TMP/rb_$n")" = "$got" ] || die "$n: read back from S3 differs"
    log "read back ok: $n $got"
  done
  # the plain byte table folder (TSAI, 7 Dec): three table files and byte_table.sha256, whose own sha256 must be the pin pair BT_PIN.
  # Not found or not matching: a warning only (the first run uses its bundle and does not need it); BYTE_TABLE_URI is written when it is uploaded.
  local btdir=${BOX_PLAIN_BYTE_TABLE_DIR:-} c
  if [ -z "$btdir" ]; then
    for c in $(remote_find byte_table.sha256); do
      [ "$("${SSH[@]}" "sha256sum '$c' | cut -d' ' -f1")" = "$BT_PIN" ] && { btdir=$(dirname "$c"); break; }
    done
  fi
  if [ -z "$btdir" ]; then
    log "WARNING: no plain byte table folder with byte_table.sha256 $BT_PIN on the box: BYTE_TABLE_URI not set"
  else
    local btn=byte_table_indic3.tar.gz btf="$dest/byte_table_indic3.tar.gz" btsha btkey
    "${SSH[@]}" "cd '$btdir' && tar --sort=name --mtime='2026-12-03 00:00:00Z' --owner=0 --group=0 --numeric-owner -cf - byte_table_bytes.bin byte_table_lengths.u8 byte_table_offsets.u32 byte_table.sha256 | gzip -9 -n" > "$btf" || die "tar of $btdir failed"
    btsha=$(sha "$btf"); echo "$btsha  $btn" > "$btf.sha256"
    btkey="$S3_PREFIX/artifacts/$btsha/$btn"
    put "$btf" "$btkey"; put "$btf.sha256" "$btkey.sha256"
    "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$btkey" "$TMP/rb_$btn"
    [ "$(sha "$TMP/rb_$btn")" = "$btsha" ] || die "$btn: read back from S3 differs"
    printf "BYTE_TABLE_URI='s3://%s/%s'\nBYTE_TABLE_ARCHIVE_SHA256='%s'\nBYTE_TABLE_SHA256='%s'\n" "$S3_BUCKET" "$btkey" "$btsha" "$BT_PIN" > "$LOG_DIR/byte_table.env"
    log "plain byte table: s3://$S3_BUCKET/$btkey (archive sha256 $btsha; byte_table.sha256 pin $BT_PIN)"
  fi
  printf '{"dictionary_sha256": "%s", "p1536_tokenizer_sha256": "%s", "encoder_sha256": "%s", "archive_sha256": "%s"}\n' "$DICT_SHA" "$P1536_SHA" "$ENC_SHA" "$ARCHIVE_SHA" > "$dest/PINS.json"
  s=$(sha "$dest/PINS.json"); put "$dest/PINS.json" "$S3_PREFIX/artifacts/$s/PINS.json"
  log "artifacts done"
}

now() { python3 -c 'import time; print(time.time())'; }
lap() { python3 -c 'import sys; print(round(float(sys.argv[2]) - float(sys.argv[1]), 3))' "$1" "$(now)"; }

# par_each FUNC < catalog.tsv: FUNC REL BYTES SHA for each line, at most $JOBS at a time (UPLOAD_JOBS, default 4; 1 = serial).
# Fails when any job failed; exit code 3 (denied) wins over 1, so a denied write is never reported as a plain failure. bash 3.2 safe (no wait -n).
par_each() {
  local fn=$1 rel size sha pids=() p worst=0 rc running
  while IFS=$'\t' read -r rel size sha; do
    while :; do running=$(jobs -rp | wc -l | tr -d ' '); [ "$running" -lt "${UPLOAD_JOBS:-4}" ] && break; sleep 0.2; done
    ( "$fn" "$rel" "$size" "$sha" ) </dev/null &
    pids+=($!)
  done
  for p in ${pids[@]+"${pids[@]}"}; do
    if wait "$p"; then rc=0; else rc=$?; fi
    if [ "$rc" -eq 3 ]; then worst=3; elif [ "$rc" -ne 0 ] && [ "$worst" -eq 0 ]; then worst=1; fi
  done
  return "$worst"
}

xfer_up() {  # REL BYTES SHA: one conditional put (or a same-content skip), timed
  local rel=$1 size=$2 t0 oc op=skip b=0
  oc=$(mktemp "$TMP/oc.XXXXXX"); t0=$(now)
  PUT_OUTCOME_FILE=$oc put "$LOCAL_STORE/$rel" "$KEYBASE/$rel"
  if [ "$(cat "$oc")" = uploaded ]; then op=put; b=$size; fi
  printf '%s\t%s\t%s\n' "$op" "$b" "$(lap "$t0")" >> "$TMP/metrics.tsv"
}

xfer_down() {  # REL BYTES SHA: read the object back and compare its sha256 with the catalog; a verified object is not fetched again on a retry
  local rel=$1 size=$2 sha=$3 t0 got
  if grep -qxF "$rel"$'\t'"$sha" "$VERIFIED" && [ -f "$DOWN/$rel" ] && [ "$(wc -c < "$DOWN/$rel" | tr -d ' ')" = "$size" ]; then
    printf 'get_skipped\t0\t0\n' >> "$TMP/metrics.tsv"; return 0
  fi
  mkdir -p "$DOWN/$(dirname "$rel")"; t0=$(now)
  "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$KEYBASE/$rel" "$DOWN/$rel" || die "read back of $rel failed"
  got=$(sha "$DOWN/$rel")
  [ "$got" = "$sha" ] || die "$rel: read back from S3 differs ($got, expected $sha)"
  printf '%s\t%s\n' "$rel" "$sha" >> "$VERIFIED"
  printf 'get\t%s\t%s\n' "$size" "$(lap "$t0")" >> "$TMP/metrics.tsv"
}

# V9-LD-002: the small operational records are bound to the verification (sha256 in RESULT.json), STATE is a successful terminal record, and the restored records
# pass the same validators the worker and the verify step use: the queue against its admission sidecar (stream_v1.py check-queue) and the verify sample against the queue.
# Run before any upload and again right before the receipt is written.
# V10-LD-001: the two validators (stream_v1.py, verify_sample.py) live in the pinned checkout. In the source tree they sit beside this script; in the delivered
# package (08_run_scripts) they do not, so they are taken from the pinned LAB_REPO that this wrapper already requires. The wrapper never looks for them beside itself
# in a layout where they are not.
validator_pipe() {
  local beside; beside=$(cd "$HERE/.." && pwd)
  if [ -f "$beside/stream_v1.py" ] && [ -f "$beside/../../01-data-a/pipeline/verify_sample.py" ]; then echo "$beside"; else echo "${LAB_REPO:?set LAB_REPO}/teams/02-data-b/pipeline"; fi
}
require_validators() {   # before any payload is pulled: the helpers this wrapper will run must exist
  local pipe; pipe=$(validator_pipe)
  [ -f "$pipe/stream_v1.py" ] || die "stream_v1.py is not at $pipe: set LAB_REPO to the pinned checkout"
  [ -f "$pipe/../../01-data-a/pipeline/verify_sample.py" ] || die "verify_sample.py is not beside $pipe: set LAB_REPO to the pinned checkout"
}
check_records() {
  local run=$1 pipe; pipe=$(validator_pipe)
  python3 -I "$HERE/transfer_tools.py" records --root "$LOCAL_STORE" --run "$run" || die "the recovery records are not the successful run's sealed records"
  python3 -I "$pipe/stream_v1.py" check-queue --queue "$LOCAL_STORE/queue.jsonl" >/dev/null || die "the restored queue does not match its admission record (check-queue refused)"
  python3 -I "$pipe/../../01-data-a/pipeline/verify_sample.py" check --sample "$LOCAL_STORE/verify_sample.json" --queue "$LOCAL_STORE/queue.jsonl" >/dev/null \
    || die "the restored verify sample is not this queue's sample (verify_sample.py check refused)"
}

# readback RUN_ID. Policy (V2-PK-009): first publication reads back and hashes every object. A retry reuses what is already verified:
#  - $VERIFIED (next to the recovery copy) lists "path<TAB>sha256" of every object whose read-back matched; those are not downloaded again
#  - when every object is already in S3 with the right checksum (HEAD) and the stored UPLOAD_COMPLETE.json equals the receipt computed from the
#    local catalog, the run is already complete: nothing is downloaded and nothing is written
readback() {
  local run=${1:?usage: readback RUN_ID}
  check
  require_validators
  local recovery=${RECOVERY_DIR:-$HOME/runfirst_recovery}
  LOCAL_STORE="$recovery/$run"; DOWN="$recovery/$run.readback"; VERIFIED="$recovery/$run.verified.tsv"
  KEYBASE="$S3_PREFIX/${RUN_KIND:-first_pack}/$run"
  mkdir -p "$LOCAL_STORE" "$DOWN"; touch "$VERIFIED"; : > "$TMP/metrics.tsv"
  # V7-LD-003: the first hop carries only what RESULT.json commits plus the metadata list (transfer_tools.META_PREFIXES): an orphan attempt is never pulled.
  # RESULT.json first (alone), then the filter rules made from it, then the rest.
  local remote="$BOX_HOST:${REMOTE_REPO:-$BOX_REPO}/out/${RUN_KIND:-first_pack}/$run/"
  rsync -a --partial -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" "${remote}RESULT.json" "$LOCAL_STORE/" || die "RESULT.json could not be pulled"
  local result_sha; result_sha=$(shasum -a 256 "$LOCAL_STORE/RESULT.json" | cut -d' ' -f1)
  python3 -I "$HERE/transfer_tools.py" rules --result "$LOCAL_STORE/RESULT.json" --out "$TMP/pull_rules.txt" || die "the pull rules cannot be made from RESULT.json"
  # V9-LD-002: a record of the recovery folder is present only when THIS pull brings it from the source. One left by an earlier recovery copy under the same name
  # is removed first, so it can never stand in for a record that is absent at the source (the catalog then refuses the missing record).
  local rec; for rec in $(python3 -I "$HERE/transfer_tools.py" record-names); do rm -f "$LOCAL_STORE/$rec"; done
  rsync -a --partial -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" -f "merge $TMP/pull_rules.txt" "$remote" "$LOCAL_STORE/"
  [ -f "$LOCAL_STORE/RESULT.json" ] || die "no RESULT.json in the pulled store"
  # V8-LD-002: both pulls are of ONE verification: the same RESULT.json, a successful state, this run, and an authority (done markers, committed objects) that still matches
  [ "$(shasum -a 256 "$LOCAL_STORE/RESULT.json" | cut -d' ' -f1)" = "$result_sha" ] || die "RESULT.json changed between the two pulls: the run was verified again; start the readback again"
  python3 -I "$HERE/transfer_tools.py" bind --root "$LOCAL_STORE" --run "$run" --lab-repo "${LAB_REPO:?set LAB_REPO}" || die "the pulled store is not the one the verifier accepted"
  check_records "$run"
  python3 -I - "$LOCAL_STORE" <<'PYEOF' || die "RESULT.json lists problems or a file differs from its sha256"
import hashlib, json, os, sys
root = sys.argv[1]
res = json.load(open(os.path.join(root, "RESULT.json")))
if res["problems"]:
    sys.exit(res["problems"])
for f in res["files"]:
    h = hashlib.sha256()
    with open(os.path.join(root, f["path"]), "rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    if h.hexdigest() != f["sha256"]:
        sys.exit(f"{f['path']}: {h.hexdigest()} != {f['sha256']}")
print("pulled store matches RESULT.json:", len(res["files"]), "files")
PYEOF
  # the catalog (path, bytes, sha256 of every file) is the manifest: an empty or odd store is refused here, before any upload
  python3 -I "$HERE/transfer_tools.py" catalog --root "$LOCAL_STORE" --out "$TMP/catalog.tsv" || die "the pulled store has no valid catalog"
  python3 -I "$HERE/transfer_tools.py" receipt --root "$LOCAL_STORE" --catalog "$TMP/catalog.tsv" --run "$run" --dictionary-sha256 "$DICT_SHA" --out "$TMP/UPLOAD_COMPLETE.json" \
    || die "the receipt cannot be built from the catalog"
  par_each xfer_up < "$TMP/catalog.tsv"
  if ! grep -q '^put' "$TMP/metrics.tsv" && same_remote "$TMP/UPLOAD_COMPLETE.json" "$KEYBASE/UPLOAD_COMPLETE.json"; then
    log "already complete: every object is in S3 with its checksum and the stored receipt equals this catalog's (no download, nothing written)"
    return 0
  fi
  log "read back from S3"
  par_each xfer_down < "$TMP/catalog.tsv"
  python3 -I "$HERE/readback_check.py" --root "$DOWN" --lab-repo "${LAB_REPO:?set LAB_REPO}" --dictionary-sha256 "$DICT_SHA" --tokenizer-sha256 "$P1536_SHA" --eos-id 130822
  # the receipt: only now is the upload complete (a worker-local done marker is not this). V9-LD-002: the records are checked once more first.
  check_records "$run"
  put "$TMP/UPLOAD_COMPLETE.json" "$KEYBASE/UPLOAD_COMPLETE.json"
  python3 -I "$HERE/transfer_tools.py" metrics --log "$TMP/metrics.tsv" --out "$LOG_DIR/transfer_metrics.json" >/dev/null
  rm -rf "$DOWN" "$VERIFIED"
  log "readback done: s3://$S3_BUCKET/$KEYBASE/ (receipt written; recovery copy kept in $LOCAL_STORE, delete it by hand when you no longer need it; metrics in $LOG_DIR/transfer_metrics.json)"
}

case "${1:-}" in
  check) check ;;
  artifacts) artifacts ;;
  readback) readback "${2:-}" ;;
  *) echo "usage: $0 check | artifacts | readback <RUN_ID>" >&2; exit 2 ;;
esac
