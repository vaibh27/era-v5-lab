# s3_put.sh: put LOCAL KEY. Sourced by mac_upload_and_readback.sh. Needs: AWS (array), S3_BUCKET, log, and die (exit 1) / die_denied (exit 3).
#  - absence is told from other HEAD errors: only "not found" lets the upload go on; a 403 or a network error stops the script
#  - an existing key is skipped only when its stored SHA-256 equals the local file's (same size is not enough); an object stored without a
#    checksum is downloaded and compared
#  - the write is conditional (If-None-Match: *): two writers cannot both create the key, and nothing is ever overwritten
#  - AccessDenied is a failure with its own exit code (3): it never counts as success
#  - the caller runs under set -euo pipefail, so every AWS call whose failure is expected is captured inside an `if out=$(...)` branch:
#    a plain `x=$(cmd); rc=$?` exits the script at the failing assignment, before the branch that handles it (V2-PK-002)
#  - one object is one single PUT. MAX_PUT_BYTES (default 4 GiB, under the 5 GB single-PUT limit of S3) is the declared largest output object;
#    a bigger file is refused with a message (no multipart path exists here), never sent (V2-PK-009)
sha_b64() { openssl dgst -sha256 -binary "$1" | base64; }
json_field() { python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get(sys.argv[1], ""))' "$1"; }
MAX_PUT_BYTES=${MAX_PUT_BYTES:-4294967296}

same_content() {  # same_content LOCAL KEY HEAD_JSON -> 0 when the stored object equals the local file
  local file=$1 key=$2 head=$3 size have_size have_sum tmp
  size=$(wc -c < "$file" | tr -d ' ')
  have_size=$(printf '%s' "$head" | json_field ContentLength)
  have_sum=$(printf '%s' "$head" | json_field ChecksumSHA256)
  if [ "$have_size" != "$size" ]; then return 1; fi
  if [ -n "$have_sum" ]; then
    if [ "$have_sum" = "$(sha_b64 "$file")" ]; then return 0; fi
    return 1
  fi
  tmp=$(mktemp)
  if ! "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$key" "$tmp"; then rm -f "$tmp"; return 1; fi
  if cmp -s "$tmp" "$file"; then rm -f "$tmp"; return 0; fi
  rm -f "$tmp"; return 1
}

outcome() { if [ -n "${PUT_OUTCOME_FILE:-}" ]; then echo "$1" > "$PUT_OUTCOME_FILE"; fi; }   # uploaded | skipped, for the transfer metrics

same_remote() {  # same_remote LOCAL KEY -> 0 when KEY exists in S3 with the local file's content (read only)
  local head
  if head=$("${AWS[@]}" s3api head-object --bucket "$S3_BUCKET" --key "$2" --checksum-mode ENABLED --output json 2>&1); then same_content "$1" "$2" "$head"; else return 1; fi
}

put() {
  local file=$1 key=$2 size head out
  size=$(wc -c < "$file" | tr -d ' ')
  if [ "$size" -gt "$MAX_PUT_BYTES" ]; then
    die "$key is $size bytes, over MAX_PUT_BYTES=$MAX_PUT_BYTES: this script makes single PUTs only. Split the object (a shard is far below this) or add a conditional multipart upload first"
  fi
  if head=$("${AWS[@]}" s3api head-object --bucket "$S3_BUCKET" --key "$key" --checksum-mode ENABLED --output json 2>&1); then
    if same_content "$file" "$key" "$head"; then log "exists, same content, skipped: $key"; outcome skipped; return 0; fi
    die "s3://$S3_BUCKET/$key exists with other content: not overwriting"
  fi
  case "$head" in
    *"Not Found"*|*"(404)"*|*NoSuchKey*) ;;                                  # the key is absent: go on
    *) die "head-object of $key failed and is not an absent key (access or network): $head" ;;
  esac
  if out=$("${AWS[@]}" s3api put-object --bucket "$S3_BUCKET" --key "$key" --body "$file" --checksum-algorithm SHA256 --if-none-match '*' 2>&1); then
    log "uploaded: $key ($size bytes)"
    outcome uploaded; return 0
  fi
  case "$out" in
    *AccessDenied*) die_denied "S3 write denied for $key. Nothing is marked done; keep the recovery copy and rerun when the write is granted." ;;
    *PreconditionFailed*|*"(412)"*)                                           # someone created it first: it must be the same content
      if head=$("${AWS[@]}" s3api head-object --bucket "$S3_BUCKET" --key "$key" --checksum-mode ENABLED --output json 2>&1) && same_content "$file" "$key" "$head"; then
        log "created by another writer with the same content: $key"; outcome skipped; return 0
      fi
      die "s3://$S3_BUCKET/$key was created by another writer with other content" ;;
    *) die "upload of $key failed: $out" ;;
  esac
}
