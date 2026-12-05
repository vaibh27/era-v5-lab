#!/bin/bash
# T07 R1: the Spot node's user data. spot_launch.py fills in the settings and node_agent.py, then sends it to EC2.
#
# In simple words: when the node boots it (1) pulls the code at exactly one commit and checks the hash, (2) pulls the
# training image if one is named (already in the machine image, R4, so this is quick), (3) runs V5_TRAIN_CMD, which
# already carries the start arguments (--resume-committed or --checkpoint-at-start) the launcher chose from S3,
# through docker/launch_spot.sh when the code has it, (4) uploads what happened to <run>/attempts/<instance>.json and
# powers off, so a finished or failed node does not keep billing. The launcher (supervise) starts the next node.
#
# Needs on the machine image: bash, git, python3, the AWS CLI (for the attempt record), docker if V5_IMAGE is set,
# and an instance role that may read and write the run's S3 prefix. No keys in here.
set -uo pipefail

# @SETTINGS@

V5_LOG_DIR=${V5_LOG_DIR:-/var/log/v5}
mkdir -p "$V5_LOG_DIR"
exec > >(tee -a "$V5_LOG_DIR/boot.log") 2>&1
up() { cut -d' ' -f1 /proc/uptime 2>/dev/null || echo 0; }
say() { echo "$(date -u +%FT%TZ) v5-boot: $*"; }
RECORD="$V5_LOG_DIR/attempt.json"
V5_INSTANCE_ID=$(TOKEN=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token \
  -H "X-aws-ec2-metadata-token-ttl-seconds: 60") && curl -sf -m 2 -H "X-aws-ec2-metadata-token: $TOKEN" \
  http://169.254.169.254/latest/meta-data/instance-id || echo "unknown-instance")
export V5_INSTANCE_ID

s3_args=()
[[ -n "${V5_S3_ENDPOINT:-}" ]] && s3_args+=(--endpoint-url "$V5_S3_ENDPOINT")
finish() {   # upload the record, then power off (the launch request sets shutdown = terminate)
  local code=$1 why=$2
  [[ -s "$RECORD" ]] || python3 -c 'import json, sys
print(json.dumps({"exit": int(sys.argv[1]), "stage": sys.argv[2], "v5_run_id": sys.argv[3], "instance": sys.argv[4]}))' \
    "$code" "$why" "$V5_RUN_ID" "$V5_INSTANCE_ID" > "$RECORD"
  aws s3 cp ${s3_args[@]+"${s3_args[@]}"} "$RECORD" "${V5_REMOTE_ROOT%/}/$V5_RUN_ID/attempts/$V5_INSTANCE_ID.json" \
    || say "could not upload the attempt record"
  say "done (exit $code, $why); powering off"
  [[ "${V5_NO_SHUTDOWN:-0}" == 1 ]] || shutdown -h now
  exit "$code"
}

# 1. The code, at exactly one commit. A different commit would change code_sha256 and the restore would refuse it.
say "start mode $V5_START_MODE, code $V5_CODE_SHA"
for try in 1 2 3; do
  rm -rf "$V5_CODE_DIR" && mkdir -p "$V5_CODE_DIR" && cd "$V5_CODE_DIR" \
    && git init -q && git remote add origin "$V5_CODE_URL" \
    && git fetch -q --depth 1 origin "$V5_CODE_SHA" && git checkout -q --detach FETCH_HEAD && break
  say "code fetch failed (try $try)"; sleep $((try * 10))
done
got=$(git -C "$V5_CODE_DIR" rev-parse --verify -q HEAD 2>/dev/null) || got=none
[[ "$got" == "$V5_CODE_SHA" ]] || finish 78 "code: wanted $V5_CODE_SHA, got $got"
export V5_BOOT_CODE_S=$(up)

# 2. The training image (normally already on the machine image, so this only checks it).
if [[ -n "${V5_IMAGE:-}" ]]; then
  docker pull -q "$V5_IMAGE" || finish 75 "image pull failed: $V5_IMAGE"
fi
export V5_BOOT_IMAGE_S=$(up)

# 3. Train. docker/launch_spot.sh (production tree) reads V5_TRAIN_CMD; without it the command runs as is.
cd "$V5_CODE_DIR"
if [[ -x docker/launch_spot.sh ]]; then cmd=(docker/launch_spot.sh); else cmd=(bash -c "$V5_TRAIN_CMD"); fi
export V5_BOOT_TRAIN_START_S=$(up)
say "training: ${cmd[*]}  (V5_TRAIN_CMD=$V5_TRAIN_CMD)"
cat > "$V5_LOG_DIR/node_agent.py" <<'V5_AGENT_EOF'
# @AGENT@
V5_AGENT_EOF
python3 "$V5_LOG_DIR/node_agent.py" --record "$RECORD" -- "${cmd[@]}"
finish $? "trainer ended"
