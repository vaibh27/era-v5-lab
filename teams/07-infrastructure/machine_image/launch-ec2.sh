#!/usr/bin/env bash
# launch-ec2.sh
# Builds an AMI for one of two node kinds, selected by MODE:
#   train   GPU training node. Base: latest Deep Learning Base AMI with Single CUDA
#           (Ubuntu 24.04). Builds Dockerfile.gpu and runs the multi-GPU NCCL test.
#   worker  CPU worker node. Base: plain Ubuntu 24.04 (Canonical). Docker is installed by
#           prepare-ami.sh. Builds Dockerfile.cpu and prints the versions of the pinned
#           libraries instead of running NCCL. Runs on any x86_64 instance type.
# A one-time spot instance runs prepare-ami.sh as user data: it clones GITHUB_REPO, builds
# the Docker image in DOCKER_DIR, runs the mode's test, then prints PREPARE_AMI_RESULT=SUCCESS
# (or FAILED) to the console. Spot instances cannot be stopped, so this script watches the
# console output, saves it to LOG_DIR, and terminates the instance itself. The root volume
# is kept (DeleteOnTermination=false). It is snapshotted, an AMI is registered from the
# snapshot, and then the volume is deleted.
#
# Usage:
#   MODE=train INSTANCE_TYPE=g4dn.12xlarge GITHUB_REPO=https://github.com/org/repo.git \
#     DOCKER_DIR=07-infrastructure/machine_image/docker ./launch-ec2.sh
#   MODE=worker INSTANCE_TYPE=t3a.medium GITHUB_REPO=https://github.com/org/repo.git \
#     DOCKER_DIR=07-infrastructure/machine_image/docker ./launch-ec2.sh
#
# The AMI is named era-v5-<mode>-YYYYMMDDHHMM-<instance type> and tagged Mode=<mode>.
# Per-mode defaults (any of them can be overridden by its environment variable):
#                  train                          worker
#   INSTANCE_TYPE  required                       required
#   DISK_GB        70                             30
#   STATE_FILE     ./prepare-ami-train.state      ./prepare-ami-worker.state
#
# STATE_FILE records progress, so rerunning the script resumes where the last run stopped:
#   no state file    launch the spot instance, wait for the result marker, terminate the
#                    instance, snapshot the root volume
#   snapshot started WAIT=1: wait for the snapshot. WAIT=0: report its status and exit
#   snapshot done    register the AMI, delete the root volume, archive the state file
# With WAIT=0 the first run exits as soon as the snapshot starts. Rerun it later.
# If the build fails, the instance is left running for inspection. If the spot instance is
# interrupted, its root volume is kept. In both cases the error names the resource, and you
# remove it by hand and delete STATE_FILE to start over.
#
# Logs go to stderr. The prepared AMI ID is printed to stdout, so it can be captured:
#   AMI=$(MODE=worker ./launch-ec2.sh)

set -Eeuo pipefail

# ---- Global settings (override with environment variables) ----
MODE="${MODE:-train}"                                 # train: GPU training node. worker: CPU worker node
AWS_REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-}}"  # default: `aws configure get region`
BASE_AMI_ID="${AMI_ID:-}"                             # default: latest base AMI of the mode via SSM parameter
INSTANCE_TYPE="${INSTANCE_TYPE:-}"                    # required. train: the target GPU type (warm caches are per GPU). worker: an x86_64 CPU type
DISK_GB="${DISK_GB:-}"                                # train: 70 (the DLAMI root volume is 35 GB). worker: 30 (Ubuntu root is 8 GB)
GITHUB_REPO="${GITHUB_REPO:-}"
DOCKER_DIR="${DOCKER_DIR:-}"
WAIT="${WAIT:-1}"                                     # 1: wait for the snapshot. 0: report its status and exit
POLL_INTERVAL="${POLL_INTERVAL:-30}"                  # seconds between status checks
PREP_TIMEOUT="${PREP_TIMEOUT:-7200}"                  # max seconds to wait for the result marker
SNAPSHOT_TIMEOUT="${SNAPSHOT_TIMEOUT:-3600}"          # max seconds to wait for the snapshot
STATE_FILE="${STATE_FILE:-}"                           # default: ./prepare-ami-<mode>.state
LOG_DIR="${LOG_DIR:-./logs}"                          # console output of the build instance is saved here
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_DATA_SCRIPT="${USER_DATA_SCRIPT:-$SCRIPT_DIR/prepare-ami.sh}"

# Set by apply_mode_defaults
BASE_AMI_PARAM=""
BASE_AMI_DESC=""

# ---- Runtime state (saved to STATE_FILE) ----
INSTANCE_ID=""
VOLUME_ID=""
PREPARED=0                                            # 1 once the success marker was seen
SNAPSHOT_ID=""
ROOT_DEVICE=""
BOOT_MODE=""
PREPARED_AMI_ID=""

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

resolve_region() {
  if [[ -z "$AWS_REGION" ]]; then
    AWS_REGION="$(aws configure get region || true)"
  fi
  [[ -n "$AWS_REGION" ]] || die "AWS region not set. Export AWS_REGION or run 'aws configure'."
  [[ "$WAIT" == 0 || "$WAIT" == 1 ]] || die "WAIT must be 0 or 1"
  log "Region: $AWS_REGION"
}

# Validates MODE and fills the settings the user left unset. Must run before STATE_FILE is used.
apply_mode_defaults() {
  case "$MODE" in
    train)
      BASE_AMI_PARAM="/aws/service/deeplearning/ami/x86_64/base-with-single-cuda-ubuntu-24.04/latest/ami-id"
      BASE_AMI_DESC="Deep Learning Base AMI (Ubuntu 24.04)"
      : "${DISK_GB:=70}" ;;
    worker)
      BASE_AMI_PARAM="/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
      BASE_AMI_DESC="Ubuntu 24.04 (CPU)"
      : "${DISK_GB:=30}" ;;
    *) die "MODE must be 'train' or 'worker' (got '$MODE')" ;;
  esac
  : "${STATE_FILE:=./prepare-ami-$MODE.state}"
  log "Mode: $MODE (state file $STATE_FILE)"
}

save_state() {
  {
    printf 'MODE=%q\n' "$MODE"
    printf 'INSTANCE_ID=%q\n' "$INSTANCE_ID"
    printf 'VOLUME_ID=%q\n' "$VOLUME_ID"
    printf 'PREPARED=%q\n' "$PREPARED"
    printf 'SNAPSHOT_ID=%q\n' "$SNAPSHOT_ID"
    printf 'ROOT_DEVICE=%q\n' "$ROOT_DEVICE"
    printf 'BOOT_MODE=%q\n' "$BOOT_MODE"
    printf 'DISK_GB=%q\n' "$DISK_GB"
    printf 'INSTANCE_TYPE=%q\n' "$INSTANCE_TYPE"
  } > "$STATE_FILE"
}

# Sets MODE, INSTANCE_ID, VOLUME_ID, PREPARED, SNAPSHOT_ID, ROOT_DEVICE, BOOT_MODE, DISK_GB and INSTANCE_TYPE from the saved run.
load_state() {
  local requested_mode="$MODE"
  # shellcheck disable=SC1090
  source "$STATE_FILE"
  [[ "$MODE" == "$requested_mode" ]] || die "$STATE_FILE belongs to a MODE=$MODE build but MODE=$requested_mode was requested. Use the matching MODE or another STATE_FILE."
  [[ "$INSTANCE_ID" == i-* ]] || die "no valid INSTANCE_ID in $STATE_FILE. Delete the file to start over."
  log "Resuming build from $STATE_FILE: instance $INSTANCE_ID, volume ${VOLUME_ID:-unknown}, snapshot ${SNAPSHOT_ID:-none}."
  log "To start a new build instead, delete $STATE_FILE and remove those resources by hand."
}

# worker AMIs are x86_64 and must not be built on a GPU type. A train build on a type without
# a GPU only warns, because prepare-ami.sh fails it anyway. If the lookup fails, the checks
# are skipped (run-instances reports an unknown type or an architecture mismatch itself).
check_instance_type() {
  local info archs gpu
  info="$(aws ec2 describe-instance-types --region "$AWS_REGION" --instance-types "$INSTANCE_TYPE" \
    --query 'InstanceTypes[0].[join(`,`, ProcessorInfo.SupportedArchitectures), GpuInfo.Gpus[0].Name || `"none"`]' \
    --output text 2>/dev/null)" || { log "WARNING: could not look up $INSTANCE_TYPE. Skipping instance type checks."; return 0; }
  IFS=$'\t' read -r archs gpu <<< "$info"
  [[ ",$archs," == *,x86_64,* ]] || die "$INSTANCE_TYPE is not x86_64 (architectures: $archs). The AMI is registered as x86_64."
  if [[ "$MODE" == worker && "$gpu" != none ]]; then
    die "$INSTANCE_TYPE has a GPU ($gpu). Use MODE=train for GPU instance types, or pick a CPU type for MODE=worker."
  elif [[ "$MODE" == train && "$gpu" == none ]]; then
    log "WARNING: $INSTANCE_TYPE has no GPU. MODE=train needs a GPU instance type."
  fi
}

launch_instance() {
  [[ -n "$INSTANCE_TYPE" ]] || die "INSTANCE_TYPE is not set (MODE=train: the target GPU type. MODE=worker: an x86_64 CPU type such as t3a.medium)"
  check_instance_type
  [[ -n "$GITHUB_REPO" ]] || die "GITHUB_REPO is not set"
  [[ -n "$DOCKER_DIR" ]] || die "DOCKER_DIR is not set"
  [[ -f "$USER_DATA_SCRIPT" ]] || die "user data script not found: $USER_DATA_SCRIPT"

  if [[ -z "$BASE_AMI_ID" ]]; then
    BASE_AMI_ID="$(aws ssm get-parameter --region "$AWS_REGION" --name "$BASE_AMI_PARAM" \
      --query Parameter.Value --output text)"
  fi
  local boot
  read -r ROOT_DEVICE boot < <(aws ec2 describe-images --region "$AWS_REGION" --image-ids "$BASE_AMI_ID" \
    --query 'Images[0].[RootDeviceName,BootMode]' --output text)
  BOOT_MODE=""
  [[ "$boot" == None ]] || BOOT_MODE="$boot"
  log "Base AMI: $BASE_AMI_ID (root device $ROOT_DEVICE, boot mode ${BOOT_MODE:-default})"

  # Plain-text user data: env exports followed by prepare-ami.sh. The AWS CLI encodes it.
  local user_data
  user_data="$(printf '#!/bin/bash\nexport MODE=%q\nexport GITHUB_REPO=%q\nexport DOCKER_DIR=%q\n' "$MODE" "$GITHUB_REPO" "$DOCKER_DIR"
               sed '1{/^#!/d}' "$USER_DATA_SCRIPT")"

  log "Launching spot $INSTANCE_TYPE ($MODE build) with a ${DISK_GB} GB root volume"
  INSTANCE_ID="$(aws ec2 run-instances --region "$AWS_REGION" \
    --image-id "$BASE_AMI_ID" \
    --instance-type "$INSTANCE_TYPE" \
    --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
    --block-device-mappings "DeviceName=$ROOT_DEVICE,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=false}" \
    --user-data "$user_data" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=prepare-ami-$MODE},{Key=Mode,Value=$MODE}]" \
    --query 'Instances[0].InstanceId' --output text)"
  [[ "$INSTANCE_ID" == i-* ]] || die "run-instances returned no instance ID"
  save_state
  log "Launched instance $INSTANCE_ID"
  find_volume_id
}

# The root volume ID can take a few seconds to show up after launch. It is saved because the
# volume outlives the instance (DeleteOnTermination=false).
find_volume_id() {
  local tries
  for tries in 1 2 3 4 5 6 7 8 9 10 11 12; do
    VOLUME_ID="$(aws ec2 describe-instances --region "$AWS_REGION" --instance-ids "$INSTANCE_ID" \
      --query "Reservations[0].Instances[0].BlockDeviceMappings[?DeviceName=='$ROOT_DEVICE'].Ebs.VolumeId | [0]" \
      --output text)"
    [[ "$VOLUME_ID" == vol-* ]] && break
    sleep 5
  done
  [[ "$VOLUME_ID" == vol-* ]] || die "root volume for $ROOT_DEVICE not found on $INSTANCE_ID"
  save_state
  log "Root volume: $VOLUME_ID (kept after the instance is terminated)"
}

# Copies the instance console output (the last 64 KB, including the user data log) to
# LOG_DIR so a build can be checked later. Argument: file holding the console output.
keep_console_log() {
  local file="$LOG_DIR/$INSTANCE_ID-$(date -u +%Y%m%d-%H%M%S).log"
  mkdir -p "$LOG_DIR"
  cp "$1" "$file" && log "Console output saved to $file"
}

# Polls the console output until prepare-ami.sh prints its result marker. Success returns
# and records PREPARED=1. A failed build or a lost instance stops the script, and the
# instance of a failed build is left running for inspection.
wait_for_prepare() {
  local start state out
  [[ "$VOLUME_ID" == vol-* ]] || find_volume_id
  out="$(mktemp)"
  start=$(date +%s)
  while :; do
    state="$(aws ec2 describe-instances --region "$AWS_REGION" --instance-ids "$INSTANCE_ID" \
      --query 'Reservations[0].Instances[0].State.Name' --output text)"
    case "$state" in
      running)
        if aws ec2 get-console-output --region "$AWS_REGION" --instance-id "$INSTANCE_ID" --latest \
            --query Output --output text > "$out" 2>/dev/null; then
          if grep -q 'PREPARE_AMI_RESULT=SUCCESS' "$out"; then
            keep_console_log "$out"; rm -f "$out"
            PREPARED=1; save_state
            log "Preparation finished on $INSTANCE_ID."
            return 0
          elif grep -q 'PREPARE_AMI_RESULT=FAILED' "$out"; then
            keep_console_log "$out"; rm -f "$out"
            die "preparation failed. Instance $INSTANCE_ID is left running for inspection (/var/log/prepare-ami.log). Terminate it and delete volume $VOLUME_ID and $STATE_FILE when done."
          fi
        fi ;;
      pending) ;;
      *)
        rm -f "$out"
        die "instance $INSTANCE_ID is $state before preparation finished (spot interruption?). Its root volume $VOLUME_ID was kept. Delete the volume and $STATE_FILE to start over." ;;
    esac
    if (( $(date +%s) - start > PREP_TIMEOUT )); then
      rm -f "$out"
      die "timed out after ${PREP_TIMEOUT}s. Instance $INSTANCE_ID is $state and is left running. Check /var/log/prepare-ami.log on it."
    fi
    log "Instance $INSTANCE_ID: $state (preparing)"
    sleep "$POLL_INTERVAL"
  done
}

# Spot instances cannot be stopped, so the instance is terminated. The volume stays and
# becomes available, which makes the snapshot consistent. Safe to repeat.
release_volume() {
  log "Terminating instance $INSTANCE_ID"
  aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$INSTANCE_ID" >/dev/null
  aws ec2 wait instance-terminated --region "$AWS_REGION" --instance-ids "$INSTANCE_ID"
  aws ec2 wait volume-available --region "$AWS_REGION" --volume-ids "$VOLUME_ID"
  log "Instance terminated. Volume $VOLUME_ID is available."
}

create_snapshot() {
  SNAPSHOT_ID="$(aws ec2 create-snapshot --region "$AWS_REGION" --volume-id "$VOLUME_ID" \
    --description "prepare-ami ($MODE) from $INSTANCE_ID" \
    --tag-specifications "ResourceType=snapshot,Tags=[{Key=Name,Value=prepare-ami-$MODE-$INSTANCE_ID},{Key=Mode,Value=$MODE}]" \
    --query SnapshotId --output text)"
  [[ "$SNAPSHOT_ID" == snap-* ]] || die "create-snapshot returned no snapshot ID"
  save_state
  log "Snapshot creation started: $SNAPSHOT_ID of $VOLUME_ID"
}

# Returns 0 once the snapshot is completed. If it is still pending, polls when WAIT=1
# and reports its progress and exits when WAIT=0.
wait_for_snapshot() {
  local start state progress
  start=$(date +%s)
  while :; do
    read -r state progress < <(aws ec2 describe-snapshots --region "$AWS_REGION" \
      --snapshot-ids "$SNAPSHOT_ID" --query 'Snapshots[0].[State,Progress]' --output text)
    case "$state" in
      completed)
        log "Snapshot $SNAPSHOT_ID completed."
        return 0 ;;
      error)
        die "snapshot $SNAPSHOT_ID failed. Delete $STATE_FILE to start over." ;;
    esac
    if (( ! WAIT )); then
      log "Snapshot $SNAPSHOT_ID in progress ($state ${progress:-}). Rerun later to continue."
      exit 0
    fi
    if (( $(date +%s) - start > SNAPSHOT_TIMEOUT )); then
      die "timed out after ${SNAPSHOT_TIMEOUT}s waiting for snapshot $SNAPSHOT_ID ($state, $progress)"
    fi
    log "Snapshot $SNAPSHOT_ID: $state ${progress:-}"
    sleep "$POLL_INTERVAL"
  done
}

register_ami() {
  local boot_args=()
  [[ -z "$BOOT_MODE" ]] || boot_args=(--boot-mode "$BOOT_MODE")

  log "Registering AMI from snapshot $SNAPSHOT_ID"
  PREPARED_AMI_ID="$(aws ec2 register-image --region "$AWS_REGION" \
    --name "era-v5-$MODE-$(date -u +%Y%m%d%H%M)-$INSTANCE_TYPE" \
    --description "ERA v5 $MODE on $BASE_AMI_DESC, built on $INSTANCE_TYPE, from snapshot $SNAPSHOT_ID" \
    --tag-specifications "ResourceType=image,Tags=[{Key=Project,Value=era-v5},{Key=Mode,Value=$MODE},{Key=InstanceType,Value=$INSTANCE_TYPE}]" \
    --architecture x86_64 \
    --virtualization-type hvm \
    --root-device-name "$ROOT_DEVICE" \
    --block-device-mappings "DeviceName=$ROOT_DEVICE,Ebs={SnapshotId=$SNAPSHOT_ID,VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true}" \
    --ena-support \
    ${boot_args[@]+"${boot_args[@]}"} \
    --query ImageId --output text)"
  [[ "$PREPARED_AMI_ID" == ami-* ]] || die "register-image returned no AMI ID"
  log "AMI registered: $PREPARED_AMI_ID"
}

# The AMI uses the snapshot, so the original root volume is no longer needed.
delete_volume() {
  if aws ec2 delete-volume --region "$AWS_REGION" --volume-id "$VOLUME_ID"; then
    log "Deleted root volume $VOLUME_ID"
  else
    log "WARNING: could not delete volume $VOLUME_ID. Delete it manually."
  fi
}

archive_state() {
  local archive
  archive="$STATE_FILE.$(date -u +%Y%m%d-%H%M%S).bak"
  {
    cat "$STATE_FILE"
    printf 'PREPARED_AMI_ID=%q\n' "$PREPARED_AMI_ID"
  } > "$archive"
  rm -f "$STATE_FILE"
  log "State archived to $archive"
}

main() {
  case "${1:-}" in
    "") ;;
    -h|--help) sed -n '/^#/!q; 2,$p' "$0"; exit 0 ;;
    *) die "unknown argument: $1. Configuration is by environment variable (see --help)." ;;
  esac
  command -v aws >/dev/null || die "aws CLI not found in PATH"
  apply_mode_defaults
  resolve_region

  if [[ -f "$STATE_FILE" ]]; then
    load_state
  else
    launch_instance
  fi

  if [[ -z "$SNAPSHOT_ID" ]]; then
    (( PREPARED )) || wait_for_prepare
    release_volume
    create_snapshot
    if (( ! WAIT )); then
      log "WAIT=0: not waiting. Rerun this script later to check the snapshot and create the AMI."
      exit 0
    fi
  fi

  wait_for_snapshot
  register_ami
  delete_volume
  archive_state
  echo "$PREPARED_AMI_ID"
}

main "$@"
