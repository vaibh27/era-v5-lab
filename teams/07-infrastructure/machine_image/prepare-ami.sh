#!/bin/bash
# prepare-ami.sh
# EC2 user data, run once as root on first boot. launch-ec2.sh prepends the
# MODE, GITHUB_REPO and DOCKER_DIR exports, so all three must be set when this runs.
# DOCKER_DIR is the repo-relative directory holding the Dockerfile, the requirements file
# and (train only) nccl_test.py. Its parent directory is the v5prod tree.
#
# MODE=train   GPU training node (Deep Learning Base AMI, Docker and NVIDIA runtime preinstalled).
#              Builds Dockerfile.gpu with requirements-gpu.txt, then runs the multi-GPU NCCL test.
# MODE=worker  CPU worker node (plain Ubuntu 24.04). Installs Docker, builds Dockerfile.cpu
#              with requirements-cpu.txt, then prints the installed versions of the pinned
#              libraries and fails if one differs from its pin. No GPU checks, no NCCL test.
#
# Log: /var/log/prepare-ami.log (cloud-init output is also in /var/log/cloud-init-output.log).
# The instance is a spot instance and cannot be stopped. The script prints a result marker
# (PREPARE_AMI_RESULT=SUCCESS or FAILED) to the console. launch-ec2.sh reads it from the
# console output, then terminates the instance itself and snapshots the root volume.
# On success this script stops Docker, syncs the disk and waits to be terminated.
# On failure the instance stays running so the log can be inspected.

set -Eeuo pipefail

LOG_FILE=/var/log/prepare-ami.log
CLONE_DIR=/opt/app

exec > >(tee -a "$LOG_FILE") 2>&1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
# Printed to stdout and to the serial console, where launch-ec2.sh looks for it.
marker() { echo "PREPARE_AMI_RESULT=$1"; echo "PREPARE_AMI_RESULT=$1" > /dev/console 2>/dev/null || true; }
trap 'log "ERROR: failed at line $LINENO (exit $?). Instance left running for inspection."; marker FAILED' ERR

log "prepare-ami starting"
: "${MODE:?MODE not set}"
: "${GITHUB_REPO:?GITHUB_REPO not set}"
: "${DOCKER_DIR:?DOCKER_DIR not set}"

# File names in the repo differ per mode.
case "$MODE" in
  train)  SUFFIX=gpu ;;
  worker) SUFFIX=cpu ;;
  *) log "ERROR: MODE must be 'train' or 'worker' (got '$MODE')"; exit 1 ;;
esac
DOCKERFILE="Dockerfile.$SUFFIX"
REQS="requirements-$SUFFIX.txt"
TAG="${TAG:-v5prod-$MODE:dev}"
log "Mode: $MODE (Dockerfile $DOCKERFILE, requirements $REQS, image $TAG)"

export DEBIAN_FRONTEND=noninteractive
# On first boot cloud-init or unattended-upgrades may still hold the dpkg lock.
APT=(-o DPkg::Lock::Timeout=300)

# The Deep Learning Base AMI already ships Docker and the NVIDIA container toolkit.
# The plain Ubuntu image used for worker needs Docker installed.
missing=()
for tool in git rsync; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if [[ "$MODE" == worker ]]; then
  command -v docker >/dev/null || missing+=(docker.io)
fi
if (( ${#missing[@]} )); then
  log "Installing ${missing[*]}"
  apt-get "${APT[@]}" update -y
  apt-get "${APT[@]}" install -y "${missing[@]}"
fi

if [[ "$MODE" == worker ]]; then
  # Docker starts on boot, and the default user can run it (launch-time.sh runs `docker images` as ubuntu).
  systemctl enable --now docker
  usermod -aG docker ubuntu
  docker info >/dev/null
else
  log "Checking GPU and Docker NVIDIA runtime"
  nvidia-smi
  docker info --format '{{json .Runtimes}}' | grep -q nvidia || { log "ERROR: Docker has no nvidia runtime"; exit 1; }
fi

log "Cloning $GITHUB_REPO into $CLONE_DIR"
rm -rf "$CLONE_DIR"
git clone --depth 1 "$GITHUB_REPO" "$CLONE_DIR"

HERE="$CLONE_DIR/$DOCKER_DIR"
needed=("$DOCKERFILE" "$REQS")
[[ "$MODE" == train ]] && needed+=(nccl_test.py)
for f in "${needed[@]}"; do
  [[ -f "$HERE/$f" ]] || { log "ERROR: $f not found in $HERE"; exit 1; }
done

log "Assembling build context from $HERE"
CTX="$(mktemp -d)"
if [[ "$MODE" == train ]]; then
  # Dockerfile.gpu copies the v5prod tree into the image.
  rsync -a --exclude "__pycache__" --exclude "*.bak*" --exclude "cache/" --exclude "_v4_ref/" \
    --exclude ".git" --exclude "docker/" \
    "$HERE/../" "$CTX/v5prod/"
fi
# Worker nodes get the training code at runtime, so Dockerfile.cpu copies no code.
cp "${needed[@]/#/$HERE/}" "$CTX/"

log "Docker image build started: $TAG"
docker build -f "$CTX/$DOCKERFILE" -t "$TAG" "$CTX"
log "Docker image build finished: $TAG"

if [[ "$MODE" == train ]]; then
  # Multi-GPU NCCL test. A GPU is not available during `docker build`, so it runs here against
  # the built image. torchrun is the entrypoint and nccl_test.py needs only torch.
  # The script is the copy baked into the image (/opt/nccl_test.py).
  NGPU="$(nvidia-smi -L | wc -l)"
  log "NCCL multi-GPU test started ($NGPU GPUs)"
  (( NGPU >= 2 )) || log "WARNING: only $NGPU GPU on this instance, the NCCL test is not multi-GPU"
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
    -e NCCL_DEBUG=WARN \
    --entrypoint torchrun "$TAG" --standalone --nproc_per_node="$NGPU" /opt/nccl_test.py
  log "NCCL multi-GPU test finished"
else
  # Print the installed version of every package in the requirements file. A package that is
  # missing, or that has a different version than its == pin, fails the build.
  log "Pinned library versions in $TAG"
  docker run --rm -i -v "$CTX/$REQS:/tmp/reqs.txt:ro" --entrypoint python "$TAG" - <<'PY'
import re
import sys
from importlib.metadata import PackageNotFoundError, version

bad = 0
for line in open("/tmp/reqs.txt"):
    line = line.split("#")[0].strip()
    if not line or line.startswith("-"):
        continue
    m = re.match(r"([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*(==|>=|<=|~=|!=|<|>)?\s*([^;\s,]+)?", line)
    name, op, pin = m.groups()
    try:
        got = version(name)
    except PackageNotFoundError:
        print(f"{name:32} MISSING")
        bad = 1
        continue
    note = ""
    if op == "==" and got != pin:
        note = f"  MISMATCH (pinned {pin})"
        bad = 1
    print(f"{name:32} {got}{note}")

import torch
print(f"{'python':32} {sys.version.split()[0]}")
print(f"torch import ok, cuda available: {torch.cuda.is_available()}")
sys.exit(bad)
PY
  log "Library version check finished"
fi

rm -rf "$CTX"

log "Preparation complete. Stopping Docker and syncing so the root volume is consistent."
systemctl stop docker.socket docker || true
sync
log "Waiting for launch-ec2.sh to terminate this instance"
marker SUCCESS
sleep infinity
