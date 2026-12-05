# ERA node AMIs

Scripts that build an AMI with the Docker image and pinned libraries preinstalled, so a node is ready within 3 minutes of launch. `MODE` selects the kind of node:

| `MODE`   | Node                | Base AMI                                              | Dockerfile       | Requirements           | Test during the build            |
|----------|---------------------|-------------------------------------------------------|------------------|------------------------|----------------------------------|
| `train` (default) | GPU training | Deep Learning Base AMI, Single CUDA, Ubuntu 24.04     | `Dockerfile.gpu` | `requirements-gpu.txt` | Multi-GPU NCCL test              |
| `worker` | CPU worker          | Plain Ubuntu 24.04 (Canonical). Docker is installed.  | `Dockerfile.cpu` | `requirements-cpu.txt` | Prints versions of pinned libraries |

| File              | Purpose                                                                          |
|-------------------|----------------------------------------------------------------------------------|
| `launch-ec2.sh`   | Builds the AMI. This is the main script.                                         |
| `prepare-ami.sh`  | Runs on the build instance as user data. `launch-ec2.sh` injects it, so you don't run it yourself. |
| `launch-time.sh`  | Optional check. Launches a node from the AMI and prints how long it took to be ready. |

## How the AMI is built

1. `launch-ec2.sh` starts a one-time spot instance from the base AMI of the mode (latest version via SSM parameter), or from `AMI_ID` if set. The root volume is enlarged to `DISK_GB`.
2. On the instance, `prepare-ami.sh` clones `GITHUB_REPO` and builds the Docker image from `DOCKER_DIR`:
   - `train`: `Dockerfile.gpu`. CUDA 13.0 with cuDNN, Python 3.12, PyTorch from the CUDA 13.0 wheel index, the libraries pinned in `requirements-gpu.txt`, and the `v5prod` tree. Image tag `v5prod-train:dev`.
   - `worker`: `Dockerfile.cpu`. Python 3.12 slim and the libraries pinned in `requirements-cpu.txt` (CPU-only PyTorch). No training code is baked in. Image tag `v5prod-worker:dev`. Docker (`docker.io`) is installed on the host first, enabled at boot, and the `ubuntu` user is added to the `docker` group.
3. It runs the test of the mode and prints `PREPARE_AMI_RESULT=SUCCESS` or `FAILED` to the console:
   - `train`: a multi-GPU NCCL test inside the image.
   - `worker`: no NCCL test. It prints the installed version of every package in `requirements-cpu.txt` and fails the build if a package is missing or differs from its `==` pin.
4. `launch-ec2.sh` reads the marker from the console output, saves the console log to `LOG_DIR`, and terminates the instance (spot instances cannot be stopped).
5. It snapshots the root volume, registers an AMI named `era-v5-<mode>-YYYYMMDDHHMM-<instance type>`, deletes the volume, and prints the AMI ID on stdout.

The AMI and its snapshot carry the tag `Mode=<mode>`. The AMI also has `Project=era-v5` and `InstanceType=<type>`. Filter on the tags rather than on the name, because AMIs built before `MODE` existed are named `era-v5-<timestamp>-<type>` and have no tags.

For `train`, build on the same instance type that nodes will run on. Caches warmed during the build, such as Triton, are specific to the GPU architecture. A `worker` AMI is x86_64 and can run on any x86_64 CPU instance type.

## Prerequisites

- AWS CLI, configured with permission to launch and terminate instances, create snapshots, register and delete images and volumes, read console output, and read SSM parameters.
- The instance type must be available as spot capacity in the region.
- `train`: the host needs an NVIDIA driver and the NVIDIA container toolkit. The Deep Learning Base AMI includes both.
- The permissions above also include `ec2:DescribeInstanceTypes` (an instance type check, skipped with a warning if denied) and `ec2:CreateTags` on images.

## Repository layout expected by the build

`DOCKER_DIR` is the repo-relative directory that holds:

| File                                  | `train` | `worker` |
|---------------------------------------|:-------:|:--------:|
| `Dockerfile.gpu`, `requirements-gpu.txt`, `nccl_test.py` | required | not used |
| `Dockerfile.cpu`, `requirements-cpu.txt`                 | not used | required |

For `train`, the parent of `DOCKER_DIR` is copied into the image as the `v5prod` tree. For `worker`, no code is copied, because workers receive the training code at runtime. Sample repository: https://github.com/uz9ai/era-docker (`DOCKER_DIR=docker`).

If the final tree structure differs, a **minor** change to a `COPY` path in a Dockerfile may be needed.

## Usage

GPU training AMI:

```bash
MODE=train \
AWS_REGION=<region> \
INSTANCE_TYPE=<gpu-instance-type> \
GITHUB_REPO=https://github.com/uz9ai/era-docker \
DOCKER_DIR=docker \
./launch-ec2.sh
```

CPU worker AMI:

```bash
MODE=worker \
AWS_REGION=<region> \
INSTANCE_TYPE=<cpu-instance-type> \
GITHUB_REPO=https://github.com/uz9ai/era-docker \
DOCKER_DIR=docker \
./launch-ec2.sh
```

Capture the AMI ID:

```bash
AMI=$(MODE=worker AWS_REGION=<region> \
      GITHUB_REPO=https://github.com/uz9ai/era-docker DOCKER_DIR=docker ./launch-ec2.sh)
```

Progress is logged to stderr. A `train` build took about 55 minutes in the reference run, mostly the snapshot. `./launch-ec2.sh --help` prints the header of the script.

### Settings

All settings are environment variables.

| Variable           | Default                          | Description                                                       |
|--------------------|----------------------------------|-------------------------------------------------------------------|
| `MODE`             | `train`                          | `train` (GPU training AMI) or `worker` (CPU worker AMI).          |
| `INSTANCE_TYPE`    | required | Instance type to build on. `train`: the target GPU type. `worker`: any x86_64 CPU type. A GPU type is rejected for `worker`, and an ARM type for both. |
| `GITHUB_REPO`      | required                         | Repository to clone on the build instance.                        |
| `DOCKER_DIR`       | required                         | Directory in the repo that holds the Dockerfile.                  |
| `AWS_REGION`       | `AWS_DEFAULT_REGION`, then `aws configure get region` | Region to build in.                          |
| `AMI_ID`           | `train`: latest Deep Learning Base AMI. `worker`: latest Ubuntu 24.04 | Base AMI.                                    |
| `DISK_GB`          | `train`: `70`. `worker`: `30`    | Root volume size in GB (the base AMIs have 35 GB and 8 GB).       |
| `WAIT`             | `1`                              | `1` waits for the snapshot. `0` exits when it starts.             |
| `POLL_INTERVAL`    | `30`                             | Seconds between status checks.                                    |
| `PREP_TIMEOUT`     | `7200`                           | Maximum seconds to wait for the build result.                     |
| `SNAPSHOT_TIMEOUT` | `3600`                           | Maximum seconds to wait for the snapshot.                         |
| `STATE_FILE`       | `./prepare-ami-<mode>.state`     | Progress file used to resume. Separate per mode, so a `train` and a `worker` build can run at the same time. |
| `LOG_DIR`          | `./logs`                         | Where the build instance's console output is saved.               |
| `USER_DATA_SCRIPT` | `prepare-ami.sh` next to the script | Script run on the build instance.                              |

### Resuming and failures

- The state file records progress and the `MODE`. Rerunning the script resumes at the last completed step: launch, snapshot, then AMI registration. Rerun it with the same `MODE`. A state file from the other mode is refused.
- With `WAIT=0`, the first run exits once the snapshot starts. Rerun it later to report the snapshot status, and to register the AMI when the snapshot is complete.
- If the build fails, the instance is left running. Inspect `/var/log/prepare-ami.log` on it and the console log in `LOG_DIR`. Then terminate the instance, delete its root volume and delete the state file to start over.
- If the spot instance is interrupted, the root volume is kept. Delete it and the state file to start over.
- When a run completes, the state file is archived as `<STATE_FILE>.<timestamp>.bak` and includes the AMI ID.

## Check launch time (optional)

`launch-time.sh` starts a spot instance from the AMI, waits for SSH, runs `docker images`, prints the elapsed time at each step, and terminates the instance on exit. It works for both modes. For a worker AMI, pass a CPU `INSTANCE_TYPE` such as `t3a.medium`.

```bash
REGION=<region> \
KEY_NAME=<key-pair-name> \
SG_ID=<security-group-id> \
AMI_ID=<prepared-ami-id> \
INSTANCE_TYPE=<instance-type> \
./launch-time.sh
```

All five variables are required. The private key must be at `~/.ssh/<key-pair-name>.pem`. The SSH user is `ubuntu`.

In the reference run, SSH was reachable 76 s after the launch call and `docker images` finished at 110 s.

## Cost

Both `launch-ec2.sh` and `launch-time.sh` start billable spot instances, and the AMI keeps an EBS snapshot. Delete AMIs and snapshots you no longer need.
