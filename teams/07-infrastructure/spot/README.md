# T07 R1: Spot launch script

Start a GPU node on Spot from an EC2 launch template, pull the code at one exact commit, and resume the run from
the latest committed checkpoint in S3. When the node ends (Spot loss, Spot notice, crash, done), start the next one.

> **In simple words.** `spot_launch.py` looks at the run's checkpoints in S3 and decides how the trainer starts:
> from the latest committed checkpoint (`--resume-committed`) or from the beginning (`--checkpoint-at-start`). It
> refuses if a node of this run is still alive, so two trainers never write one run. Then it asks EC2 for one Spot
> node. On the node, `node_boot.sh` pulls the code, runs `V5_TRAIN_CMD` through `docker/launch_spot.sh`, turns the
> 2-minute Spot notice into a save (SIGTERM, exit 75), writes what happened to `<run>/attempts/<instance>.json` and
> powers off. `supervise` reads that record and starts the next node, until the run is done (0) or must wait for a
> person (78).

## Files

| File | Runs on | What |
|---|---|---|
| `spot_launch.py` | the operator's machine | `plan`, `launch` (`--dry-run`, `--aws-dry-run`), `supervise`, `user-data` |
| `node_boot.sh` | the Spot node (EC2 user data) | pull the code at `V5_CODE_SHA`, pull `V5_IMAGE`, run `V5_TRAIN_CMD`, upload the record, power off |
| `node_agent.py` | the Spot node (embedded in the user data) | run the trainer in its own process group; Spot notice → SIGTERM → SIGKILL after `V5_STOP_DEADLINE_S` |
| `spot.env.example` | | every setting, no secrets |
| `test_spot_launch.py` | CPU | 27 tests, moto for EC2 and S3, the node script run for real with bash and git |
| `dry_run_demo.py` | CPU | `launch --dry-run` against an emulated account, for reviewers without AWS |

## The interfaces it uses

- **How the trainer starts:** `queue/job_queue.py start_mode()`, which uses `ckpt/candidates.py pick_candidates()`,
  the same rule `Checkpointer.restore()` uses (`v5/ckpt/candidates.py` in the review repo). `fresh` and
  `claimed_only` start with `V5_FRESH_ARGS`, `resume` with `V5_RESUME_ARGS`. A store that cannot be read, or a
  commit history without `latest.json`, holds (78); it never looks like a fresh run.
- **`claimed_only`** (a claim with no commit) starts with `--checkpoint-at-start` only because the launcher has
  already checked that no node of the run is alive; the trainer re-reads the commits after claiming and exits 78
  if one appeared (Team 05's #826).
- **The production tree:** the node runs `docker/launch_spot.sh` with `V5_TRAIN_CMD` set, when the code has it (the
  5 Dec release). Without it, the command runs as is. The start arguments are already appended to `V5_TRAIN_CMD`;
  `V5_START_MODE` and `V5_START_ARGS` are exported too.
- **Exit codes:** 0 done, 75 run again (Spot notice or SIGTERM: saved), 78 hold. `supervise` relaunches on 75, on a
  Spot loss (`Server.SpotInstanceTermination`, no record) and on a crash, and holds after 3 crashes in 30 min.

## How to run it (reviewer, CPU, no AWS account)

From `teams/07-infrastructure/`, Python 3.12:

```bash
pip install "boto3==1.35.99" "moto[ec2,s3]==5.0.28" "pytest==8.3.4"
python -m pytest -q spot/test_spot_launch.py
python spot/dry_run_demo.py
```

The tests need `git` and `bash` on the path for the two node-script tests.

## How to run it on the account (TSAI)

1. A launch template with the machine image from R4, the instance type, an instance profile that may read and
   write `s3://<bucket>/<prefix>/<run>/` (and nothing else it does not need), the security group and the disks.
   The image needs bash, git, python3, the AWS CLI, and docker when `V5_IMAGE` is set.
2. The operator's role: `ec2:RunInstances`, `ec2:CreateTags`, `ec2:DescribeInstances`, `iam:PassRole` for that
   instance profile, and `s3:GetObject` / `s3:ListBucket` on the run's prefix.
3. Then, from `teams/07-infrastructure/`:

```bash
cp spot/spot.env.example spot/spot.env        # fill in; no keys
python spot/spot_launch.py plan      --env spot/spot.env
python spot/spot_launch.py launch    --env spot/spot.env --dry-run
python spot/spot_launch.py launch    --env spot/spot.env --aws-dry-run    # EC2 checks the request and permissions
python spot/spot_launch.py launch    --env spot/spot.env --yes            # start one node
python spot/spot_launch.py supervise --env spot/spot.env --yes            # start, wait, restart until 0 or 78
```

A real `launch` or `supervise` needs `--yes`. Without it the command holds (78) before it contacts EC2, so a
copied command line cannot start a paid node. `plan`, `--dry-run` and `--aws-dry-run` never need it.

On the node: `/var/log/v5/boot.log` (each phase, with seconds since boot for the 3-minute target of R4) and
`/var/log/v5/attempt.json`, uploaded to `<run>/attempts/<instance>.json`.

## Limits (not done here)

- Not run on a real account: the tests and the demo use moto. TSAI runs the dry runs and the first launch.
- One node per run. Several nodes for one run need a rendezvous step in `V5_TRAIN_CMD`; nothing here prevents it,
  but it is not tested.
- The Spot capacity-rebalance signal is not used; only the 2-minute interruption notice.
- `supervise` keeps its crash count in memory: if it is restarted, the count starts again.
- The pause and resume proof (same loss curve, same data position after a relaunch) is R2.
