"""T07 R1: the launcher's --dry-run against an emulated account, so a reviewer sees its output without AWS.

    python spot/dry_run_demo.py

It makes a moto S3 bucket with a run that committed steps 600 and 1200, a moto launch template, then runs exactly
`spot_launch.py launch --env <file> --dry-run`, then `plan` and `launch` for real (inside the emulator), and shows
that a second launch is refused while the first node is alive. Nothing reaches a cloud account.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import boto3
import moto

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spot_launch as sl  # noqa: E402

BUCKET, PREFIX, RUN, REGION = "v5-ckpt-demo", "runs", "v5-demo-run", "us-east-1"


def main() -> int:
    sys.stderr = sys.stdout           # keep HOLD lines in order with the rest
    os.environ.update({"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
                       "AWS_DEFAULT_REGION": REGION, "V5_S3_REGION": REGION})
    for k in ("V5_S3_ENDPOINT", "V5_S3_ACCESS_KEY", "V5_S3_SECRET_KEY", "AWS_PROFILE"):
        os.environ.pop(k, None)
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(Bucket=BUCKET)
        lines = ""
        for step in (600, 1200):
            path = f"main/step_{step:08d}-e1"
            man = {"step": step, "files": {"model.distcp": {"sha256": "ab" * 32}}, "env": {}, "keys": {},
                   "probe_loss": {}, "frozen": {}, "world_size": 8, "state_digest": "cd" * 32,
                   "tokens": step * 1000, "next_batch": {"position": step}}
            s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/{RUN}/{path}/MANIFEST.json", Body=json.dumps(man).encode())
            lines += json.dumps({"step": step, "branch": "main", "path": path, "epoch": 1}) + "\n"
        s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/{RUN}/commits.jsonl", Body=lines.encode())
        s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/{RUN}/latest.json", Body=json.dumps(
            {"step": 1200, "branch": "main", "path": "main/step_00001200-e1", "epoch": 1, "job": None}).encode())
        ec2 = boto3.client("ec2", region_name=REGION)
        ec2.create_launch_template(LaunchTemplateName="v5-spot-demo",
                                   LaunchTemplateData={"ImageId": ec2.describe_images()["Images"][0]["ImageId"]})
        env = Path(tempfile.mkdtemp()) / "spot.env"
        env.write_text("\n".join([
            f"V5_RUN_ID={RUN}", f"V5_REMOTE_ROOT=s3://{BUCKET}/{PREFIX}", "V5_LAUNCH_TEMPLATE=v5-spot-demo",
            "V5_CODE_URL=https://github.com/theschoolofai/era-v5-lab.git",
            "V5_CODE_SHA=0123456789abcdef0123456789abcdef01234567",
            "V5_TRAIN_CMD=torchrun --nproc_per_node 8 -m v5.train --config cfg.yaml"]) + "\n")

        print("$ python spot/spot_launch.py launch --env spot.env --dry-run")
        rc = sl.main(["launch", "--env", str(env), "--dry-run", "--region", REGION])
        alive = sl.live_nodes(ec2, RUN)
        print(f"exit {rc}; nodes of the run alive after the dry run: {alive}\n")

        print("$ python spot/spot_launch.py launch --env spot.env      (inside the emulator)")
        rc = sl.main(["launch", "--env", str(env), "--region", REGION])
        print(f"exit {rc}; nodes alive: {len(sl.live_nodes(ec2, RUN))}\n")

        print("$ python spot/spot_launch.py launch --env spot.env      (again, while that node is alive)")
        rc = sl.main(["launch", "--env", str(env), "--region", REGION])
        print(f"exit {rc}; nodes alive: {len(sl.live_nodes(ec2, RUN))}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
