"""T07 R1: start a Spot GPU node from a launch template, pull the code, resume from the latest checkpoint in S3.

In simple words: this is the button that starts (or restarts) the main run on a cloud Spot node. It
  1. reads the run's checkpoint store in S3 and decides how the trainer starts: fresh, or resume from the latest
     committed checkpoint. The rule is queue/job_queue.py start_mode(), the same one Checkpointer.restore() uses,
     so the launcher and the restore cannot disagree;
  2. refuses (exit 78) when a node of this run is still alive, so two trainers never write the same run;
  3. asks EC2 for one Spot node from the launch template. The node's user data (node_boot.sh) pulls the code at
     one exact commit, then runs V5_TRAIN_CMD with the start arguments through docker/launch_spot.sh;
  4. with `supervise`, waits for that node to end and starts the next one, until the run finishes (exit 0) or
     must wait for a person (exit 78).

Commands (run from teams/07-infrastructure/):
    python spot/spot_launch.py plan      --env spot/spot.env           what would start, read-only
    python spot/spot_launch.py launch    --env spot/spot.env --dry-run  the exact EC2 request, nothing started
    python spot/spot_launch.py launch    --env spot/spot.env --aws-dry-run   EC2 checks permissions only
    python spot/spot_launch.py launch    --env spot/spot.env --yes      start one node
    python spot/spot_launch.py supervise --env spot/spot.env --yes      start, wait, restart until done or held

A real launch or supervise needs --yes: without it the command holds (78) before it talks to EC2, so a copied
command line cannot start a paid node by accident. The dry runs and `plan` never need it.

Exit codes, as everywhere in Team 7: 0 started / done, 75 try again later (no Spot capacity), 78 hold for a person.
Credentials come from the usual AWS chain (instance role or profile); nothing secret is read from the env file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "queue"))
sys.path.insert(0, str(TEAM))
import job_queue  # noqa: E402  (start_mode: the shared fresh / resume rule)

EXIT_DONE, EXIT_RETRY, EXIT_HOLD = 0, 75, 78
TAG_RUN = "v5:run-id"
ALIVE = ("pending", "running", "stopping", "shutting-down")
USER_DATA_MAX = 16384                     # EC2's limit on user data, before base64
CAPACITY_ERRORS = {"InsufficientInstanceCapacity", "SpotMaxPriceTooLow", "MaxSpotInstanceCountExceeded",
                   "InsufficientCapacity", "Unsupported"}
SPOT_LOSS = "Server.SpotInstanceTermination"

# Settings: every one can come from the environment or from the --env file. Nothing here is secret.
REQUIRED = ("V5_RUN_ID", "V5_REMOTE_ROOT", "V5_LAUNCH_TEMPLATE", "V5_CODE_URL", "V5_CODE_SHA", "V5_TRAIN_CMD")
DEFAULTS = {
    "V5_LAUNCH_TEMPLATE_VERSION": "$Default",
    "V5_RESUME_ARGS": "--resume-committed",
    "V5_FRESH_ARGS": "--checkpoint-at-start",
    "V5_CODE_DIR": "/opt/v5/code",
    "V5_IMAGE": "",
    "V5_STOP_DEADLINE_S": "100",           # after a Spot notice: SIGTERM, then SIGKILL after this many seconds
    "V5_SUBNET_ID": "",
    "V5_MAX_PRICE": "",
    "V5_CRASHLOOP_N": "3",
    "V5_CRASHLOOP_WINDOW_S": "1800",
    "V5_POLL_S": "30",
}
# Passed through to the node (the S3 settings the checkpoint store reads; no keys: the node uses its role).
NODE_PASSTHROUGH = ("V5_S3_ENDPOINT", "V5_S3_REGION", "AWS_REGION", "AWS_DEFAULT_REGION")


class Hold(Exception):
    """Stop and wait for a person (exit 78)."""


class Retry(Exception):
    """Nothing is wrong with the run; try again later (exit 75)."""


# ------------------------------------------------------------------ settings
def read_env_file(path: str) -> dict:
    out = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise Hold(f"{path} line {n}: expected NAME=value")
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k.strip()] = v
    return out


def load_config(env_file: str = None, environ: dict = None) -> dict:
    environ = os.environ if environ is None else environ
    cfg = dict(DEFAULTS)
    if env_file:
        cfg.update(read_env_file(env_file))
    cfg.update({k: v for k, v in environ.items() if k in REQUIRED or k in DEFAULTS or k in NODE_PASSTHROUGH})
    missing = [k for k in REQUIRED if not cfg.get(k)]
    if missing:
        raise Hold(f"missing settings: {', '.join(missing)}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg["V5_RUN_ID"]):
        raise Hold("V5_RUN_ID: letters, digits, dots, dashes and underscores only")
    if not re.fullmatch(r"[0-9a-f]{40}", cfg["V5_CODE_SHA"]):
        raise Hold("V5_CODE_SHA must be a full 40-character commit hash: the code goes into every checkpoint "
                   "(code_sha256), so a branch name could restart on different code and be refused")
    if not cfg["V5_REMOTE_ROOT"].startswith("s3://"):
        raise Hold("V5_REMOTE_ROOT must be s3://bucket/prefix: a Spot node has no shared folder")
    for k in ("V5_STOP_DEADLINE_S", "V5_CRASHLOOP_N", "V5_CRASHLOOP_WINDOW_S", "V5_POLL_S"):
        float(cfg[k])
    return cfg


# ------------------------------------------------------------------ 1. how does the trainer start?
def start_plan(cfg: dict, tries: int = 3, wait_s: float = 5.0) -> dict:
    """fresh | resume | claimed_only from the store, and the arguments the trainer gets.

    claimed_only = a claim in latest.json with no committed checkpoint. The launcher only gets here after
    live_nodes() found no node of this run alive, so the attempt that made the claim has stopped, and the trainer
    may start over it with --checkpoint-at-start (Team 05's #826: it re-reads the commits after claiming and exits
    78 if one appeared). A store that cannot be read holds (78); it is never taken for a fresh run."""
    try:
        mode = job_queue.start_mode(cfg["V5_REMOTE_ROOT"], cfg["V5_RUN_ID"], tries=tries, wait_s=wait_s)
    except Exception as e:  # noqa: BLE001 - every store problem is a hold, never a guess
        raise Hold(f"cannot read the checkpoint store: {e}") from e
    args = cfg["V5_RESUME_ARGS"] if mode == "resume" else cfg["V5_FRESH_ARGS"]
    plan = {"mode": mode, "start_args": args, "train_cmd": f"{cfg['V5_TRAIN_CMD']} {args}".strip()}
    if mode == "resume":
        from ckpt.store import open_store
        latest = open_store(cfg["V5_REMOTE_ROOT"].rstrip("/") + "/" + cfg["V5_RUN_ID"]).get_json("latest.json")
        plan.update(resume_step=latest.get("step"), resume_path=latest.get("path"), epoch=latest.get("epoch"))
    return plan


# ------------------------------------------------------------------ 2. is a node of this run still alive?
def live_nodes(ec2, run_id: str) -> list:
    out = []
    pages = ec2.get_paginator("describe_instances").paginate(Filters=[
        {"Name": f"tag:{TAG_RUN}", "Values": [run_id]},
        {"Name": "instance-state-name", "Values": list(ALIVE)}])
    for page in pages:
        for r in page["Reservations"]:
            out += [i["InstanceId"] for i in r["Instances"]]
    return sorted(out)


# ------------------------------------------------------------------ 3. the node's user data and the EC2 request
def render_user_data(cfg: dict, plan: dict) -> str:
    """node_boot.sh with the settings on top and node_agent.py inside, so the node needs nothing from this repo."""
    env = {
        "V5_RUN_ID": cfg["V5_RUN_ID"], "V5_REMOTE_ROOT": cfg["V5_REMOTE_ROOT"],
        "V5_CODE_URL": cfg["V5_CODE_URL"], "V5_CODE_SHA": cfg["V5_CODE_SHA"], "V5_CODE_DIR": cfg["V5_CODE_DIR"],
        "V5_IMAGE": cfg["V5_IMAGE"], "V5_TRAIN_CMD": plan["train_cmd"], "V5_START_MODE": plan["mode"],
        "V5_START_ARGS": plan["start_args"], "V5_STOP_DEADLINE_S": cfg["V5_STOP_DEADLINE_S"], "RUN_ID": cfg["V5_RUN_ID"],
    }
    env.update({k: cfg[k] for k in NODE_PASSTHROUGH if cfg.get(k)})
    settings = "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in env.items())
    boot = (HERE / "node_boot.sh").read_text()
    agent = (HERE / "node_agent.py").read_text()
    if "V5_AGENT_EOF" in agent:
        raise Hold("node_agent.py must not contain the heredoc marker")
    text = boot.replace("# @SETTINGS@", settings).replace("# @AGENT@", agent.rstrip("\n"))
    if len(text.encode()) > USER_DATA_MAX:
        raise Hold(f"user data is {len(text.encode())} bytes; EC2 allows {USER_DATA_MAX}")
    return text


def launch_request(cfg: dict, plan: dict) -> dict:
    lt = cfg["V5_LAUNCH_TEMPLATE"]
    template = {"LaunchTemplateId" if lt.startswith("lt-") else "LaunchTemplateName": lt,
                "Version": cfg["V5_LAUNCH_TEMPLATE_VERSION"]}
    spot = {"SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}
    if cfg["V5_MAX_PRICE"]:
        spot["MaxPrice"] = cfg["V5_MAX_PRICE"]
    tags = [{"Key": TAG_RUN, "Value": cfg["V5_RUN_ID"]}, {"Key": "v5:code-sha", "Value": cfg["V5_CODE_SHA"]},
            {"Key": "v5:start-mode", "Value": plan["mode"]}]
    req = {
        "LaunchTemplate": template, "MinCount": 1, "MaxCount": 1,
        "InstanceMarketOptions": {"MarketType": "spot", "SpotOptions": spot},
        "InstanceInitiatedShutdownBehavior": "terminate",      # the node powers off when the trainer ends: no idle GPUs
        "UserData": render_user_data(cfg, plan),
        "TagSpecifications": [{"ResourceType": "instance", "Tags": tags}, {"ResourceType": "volume", "Tags": tags}],
    }
    if cfg["V5_SUBNET_ID"]:
        req["SubnetId"] = cfg["V5_SUBNET_ID"]
    return req


def show_request(req: dict) -> dict:
    """The request as printed by --dry-run: the user data shortened to its size and sha256."""
    import hashlib
    ud = req["UserData"].encode()
    return dict(req, UserData={"bytes": len(ud), "sha256": hashlib.sha256(ud).hexdigest()})


# ------------------------------------------------------------------ launch one node
def launch(cfg: dict, ec2, dry_run: bool = False, aws_dry_run: bool = False, plan: dict = None) -> dict:
    alive = live_nodes(ec2, cfg["V5_RUN_ID"])
    if alive:
        raise Hold(f"run {cfg['V5_RUN_ID']} still has a live node {alive}; two trainers must never share a run. "
                   "Wait until it has ended (or terminate it on purpose), then launch again")
    plan = plan or start_plan(cfg)
    req = launch_request(cfg, plan)
    out = {"run_id": cfg["V5_RUN_ID"], "plan": plan, "request": show_request(req)}
    if dry_run:
        out["launched"] = None
        return out
    from botocore.exceptions import ClientError
    if aws_dry_run:
        out["launched"] = None
        try:
            ec2.run_instances(DryRun=True, **req)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code != "DryRunOperation":
                raise Hold(f"EC2 refused the dry run: {code}: {e}") from e
            out["aws_dry_run"] = "DryRunOperation: the request would have succeeded"
            return out
        raise Hold("EC2 did not answer the dry run with DryRunOperation; check the endpoint before a real launch")
    try:
        resp = ec2.run_instances(**req)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in CAPACITY_ERRORS:
            raise Retry(f"no Spot capacity now ({code}); try again later") from e
        raise Hold(f"EC2 refused the launch: {code}: {e}") from e
    out["launched"] = resp["Instances"][0]["InstanceId"]
    return out


# ------------------------------------------------------------------ 4. supervise: start, wait, start again
def attempt_record(cfg: dict, instance_id: str):
    """What the node wrote when its trainer ended (node_boot.sh uploads it), or None (Spot loss, hard crash)."""
    from ckpt.store import open_store
    st = open_store(cfg["V5_REMOTE_ROOT"].rstrip("/") + "/" + cfg["V5_RUN_ID"])
    key = f"attempts/{instance_id}.json"
    return st.get_json(key) if st.exists(key) else None


def node_end(ec2, instance_id: str) -> dict:
    inst = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"][0]["Instances"][0]
    return {"state": inst["State"]["Name"], "reason": inst.get("StateReason", {}).get("Code", "")}


def outcome(record, end: dict) -> str:
    """done | hold | retry | crash for one ended node."""
    if record is not None:
        code = int(record.get("exit", 1))
        if code == EXIT_DONE:
            return "done"
        if code == EXIT_HOLD:
            return "hold"
        if code == EXIT_RETRY:
            return "retry"            # saved and asked to be run again (Spot notice, SIGTERM, time cap)
        return "crash"
    return "retry" if end["reason"] == SPOT_LOSS else "crash"


def supervise(cfg: dict, ec2, sleep=time.sleep, clock=time.time, max_nodes: int = 1000, log=print) -> int:
    crashes = []
    for _ in range(max_nodes):
        try:
            res = launch(cfg, ec2)
        except Retry as e:
            log(json.dumps({"event": "spot.no_capacity", "detail": str(e)}))
            sleep(float(cfg["V5_POLL_S"]))
            continue
        iid = res["launched"]
        log(json.dumps({"event": "spot.launched", "instance": iid, "mode": res["plan"]["mode"],
                        "resume_step": res["plan"].get("resume_step")}))
        while True:
            end = node_end(ec2, iid)
            if end["state"] in ("terminated", "stopped"):
                break
            sleep(float(cfg["V5_POLL_S"]))
        rec = attempt_record(cfg, iid)
        what = outcome(rec, end)
        log(json.dumps({"event": "spot.node_ended", "instance": iid, "outcome": what, "reason": end["reason"],
                        "exit": None if rec is None else rec.get("exit")}))
        if what == "done":
            return EXIT_DONE
        if what == "hold":
            raise Hold(f"the trainer on {iid} exited 78; read its attempt record and log before relaunching")
        if what == "crash":
            now = clock()
            crashes = [t for t in crashes if now - t < float(cfg["V5_CRASHLOOP_WINDOW_S"])] + [now]
            if len(crashes) >= int(cfg["V5_CRASHLOOP_N"]):
                raise Hold(f"{len(crashes)} crashes within {cfg['V5_CRASHLOOP_WINDOW_S']} s: not a one-off fault")
    raise Hold(f"stopped after {max_nodes} nodes")


# ------------------------------------------------------------------ command line
def ec2_client(region: str = None):
    import boto3
    return boto3.client("ec2", **({"region_name": region} if region else {}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["plan", "launch", "supervise", "user-data"])
    ap.add_argument("--env", help="settings file (see spot/spot.env.example)")
    ap.add_argument("--region", help="AWS region for EC2 (default: the AWS configuration)")
    ap.add_argument("--dry-run", action="store_true", help="read the store and EC2, print the request, start nothing")
    ap.add_argument("--aws-dry-run", action="store_true", help="send the request with DryRun=True: EC2 checks it")
    ap.add_argument("--yes", action="store_true", help="confirm a real launch: launch and supervise start paid nodes")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.env)
        if a.command == "plan":
            print(json.dumps(start_plan(cfg), indent=1))
            return EXIT_DONE
        if a.command == "user-data":
            print(render_user_data(cfg, start_plan(cfg)))
            return EXIT_DONE
        if not (a.dry_run or a.aws_dry_run or a.yes):
            raise Hold(f"`{a.command}` starts real nodes: run it with --dry-run first, then again with --yes")
        ec2 = ec2_client(a.region)
        if a.command == "launch":
            print(json.dumps(launch(cfg, ec2, dry_run=a.dry_run, aws_dry_run=a.aws_dry_run), indent=1))
            return EXIT_DONE
        if a.dry_run or a.aws_dry_run:
            print(json.dumps(launch(cfg, ec2, dry_run=a.dry_run, aws_dry_run=a.aws_dry_run), indent=1))
            return EXIT_DONE
        return supervise(cfg, ec2)
    except Retry as e:
        print(f"RETRY (75): {e}", file=sys.stderr)
        return EXIT_RETRY
    except Hold as e:
        print(f"HOLD (78): {e}", file=sys.stderr)
        return EXIT_HOLD


if __name__ == "__main__":
    sys.exit(main())
