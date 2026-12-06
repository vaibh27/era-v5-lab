"""T07 R1 tests: Spot launch from a launch template, resume from the latest S3 checkpoint. CPU only, no network.

Run from teams/07-infrastructure/:
    pip install "boto3==1.35.99" "moto[ec2,s3]==5.0.28" "pytest==8.3.4"
    python -m pytest -q spot/test_spot_launch.py

EC2 and S3 are the moto emulator (mock_aws), so nothing reaches a cloud account. The node side is run for real:
node_boot.sh is rendered exactly as it is sent to EC2 and run with bash against a local git repository, and
node_agent.py runs a small trainer that saves on SIGTERM.
"""
import base64
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import node_agent  # noqa: E402
import spot_launch as sl  # noqa: E402

BUCKET, PREFIX, RUN = "v5-ckpt-test", "runs", "spot-r1-test"
SHA = "0123456789abcdef0123456789abcdef01234567"
REGION = "us-east-1"


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def aws(monkeypatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_DEFAULT_REGION": REGION,
                 "V5_S3_REGION": REGION}.items():
        monkeypatch.setenv(k, v)
    for k in ("V5_S3_ENDPOINT", "V5_S3_ACCESS_KEY", "V5_S3_SECRET_KEY", "V5_EVENTS_DIR", "AWS_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(Bucket=BUCKET)
        ec2 = boto3.client("ec2", region_name=REGION)
        ami = ec2.describe_images()["Images"][0]["ImageId"]
        ec2.create_launch_template(LaunchTemplateName="v5-spot-test",
                                   LaunchTemplateData={"ImageId": ami})
        yield {"s3": s3, "ec2": ec2}


def config(**over):
    env = {"V5_RUN_ID": RUN, "V5_REMOTE_ROOT": f"s3://{BUCKET}/{PREFIX}", "V5_LAUNCH_TEMPLATE": "v5-spot-test",
           "V5_CODE_URL": "https://example.org/v5.git", "V5_CODE_SHA": SHA,
           "V5_TRAIN_CMD": "torchrun --nproc_per_node 8 train.py --config cfg.yaml", "V5_POLL_S": "0"}
    env.update(over)
    return sl.load_config(environ=env)


def put(s3, key, obj):
    body = obj if isinstance(obj, str) else json.dumps(obj)
    s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/{RUN}/{key}", Body=body.encode())


def commit(s3, step, epoch=1, latest=True):
    """One committed checkpoint the way ckpt.py writes it: MANIFEST.json, a commits.jsonl line, latest.json."""
    path = f"main/step_{step:08d}-e{epoch}"
    put(s3, f"{path}/MANIFEST.json", {"step": step, "files": {"model.distcp": {"sha256": "ab" * 32}}, "env": {},
                                      "keys": {}, "probe_loss": {}, "frozen": {}, "world_size": 8,
                                      "state_digest": "cd" * 32, "tokens": step * 1000, "next_batch": {"position": step}})
    line = {"step": step, "branch": "main", "path": path, "epoch": epoch}
    try:
        old = s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/{RUN}/commits.jsonl")["Body"].read().decode()
    except s3.exceptions.NoSuchKey:
        old = ""
    put(s3, "commits.jsonl", old + json.dumps(line) + "\n")
    if latest:
        put(s3, "latest.json", dict(line, job=None))
    return path


def instances(ec2, states=("pending", "running")):
    r = ec2.describe_instances(Filters=[{"Name": "instance-state-name", "Values": list(states)}])
    return [i for res in r["Reservations"] for i in res["Instances"]]


def user_data(ec2, iid):
    v = ec2.describe_instance_attribute(InstanceId=iid, Attribute="userData")["UserData"]["Value"]
    return base64.b64decode(v).decode()


# ------------------------------------------------------------------ the launcher
def test_fresh_run_starts_one_spot_node_with_checkpoint_at_start(aws):
    out = sl.launch(config(), aws["ec2"])
    assert out["plan"]["mode"] == "fresh"
    assert out["plan"]["train_cmd"].endswith("--checkpoint-at-start")
    req = out["request"]
    assert req["InstanceMarketOptions"]["MarketType"] == "spot"
    assert req["LaunchTemplate"] == {"LaunchTemplateName": "v5-spot-test", "Version": "$Default"}
    assert req["InstanceInitiatedShutdownBehavior"] == "terminate"
    live = instances(aws["ec2"])
    assert [i["InstanceId"] for i in live] == [out["launched"]]
    tags = {t["Key"]: t["Value"] for t in live[0]["Tags"]}
    assert tags == {"v5:run-id": RUN, "v5:code-sha": SHA, "v5:start-mode": "fresh"}
    ud = user_data(aws["ec2"], out["launched"])
    assert f"export V5_CODE_SHA={SHA}" in ud
    assert "--checkpoint-at-start" in ud and "def spot_notice" in ud


def test_resume_from_the_latest_committed_checkpoint(aws):
    commit(aws["s3"], 600, epoch=1)
    path = commit(aws["s3"], 1200, epoch=1)
    out = sl.launch(config(), aws["ec2"])
    plan = out["plan"]
    assert (plan["mode"], plan["resume_step"], plan["resume_path"]) == ("resume", 1200, path)
    assert plan["train_cmd"] == "torchrun --nproc_per_node 8 train.py --config cfg.yaml --resume-committed"
    assert "--resume-committed" in user_data(aws["ec2"], out["launched"])


def test_claim_without_commit_starts_over_it_once_no_node_is_alive(aws):
    put(aws["s3"], "latest.json", {"path": None, "step": None, "epoch": 1, "job": None})
    plan = sl.start_plan(config(), tries=1)
    assert plan["mode"] == "claimed_only" and plan["start_args"] == "--checkpoint-at-start"


def test_a_live_node_of_the_run_blocks_a_second_launch(aws):
    first = sl.launch(config(), aws["ec2"])
    with pytest.raises(sl.Hold, match="still has a live node"):
        sl.launch(config(), aws["ec2"])
    assert [i["InstanceId"] for i in instances(aws["ec2"])] == [first["launched"]]
    # another run is not blocked by it
    other = sl.launch(config(V5_RUN_ID="another-run"), aws["ec2"])
    assert other["launched"] and len(instances(aws["ec2"])) == 2


def test_dry_run_starts_nothing(aws):
    commit(aws["s3"], 300)
    out = sl.launch(config(), aws["ec2"], dry_run=True)
    assert out["launched"] is None and out["plan"]["mode"] == "resume"
    assert out["request"]["UserData"]["bytes"] < sl.USER_DATA_MAX
    assert instances(aws["ec2"], states=sl.ALIVE) == []


def env_file(tmp_path):
    env = tmp_path / "spot.env"
    env.write_text("\n".join(f"{k}={v}" for k, v in {
        "V5_RUN_ID": RUN, "V5_REMOTE_ROOT": f"s3://{BUCKET}/{PREFIX}", "V5_LAUNCH_TEMPLATE": "v5-spot-test",
        "V5_CODE_URL": "https://example.org/v5.git", "V5_CODE_SHA": SHA,
        "V5_TRAIN_CMD": '"torchrun --nproc_per_node 8 train.py"'}.items()))
    return env


def test_cli_dry_run_prints_the_request(aws, tmp_path, capsys):
    env = env_file(tmp_path)
    assert sl.main(["launch", "--env", str(env), "--dry-run", "--region", REGION]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["launched"] is None and out["plan"]["train_cmd"] == "torchrun --nproc_per_node 8 train.py --checkpoint-at-start"
    assert instances(aws["ec2"], states=sl.ALIVE) == []


@pytest.mark.parametrize("command", ["launch", "supervise"])
def test_a_real_launch_without_yes_holds_before_ec2(aws, tmp_path, capsys, monkeypatch, command):
    def no_ec2(region=None):
        raise AssertionError("EC2 was contacted without --yes")
    monkeypatch.setattr(sl, "ec2_client", no_ec2)
    assert sl.main([command, "--env", str(env_file(tmp_path)), "--region", REGION]) == sl.EXIT_HOLD
    assert "--yes" in capsys.readouterr().err
    assert instances(aws["ec2"], states=sl.ALIVE) == []


def test_cli_launch_with_yes_starts_one_node(aws, tmp_path, capsys):
    assert sl.main(["launch", "--env", str(env_file(tmp_path)), "--region", REGION, "--yes"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["launched"] and len(instances(aws["ec2"], states=sl.ALIVE)) == 1


def test_an_inconsistent_store_holds_and_starts_nothing(aws, capsys):
    put(aws["s3"], "commits.jsonl", json.dumps({"step": 5, "branch": "main", "path": "main/step_00000005-e1",
                                                "epoch": 1}) + "\n")      # commits but no latest.json
    with pytest.raises(sl.Hold, match="cannot read the checkpoint store"):
        sl.start_plan(config(), tries=1, wait_s=0)
    assert instances(aws["ec2"], states=sl.ALIVE) == []


@pytest.mark.parametrize("bad, why", [({"V5_CODE_SHA": "main"}, "40-character"),
                                      ({"V5_REMOTE_ROOT": "/shared/ckpt"}, "s3://"),
                                      ({"V5_TRAIN_CMD": ""}, "missing settings")])
def test_bad_settings_hold(bad, why):
    with pytest.raises(sl.Hold, match=why):
        config(**bad)


def test_no_spot_capacity_is_a_retry_not_a_hold(aws, monkeypatch):
    from botocore.exceptions import ClientError

    def no_capacity(**_):
        raise ClientError({"Error": {"Code": "InsufficientInstanceCapacity", "Message": "none"}}, "RunInstances")
    monkeypatch.setattr(aws["ec2"], "run_instances", no_capacity)
    with pytest.raises(sl.Retry):
        sl.launch(config(), aws["ec2"])


@pytest.mark.parametrize("record, reason, want", [
    ({"exit": 0}, "", "done"), ({"exit": 78}, "", "hold"), ({"exit": 75}, "", "retry"), ({"exit": 137}, "", "crash"),
    (None, sl.SPOT_LOSS, "retry"), (None, "Client.UserInitiatedShutdown", "crash")])
def test_outcome_of_an_ended_node(record, reason, want):
    assert sl.outcome(record, {"state": "terminated", "reason": reason}) == want


def test_supervise_relaunches_after_a_spot_save_and_stops_when_done(aws):
    """Node 1 gets a Spot notice, saves at step 400 and exits 75; node 2 resumes from it and finishes (exit 0)."""
    cfg = config()
    exits = iter([75, 0])
    log = []

    def node_runs(_):        # stands in for the wait: the live node trains, writes its record and terminates
        iid = instances(aws["ec2"])[0]["InstanceId"]
        code = next(exits)
        if code == 75:
            commit(aws["s3"], 400)
        put(aws["s3"], f"attempts/{iid}.json", {"exit": code})
        aws["ec2"].terminate_instances(InstanceIds=[iid])

    assert sl.supervise(cfg, aws["ec2"], sleep=node_runs, log=log.append) == 0
    events = [json.loads(x) for x in log]
    launched = [e for e in events if e["event"] == "spot.launched"]
    assert [(e["mode"], e["resume_step"]) for e in launched] == [("fresh", None), ("resume", 400)]
    assert [e["outcome"] for e in events if e["event"] == "spot.node_ended"] == ["retry", "done"]


def test_supervise_holds_after_three_crashes(aws):
    cfg = config(V5_CRASHLOOP_N="3", V5_CRASHLOOP_WINDOW_S="1800")

    def crash(_):
        iid = instances(aws["ec2"])[0]["InstanceId"]
        put(aws["s3"], f"attempts/{iid}.json", {"exit": 1})
        aws["ec2"].terminate_instances(InstanceIds=[iid])

    with pytest.raises(sl.Hold, match="3 crashes"):
        sl.supervise(cfg, aws["ec2"], sleep=crash, log=lambda _: None)


# ------------------------------------------------------------------ the node
TRAINER = textwrap.dedent("""\
    import signal, sys, time
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1) if {save} else None)
    for step in range(600):
        if stop:
            print("saved at step", step, flush=True); sys.exit(75)
        time.sleep(0.05)
    sys.exit(0)
    """)


@pytest.mark.parametrize("saves, want_exit, killed", [(True, 75, False), (False, 137, True)])
def test_node_agent_turns_a_spot_notice_into_a_save(tmp_path, monkeypatch, saves, want_exit, killed):
    trainer = tmp_path / "trainer.py"
    trainer.write_text(TRAINER.format(save=saves))
    notice = tmp_path / "notice"
    monkeypatch.setenv("V5_SPOT_NOTICE_FILE", str(notice))
    monkeypatch.setenv("V5_INSTANCE_ID", "i-test")
    t0 = time.time()

    def later():
        if time.time() - t0 > 1.0:
            notice.write_text("terminate in 2 minutes")
        return node_agent.spot_notice()
    rec = node_agent.run([sys.executable, str(trainer)], poll_s=0.1, deadline_s=1.0, notice=later)
    assert rec["exit"] == want_exit and rec["killed"] is killed
    assert rec["notice"]["detail"] == "terminate in 2 minutes"


@pytest.mark.skipif(not shutil.which("git") or not shutil.which("bash"), reason="needs git and bash")
def test_boot_script_pulls_the_exact_commit_and_runs_v5_train_cmd(aws, tmp_path):
    """node_boot.sh as sent to EC2, run with bash: it fetches one commit from a git repo, runs the code's
    docker/launch_spot.sh with V5_TRAIN_CMD (resume arguments included) and writes the attempt record."""
    repo = tmp_path / "code"
    (repo / "docker").mkdir(parents=True)
    launcher = repo / "docker" / "launch_spot.sh"
    launcher.write_text('#!/bin/bash\necho "$V5_TRAIN_CMD" > "$V5_LOG_DIR/ran.txt"\nexit 0\n')
    launcher.chmod(0o755)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "code"], check=True)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    commit(aws["s3"], 800)
    cfg = config(V5_CODE_URL=f"file://{repo}", V5_CODE_SHA=sha, V5_CODE_DIR=str(tmp_path / "node" / "code"),
                 V5_TRAIN_CMD=f"{sys.executable} -c 'print(1)'")
    script = tmp_path / "user_data.sh"
    script.write_text(sl.render_user_data(cfg, sl.start_plan(cfg, tries=1)))
    logs = tmp_path / "log"
    env = dict(os.environ, V5_LOG_DIR=str(logs), V5_NO_SHUTDOWN="1", PATH=os.environ["PATH"])
    p = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (logs / "ran.txt").read_text().strip().endswith("--resume-committed")
    rec = json.loads((logs / "attempt.json").read_text())
    assert rec["exit"] == 0 and rec["v5_start_mode"] == "resume" and rec["v5_code_sha"] == sha
    assert "start mode resume" in (logs / "boot.log").read_text()


def test_boot_script_holds_on_the_wrong_commit(aws, tmp_path):
    repo = tmp_path / "code"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f").write_text("x")
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", "add", "-A"],
                   check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q",
                    "-m", "c"], check=True)
    cfg = config(V5_CODE_URL=f"file://{repo}", V5_CODE_DIR=str(tmp_path / "node" / "code"))   # SHA not in the repo
    script = tmp_path / "user_data.sh"
    script.write_text(sl.render_user_data(cfg, sl.start_plan(cfg, tries=1)).replace("sleep $((try * 10))", ":"))
    logs = tmp_path / "log"
    env = dict(os.environ, V5_LOG_DIR=str(logs), V5_NO_SHUTDOWN="1")
    p = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 78
    rec = json.loads((logs / "attempt.json").read_text())
    assert rec["exit"] == 78 and rec["stage"].startswith("code: wanted")


def test_user_data_is_valid_bash_and_fits(aws):
    ud = sl.render_user_data(config(), sl.start_plan(config(), tries=1))
    assert len(ud.encode()) < sl.USER_DATA_MAX
    assert subprocess.run(["bash", "-n"], input=ud, text=True).returncode == 0
    assert "@SETTINGS@" not in ud and "@AGENT@" not in ud
