"""T07 R1, node side: run the trainer, turn the Spot 2-minute notice into a save, write what happened.

In simple words: on the Spot node this program starts the training command and watches for the cloud's warning
that the node will be taken back (about 2 minutes ahead). On the warning it sends SIGTERM to the trainer, which
saves at the next step boundary and exits 75; if it has not ended after V5_STOP_DEADLINE_S it is killed. At the end
it writes one JSON record (exit code, start mode, timings, whether a notice came). node_boot.sh uploads the record to
<run>/attempts/<instance>.json, where spot_launch.py supervise reads it to decide: done, hold, or start a new node.

Standard library only: node_boot.sh embeds this file in the user data, so the node needs nothing from this repo.

    python3 node_agent.py --record /var/log/v5/attempt.json -- <command> [args...]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

IMDS = os.environ.get("V5_IMDS_URL", "http://169.254.169.254")


def imds_get(path: str, timeout: float = 2.0) -> str:
    """One IMDSv2 read; "" when there is nothing (404) or no metadata service (not on a cloud node)."""
    try:
        req = urllib.request.Request(f"{IMDS}/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = urllib.request.urlopen(req, timeout=timeout).read().decode()
        req = urllib.request.Request(f"{IMDS}/latest/meta-data/{path}", headers={"X-aws-ec2-metadata-token": token})
        return urllib.request.urlopen(req, timeout=timeout).read().decode().strip()
    except Exception:  # noqa: BLE001 - 404, timeout, no route: all mean "no answer"
        return ""


def spot_notice() -> str:
    """The Spot interruption notice, or "". A drill writes the file named by V5_SPOT_NOTICE_FILE instead."""
    f = os.environ.get("V5_SPOT_NOTICE_FILE")
    if f:
        return (open(f).read().strip() or "spot notice (drill)") if os.path.exists(f) else ""
    return imds_get("spot/instance-action")


def run(cmd: list, poll_s: float = 5.0, deadline_s: float = 100.0, notice=spot_notice) -> dict:
    t0 = time.time()
    child = subprocess.Popen(cmd, start_new_session=True)      # its own process group: the signal reaches every rank
    rec = {"cmd": cmd, "pid": child.pid, "notice": None, "killed": False}
    stop_at = None
    while child.poll() is None:
        if rec["notice"] is None:
            n = notice()
            if n:
                rec["notice"] = {"detail": n[:300], "after_s": round(time.time() - t0, 1)}
                print(f"node_agent: Spot notice, SIGTERM to the trainer: {n[:200]}", flush=True)
                os.killpg(child.pid, signal.SIGTERM)
                stop_at = time.time() + deadline_s
        if stop_at is not None and time.time() > stop_at:
            print(f"node_agent: trainer still running {deadline_s:.0f} s after SIGTERM: SIGKILL", flush=True)
            os.killpg(child.pid, signal.SIGKILL)
            rec["killed"] = True
            stop_at = None
        try:
            child.wait(timeout=poll_s)
        except subprocess.TimeoutExpired:
            pass
    rc = child.returncode
    rec["exit"] = 128 - rc if rc < 0 else rc          # killed by signal N reads as 128+N, as in a shell
    rec["train_s"] = round(time.time() - t0, 1)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="where to write the JSON record")
    ap.add_argument("--poll-s", type=float, default=float(os.environ.get("V5_SPOT_POLL_S", "5")))
    ap.add_argument("--deadline-s", type=float, default=float(os.environ.get("V5_STOP_DEADLINE_S", "100")))
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("give the command after --")
    rec = run(cmd, a.poll_s, a.deadline_s)
    rec.update({k.lower(): os.environ.get(k) for k in ("V5_RUN_ID", "V5_START_MODE", "V5_CODE_SHA")})
    rec["instance"] = os.environ.get("V5_INSTANCE_ID") or imds_get("instance-id") or None
    for k in ("V5_BOOT_CODE_S", "V5_BOOT_IMAGE_S", "V5_BOOT_TRAIN_START_S"):
        if os.environ.get(k):
            rec[k.lower()[3:]] = float(os.environ[k])
    with open(a.record, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"node_agent: trainer exit {rec['exit']}, record {a.record}", flush=True)
    return rec["exit"]


if __name__ == "__main__":
    sys.exit(main())
