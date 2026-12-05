"""bench_parallel_save.py --dry-run (cloud rule: every cloud script has a tested dry run). CPU only, ~5 s.

    cd teams/07-infrastructure && python -m pytest -q ckpt/test_bench_dry_run.py

In simple words: the dry run prints what the benchmark would write and where, and touches nothing: no tensors, no
store, no S3 call (no endpoint or keys are set here, so any S3 call would fail the test)."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def test_dry_run_prints_the_plan_and_touches_nothing(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("V5_S3_", "AWS_"))}
    env["TMPDIR"] = str(tmp_path)                       # a real run would create its temp folder here
    p = subprocess.run([sys.executable, os.path.join(HERE, "bench_parallel_save.py"), "--mb", "1024", "--threads",
                        "1", "8", "--remote", "s3://no-such-bucket/bench", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    plan = json.loads(p.stdout.strip().splitlines()[-1])
    assert plan["dry_run"] is True and plan["remote"] == "s3://no-such-bucket/bench" and plan["threads"] == [1, 8]
    assert plan["state_gib"] == 3.0 and len(plan["writes"]) == 2 and plan["hardware"]
    assert list(tmp_path.iterdir()) == []               # nothing written
