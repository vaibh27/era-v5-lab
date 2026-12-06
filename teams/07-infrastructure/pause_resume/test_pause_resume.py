"""CPU test for T07 R2 (pause and resume). Runs the whole drill on Team 6's synthetic shard-v1 shards (written by
their CLI, same tokenizer ids as production), so it needs no download:

    python -m pytest teams/07-infrastructure/pause_resume/test_pause_resume.py -q
"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
G6 = os.path.abspath(os.path.join(HERE, "..", "..", "06-performance"))
sys.path.insert(0, HERE)
from pause_resume import compare  # noqa: E402


@pytest.fixture(scope="module")
def mix(tmp_path_factory):
    work = tmp_path_factory.mktemp("mix")
    subprocess.run([sys.executable, "-m", "dataio.mixture", "--data", "synthetic", "--weights", "equal",
                    "--allow-missing", "--seq-len", "64", "--rows", "2", "--work", str(work)],
                   cwd=G6, env=dict(os.environ, PYTHONPATH=G6), check=True, capture_output=True)
    return str(work / "config.yaml")


@pytest.mark.parametrize("sig", ["KILL", "TERM"])
def test_drill_passes(mix, tmp_path, sig):
    work = tmp_path / "w"
    r = subprocess.run([sys.executable, os.path.join(HERE, "pause_resume.py"), "drill", "--mixture-config", mix,
                        "--work", str(work), "--steps", "12", "--save-every", "4", "--kill-at", "7",
                        "--signal", sig, "--optim", "adamw", "--dim", "16"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.load(open(work / "result.json"))
    assert res["pass"] and res["attempts"] == 2
    if sig == "KILL":     # no last save: back to the last interval commit (4), steps after it trained twice
        r_step, twice = res["restored_step"], res["steps_trained_twice"]
        assert r_step % 4 == 0 and 0 < r_step <= res["killed_after_step"]
        assert twice and twice[0] == r_step + 1 and res["killed_after_step"] in twice
    else:                 # the notice: saved at the step it arrived in, nothing trained twice
        assert res["restored_step"] >= res["killed_after_step"] and res["steps_trained_twice"] == []
    assert res["loader_position_after_restore"] == res["restored_step"]


def test_compare_catches_drift(tmp_path):
    rec = {"loss": 1.0, "loss_bits": "3f800000", "tokens": 10, "position": 0, "batch_sha256": "aa", "pid": 1}
    base, drill = tmp_path / "b.jsonl", tmp_path / "d.jsonl"
    base.write_text(json.dumps(dict(rec, step=1)) + "\n")
    drill.write_text("\n".join(json.dumps(x) for x in (
        {"event": "start", "restored_step": None, "loader_position": 0},
        {"event": "start", "restored_step": 0, "loader_position": 0},
        dict(rec, step=1, loss_bits="3f800001", pid=2))) + "\n")
    res = compare(str(base), str(drill), 1)
    assert not res["pass"] and "loss_bits" in res["problems"][0]


def test_compare_fails_on_uncommitted_stop_and_extra_attempt(tmp_path):
    rec = {"loss": 1.0, "loss_bits": "3f800000", "tokens": 10, "position": 0, "batch_sha256": "aa", "pid": 1}
    base, drill = tmp_path / "b.jsonl", tmp_path / "d.jsonl"
    base.write_text(json.dumps(dict(rec, step=1)) + "\n")
    start = {"event": "start", "restored_step": None, "loader_position": 0}
    lines = [start, dict(rec, step=1), {"event": "stopped", "signal": "SIGTERM", "step": 1, "committed": False},
             dict(start, restored_step=0)]
    drill.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    res = compare(str(base), str(drill), 1)
    assert not res["pass"] and "not committed" in res["problems"][0]
    lines[2]["committed"] = True                     # committed, but a third attempt: not the two the drill expects
    drill.write_text("\n".join(json.dumps(x) for x in lines + [dict(start, restored_step=1)]) + "\n")
    assert compare(str(base), str(drill), 1)["attempts"] == 3 and not compare(str(base), str(drill), 1)["pass"]
