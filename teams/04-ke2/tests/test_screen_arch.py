"""screen_arch.py: the queue, eval points, kill rule and per-run summary of the design-task-4 screen."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

TEAMS = Path(__file__).resolve().parents[2]
SRC = TEAMS / "04-ke2" / "src"
sys.path.insert(0, str(SRC))

from arch49m.screen_arch import (  # noqa: E402
    EVAL,
    KILL,
    ORDER,
    STEPS,
    default_queue,
    eval_steps,
    kill_at_20m,
    merge_screens,
    next_runs,
    parse_queue,
    run_summary,
)

pytestmark = pytest.mark.no_kronecker


def test_screen_defaults():
    assert STEPS == 3663 and EVAL == [1221, 2442, 3663] and KILL == 0.004
    assert eval_steps(STEPS) == [1221, 2442, 3663]
    assert ORDER[:4] == ["base", "drop00", "drop10", "drop20"]
    q = default_queue()
    assert q[0] == ("base", 1234) and q[9] == ("base", 1235) and len(q) == 18


def test_parse_queue():
    assert parse_queue("base:1234, drop10:1235") == [("base", 1234), ("drop10", 1235)]
    with pytest.raises(ValueError):
        parse_queue("nosucharm:1234")


def test_kill_rule():
    assert kill_at_20m(arm_bpb=2.0045, base_bpb=2.0000) is True
    assert kill_at_20m(arm_bpb=2.0040, base_bpb=2.0000) is False      # exactly 0.004 behind: keep
    assert kill_at_20m(arm_bpb=1.9900, base_bpb=2.0000) is False


def test_skip_seed_1235_of_killed_arm_and_done_runs():
    q = default_queue()
    left = next_runs(q, {("ngram4", 1234): "killed_20M", ("base", 1234): "complete"})
    assert ("ngram4", 1235) not in left and ("base", 1234) not in left and ("base", 1235) in left


def test_pick_next_skips_arms_not_built_yet():
    from arch49m.screen_arch import pick_next
    todo = [("ngram3", 1234), ("drop10", 1234), ("mtp", 1234)]
    assert pick_next(todo, ready=lambda arm: arm.startswith("drop")) == ("drop10", 1234)
    assert pick_next(todo, ready=lambda arm: False) is None
    assert pick_next(todo, ready=lambda arm: True) == ("ngram3", 1234)


def test_arm_ready_reports_built_arms():
    from arch49m.screen_arch import arm_ready
    assert arm_ready("drop10") is True


def write_run(d, steps=(21, 22, 1221, 2442), bpb=(2.5, 2.4), status="SMOKE"):
    d.mkdir(parents=True)
    rows = [{"step": 0, "val/bpb": 3.0}]
    for s in steps:
        rows.append({"step": s, "perf/step_ms": 1000.0, "tokens_per_second": 8192.0, "train/utf8_bytes": 30000,
                     "gpu_peak_gb": 9.5})
    rows += [{"step": 1221, "val/bpb": bpb[0], "val/three_group_bpb": bpb[0] + 0.1},
             {"step": 2442, "val/bpb": bpb[1], "val/three_group_bpb": bpb[1] + 0.1}]
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "optim_time.jsonl").write_text("\n".join(json.dumps({"step": s, "optim_ms": 100.0}) for s in steps) + "\n")
    (d / "summary.json").write_text(json.dumps({"status": status, "final_model_sha256": "ab" * 32}))


def test_run_summary(tmp_path):
    write_run(tmp_path / "r")
    s = run_summary(tmp_path / "r")
    assert s["bpb"] == {"10M": 2.5, "20M": 2.4}
    assert s["optimizer_share"] == pytest.approx(0.1)
    assert s["tokens_per_second_median"] == 8192.0 and s["bytes_per_second"] == pytest.approx(30000.0)
    assert s["gpu_peak_gb"] == 9.5 and s["final_model_sha256"] == "ab" * 32


def test_merge_screens(tmp_path):
    for name, runs in (("kaggle", {"base:1234": {"status": "complete"}}),
                       ("colab", {"drop10:1234": {"status": "running"}})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "screen.json").write_text(json.dumps({"runs": runs}))
    merged = merge_screens([tmp_path / "kaggle", tmp_path / "colab"])
    assert set(merged["runs"]) == {"base:1234", "drop10:1234"}


def test_dry_run_lists_commands(tmp_path):
    r = subprocess.run([sys.executable, str(SRC / "arch49m" / "screen_arch.py"), "--dry-run", "--out", str(tmp_path),
                        "--train-data", "t.jsonl", "--tokenizer", "tok.json", "--eval-batch-tokens", "64"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("run_arch.py --arm") == 18
    assert "--smoke-steps 3663" in r.stdout and "--seed 1235" in r.stdout
    assert r.stdout.count("--no-checkpoint") == 18 - 8          # base and dropout keep checkpoints, both seeds


def test_runs_claimed_elsewhere_are_skipped_by_the_default_queue(tmp_path):
    from arch49m.screen_arch import claimed_elsewhere, drop_claimed
    f = tmp_path / "elsewhere.txt"
    f.write_text("# seed 1235 runs in another session\nbase:1235\ndrop10:1235\n")
    claimed = claimed_elsewhere(f)
    assert claimed == {("base", 1235), ("drop10", 1235)}
    todo = [("ngram3", 1234), ("base", 1235), ("drop10", 1235), ("drop20", 1235)]
    assert drop_claimed(todo, claimed, explicit_queue=False) == [("ngram3", 1234), ("drop20", 1235)]
    assert drop_claimed(todo, claimed, explicit_queue=True) == todo      # an explicit --queue runs what it lists
    assert claimed_elsewhere(tmp_path / "missing.txt") == set()


def test_elsewhere_lists_the_seed_1235_runs():
    from arch49m.screen_arch import ELSEWHERE, claimed_elsewhere
    assert claimed_elsewhere(ELSEWHERE) == {(arm, 1235) for arm in ORDER}


def test_explicit_queue_marks_children(tmp_path):
    r = subprocess.run([sys.executable, str(SRC / "arch49m" / "screen_arch.py"), "--dry-run", "--out", str(tmp_path),
                        "--train-data", "t.jsonl", "--eval-batch-tokens", "64", "--queue", "base:1235"], capture_output=True, text=True)
    assert "ARCH_SCREEN_EXPLICIT=1" in r.stdout


def test_progress_line(tmp_path):
    from arch49m.screen_arch import progress_line
    write_run(tmp_path / "r", steps=(21, 22, 1221, 1500))
    line = progress_line("base:1234", tmp_path / "r", steps=3663)
    assert line.startswith("progress base:1234 step 1500/3663") and "s/step 1.00" in line and "bpb@10M 2.5000" in line
