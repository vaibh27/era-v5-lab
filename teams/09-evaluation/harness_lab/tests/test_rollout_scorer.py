"""rollout_scorer.py with Team 10's rollout_check.py: real exports, real verdicts, a stand-in for minibench_lab.py.

The stand-in writes minibench_cont_v1 score files with made-up numbers and no benchmark item, so the verdicts come from
Team 10's rollout_check.py and Team 9's minibench_compare.py as they run in a training job.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_rollout_scorer.py -q
"""
import json
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("numpy")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "10-post-training" / "rl-loop"))
import eval_watcher as ew  # noqa: E402
import rollout_check as rc  # noqa: E402
import rollout_scorer as rs  # noqa: E402

HASHES = {k: f"made-up {k}" for k in ("suite_sha256", "items_sha256", "heldout_sha256", "heldout_sources_sha256",
                                      "tokenizer_sha256")}

# minibench_lab.py's command line, a made-up score file: gold nats per item from nll.json in the step folder (default 1.0)
STAND_IN = textwrap.dedent(f'''
    import json, sys
    from pathlib import Path
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    role = Path(a["--weights-safetensors"]).stem
    nll_file = Path(a["--model-config"]).with_name("nll.json")
    nll = json.loads(nll_file.read_text()).get(role, 1.0) if nll_file.is_file() else 1.0
    rows = [{{"id": f"x{{i}}", "gold_nll_nats": nll + i % 3 / 100, "utf8_bytes": 10, "correct": True}} for i in range(40)]
    doc = {{"schema_version": "minibench_cont_v1", "suite": "minibench_v1", "profile": a["--profile"], **{HASHES!r},
           "items": {{"mmlu_x": rows}}, "heldout": {{"val/bpb": 2.0}}, "device": a["--device"], "hardware": "test cpu",
           "dtype": "float32", "format": "fp32", "model_revision": a["--weights-sha256"], "step": int(a["--step"]),
           "rule": a["--rule"]}}
    Path(a["--out"]).write_text(json.dumps(doc))
    print("scored", role)
''')


def stand_in(fail=False):
    """In-process stand-in for eval_watcher.run_scorer: runs STAND_IN without a process and records each call."""
    calls = []

    def run(argv, log_path, timeout, stop):
        a = dict(zip(argv[2::2], argv[3::2]))
        calls.append((Path(a["--out"]).parent.parent.name, int(a["--step"]), Path(a["--weights-safetensors"]).stem))
        if fail:
            return 1
        old = sys.argv
        sys.argv = argv[1:]
        try:
            exec(compile(STAND_IN, "stand_in", "exec"), {"__name__": "stand_in"})
        finally:
            sys.argv = old
        return 0

    run.calls = calls
    return run


def export(root, step, learner=True, nll=None):
    torch.manual_seed(step)
    d = rc.export(root, step, torch.nn.Linear(4, 4) if learner else None, torch.nn.Linear(4, 4), "bf16",
                  {"vocab_size": 4}, "ab" * 32)
    if nll:
        (d / "nll.json").write_text(json.dumps(nll))
    return d


def args(tmp_path, dirs, *extra):
    return [x for d in dirs for x in ("--check-dir", str(d))] + [
        "--device", "cpu", "--tokenizer", "t.json", "--tokenizer-sha256", "ab" * 32, "--byte-table", "b.npz",
        "--cache", "cache", "--slot-lock", str(tmp_path / "gpu_slot.lock"), "--max-batch-tokens", "4096", *extra]


def run(tmp_path, dirs, scorer, *extra, stop=None):
    return rs.main(args(tmp_path, dirs, *extra), run=scorer, stop=stop or threading.Event())


def log(root):
    return [json.loads(x) for x in (root / rs.LOG).read_text(encoding="utf-8").splitlines()]


def test_each_file_is_scored_once_with_team10s_command_and_a_restart_skips_it(tmp_path):
    d = export(tmp_path / "run", 10)
    scorer = stand_in()
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0
    assert scorer.calls == [("run", 10, "learner"), ("run", 10, "rollout")]
    request = json.loads((d / "request.json").read_text())
    for role in ("learner", "rollout"):
        doc = json.loads((d / request["scores"][role]).read_text())
        assert (doc["model_revision"], doc["step"], doc["profile"]) == (request["weights"][role]["sha256"], 10, "quick")
    assert [r["status"] for r in log(tmp_path / "run")] == ["scored", "scored"]
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0   # a restart: both scores are there
    assert len(scorer.calls) == 2


def test_the_real_process_path_runs_minibench_labs_command_line(tmp_path):
    """eval_watcher.run_scorer starts the scorer as its own process with Team 10's documented arguments."""
    script = tmp_path / "minibench_stand_in.py"
    script.write_text(STAND_IN)
    d = export(tmp_path / "run", 10, learner=False)
    assert rs.main(args(tmp_path, [tmp_path / "run"], "--minibench", str(script)), stop=threading.Event()) == 0
    assert (d / "rollout.score.json").is_file()
    text = (tmp_path / "run" / rs.LOGS / "step_000010.rollout.log").read_text()
    assert "--weights-safetensors" in text and "--profile quick" in text and "scored rollout" in text


def test_a_scorer_past_its_timeout_is_stopped_and_counted_as_failed(tmp_path):
    script = tmp_path / "hangs.py"
    script.write_text("import time\ntime.sleep(60)\n")
    export(tmp_path / "run", 10, learner=False)
    assert rs.main(args(tmp_path, [tmp_path / "run"], "--minibench", str(script), "--timeout", "1"),
                   stop=threading.Event()) == 1
    (row,) = log(tmp_path / "run")
    assert row["status"] == "failed" and "timeout" in row["error"]


@pytest.mark.parametrize("rollout_nll, verdict", [(1.0, "ok"), (2.0, "worse")])
def test_team10s_judge_reads_the_scores_and_removes_the_weights(tmp_path, rollout_nll, verdict):
    d = export(tmp_path / "run", 10, nll={"learner": 1.0, "rollout": rollout_nll})
    assert run(tmp_path, [tmp_path / "run"], stand_in()) == 0
    got = rc.poll(tmp_path / "run", rc.load_compare())
    assert [v["verdict"] for v in got["new"]] == [verdict] and not got["errors"] and not got["pending"]
    assert not list(d.glob("*.safetensors"))


def test_a_run_and_its_control_are_scored_oldest_step_first(tmp_path):
    for step in (10, 20):
        export(tmp_path / "run", step)
    export(tmp_path / "control", 10, learner=False)
    scorer = stand_in()
    assert run(tmp_path, [tmp_path / "run", tmp_path / "control"], scorer) == 0
    assert scorer.calls == [("run", 10, "learner"), ("run", 10, "rollout"), ("control", 10, "rollout"),
                            ("run", 20, "learner"), ("run", 20, "rollout")]
    got = rc.poll(tmp_path / "run", rc.load_compare(), control=tmp_path / "control")
    assert [v["step"] for v in got["new"]] == [10] and got["pending"] == [20]


def test_weights_that_differ_from_the_request_are_refused_then_given_up(tmp_path):
    d = export(tmp_path / "run", 10)
    (d / "rollout.safetensors").write_bytes(b"not the exported weights")
    scorer = stand_in()
    for _ in range(3):
        assert run(tmp_path, [tmp_path / "run"], scorer) == 1
    assert scorer.calls == [("run", 10, "learner")]
    assert not (d / "rollout.score.json").exists()
    assert [r["status"] for r in log(tmp_path / "run") if r["role"] == "rollout"] == ["refused", "refused", "gave_up"]


def test_a_failing_score_is_retried_across_restarts_then_given_up(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    scorer = stand_in(fail=True)
    for _ in range(4):
        assert run(tmp_path, [tmp_path / "run"], scorer) == 1
    assert len(scorer.calls) == 2
    assert [r["status"] for r in log(tmp_path / "run")] == ["failed", "failed", "gave_up"]


def test_a_redone_step_is_scored_again(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    scorer = stand_in()
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0
    torch.manual_seed(99)
    rc.export(tmp_path / "run", 10, None, torch.nn.Linear(4, 4), "bf16", {"vocab_size": 4})   # new weights, same step
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0
    assert scorer.calls == [("run", 10, "rollout")] * 2


def test_weights_removed_before_scoring_are_logged_once(tmp_path):
    d = export(tmp_path / "run", 10, learner=False)
    (d / "rollout.safetensors").unlink()
    scorer = stand_in()
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0
    assert not scorer.calls
    assert [r["status"] for r in log(tmp_path / "run")] == ["no_weights"]


def test_a_score_waits_for_the_gpu_slot_and_a_stop_while_waiting_exits_75(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    slot = ew.FileLock(tmp_path / "gpu_slot.lock")
    assert slot.try_acquire()
    threading.Timer(1.5, slot.release).start()
    assert run(tmp_path, [tmp_path / "run"], stand_in()) == 0
    (row,) = log(tmp_path / "run")
    assert row["slot_wait_s"] >= 1
    export(tmp_path / "run", 20, learner=False)
    assert slot.try_acquire()
    stop = threading.Event()
    threading.Timer(1.5, stop.set).start()
    try:
        assert run(tmp_path, [tmp_path / "run"], stand_in(), stop=stop) == 75
    finally:
        slot.release()
    assert len(log(tmp_path / "run")) == 1


def test_a_second_job_on_the_same_folder_is_refused(tmp_path):
    export(tmp_path / "run", 10)
    held = ew.FileLock(tmp_path / "run" / rs.LOCK)
    assert held.try_acquire()
    try:
        scorer = stand_in()
        assert run(tmp_path, [tmp_path / "run"], scorer) == 2
        assert not scorer.calls
    finally:
        held.release()
    assert run(tmp_path, [tmp_path / "run"], stand_in()) == 0


def test_a_killed_job_leaves_no_lock_behind(tmp_path):
    """SIGKILL (or a lost machine) gives no chance to clean up: the OS drops the lock with the process."""
    export(tmp_path / "run", 10)
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; sys.path.insert(0, sys.argv[1]); import eval_watcher as ew; "
         "from pathlib import Path; lock = ew.FileLock(Path(sys.argv[2])); assert lock.try_acquire(); "
         "print('held', flush=True); time.sleep(120)", str(HERE.parent), str(tmp_path / "run" / rs.LOCK)],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert run(tmp_path, [tmp_path / "run"], stand_in()) == 2
    finally:
        holder.kill()
        holder.wait()
    scorer = stand_in()
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0 and len(scorer.calls) == 2


def test_a_half_written_log_line_from_a_crash_is_skipped_at_restart(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    scorer = stand_in(fail=True)
    assert run(tmp_path, [tmp_path / "run"], scorer) == 1
    with (tmp_path / "run" / rs.LOG).open("a", encoding="utf-8") as stream:
        stream.write('{"step": 10, "role": "rollout", "sta')
    assert run(tmp_path, [tmp_path / "run"], scorer) == 1   # the second attempt, logged on a line of its own
    assert run(tmp_path, [tmp_path / "run"], scorer) == 1
    assert len(scorer.calls) == 2
    lines = (tmp_path / "run" / rs.LOG).read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["status"] for x in lines[2:]] == ["failed", "gave_up"]


def test_a_log_row_without_a_status_is_skipped_at_restart(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    scorer = stand_in(fail=True)
    assert run(tmp_path, [tmp_path / "run"], scorer) == 1
    first = json.loads((tmp_path / "run" / rs.LOG).read_text(encoding="utf-8").splitlines()[0])
    with (tmp_path / "run" / rs.LOG).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({k: first[k] for k in ("step", "role", "sha256")}) + "\n")
    assert run(tmp_path, [tmp_path / "run"], scorer) == 1   # no KeyError: the row is skipped, one attempt left
    assert len(scorer.calls) == 2


def score_doc(root, step, role):
    return json.loads((root / f"step_{step:06d}" / f"{role}.score.json").read_text(encoding="utf-8"))


def test_the_rule_defaults_to_production_reaches_minibench_and_is_logged(tmp_path):
    export(tmp_path / "run", 10)
    assert run(tmp_path, [tmp_path / "run"], stand_in()) == 0
    assert score_doc(tmp_path / "run", 10, "rollout")["rule"] == "production"
    assert {row["rule"] for row in log(tmp_path / "run")} == {"production"}
    lab_dir = export(tmp_path / "lab", 10)
    assert run(tmp_path, [tmp_path / "lab"], stand_in(), "--rule", "lab") == 0
    assert score_doc(tmp_path / "lab", 10, "rollout")["rule"] == "lab" and lab_dir.is_dir()


def test_a_file_scored_under_the_other_rule_is_scored_again_and_then_skipped(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    scorer = stand_in()
    assert run(tmp_path, [tmp_path / "run"], scorer, "--rule", "lab") == 0 and len(scorer.calls) == 1
    assert run(tmp_path, [tmp_path / "run"], scorer, "--rule", "lab") == 0 and len(scorer.calls) == 1   # same rule: done
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0 and len(scorer.calls) == 2                       # production: scored again
    assert score_doc(tmp_path / "run", 10, "rollout")["rule"] == "production"
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0 and len(scorer.calls) == 2


def test_a_score_file_without_a_rule_counts_as_lab(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    scorer = stand_in()
    run(tmp_path, [tmp_path / "run"], scorer, "--rule", "lab")
    path = tmp_path / "run" / "step_000010" / "rollout.score.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["rule"]
    path.write_text(json.dumps(doc), encoding="utf-8")   # a file from before minibench_lab.py had --rule
    run(tmp_path, [tmp_path / "run"], scorer, "--rule", "lab")
    assert len(scorer.calls) == 1
    run(tmp_path, [tmp_path / "run"], scorer)
    assert len(scorer.calls) == 2


def test_a_step_half_scored_on_lab_ends_on_one_rule_after_the_default_changes(tmp_path):
    from minibench_compare import compare
    export(tmp_path / "run", 10)
    assert run(tmp_path, [tmp_path / "run"], stand_in(), "--rule", "lab") == 0
    (tmp_path / "run" / "step_000010" / "rollout.score.json").unlink()   # the restart lost one file
    scorer = stand_in()
    assert run(tmp_path, [tmp_path / "run"], scorer) == 0                 # the job now runs on the production default
    assert sorted(call[2] for call in scorer.calls) == ["learner", "rollout"]   # the lab learner is scored again too
    learner, rollout = (score_doc(tmp_path / "run", 10, role) for role in ("learner", "rollout"))
    assert learner["rule"] == rollout["rule"] == "production"
    compare(learner, rollout)   # no "Comparison requires the same rule"



def test_the_batch_is_required(tmp_path, capsys):
    # TSAI's stage-value rule (6 Dec): no default batch here or in minibench_lab.py
    argv = args(tmp_path, [tmp_path / "run"])
    i = argv.index("--max-batch-tokens")
    with pytest.raises(SystemExit) as e:
        rs.parser().parse_args(argv[:i] + argv[i + 2:])
    assert e.value.code == 2 and "--max-batch-tokens" in capsys.readouterr().err


def test_the_batch_goes_to_minibench_as_given(tmp_path):
    export(tmp_path / "run", 10, learner=False)
    inner, seen = stand_in(), []

    def scorer(argv, log_path, timeout, stop):
        seen.append([str(x) for x in argv])
        return inner(argv, log_path, timeout, stop)

    assert run(tmp_path, [tmp_path / "run"], scorer, "--max-batch-tokens", "8192") == 0
    (argv,) = seen
    assert argv[argv.index("--max-batch-tokens") + 1] == "8192"
