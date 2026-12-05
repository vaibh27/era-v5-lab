"""Launcher and trainer-side start over a claim with no commit (D3): mainrun.sbatch with a fake sacct, then Team 05's
real claim_for_start on Team 07's real Checkpointer (checklist #819, C12; follows #826 and #956).

Nothing here needs CUDA, Slurm or S3. The launcher runs for real (bash, with fake srun, scontrol and sacct, through
run_mainrun from test_queue.py). The trainer is not started: the test takes the arguments the launcher would hand
to train_week2.py and, when they contain --checkpoint-at-start, runs what train_week2.py runs for that flag
(`claim_for_start(checkpointer)`, then the step-0 save) on a Checkpointer over a local-directory store. Every claim
is made by the real Checkpointer.claim(), which writes the job id from SLURM_JOB_ID into latest.json for
`job_queue.py claim-owner` to read. The launcher's job in run_mainrun is 42; the earlier attempt is job 7.
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.join(HERE, "..", "..")
sys.path[:0] = [TEAM]
# Appended, not prepended: Team 05's harness must not shadow Team 07's packages.
sys.path.extend([os.path.join(TEAM, "support", "simulation"),
                 os.path.join(TEAM, "..", "05-architecture", "harness")])
from ckpt.ckpt import Checkpointer, CheckpointError  # noqa: E402
from common.reasons import EXIT_FATAL  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, make_probe_fn  # noqa: E402
from week2.precommit import claim_for_start  # noqa: E402

import torch  # noqa: E402
from test_queue import fake_sacct, run_mainrun, trainer_args  # noqa: E402

RUN = "r1"                     # RUN_ID in run_mainrun


@pytest.fixture(autouse=True)
def attempt_env(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


def state():
    torch.manual_seed(1234)
    model = TinyLM(1234)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(1234, 8, 0, 1), make_probe_fn(1234)


def attempt(tmp_path, monkeypatch, job, name):
    """A Checkpointer for the run in the launcher's store, as the trainer of Slurm job `job` would open it."""
    monkeypatch.setenv("SLURM_JOB_ID", job)
    return Checkpointer(RUN, str(tmp_path / f"cache-{name}"), str(tmp_path / "store"))


def claim_by_job_7(tmp_path, monkeypatch):
    """The earlier attempt: job 7 claimed the run (epoch 1) and has not committed. Returns its live Checkpointer."""
    earlier = attempt(tmp_path, monkeypatch, "7", "job7")
    assert earlier.claim() == 1
    assert earlier.store.get_json("latest.json")["job"] == "7"
    return earlier


def snapshot(tmp_path):
    """Every file of the run in the store, as bytes."""
    root = tmp_path / "store" / RUN
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_ended_job_starts_over_commits_step_0_and_the_next_launch_resumes_without_sacct(tmp_path, monkeypatch):
    claim_by_job_7(tmp_path, monkeypatch)
    fake_sacct(tmp_path, "7|FAILED\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert args[-1] == "--checkpoint-at-start" and "--resume-committed" not in args
    assert "job 7 has ended (sacct state FAILED)" in process.stderr
    assert (tmp_path / "sacct.args").read_text() == "-j 7 -X -n -P -o JobID,State"

    # What train_week2.py does for --checkpoint-at-start (job 42 is the launcher's job).
    trainer = attempt(tmp_path, monkeypatch, "42", "job42")
    assert claim_for_start(trainer) == 2
    assert trainer.save(0, *state(), reason="start")
    assert trainer.wait() and not trainer.any_fenced()
    pointer = trainer.store.get_json("latest.json")
    assert (pointer["epoch"], pointer["step"], pointer["job"]) == (2, 0, "42")
    assert [c["step"] for c in trainer.commits()] == [0]
    assert trainer.store.exists(pointer["path"] + "/MANIFEST.json")

    # Next launch (job 43): the store now has a commit, so it resumes and never asks sacct.
    (tmp_path / "sacct.args").unlink()
    fake_sacct(tmp_path, "", 1, "sacct must not be asked when a commit exists")
    process, got = run_mainrun(tmp_path, env={"SLURM_JOB_ID": "43"})
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert "--resume-committed" in args and "--checkpoint-at-start" not in args
    assert not (tmp_path / "sacct.args").exists()


@pytest.mark.parametrize("sacct_rows, state_word", [
    ("7|RUNNING\n", "RUNNING"),
    ("7|PENDING\n", "PENDING"),
    ("7|FAILED\n7|REQUEUED\n", "REQUEUED"),       # the newest row decides: job 7 was requeued after it failed
])
def test_job_not_confirmed_ended_holds_and_never_reaches_the_trainer(tmp_path, monkeypatch, sacct_rows, state_word):
    earlier = claim_by_job_7(tmp_path, monkeypatch)
    before = snapshot(tmp_path)
    fake_sacct(tmp_path, sacct_rows)
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 78
    assert got["argv"] == []                                  # srun, and so the trainer, was never called
    assert f"job 7 is not confirmed ended (sacct state {state_word})" in process.stderr
    assert snapshot(tmp_path) == before and list(before) == ["latest.json"]
    assert earlier.store.get_json("latest.json")["epoch"] == 1


def test_commit_after_the_launcher_check_is_refused_by_the_trainer_and_the_next_launch_resumes(tmp_path, monkeypatch):
    earlier = claim_by_job_7(tmp_path, monkeypatch)
    fake_sacct(tmp_path, "7|FAILED\n")
    process, got = run_mainrun(tmp_path)                      # the launcher saw a claim with no commit
    assert process.returncode == 0, process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start"

    # Before the trainer starts, the earlier attempt (alive after all) commits step 0 under its own epoch.
    assert earlier.save(0, *state(), reason="start")
    assert earlier.wait()
    store = tmp_path / "store" / RUN
    latest_bytes, commits_bytes = (store / "latest.json").read_bytes(), (store / "commits.jsonl").read_bytes()

    trainer = attempt(tmp_path, monkeypatch, "42", "job42")
    with pytest.raises(CheckpointError, match="use --resume-committed"):
        claim_for_start(trainer)
    assert EXIT_FATAL == 78                                   # train_week2.py exits with this on CheckpointError
    assert trainer.epoch is None                              # it did not claim
    assert (store / "latest.json").read_bytes() == latest_bytes
    assert (store / "commits.jsonl").read_bytes() == commits_bytes

    # The held job is released (job 43): the launcher now sees the commit and resumes from it.
    (tmp_path / "sacct.args").unlink()
    fake_sacct(tmp_path, "", 1, "sacct must not be asked when a commit exists")
    process, got = run_mainrun(tmp_path, env={"SLURM_JOB_ID": "43"})
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert "--resume-committed" in args and "--checkpoint-at-start" not in args
    assert not (tmp_path / "sacct.args").exists()
