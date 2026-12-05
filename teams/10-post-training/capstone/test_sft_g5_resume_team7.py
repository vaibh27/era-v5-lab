"""`sft_g5.py --save-every` with `--team7-ckpt-remote`: the resume state goes through Team 7's Checkpointer.

The same tiny CPU model and stand-in adapter result as test_sft_g5_resume.py, with Team 7's real Checkpointer writing to a
directory store. A run stopped mid-way and started again must match an unbroken run in every loss and in the saved model's
sha256, and Team 7's own checks (strict keys, state digest, probe loss, next batch, environment) must pass on the way.
It also covers what the trainer refuses: a state that was loaded but not applied, a second process, a skip, a lost
save at the time cap, and a changed frozen router or tokenizer.
The `real_standin` test kills the trainer's command line with SIGKILL on a G10 stand-in run folder (G10_STANDIN_ADAPTER),
on the CPU and, when there is one, on a GPU.
Mechanics only.

    python -m pytest capstone/test_sft_g5_resume_team7.py -q
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("torch.distributed.checkpoint")
import test_sft_g5_resume as local  # noqa: E402
from test_sft_g5_resume import _argv, _die_in_update, _losses, _run, _same_saved_model, _with_dropout  # noqa: E402
from test_sft_router_freeze import _py, _standin_args, needs_standin  # noqa: E402
import sft_g5  # noqa: E402
import team5_adapter as ta  # noqa: E402

_parametrize = pytest.mark.parametrize
deterministic, standin = local.deterministic, local.standin  # the same fixtures
MUON = ["--optimizer", "hybrid_muon", "--muon-lr", "0.01"]
METHODS = [("full", []), ("full", MUON), ("lora", []), ("dt", []), ("dt", MUON),
           ("dt", MUON + ["--grad-checkpointing"]), ("markers", ["--marker-rows"])]
IDS = ["full", "full-muon", "lora", "dt", "dt-muon", "dt-recompute", "markers"]


def _t7(d: Path, out: str, every: int = 2, check_env: bool = False) -> list:
    # these tests run without an image digest, so they opt out of the refusal (TSAI on #1151) unless check_env is set
    return ["--save-every", str(every), "--team7-ckpt-remote", str(d / f"store-{out}"),
            *([] if check_env else ["--team7-allow-unchecked-env"])]


def _store(d: Path, out: str) -> Path:
    return d / f"store-{out}" / f"{out}.resume"


def _wait_committed(d: Path, out: str, step: int, seconds: float = 60.0) -> None:
    """Team 7 commits in a background thread, which outlives a simulated crash: wait for it before starting again."""
    latest = _store(d, out) / "latest.json"
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if latest.exists() and json.loads(latest.read_text()).get("step") == step:
            for t in threading.enumerate():
                if t is not threading.current_thread() and t.daemon and "_upload_and_commit" in t.name:
                    t.join(seconds)
            return
        time.sleep(0.05)
    raise AssertionError(f"step {step} of {out} was not committed")


def _crash(d: Path, monkeypatch, out: str, method: str, *extra: str, update: int = 6, committed: int = 4,
           device: str = "cpu") -> None:
    restore = _die_in_update(monkeypatch, update)
    with pytest.raises(KeyboardInterrupt):
        _run(d, out, method, *extra, *_t7(d, out), device=device)
    restore()
    _wait_committed(d, out, committed)


def _resume_equals_whole(d: Path, monkeypatch, method: str, extra: list, device: str = "cpu") -> dict:
    whole = _run(d, "whole", method, *extra, *_t7(d, "whole"), device=device)
    _crash(d, monkeypatch, "crashed", method, *extra, device=device)
    done = _run(d, "crashed", method, *extra, *_t7(d, "crashed"), device=device)
    assert done["resumed_from_step"] == 4 and "resumed_from_step" not in whole
    assert _losses(done) == _losses(whole) and len(done["log"]) == 7
    assert _same_saved_model(d, "whole", "crashed") and done["reload_parity"]["pass"]
    assert done["optimizer"]["optim_steps"] == whole["optimizer"]["optim_steps"] == 7
    assert whole["team7_resume"]["saved_steps"] == [2, 4, 6] and done["team7_resume"]["saved_steps"] == [6]
    assert not (d / "crashed" / "train_state.pt").exists() and not (d / "whole" / "train_state.pt").exists()
    return done


@_parametrize("method,extra", METHODS, ids=IDS)
def test_crash_and_resume_through_team7_equals_uninterrupted(standin, monkeypatch, method, extra):
    done = _resume_equals_whole(standin, monkeypatch, method, extra)
    if method == "dt":
        whole = json.loads((standin / "whole" / "sft_report.json").read_text())
        assert done["method"]["deletion_final"] == whole["method"]["deletion_final"]
        assert (standin / "crashed" / "dt_keep_masks.bin").read_bytes() == (standin / "whole" / "dt_keep_masks.bin").read_bytes()


@_parametrize("method,extra", METHODS, ids=IDS)
def test_saving_through_team7_leaves_the_training_unchanged(standin, monkeypatch, method, extra):
    """A save only reads the model, the optimizer and the generators: a run that saves after every update has the losses
    and the saved model of a run that never saves."""
    _with_dropout(monkeypatch)
    never = _run(standin, "never", method, *extra)
    saving = _run(standin, "saving", method, *extra, *_t7(standin, "saving", 1))
    assert saving["team7_resume"]["saved_steps"] == [1, 2, 3, 4, 5, 6]
    assert _losses(saving) == _losses(never) and _same_saved_model(standin, "never", "saving")


@_parametrize("method", ["full", "lora", "dt"])
def test_crash_and_resume_through_team7_with_dropout(standin, monkeypatch, method):
    """Every update draws from torch's generator, which Team 7 restores; its probe runs in eval mode and draws nothing."""
    _with_dropout(monkeypatch)
    _resume_equals_whole(standin, monkeypatch, method, [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@_parametrize("method,extra", [("full", []), ("full", MUON), ("lora", []), ("dt", [])],
              ids=["full", "full-muon", "lora", "dt"])
def test_crash_and_resume_through_team7_with_dropout_on_cuda(standin, monkeypatch, method, extra):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _with_dropout(monkeypatch)
    _resume_equals_whole(standin, monkeypatch, method, extra, device="cuda")


def test_a_damaged_newest_commit_falls_back_to_the_one_before(standin, monkeypatch):
    whole = _run(standin, "whole", "full", *_t7(standin, "whole"))
    _crash(standin, monkeypatch, "a", "full")
    newest = _store(standin, "a") / json.loads((_store(standin, "a") / "latest.json").read_text())["path"]
    data = sorted(newest.glob("__0_*"))[0]
    raw = bytearray(data.read_bytes())
    raw[len(raw) // 2] ^= 1
    data.write_bytes(bytes(raw))
    done = _run(standin, "a", "full", *_t7(standin, "a"))
    assert done["resumed_from_step"] == 2
    assert _losses(done) == _losses(whole) and _same_saved_model(standin, "whole", "a")


@_parametrize("change", ["lr", "train_rows", "base_model"])
def test_a_commit_from_a_different_run_is_refused_with_exit_78(standin, monkeypatch, capsys, change):
    _crash(standin, monkeypatch, "a", "full", update=4, committed=2)
    commits = (_store(standin, "a") / "commits.jsonl").read_bytes()
    lr = "1e-2"
    if change == "lr":
        lr = "2e-2"
    elif change == "train_rows":
        p = standin / "train.jsonl"
        p.write_text("".join(p.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    else:
        real = ta.build

        def other(config, device="cpu"):
            result = real(config, device)
            with torch.no_grad():
                result.require_bundle().model.blocks[0].attn.q.weight.add_(1e-3)
            return result

        monkeypatch.setattr(ta, "build", other)
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"), lr=lr)
    assert stop.value.code == 78
    assert "belongs to a different run" in capsys.readouterr().err
    assert (_store(standin, "a") / "commits.jsonl").read_bytes() == commits
    assert not (standin / "a" / "sft_report.json").exists()


def test_a_run_stopped_by_the_time_cap_commits_and_continues(standin):
    whole = _run(standin, "whole", "full", *_t7(standin, "whole", 5))
    first = _run(standin, "capped", "full", *_t7(standin, "capped", 5), "--max-train-seconds", "1e-9")
    assert first["stopped_early"]["after_step"] == 1 and first["team7_resume"]["saved_steps"] == [1]
    done = _run(standin, "capped", "full", *_t7(standin, "capped", 5))
    assert done["resumed_from_step"] == 1 and "stopped_early" not in done
    assert _losses(done) == _losses(whole) and _same_saved_model(standin, "whole", "capped")


def test_the_same_command_after_a_finished_run_repeats_its_tail(standin):
    """Commits stay in the store (retention is Team 7's job), so a second start continues from the last periodic one."""
    first = _run(standin, "a", "lora", *_t7(standin, "a"))
    sha = first["reload_parity"]["state_sha256"]
    again = _run(standin, "a", "lora", *_t7(standin, "a"))
    assert again["resumed_from_step"] == 6 and _losses(again) == _losses(first)
    assert again["reload_parity"]["state_sha256"] == sha


@_parametrize("failing,fenced,code", [(1, False, 75), (1, True, 78), (3, False, 75)],
              ids=["first-retry", "first-fenced", "last-retry"])
def test_a_commit_that_fails_stops_the_run(standin, monkeypatch, capsys, failing, fenced, code):
    """Of the commits after updates 2, 4 and 6, one fails: the next save, or the end of training, must stop the run."""
    t7 = sft_g5._load_team7_ckpt()
    real, calls = t7.Checkpointer._upload_and_commit, []

    def commit(self, *args, **kwargs):
        calls.append(None)
        if len(calls) != failing:
            return real(self, *args, **kwargs)
        self._saved_step = args[0]    # the real method records the step first; wait() judges the newest save (#1187)
        self._ok, self.fenced = False, fenced

    monkeypatch.setattr(sft_g5, "_load_team7_ckpt", lambda: t7)
    monkeypatch.setattr(t7.Checkpointer, "_upload_and_commit", commit)
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == code
    assert "commit failed" in capsys.readouterr().err
    assert not (standin / "a" / "sft_report.json").exists()


@_parametrize("idle,extra", [("expert", MUON), ("spare", [])], ids=["muon-idle-expert", "adamw-no-gradient"])
def test_a_never_updated_parameter_resumes_or_is_refused_before_the_first_commit(standin, monkeypatch, capsys, idle,
                                                                                 extra):
    """An expert that sees no tokens has no Muon state, and a parameter that never gets a gradient has no AdamW state.
    A torch that cannot load such a state must say so at the first save, not after a crash."""
    if idle == "expert":
        real = ta.build

        def build(config, device="cpu"):
            result = real(config, device)
            result.require_bundle().model.blocks[0].moe.experts[1].gate.weight.register_hook(torch.zeros_like)
            return result

        monkeypatch.setattr(ta, "build", build)
    else:
        init = local.LanguageModel.__init__

        def with_spare(self, *args, **kwargs):  # in every model, the reloaded one too
            init(self, *args, **kwargs)
            self.blocks[0].register_parameter("spare", torch.nn.Parameter(torch.ones(3, 3)))

        monkeypatch.setattr(local.LanguageModel, "__init__", with_spare)
    if sft_g5._torch_reads_absent_optim_state():
        _resume_equals_whole(standin, monkeypatch, "full", extra)
        assert any(json.loads(p.read_text())["optim_state_absent"] for p in
                   _store(standin, "whole").glob("main/*/MANIFEST.json"))
    else:
        with pytest.raises(SystemExit) as stop:
            _run(standin, "a", "full", *extra, *_t7(standin, "a"))
        assert stop.value.code == 78
        assert "never updated" in capsys.readouterr().err
        assert not (_store(standin, "a") / "commits.jsonl").exists()


def test_when_every_commit_is_damaged_the_run_is_refused_not_restarted(standin, monkeypatch, capsys):
    monkeypatch.delenv("V5_EVENTS_DIR", raising=False)
    _crash(standin, monkeypatch, "a", "full", update=4, committed=2)
    for data in _store(standin, "a").glob("main/*/__0_*"):
        raw = bytearray(data.read_bytes())
        raw[len(raw) // 2] ^= 1
        data.write_bytes(bytes(raw))
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == 78
    err = capsys.readouterr().err
    assert "no usable checkpoint" in err and "V5_EVENTS_DIR" in err
    assert not (standin / "a" / "sft_report.json").exists()


def test_a_local_state_file_is_not_silently_ignored(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "a", "full", "--save-every", "2")
    restore()
    kept = (standin / "a" / "train_state.pt").read_bytes()
    with pytest.raises(SystemExit, match="without --team7-ckpt-remote"):
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert (standin / "a" / "train_state.pt").read_bytes() == kept


def _change(key: str, st: dict) -> dict:
    """The saved state with one item wrong or missing, as a loader that does not apply it would leave the trainer."""
    if key == "dt_steps":
        return {**st, key: [0, *st[key][1:]]}  # one mask's position only
    if key in ("optim_seconds", "optim_steps"):
        return {**st, key: 0}
    if key == "rng":
        return {**st, key: random.Random(0).getstate()}  # the next batch is still the same rows
    if key in ("order", "log"):
        return {**st, key: st[key][:-1]}
    return {k: v for k, v in st.items() if k != key}


@_parametrize("key", ["dt_steps", "optim_seconds", "optim_steps", "rng", "order", "log", "writeback_step1"])
def test_a_trainer_state_that_was_not_applied_is_refused_with_exit_78(standin, monkeypatch, capsys, key):
    """The files verify and only the application is wrong: Team 7's next-batch comparison must catch it."""
    method = "full" if key == "writeback_step1" else "dt"
    _crash(standin, monkeypatch, "a", method, update=4, committed=2)
    commits = (_store(standin, "a") / "commits.jsonl").read_bytes()
    real = sft_g5._Team7Resume.__init__

    def init(self, *args, **kwargs):
        real(self, *args, **kwargs)
        apply = self.apply
        self.apply = lambda st: apply(_change(key, st))

    monkeypatch.setattr(sft_g5._Team7Resume, "__init__", init)
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", method, *_t7(standin, "a"))
    assert stop.value.code == 78
    assert "no usable checkpoint" in capsys.readouterr().err
    assert (_store(standin, "a") / "commits.jsonl").read_bytes() == commits
    assert not (standin / "a" / "sft_report.json").exists()


def test_the_next_batch_id_names_the_rows_the_trainer_takes_next(standin, monkeypatch):
    """At every save, and after a restore, the id's hash is of exactly the rows of the next update."""
    last, used, ids = [], [], []
    plan, lr_at, next_id = sft_g5.bench.plan_microbatches, sft_g5.bench.lr_at, sft_g5._Team7Resume.next_batch_id

    def planning(rows, *args, **kwargs):
        last[:] = [rows]
        return plan(rows, *args, **kwargs)

    def update(step, args):  # asked once per update, after its rows were planned
        used.append((step, hashlib.sha256(json.dumps(last[0], sort_keys=True).encode()).hexdigest()))
        return lr_at(step, args)

    def naming(self):
        ids.append(next_id(self))
        return ids[-1]

    monkeypatch.setattr(sft_g5.bench, "plan_microbatches", planning)
    monkeypatch.setattr(sft_g5.bench, "lr_at", update)
    monkeypatch.setattr(sft_g5._Team7Resume, "next_batch_id", naming)
    _run(standin, "a", "full", *_t7(standin, "a", 1))
    rows = dict(used)
    saved = {i["position"]: i["sha256"] for i in ids}
    assert sorted(saved) == [1, 2, 3, 4, 5, 6]
    assert saved == {step: rows[step] for step in saved}  # position k names the rows of update k + 1
    assert len(set(saved.values())) == 6  # a different id after every batch
    used.clear()
    ids.clear()
    done = _run(standin, "a", "full", *_t7(standin, "a", 7))  # restores step 6 and saves nothing new
    assert done["resumed_from_step"] == 6 and [i["position"] for i in ids] == [6]
    assert used == [(6, ids[0]["sha256"])]


@_parametrize("source", ["WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "torch.distributed"])
def test_more_than_one_process_is_refused_before_anything_is_written(standin, monkeypatch, capsys, source):
    if source == "torch.distributed":
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **kw: 2)
    else:
        monkeypatch.setenv(source, "2")
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == 78
    assert "one process only" in capsys.readouterr().err
    assert not (standin / "a").exists() and not (standin / "store-a").exists()


def test_a_restore_with_a_skip_is_refused_by_name(standin, monkeypatch, capsys):
    _crash(standin, monkeypatch, "a", "full", update=4, committed=2)
    t7 = sft_g5._load_team7_ckpt()
    real = t7.Checkpointer.restore
    monkeypatch.setattr(t7.Checkpointer, "restore", lambda self, *a, **kw: real(self, *a, **kw, skip=1))
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == 78
    assert "skip is not supported" in capsys.readouterr().err
    with pytest.raises(t7.CheckpointError, match="skip is not supported"):
        sft_g5._SftLoaderState(step=1, rows_seen=3).add_skip(1)


def _skip_saves(monkeypatch, reason: str) -> None:
    """Team 7 returns False, without writing, when the local disk is short."""
    t7 = sft_g5._load_team7_ckpt()
    real = t7.Checkpointer.save

    def save(self, *args, **kwargs):
        return False if kwargs["reason"] == reason else real(self, *args, **kwargs)

    monkeypatch.setattr(t7.Checkpointer, "save", save)


def test_a_skipped_save_at_the_time_cap_stops_with_exit_78(standin, monkeypatch, capsys):
    _skip_saves(monkeypatch, "time_cap")
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a", 5), "--max-train-seconds", "1e-9")
    assert stop.value.code == 78
    assert "skipped the save at the time cap" in capsys.readouterr().err
    assert not (standin / "a" / "sft_report.json").exists()


def test_a_skipped_interval_save_lets_training_go_on(standin, monkeypatch, capsys):
    _skip_saves(monkeypatch, "interval")
    done = _run(standin, "a", "full", *_t7(standin, "a"))
    assert len(done["log"]) == 7 and done["team7_resume"]["saved_steps"] == []
    assert capsys.readouterr().out.count("team7_save_skipped") == 3


def _ten_seconds_per_update(monkeypatch) -> None:
    clock = [0.0]
    real = sft_g5.bench.lr_at

    def lr_at(step, args):
        clock[0] += 10.0
        return real(step, args)

    monkeypatch.setattr(sft_g5.bench, "lr_at", lr_at)
    monkeypatch.setattr(sft_g5, "time", types.SimpleNamespace(perf_counter=lambda: clock[0]))


def test_capped_sessions_exit_75_until_the_run_is_finished(standin, monkeypatch):
    """The command Team 7's supervisor restarts: each session has the whole cap, and only the last one exits 0."""
    whole = _run(standin, "whole", "full", *_t7(standin, "whole", 5))
    _ten_seconds_per_update(monkeypatch)
    argv = _argv(standin, "capped", "full", *_t7(standin, "capped", 5), "--max-train-seconds", "15")
    seen = []
    for _ in range(4):
        code = sft_g5.main(argv)
        rep = json.loads((standin / "capped" / "sft_report.json").read_text())
        seen.append((code, len(rep["log"])))
    assert seen == [(75, 2), (75, 4), (75, 6), (0, 7)]  # two updates in every session
    assert "stopped_early" not in rep and rep["train_seconds"] == 70  # the report still counts every session
    assert _losses(rep) == _losses(whole) and _same_saved_model(standin, "whole", "capped")


@_parametrize("extra", [[], ["--save-every", "5"]], ids=["no-save", "local-save"])
def test_without_team7_a_capped_run_exits_0_and_counts_earlier_sessions(standin, monkeypatch, extra):
    _ten_seconds_per_update(monkeypatch)
    argv = _argv(standin, "a", "full", *extra, "--max-train-seconds", "15")
    assert sft_g5.main(argv) == 0
    assert len(json.loads((standin / "a" / "sft_report.json").read_text())["log"]) == 2
    if extra:  # the resumed run is over the cap after one more update
        assert sft_g5.main(argv) == 0
        assert len(json.loads((standin / "a" / "sft_report.json").read_text())["log"]) == 3


def test_a_one_token_probe_row_is_refused(standin, capsys):
    p = standin / "train.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first.update(input_ids=first["input_ids"][:1], loss_mask=[0])
    p.write_text("".join(x + "\n" for x in [json.dumps(first), *lines[1:]]), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == 78
    assert "fewer than 2 tokens" in capsys.readouterr().err
    assert not (standin / "store-a").exists()


def _checkpointers(monkeypatch) -> list:
    """The arguments of every Checkpointer the trainer builds."""
    t7 = sft_g5._load_team7_ckpt()
    real, seen = t7.Checkpointer.__init__, []

    def init(self, *args, **kwargs):
        seen.append(kwargs)
        real(self, *args, **kwargs)

    monkeypatch.setattr(t7.Checkpointer, "__init__", init)
    return seen


def test_the_resume_commits_cover_the_code_that_changes_the_numbers(standin, monkeypatch):
    seen = _checkpointers(monkeypatch)
    _run(standin, "a", "full", *_t7(standin, "a"))
    resume = next(k for k in seen if k["run_id"] == "a.resume")
    names = {Path(p).relative_to(local.TEAMS).as_posix() for p in resume["code_paths"]}
    team10 = "10-post-training/"
    week2 = "05-architecture/harness/week2/"
    assert {team10 + x for x in ("capstone/sft_g5.py", "capstone/hybrid_optim.py", "rl-loop/router.py",
                                 "rl-loop/team5_adapter.py")} <= names
    assert {week2 + x for x in ("model.py", "config.py", "kas_v2.py", "kas_terms.py", "unigram.py")} <= names


@_parametrize("method", ["full", "lora"])
def test_a_router_weight_changed_during_training_is_refused_at_the_next_save(standin, monkeypatch, capsys, method):
    import router  # rl-loop/router.py

    seen = _checkpointers(monkeypatch)
    models, build, real = [], ta.build, sft_g5.bench.lr_at

    def keeping(config, device="cpu"):
        result = build(config, device)
        models.append(result.require_bundle().model)
        return result

    def lr_at(step, args):
        if step == 2:  # between the saves after updates 2 and 4
            with torch.no_grad():
                router.router_params(models[0])[0][1].add_(1e-3)
        return real(step, args)

    monkeypatch.setattr(ta, "build", keeping)
    monkeypatch.setattr(sft_g5.bench, "lr_at", lr_at)
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", method, *_t7(standin, "a"))
    assert stop.value.code == 78
    assert "frozen tensors changed" in capsys.readouterr().err
    assert seen[0]["frozen_keys"] and json.loads((_store(standin, "a") / "latest.json").read_text())["step"] == 2


def test_a_trained_router_is_not_declared_frozen(standin, monkeypatch):
    seen = _checkpointers(monkeypatch)
    _run(standin, "a", "full", "--train-router", *_t7(standin, "a"))
    assert seen[0]["frozen_keys"] == ()


def _with_tokenizer_manifest(monkeypatch) -> list:
    """Give the stand-in adapter result the manifest entry of a real one; the list holds the tokenizer's sha256."""
    build, sha = ta.build, ["a" * 64]

    def with_manifest(config, device="cpu"):
        result = build(config, device)
        result.require_bundle().manifest = {"tokenizer": {"sha256": sha[0]}}
        return result

    monkeypatch.setattr(ta, "build", with_manifest)
    return sha


def test_the_tokenizer_of_the_adapter_is_checked_on_restore(standin, monkeypatch, capsys):
    monkeypatch.delenv("TOKENIZER_SHA", raising=False)
    monkeypatch.delenv("IMAGE_DIGEST", raising=False)
    sha = _with_tokenizer_manifest(monkeypatch)
    _crash(standin, monkeypatch, "a", "full", update=4, committed=2)
    manifest = next(_store(standin, "a").glob("main/*/MANIFEST.json"))
    assert json.loads(manifest.read_text())["env"]["tokenizer_sha"] == sha[0]
    assert "TOKENIZER_SHA" not in os.environ  # the caller's environment is left as it was
    assert "IMAGE_DIGEST unset" in capsys.readouterr().err
    sha[0] = "b" * 64
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == 78 and "TOKENIZER_SHA" not in os.environ
    sha[0] = "a" * 64
    done = _run(standin, "a", "full", *_t7(standin, "a"))
    assert done["resumed_from_step"] == 2 and done["team7_resume"]["unchecked_env"] == ["IMAGE_DIGEST"]


def test_an_unset_image_digest_or_tokenizer_sha_is_refused_before_anything_is_committed(standin, monkeypatch):
    # TSAI on #1151: unset, Team 7's restore compares "unknown" with "unknown", so a resume could cross images or
    # tokenizers unseen. Without the test flag the run must stop with 78 and commit nothing.
    for unset in ("IMAGE_DIGEST", "TOKENIZER_SHA"):
        monkeypatch.setenv("TOKENIZER_SHA", "c" * 64)
        monkeypatch.setenv("IMAGE_DIGEST", "sha256:" + "d" * 64)
        monkeypatch.delenv(unset)
        with pytest.raises(SystemExit) as stop:
            _run(standin, f"no-{unset}", "full", *_t7(standin, f"no-{unset}", check_env=True))
        assert stop.value.code == 78, unset
        assert not list(_store(standin, f"no-{unset}").glob("**/MANIFEST.json")), unset
    monkeypatch.setenv("TOKENIZER_SHA", "c" * 64)
    monkeypatch.setenv("IMAGE_DIGEST", "sha256:" + "d" * 64)
    done = _run(standin, "both-set", "full", *_t7(standin, "both-set", check_env=True))
    assert done["team7_resume"]["unchecked_env"] == []


def test_a_tokenizer_sha_set_by_the_caller_is_kept(standin, monkeypatch):
    _with_tokenizer_manifest(monkeypatch)
    monkeypatch.setenv("TOKENIZER_SHA", "c" * 64)
    monkeypatch.setenv("IMAGE_DIGEST", "sha256:" + "d" * 64)
    done = _run(standin, "a", "full", *_t7(standin, "a"))
    env = json.loads(next(_store(standin, "a").glob("main/*/MANIFEST.json")).read_text())["env"]
    assert env["tokenizer_sha"] == "c" * 64 == os.environ["TOKENIZER_SHA"]
    assert done["team7_resume"]["unchecked_env"] == []


# sft_g5's command line with deterministic algorithms (two CUDA runs are bit-equal only with them). With
# G10_KILL_IN_UPDATE set it is killed with SIGKILL at the start of that update, once G10_WAIT_FOR (a latest.json) names
# update 2
_TRAINER = r"""
import json, os, signal, sys, time
sys.path.insert(0, "capstone")
import torch
import sft_g5
torch.use_deterministic_algorithms(True)
real, calls = sft_g5.bench.lr_at, []
def lr_at(step, args):
    calls.append(step)
    if len(calls) == int(os.environ.get("G10_KILL_IN_UPDATE", "0")):
        path = os.environ["G10_WAIT_FOR"]
        for _ in range(1200):
            if os.path.exists(path) and json.load(open(path)).get("step") == 2:
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(0.05)
        raise SystemExit("update 2 was never committed")
    return real(step, args)
sft_g5.bench.lr_at = lr_at
sys.exit(sft_g5.main(sys.argv[1:]))
"""


@needs_standin
@_parametrize("method", [
    ["--method", "full"],
    ["--method", "full", "--optimizer", "hybrid_muon"],
    ["--method", "lora", "--marker-rows", "--wd", "0"],
    ["--method", "dt", "--dt-targets", "g5_gate", "--dt-calib-rows", "3", "--optimizer", "hybrid_muon",
     "--grad-checkpointing"],
    ["--method", "markers", "--marker-rows", "--wd", "0", "--marker-lr", "1e-2"],
], ids=["full", "full-muon", "lora-markers", "dt-muon-recompute", "markers"])
@_parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                              reason="needs a CUDA GPU"))])
def test_real_standin_killed_and_resumed_through_team7_equals_unbroken(tmp_path, monkeypatch, device, method):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # same-seed CPU runs are then bit-equal
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.delenv("G10_KILL_IN_UPDATE", raising=False)
    common = _standin_args(tmp_path) + ["--steps", "5", "--device", device, *method]
    trainer = ["-c", _TRAINER, *common[1:]]
    whole = _py(trainer + [*_t7(tmp_path, "whole"), "--out", str(tmp_path / "whole")], tmp_path)
    if whole.returncode == 78 and "never updated" in whole.stderr and not sft_g5._torch_reads_absent_optim_state():
        pytest.skip(whole.stderr.strip().splitlines()[-1])
    assert whole.returncode == 0, whole.stderr[-3000:]
    cut = trainer + [*_t7(tmp_path, "cut"), "--out", str(tmp_path / "cut")]
    latest = _store(tmp_path, "cut") / "latest.json"
    monkeypatch.setenv("G10_KILL_IN_UPDATE", "4")
    monkeypatch.setenv("G10_WAIT_FOR", str(latest))
    killed = _py(cut, tmp_path)
    assert killed.returncode == -9, (killed.returncode, killed.stderr[-3000:])
    monkeypatch.delenv("G10_KILL_IN_UPDATE")
    assert not (tmp_path / "cut" / "sft_report.json").exists() and not (tmp_path / "cut" / "model.safetensors").exists()
    assert json.loads(latest.read_text())["step"] == 2
    again = _py(cut, tmp_path)
    assert again.returncode == 0, again.stderr[-3000:]
    whole, done = (json.loads((tmp_path / x / "sft_report.json").read_text()) for x in ("whole", "cut"))
    assert done["resumed_from_step"] == 2 and "resumed_from_step" not in whole
    assert whole["args"]["device"] == done["args"]["device"] == device
    assert _losses(done) == _losses(whole) and len(done["log"]) == 5
    assert _same_saved_model(tmp_path, "whole", "cut")
    for rep in (whole, done):
        assert rep["reload_parity"]["pass"] and rep["router_weights"]["pass"] and rep["router_bias_unchanged"]["pass"]
    assert done["optimizer"]["optim_steps"] == 5
    assert done.get("writeback_step1") == whole.get("writeback_step1")
    assert done.get("frozen_weights_unchanged") == whole.get("frozen_weights_unchanged")
    if "dt" in method:
        assert done["method"]["deletion_final"] == whole["method"]["deletion_final"]


def test_a_failed_load_is_not_cached(tmp_path, monkeypatch):
    # The whole-suite run of 1 Dec: one failed import of Team 7's module left a half-loaded `g10_team7_ckpt` in
    # sys.modules, and every later test got it without `Checkpointer`. A failure must not be cached.
    import sys  # noqa: PLC0415

    bad = tmp_path / "bad.py"
    bad.write_text("import a_module_that_does_not_exist_g10\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "g10_bad_load_probe", raising=False)
    with pytest.raises(ModuleNotFoundError):
        sft_g5._load("g10_bad_load_probe", bad)
    assert "g10_bad_load_probe" not in sys.modules
    good = tmp_path / "good.py"
    good.write_text("X = 1\n", encoding="utf-8")
    assert sft_g5._load("g10_bad_load_probe", good).X == 1
    monkeypatch.delitem(sys.modules, "g10_bad_load_probe", raising=False)
