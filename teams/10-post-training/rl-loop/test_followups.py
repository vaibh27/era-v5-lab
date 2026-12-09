"""Reviewer follow-ups: (a) protocol mandatory in the resume identity, with the dictionary and encoder sha256; (b) the capability gate is an
ALLOW-list derived from the keys train.py reads; (c) train refuses a non-docker G10_STDIO_RUNNER like the report scripts do.
Run: python -m pytest teams/10-post-training/rl-loop/test_followups.py -q -p no:cacheprovider"""
from __future__ import annotations

import ast
import glob
import inspect
import re
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import capability_gate as cg  # noqa: E402
import tasks  # noqa: E402
import test_resume_identity as RI  # noqa: E402
import test_resume_state as R  # noqa: E402
import train  # noqa: E402

NAMED = [("w", torch.nn.Parameter(torch.zeros(2, 2)))]
SHA_A, SHA_B = "a" * 64, "b" * 64


# ---------------------------------------------------------------- (a)
def test_state_identity_cannot_be_built_without_a_protocol(tmp_path):
    cfg = R.base_cfg(tmp_path, 2)
    with pytest.raises(TypeError):
        train.state_identity(cfg, NAMED)
    for empty in (None, {}):
        with pytest.raises(ValueError, match="protocol"):
            train.state_identity(cfg, NAMED, protocol=empty)


def _ident(tmp_path, **model):
    return RI._identity(tmp_path, model_extra=model)


@pytest.mark.parametrize("key", ["dictionary_sha256", "encoder_sha256"])
def test_a_changed_dictionary_or_encoder_changes_the_identity_and_refuses_resume(tmp_path, key):
    a, b = _ident(tmp_path, **{key: SHA_A}), _ident(tmp_path, **{key: SHA_B})
    assert a != b and a["protocol"][key] == SHA_A and b["protocol"][key] == SHA_B
    state = tmp_path / "state"
    train.save_state(state, 1, {"identity": a, "step": 1})
    assert train.load_state(state, a)["step"] == 1
    with pytest.raises(RuntimeError, match="different run"):
        train.load_state(state, b)


@pytest.mark.parametrize("bad", ["abc", "G" * 64, 7])
def test_a_malformed_dictionary_or_encoder_sha_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="sha256"):
        _ident(tmp_path, dictionary_sha256=bad)


# ---------------------------------------------------------------- (b)
def _reads():
    """The config keys train.py reads, found from its source: train() and _train() read cfg['train'] as `t`; the task builders read `tcfg`; the toy task
    takes its constructor arguments straight from the task block."""
    tree = ast.parse((HERE / "train.py").read_text(encoding="utf-8"))

    def keys_of(fn, name):
        out = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == name \
                    and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
                out.add(n.slice.value)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop") \
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == name and n.args \
                    and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                out.add(n.args[0].value)
        return out
    fns = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    train_keys = keys_of(fns["train"], "t") | keys_of(fns["_train"], "t") | keys_of(fns["state_identity"], "t")   # state_identity names some keys itself
    task_keys = set()
    for name in ("build_task", "math_task", "stdio_task"):
        task_keys |= keys_of(fns[name], "tcfg")
    task_keys |= set(inspect.signature(tasks.ToyTask).parameters) | {"seed"}
    return train_keys, task_keys


def test_the_allow_lists_are_exactly_the_keys_train_py_reads():
    train_keys, task_keys = _reads()
    assert cg.ALLOWED["train"] == train_keys, (sorted(train_keys - cg.ALLOWED["train"]), sorted(cg.ALLOWED["train"] - train_keys))
    assert cg.ALLOWED["task"] == task_keys, (sorted(task_keys - cg.ALLOWED["task"]), sorted(cg.ALLOWED["task"] - task_keys))


def _config_files():
    return sorted(glob.glob(str(HERE / "config" / "*.yaml")) + glob.glob(str(HERE / "pilots" / "**" / "cfg*.yaml"), recursive=True))


@pytest.mark.parametrize("path", _config_files(), ids=lambda p: str(Path(p).relative_to(HERE)))
def test_every_key_of_every_shipped_config_still_passes(path):
    text = re.sub(r"@[A-Z_]+@", "PLACEHOLDER", Path(path).read_text(encoding="utf-8"))
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict) or "train" not in cfg:
        pytest.skip("not a trainer config")
    assert cg.check_capabilities(cfg) == "single_turn_sync"


@pytest.mark.parametrize("section,key", [("train", "multi_turn_v2"), ("train", "agentic_loop"), ("train", "episode_ledger"),
                                         ("train", "turn_budget"), ("task", "tool_environment"), ("task", "n_turns"),
                                         ("train", "asynchronous")])
def test_an_unknown_key_is_refused_even_when_nothing_denies_it_by_name(tmp_path, section, key):
    cfg = R.base_cfg(tmp_path, 2)
    cfg[section][key] = True
    with pytest.raises(ValueError, match="single-turn synchronous") as e:
        train.train(cfg)
    assert key in str(e.value)


def test_a_one_turn_setting_is_no_longer_special(tmp_path):
    cfg = R.base_cfg(tmp_path, 2)
    cfg["train"]["max_turns"] = 1                    # not read by the trainer: unknown, so refused
    with pytest.raises(cg.CapabilityError, match="max_turns"):
        cg.check_capabilities(cfg)


# ---------------------------------------------------------------- (c)
@pytest.fixture
def fixture_task(tmp_path):
    import json
    rec = {"id": "fx-1", "kind": "stdio", "statement": "fixture", "time_limit_s": 1, "tests": [{"input": "1\n", "output": "1\n"}]}
    (tmp_path / "t.jsonl").write_text(json.dumps(rec) + "\n")
    (tmp_path / "tr.txt").write_text("fx-1\n")
    (tmp_path / "ho.txt").write_text("")
    return {"kind": "stdio", "tasks": str(tmp_path / "t.jsonl"), "train_ids": str(tmp_path / "tr.txt"), "heldout_ids": str(tmp_path / "ho.txt")}


class _Tok:
    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        return [1, 2, 3]

    def decode(self, ids, skip_special_tokens=True):
        return ""


@pytest.mark.parametrize("runner", ["local", "local_unisolated", "anything"])
def test_a_non_docker_runner_is_refused_in_stdio_task(monkeypatch, fixture_task, runner):
    monkeypatch.setenv("G10_STDIO_RUNNER", runner)
    with pytest.raises(SystemExit, match="refusing: code must be checked in Docker"):
        train.stdio_task(fixture_task, _Tok())


def test_a_non_docker_runner_is_refused_by_a_real_run_before_it_loads_anything(monkeypatch, tmp_path, fixture_task):
    monkeypatch.setenv("G10_STDIO_RUNNER", "local")
    cfg = R.base_cfg(tmp_path / "run", 2)
    cfg["task"] = fixture_task
    with pytest.raises(SystemExit, match="refusing: code must be checked in Docker"):
        train.train(cfg)
    assert not (tmp_path / "run" / "metrics.jsonl").exists()


def test_the_escape_for_trusted_test_programs_is_off_by_default():
    assert train.ALLOW_UNISOLATED_RUNNER_FOR_TESTS is False
