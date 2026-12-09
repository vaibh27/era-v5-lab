"""PT-015: infrastructure failure is never scored as a model wrong answer on the real stdio verifier path, with the default config.
Run: python -m pytest teams/10-post-training/rl-loop/test_verifier_path.py -q -p no:cacheprovider"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train  # noqa: E402

GOOD = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
WRONG = GOOD.replace("a + b", "a - b")
LOOP = "```python\nwhile True:\n    pass\n```"
NO_CODE = "I think the answer is three."


class Tok:
    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        return [ord(ch) % 50 for ch in msgs[0]["content"]]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("G10_STDIO_RUNNER", "local_unisolated")  # trusted fixture programs
    monkeypatch.setattr(train, "ALLOW_UNISOLATED_RUNNER_FOR_TESTS", True)  # trusted fixture programs only
    rec = {"id": "fx-1", "kind": "stdio", "statement": "fixture: add two numbers", "time_limit_s": 1,
           "tests": [{"input": "1 2\n", "output": "3\n"}, {"input": "5 7\n", "output": "12\n"}]}
    (tmp_path / "t.jsonl").write_text(json.dumps(rec) + "\n")
    (tmp_path / "tr.txt").write_text("fx-1\n")
    (tmp_path / "ho.txt").write_text("")
    return {"tasks": str(tmp_path / "t.jsonl"), "train_ids": str(tmp_path / "tr.txt"), "heldout_ids": str(tmp_path / "ho.txt")}


def _reward(task, text):
    return task.reward(task.train[0], [ord(c) for c in text])


def test_default_config_scores_model_outcomes_and_counts_them(cfg):
    task = train.stdio_task(cfg, Tok())                                  # no require_verifier key: the default must be safe
    assert [_reward(task, t) for t in (GOOD, WRONG, LOOP, NO_CODE)] == [1.0, 0.0, 0.0, 0.0]
    assert train.pop_reasons(task) == {"no_code": 1, "pass": 1, "timeout": 1, "wrong_answer": 1}   # candidate timeout is a model outcome


class _Pool:
    """A scoring pool whose behaviour on the real samples is chosen by the test; the 2-sample preflight always works."""
    mode = "ok"

    def score(self, samples):
        if len(samples) == 2 and all(rec["id"] == "stdio-preflight" for rec, _ in samples):
            return [{"reward": 1}, {"reward": 0, "reason": "wrong answer on a test"}]
        if self.mode == "crash":
            raise RuntimeError("scoring worker died")
        reason = {"container": "runner exited with 125", "outer": "timeout", "output": "no readable output file"}[self.mode]
        return [{"reward": 0, "reason": reason} for _ in samples]


@pytest.mark.parametrize("mode", ["container", "outer", "output", "crash"])
def test_infrastructure_failures_raise_with_the_default_config(cfg, mode):
    pool = _Pool()
    task = train.stdio_task(cfg, Tok(), pool)
    pool.mode = mode
    with pytest.raises(RuntimeError):
        train.score_completions(task, [(task.train[0], [ord(c) for c in GOOD])])
    assert not train.pop_reasons(task)                                   # nothing from the failed call entered the statistics


@pytest.mark.parametrize("mode", ["container", "outer", "output"])
def test_infrastructure_failures_raise_on_the_single_sample_path(cfg, mode):
    pool = _Pool()
    task = train.stdio_task(cfg, Tok(), pool)
    pool.mode = mode
    with pytest.raises(RuntimeError, match="stdio verifier runner failed"):
        task.reward(task.train[0], [ord(c) for c in GOOD])


def test_the_known_answer_preflight_runs_by_default(cfg):
    class Broken(_Pool):
        def score(self, samples):
            return [{"reward": 0, "reason": "wrong answer on a test"} for _ in samples]   # a verifier that cannot recognise a correct answer
    with pytest.raises(RuntimeError, match="preflight"):
        train.stdio_task(cfg, Tok(), Broken())


def test_the_verifier_checks_cannot_be_switched_off(cfg):
    with pytest.raises(ValueError, match="require_verifier"):
        train.stdio_task({**cfg, "require_verifier": False}, Tok())
