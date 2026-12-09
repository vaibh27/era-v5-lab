"""Tests for rl_guards.py, actor_view.py and their wiring (RL-12 group size, RL-01 actor view, RL-10 termination reasons).

Run:  python -m pytest teams/10-post-training/rl-loop/test_rl_guards.py -q -p no:cacheprovider
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import grpo  # noqa: E402
import policy as P  # noqa: E402
import rollout  # noqa: E402
import tasks  # noqa: E402
from actor_view import ACTOR_FILES, render_actor_view  # noqa: E402
from rl_guards import PartialGroupError, finish_rollout, refuse_partial_groups  # noqa: E402

RL_TASKS = HERE.parent / "rl" / "tasks"


# --- RL-12: group size -------------------------------------------------------------------------------------------

def test_complete_groups_pass_and_partial_ones_are_named():
    refuse_partial_groups({"a": [0, 1, 0, 1], "b": [1, 1, 0, 0]}, 4)
    with pytest.raises(PartialGroupError, match="'c': 3") as e:
        refuse_partial_groups({"a": [0, 1, 0, 1], "c": [1, 0, 1], "d": [1]}, 4)
    assert "'d': 1" in str(e.value)


def test_a_complete_group_split_over_two_ranks_is_partial_on_both_halves():
    rows = list(range(4))
    for half in (rows[0::2], rows[1::2]):
        with pytest.raises(PartialGroupError):
            refuse_partial_groups({"p": half}, 4)


@pytest.mark.parametrize("algo", grpo.ALL_ALGOS)
def test_advantages_refuse_a_group_that_is_not_k_and_keep_the_old_behaviour_without_k(algo):
    r = torch.tensor([1.0, 0.0, 1.0])
    with pytest.raises(PartialGroupError):
        grpo.advantages(r, algo, k=4)
    assert torch.equal(grpo.advantages(r, algo, k=3), grpo.advantages(r, algo))  # k matching or absent: same numbers


# --- RL-01: actor view ---------------------------------------------------------------------------------------------

def _task_dirs():
    return sorted(d for d, _, fs in __import__("os").walk(RL_TASKS) if "prompt.md" in fs)


def test_code_task_prompts_give_exactly_the_text_they_always_gave():
    ids = [str(Path(d).relative_to(RL_TASKS)) for d in _task_dirs()]
    assert ids
    for env, text in tasks.code_task_prompts(ids):
        assert text == (RL_TASKS / env.split("/", 1)[1] / "prompt.md").read_text(encoding="utf-8")


def test_a_canary_in_every_oracle_file_never_reaches_the_actor_view(tmp_path):
    for d in _task_dirs():
        rel = Path(d).relative_to(RL_TASKS)
        a, b = tmp_path / "a" / rel, tmp_path / "b" / rel
        shutil.copytree(d, a)
        shutil.copytree(d, b)
        for folder, canary in ((a, "CANARY_AAA"), (b, "CANARY_BBB")):
            for f in folder.iterdir():
                if f.is_file() and f.name not in ACTOR_FILES:
                    with f.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n# {canary}\n")
        va, vb = render_actor_view(a), render_actor_view(b)
        assert va == vb and "CANARY" not in va
        assert any("CANARY" in f.read_text(encoding="utf-8") for f in b.iterdir() if f.is_file() and f.name not in ACTOR_FILES)


def test_the_view_reads_only_allowlisted_files_and_can_add_visible_tests(tmp_path):
    (tmp_path / "prompt.md").write_text("P", encoding="utf-8")
    (tmp_path / "visible_tests.json").write_text("[1]", encoding="utf-8")
    (tmp_path / "hidden_tests.json").write_text("SECRET", encoding="utf-8")
    assert render_actor_view(tmp_path) == "P"
    two = render_actor_view(tmp_path, allow=("prompt.md", "visible_tests.json"), raw=False)
    assert "SECRET" not in two and "[1]" in two
    with pytest.raises(FileNotFoundError):
        render_actor_view(tmp_path / "nope")


# --- RL-10: termination reasons ------------------------------------------------------------------------------------

NAMES = {5: "A", 6: "B", 7: "C", 8: "D", 9: "E"}
KW = dict(stop_ids=(130816,), handoff_ids=(130825,), stop_strings=("CDE",), max_new=6,
          decode=lambda ids: "".join(NAMES.get(i, "x") for i in ids))


@pytest.mark.parametrize("comp,extra,want", [
    ([5, 6, 130816, 5, 5, 5], {}, ("stop", 3)),
    ([5, 6, 7, 130825, 5, 5], {}, ("handoff", 4)),
    ([5, 6, 7, 8, 9, 5], {}, ("stop_string", 5)),
    ([5, 6, 5, 6, 5, 6], {}, ("length", 6)),
    ([5, 6, 5, 6, 5, 6], {"timeout_after": 4}, ("timeout", 4)),
    ([5, 6, 5, 6, 5, 6], {"env_terminal_after": 2}, ("env_terminal", 2)),
    ([5, 6, 5, 6, 5, 130816], {}, ("stop", 6)),
    ([5, 6, 5, 130816, 5, 5], {"timeout_after": 2}, ("timeout", 2)),
])
def test_termination_matrix(comp, extra, want):
    r = finish_rollout(comp, **KW, **extra)
    assert (r["reason"], r["n_action"]) == want


def _scripted(script, eos=5, pl=3, v=12):
    def fwd(m, ids, mask):
        t = ids.shape[1] - pl
        out = torch.full((ids.shape[0], ids.shape[1], v), -1e4)
        for r in range(ids.shape[0]):
            out[r, -1, script[r][min(t, len(script[r]) - 1)]] = 0.0
        return out
    return P.Policy(torch.nn.Linear(1, 1), fwd, eos, "cpu")


def test_sampler_stores_the_reason_and_it_matches_the_mask():
    stop_row, length_row = [7, 8, 5, 9, 9, 9], [7, 8, 9, 7, 8, 9]
    pol = _scripted([stop_row, length_row])
    (roll,) = rollout.PolicySampler(pol).sample([[1, 2, 3]], 2, 6, 0.0)
    assert roll.reasons == ["stop", "length"]
    assert roll.cmask.sum(-1).tolist() == [3, 6]
    assert rollout.completion_mask(roll.seq[:, 3:], 5).equal(roll.cmask)
