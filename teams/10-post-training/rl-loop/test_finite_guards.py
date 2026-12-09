"""PT-014: finite-value and zero-action guards on every enabled algorithm (not only objective_v1).
Run: python -m pytest teams/10-post-training/rl-loop/test_finite_guards.py -q -p no:cacheprovider"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import grpo  # noqa: E402
import rollout  # noqa: E402
import test_rl_loop as T  # noqa: E402  (its scripted-task trainer harness)

ALGOS = ("grpo", "dr_grpo", "rloo", "gspo")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("algo", grpo.ALL_ALGOS)
def test_a_non_finite_reward_is_refused_for_every_algorithm(algo, bad):
    with pytest.raises(ValueError, match="finite"):
        grpo.advantages(torch.tensor([1.0, bad, 0.0, 1.0]), algo)


def _batch(k=4, t=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    new, old, ref = (-torch.rand(k, t, generator=g) for _ in range(3))
    mask = torch.zeros(k, t, dtype=torch.bool)
    for i, n in enumerate((5, 3, 4, 2)):
        mask[i, :n] = True
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    return new, old, ref, mask, adv


@pytest.mark.parametrize("algo", ALGOS)
def test_non_finite_values_in_padding_only_change_nothing(algo):
    new, old, ref, mask, adv = _batch()
    clean, _ = grpo.policy_loss(new, old, adv, mask, algo, 0.2, ref, 0.1)
    for name in ("new", "old", "ref"):
        n2, o2, r2 = new.clone(), old.clone(), ref.clone()
        {"new": n2, "old": o2, "ref": r2}[name][~mask] = float("nan")
        n2.requires_grad_(True)
        loss, st = grpo.policy_loss(n2, o2, adv, mask, algo, 0.2, r2, 0.1)
        assert torch.isfinite(loss) and torch.isclose(loss, clean), (algo, name, float(loss), float(clean))
        loss.backward()
        assert torch.isfinite(n2.grad).all(), (algo, name)


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("which", ["new", "old", "ref"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_missing_or_non_finite_real_probability_is_refused(algo, which, bad):
    new, old, ref, mask, adv = _batch()
    {"new": new, "old": old, "ref": ref}[which][0, 1] = bad                      # position (0, 1) is a real action token
    with pytest.raises(ValueError, match="non-finite"):
        grpo.policy_loss(new, old, adv, mask, algo, 0.2, ref, 0.1)


@pytest.mark.parametrize("algo", ALGOS)
def test_an_all_zero_action_mask_gives_a_zero_finite_loss(algo):
    new, old, ref, mask, adv = _batch()
    loss, _ = grpo.policy_loss(new, old, adv, torch.zeros_like(mask), algo, 0.2, ref, 0.1)
    assert torch.isfinite(loss) and float(loss) == 0.0


@pytest.mark.parametrize("algo", ["grpo", "dr_grpo", "gspo"])
def test_a_step_with_no_real_action_tokens_leaves_model_and_optimizer_unchanged(monkeypatch, tmp_path, algo):
    real = rollout.PolicySampler.sample

    def no_actions(self, *a, **kw):
        rolls = real(self, *a, **kw)
        for r in rolls:
            r.cmask = torch.zeros_like(r.cmask)
        return rolls
    monkeypatch.setattr(rollout.PolicySampler, "sample", no_actions)
    s, opt, recs, rec = T._run(monkeypatch, tmp_path, "zero_" + algo,
                               {T.MIXED: [0, 1, 0, 1], T.MIXED_B: [1, 1, 0, 0]}, kl=0.1, steps=2, algo=algo)
    assert opt.n_steps == 0 and len(opt.state) == 0
    assert [g["lr"] for g in opt.param_groups] == opt.lr0
    assert all(torch.equal(p, p0) for p, p0 in zip(opt.params(), opt.start))
    assert all(p.grad is None for p in opt.params())
    assert s["trainable_weight_change"]["share_changed"] == 0.0
