"""T04 C16 follow-up: perturb_children breaks the copy symmetry on the new experts' router rows only (teams/04-ke2/expert_growth/perturb.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expert_growth"))

import expand_experts as eg
import perturb
from test_expert_growth import fake_state  # same hand-built layout as the C16 tests

pytestmark = pytest.mark.no_kronecker


def grown_state(old=4, new=8, d=3, h=2, blocks=2, seed=0):
    with torch.random.fork_rng():  # fake_state draws with the global RNG: seed it for identical builds, leak nothing
        torch.manual_seed(seed)
        st = fake_state(old=old, d=d, h=h, blocks=blocks)
    plan = eg.make_plan(st, old=old, new=new)
    return eg.expand_model_state(st, plan), plan


def test_perturb_state_touches_only_children_router_rows():
    gs, plan = grown_state()
    before = {k: v.clone() for k, v in gs.items()}
    rec = perturb.perturb_children_state(gs, plan, eps=0.1, seed=7)
    for lay in plan.layers:
        r = gs[lay.router]
        assert torch.equal(r[: plan.old], before[lay.router][: plan.old])  # originals untouched
        assert not torch.equal(r[plan.old :], before[lay.router][plan.old :])  # every child row moved
        assert all(not torch.equal(r[c], before[lay.router][c]) for c in range(plan.old, plan.new))
        for key in lay.experts.values():
            assert torch.equal(gs[key], before[key])  # expert stacks untouched
    assert rec["eps"] == 0.1 and rec["seed"] == 7 and rec["rows_perturbed"] == (plan.new - plan.old) * len(plan.layers)
    for k in before:
        if k not in {lay.router for lay in plan.layers}:
            assert torch.equal(gs[k], before[k])


def test_perturb_scale_is_relative_to_the_parent_row_rms():
    gs, plan = grown_state(old=4, new=400, d=64)  # many children per parent so the sample RMS is tight
    ref = gs[plan.layers[0].router].clone()
    perturb.perturb_children_state(gs, plan, eps=0.05, seed=1)
    r = gs[plan.layers[0].router]
    for p in range(plan.old):
        kids = [c for c in range(plan.old, plan.new) if plan.parent[c] == p]
        noise = r[kids] - ref[kids]
        expected = 0.05 * ref[p].pow(2).mean().sqrt()
        assert abs(noise.pow(2).mean().sqrt() / expected - 1) < 0.1, p


def test_perturb_is_deterministic_in_seed_and_eps_zero_is_a_noop():
    a, plan = grown_state()
    b, _ = grown_state()
    perturb.perturb_children_state(a, plan, eps=0.1, seed=3)
    perturb.perturb_children_state(b, plan, eps=0.1, seed=3)
    assert all(torch.equal(a[k], b[k]) for k in a)
    c, _ = grown_state()
    perturb.perturb_children_state(c, plan, eps=0.1, seed=4)
    assert not torch.equal(a[plan.layers[0].router], c[plan.layers[0].router])
    d, _ = grown_state()
    before = {k: v.clone() for k, v in d.items()}
    rec = perturb.perturb_children_state(d, plan, eps=0.0, seed=3)
    assert rec["rows_perturbed"] == 0 and all(torch.equal(d[k], before[k]) for k in d)


@pytest.mark.parametrize("eps", [-0.1, float("nan"), float("inf")])
def test_perturb_rejects_bad_eps(eps):
    gs, plan = grown_state()
    with pytest.raises(ValueError):
        perturb.perturb_children_state(gs, plan, eps=eps, seed=0)


def test_perturb_children_on_a_grown_model_leaves_optimizer_state_alone():
    from dataclasses import replace

    from test_expert_growth import primed_parent
    from toy_moe import ToyMoE, optimizer_config

    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    grown = eg.grow(
        parent,
        opt,
        lambda n: ToyMoE(replace(cfg, n_experts=n)),
        optimizer_config(),
        new=2 * cfg.n_experts,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    adam = dict(grown.optimizers.named)["adamw"]
    params = dict(grown.model.named_parameters())
    router = params[grown.plan.layers[0].router]
    state_before = {k: v.clone() for k, v in adam.state[router].items()}
    weights_before = router.detach().clone()
    rec = perturb.perturb_children(grown.model, grown.plan, eps=0.05, seed=11)
    assert rec["rows_perturbed"] == cfg.n_experts * cfg.n_blocks
    assert torch.equal(router[: cfg.n_experts], weights_before[: cfg.n_experts])
    assert not torch.equal(router[cfg.n_experts :], weights_before[cfg.n_experts :])
    assert all(torch.equal(adam.state[router][k], v) for k, v in state_before.items())  # carried moments untouched
    assert router.requires_grad and router.grad is None
