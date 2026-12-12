"""Failing test: Muon drift on a parameter whose gradient is all zeros (idle MoE expert).

The claim (Team 10 Lab 5 plan, Sat 28 Nov): in the fused MoE the expert weights are built as
`torch.stack([e.gate.weight for e in self.experts])` (`model.py:265-267`), so an expert that receives no tokens
still gets an all-zero gradient tensor rather than `None`. `Muon.step` skips only `p.grad is None`
(`optim.py:78`), so a zeros gradient falls through to `zeropower_batched`, which normalises by the gradient
norm (`optim.py:46`). A stale momentum buffer therefore comes back at full unit spectral norm and Muon applies
a normal-sized step to an expert that saw nothing.

Measured on `main` at `57bdc7b`, one real step then 50 zero-gradient steps:

    total weight drift   3.7541
    original norm        1.5093
    final norm           4.1963     (2.78x growth from ZERO gradients)

Run:

    python -m pytest teams/05-architecture/harness/week2/test_muon_zero_grad.py -q

#919 landed the guard on 30 Nov, so all four tests are plain tests and must pass. The two `idle_expert`
cases were xfail(strict=True) against this issue while the bug was live; TSAI and Team 5 both asked
for the markers to come off once #919 merged.
"""

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from optim import Muon  # noqa: E402


def _muon(lr=0.02, n=16):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(n, n) * 0.1)
    opt = Muon([p], lr=lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0)
    return p, opt


def _one_real_step_then_zero_grads(n_zero_steps):
    """Build momentum with one real gradient, then feed zeros, as an idle expert receives."""
    p, opt = _muon()
    opt.zero_grad(set_to_none=True)
    p.grad = torch.randn_like(p)
    opt.step()
    start = p.detach().clone()
    for _ in range(n_zero_steps):
        opt.zero_grad(set_to_none=True)
        p.grad = torch.zeros_like(p)      # NOT None: this is what torch.stack of expert weights produces
        opt.step()
    return start, p.detach()


def test_idle_expert_is_not_moved_by_zero_gradients():
    """A parameter that receives only zero gradients must not change after the momentum decays."""
    start, end = _one_real_step_then_zero_grads(50)
    drift = float((end - start).norm())
    assert drift < 1e-3, (
        f"Muon moved an idle parameter by {drift:.4f} on 50 zero-gradient steps "
        f"(norm {float(start.norm()):.4f} -> {float(end.norm()):.4f}). "
        "An expert that gets no tokens is being trained by its own momentum."
    )


def test_idle_expert_weight_norm_does_not_grow():
    """The weight norm must not grow from zero gradients; zeropower_batched renormalises stale momentum."""
    start, end = _one_real_step_then_zero_grads(50)
    ratio = float(end.norm()) / float(start.norm())
    assert ratio < 1.05, (
        f"idle parameter norm grew {ratio:.2f}x from ZERO gradients "
        "(zeropower_batched divides by ||X|| + eps, so stale momentum returns at unit spectral norm)"
    )


def test_none_gradient_is_still_skipped():
    """Control: the existing `p.grad is None` guard must keep working, so the fix cannot break it."""
    p, opt = _muon()
    opt.zero_grad(set_to_none=True)
    p.grad = torch.randn_like(p)
    opt.step()
    start = p.detach().clone()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        p.grad = None
        opt.step()
    assert float((p.detach() - start).norm()) == 0.0


def test_zero_gradient_is_detectable_inside_step():
    """The condition a fix needs, evaluated on the gradient Muon actually receives in `step()`.

    This runs a real all-zero gradient through `Muon.step` rather than checking a bare tensor, so the
    predicate a guard would use (`grad is not None and grad.count_nonzero() == 0`) is tested where it
    has to live. Recorded on `_muon`'s parameter at the moment `step()` is entered.
    """
    p, opt = _muon()
    opt.zero_grad(set_to_none=True)
    p.grad = torch.zeros_like(p)

    seen = {}
    real_step = opt.step

    def step_with_probe(*args, **kwargs):
        for group in opt.param_groups:
            for q in group["params"]:
                seen["grad"] = q.grad
                seen["is_none"] = q.grad is None
                seen["nonzero"] = None if q.grad is None else int(q.grad.count_nonzero())
                seen["norm"] = None if q.grad is None else float(q.grad.norm())
        return real_step(*args, **kwargs)

    step_with_probe()

    assert seen["is_none"] is False, "the gradient must reach step() as a tensor, not None"
    assert seen["nonzero"] == 0, f"expected an all-zero gradient, got {seen['nonzero']} non-zeros"
    assert seen["norm"] == 0.0, f"expected grad.norm() == 0, got {seen['norm']}"


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
