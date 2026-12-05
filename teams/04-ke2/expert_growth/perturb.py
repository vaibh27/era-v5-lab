"""C16 follow-up (TSAI on #1423): break the copy symmetry at the start of the recovery window.

After an exact-copy expansion every child shares its parent's router row, so top-k ties keep a parent's copies routed and
trained in lockstep (see README "Finding for TSAI"). `perturb_children` adds small Gaussian noise to the router rows of the
NEW experts only (ids >= plan.old): row[c] += eps * rms(row[parent[c]]) * N(0, 1), with one seeded generator, so `eps` is a
dimensionless fraction of the parent row's scale and the run is reproducible. Original experts, expert stacks and the optimizer
state (the carried momentum) are untouched. `eps` is an input; TSAI sets the production value. eps == 0 is a no-op.
"""

from __future__ import annotations

import math

import torch
from expand_experts import Plan


def _check_eps(eps: float) -> None:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError(f"eps must be a finite, non-negative number, got {eps!r}")


def _perturb_rows(router: torch.Tensor, plan: Plan, eps: float, g: torch.Generator) -> dict:
    """In place on one router weight [new, d]: noise on rows >= plan.old, scaled by the parent row's RMS."""
    children = torch.arange(plan.old, plan.new, device=router.device)
    parents = torch.as_tensor(plan.parent[plan.old :], device=router.device, dtype=torch.long)
    scale = router.index_select(0, parents).float().pow(2).mean(dim=1, keepdim=True).sqrt()  # [n_children, 1]
    noise = torch.randn(len(children), router.shape[1], generator=g, dtype=torch.float32) * eps * scale.cpu()
    router[children] += noise.to(device=router.device, dtype=router.dtype)
    return {
        "rows": len(children),
        "noise_rms": float(noise.pow(2).mean().sqrt()),
        "parent_row_rms": float(scale.mean()),
    }


def perturb_children_state(model_state: dict, plan: Plan, *, eps: float, seed: int) -> dict:
    """Same as perturb_children on a (grown) model state dict, in place. Returns the record."""
    _check_eps(eps)
    g = torch.Generator().manual_seed(int(seed))
    layers = {}
    for lay in plan.layers:
        if (
            model_state[lay.router].shape[0] != plan.new
        ):  # checked before the eps == 0 shortcut: eps 0 validates the same inputs
            raise ValueError(f"{lay.router}: expected {plan.new} rows (grown), got {model_state[lay.router].shape[0]}")
        if eps == 0:
            layers[lay.prefix] = {"rows": 0, "noise_rms": 0.0, "parent_row_rms": None}
            continue
        layers[lay.prefix] = _perturb_rows(model_state[lay.router], plan, eps, g)
    return {
        "eps": eps,
        "seed": int(seed),
        "rule": "row[c] += eps * rms(row[parent[c]]) * N(0,1), children only; optimizer state untouched",
        "rows_perturbed": sum(v["rows"] for v in layers.values()),
        "layers": layers,
    }


@torch.no_grad()
def perturb_children(model: torch.nn.Module, plan: Plan, *, eps: float, seed: int) -> dict:
    """Apply the perturbation to a grown model's router parameters in place (gradients untouched). Returns the record."""
    params = dict(model.named_parameters())
    return perturb_children_state({lay.router: params[lay.router] for lay in plan.layers}, plan, eps=eps, seed=seed)
