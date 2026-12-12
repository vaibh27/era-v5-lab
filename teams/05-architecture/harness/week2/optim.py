"""Week-2 optimizers: AdamW on every weight, or Muon on every 2D matrix and AdamW on 0D/1D parameters.

Muon is the plain loop path of teams/06-performance/models/optim.py (commit 0968eb8): momentum 0.95
with Nesterov, five Newton-Schulz steps with coefficients (3.4445, -4.7750, 2.0315), and the update
scaled by sqrt(max(1, rows/cols)). Timing regions, the batched path and polar_muon_adamw are not ported.
Muon takes optim.muon_lr and no weight decay (TSAI, 21 Nov); AdamW keeps optim.lr, betas, eps and weight_decay from
the arm chain.
"""

from __future__ import annotations
import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)
MUON = {"momentum": 0.95, "nesterov": True, "ns_steps": 5}
# Router-balance arm A7 (#892): the idle-row mask (commit bb78dd5e). A row whose gradient
# norm is at most this share of its matrix's largest row norm has no gradient signal.
IDLE_ROW_REL = 1e-6


def live_rows(grads, exact=False):
    """[n, rows, 1], True where a row of a same-shape gradient stack has gradient signal (from bb78dd5e).

    The fused MoE gives an expert that saw no tokens an all-zero gradient (not None), and its router row a rounding-level
    gradient (about 1e-8 of the largest row). Newton-Schulz scales a small row of a wide matrix such as the router back
    up, so those rows would otherwise take a sizeable step from stale momentum. An all-zero matrix has no live rows.
    exact=True (arm A7x): a row is idle only when every entry of its gradient is exactly zero, with no threshold. The
    router rows of unchosen experts are exactly zero only with model.moe.gate_over_chosen. A7x applies it to the MoE
    routers only."""
    G = torch.stack(grads)
    if exact:
        return G.ne(0).any(dim=-1, keepdim=True)
    norms = G.float().norm(dim=-1, keepdim=True)
    return norms > IDLE_ROW_REL * norms.amax(dim=1, keepdim=True)


def _native_bf16():
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.get_device_capability()[0] >= 8


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Approximately orthogonalise G (the U V^T of its SVD), in bf16 where the device has it."""
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16 if (not G.is_cuda or _native_bf16()) else torch.float32)
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transpose else X


def zeropower_batched(G, steps=5, eps=1e-7):
    """zeropower_via_newtonschulz5 for a stack G[n, rows, cols] of same-shape matrices."""
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16 if (not G.is_cuda or _native_bf16()) else torch.float32)
    transpose = X.size(1) > 0 and X.size(1) > X.size(2)
    if transpose:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + eps)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.transpose(1, 2) if transpose else X


def router_rows(named):
    """The MoE router matrices (one row per expert): the only Muon matrices whose rows go idle one at a time."""
    return [p for n, p in named if n.endswith("moe.router.weight") and p.ndim == 2]


def _mask_mode(value):
    """optim.mask_idle_rows: false, true (A7: the 1e-6 relative threshold) or "exact" (A7x: exactly-zero rows)."""
    return "exact" if value == "exact" else bool(value)


class Muon(torch.optim.Optimizer):
    def __init__(
        self, params, lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0,
        skip_zero_grad=False, mask_idle_rows=False, row_mask_params=None,
    ):
        # skip_zero_grad (router-balance arm A6, from #919): an all-zero dense gradient is treated
        # like a missing one. mask_idle_rows (arm A7, commit bb78dd5e): rows without gradient signal keep
        # their weights and momentum. Both off by default: the update is then exactly the one before.
        self.skip_zero_grad = bool(skip_zero_grad)
        # mask_idle_rows "exact" (arm A7x): only rows whose gradient is exactly zero count as idle (no threshold).
        self.mask_idle_rows = "exact" if mask_idle_rows == "exact" else bool(mask_idle_rows)
        # row_mask_params: the matrices that get the row mask (build_optimizer passes the MoE routers for A7x); None
        # means every matrix, as A7 does. Rows matter only in the router: an idle expert's own matrices are all
        # zero (skip_zero_grad covers them), and stacking every matrix for the mask costs time and memory.
        self._row_mask_ids = None if row_mask_params is None else {id(p) for p in row_mask_params}
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                nesterov=nesterov,
                ns_steps=ns_steps,
                weight_decay=weight_decay,
            ),
        )

    @torch.no_grad()
    def step(self, closure=None):
        # Execution-only (TSAI): same update as the per-matrix loop, but matrices of one shape are
        # orthogonalised together in one batched Newton-Schulz call (far fewer kernel launches).
        for group in self.param_groups:
            by_shape = {}
            for p in group["params"]:
                # A fused MoE gives unselected experts dense zero gradients, not None.
                # Skip before touching state: idle weights and existing momentum stay exact,
                # and never-used parameters keep lazy state. No near-zero threshold.
                if p.grad is None or (not p.grad.is_sparse and p.grad.count_nonzero() == 0):
                    continue
                # The momentum buffer exists before the A6 skip, so every matrix with a gradient has
                # one: a checkpoint restore builds its target with an all-zero-gradient step, and
                # without this the skipped matrices had no buffer and the restore refused (29 Nov).
                # A new buffer is zeros, so the update is unchanged.
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p.grad)
                # A6 (#919): the fused MoE gives unselected experts dense zero gradients, not None.
                if self.skip_zero_grad and not p.grad.is_sparse and p.grad.count_nonzero() == 0:
                    continue
                masked = bool(self.mask_idle_rows) and (self._row_mask_ids is None or id(p) in self._row_mask_ids)
                by_shape.setdefault((tuple(p.shape), p.dtype, masked), []).append(p)
            for (shape, _, masked), ps in by_shape.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                if masked:
                    # A7 (bb78dd5e): rows with no gradient signal keep their weights and momentum.
                    live = live_rows(grads, exact=self.mask_idle_rows == "exact")
                    B, G = torch.stack(bufs), torch.stack(grads)
                    B = torch.where(live, B.lerp(G, 1 - group["momentum"]), B)
                    torch._foreach_copy_(bufs, list(B.unbind(0)))
                    gs = G.lerp(B, group["momentum"]) if group["nesterov"] else B
                    U = zeropower_batched(gs * live, group["ns_steps"]) * live
                else:
                    torch._foreach_lerp_(bufs, grads, 1 - group["momentum"])
                    gs = torch._foreach_lerp(grads, bufs, group["momentum"]) if group["nesterov"] else bufs
                    U = zeropower_batched(torch.stack(gs), group["ns_steps"])
                if group["weight_decay"]:
                    torch._foreach_mul_(ps, 1 - group["lr"] * group["weight_decay"])
                alpha = -group["lr"] * max(1.0, shape[0] / shape[1]) ** 0.5
                torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)


class Optimizers:
    """Muon and AdamW behind one zero_grad()/step()/state_dict(), so the trainer loop is unchanged."""

    def __init__(self, named):
        self.named = named

    def zero_grad(self, set_to_none=True):
        for _, o in self.named:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for _, o in self.named:
            o.step()

    def state_dict(self):
        return {name: o.state_dict() for name, o in self.named}

    def load_state_dict(self, state):
        if set(state) != {name for name, _ in self.named}:
            raise ValueError("Optimizer state names differ: " + str(sorted(state)))
        for name, o in self.named:
            o.load_state_dict(state[name])


def router_on_adamw(o):
    """A8 (TSAI, 30 Nov, relaxing ruling 3 for one ablation): the router matrices on AdamW in a Muon run, only with
    the explicit optim.router_adamw_ablation flag. router_on_muon: false on its own stays refused."""
    return o.get("name") == "muon" and bool(o.get("router_adamw_ablation", False))


def _validate_muon_options(o):
    """The Lab 5 Muon contract cannot be weakened by historical ablation switches."""
    if o.get("router_adamw_ablation") and o["name"] != "muon":
        raise ValueError("router_adamw_ablation applies to Muon runs only")
    if router_on_adamw(o):
        if o.get("router_on_muon") is True:
            raise ValueError("router_adamw_ablation puts the router on AdamW; router_on_muon=true contradicts it")
        if o.get("mask_idle_rows") == "exact":
            raise ValueError("mask_idle_rows exact acts on the router's Muon rows; it cannot run with router_adamw_ablation")
    if o["name"] == "muon":
        if o.get("router_on_muon", True) is not True and not router_on_adamw(o):
            raise ValueError("Muon requires router_on_muon=true: every 2D matrix uses Muon")
        if o.get("head_sgd", False):
            raise ValueError("Muon does not support head_sgd: every 2D matrix uses Muon")


def uses_muon(name, p, router_on_muon=True, ablation=False):
    """Shape alone selects Muon, including embedding, head and router matrices.

    Keep the historical call signature, but reject the old router exception unless it comes from the explicit A8
    ablation flag (ablation=True), which moves only the routers (`...moe.router.weight`) to AdamW.
    Scalar gates and 1D gains, biases and priors use AdamW.
    """
    if router_on_muon is not True and not ablation:
        raise ValueError("Muon requires router_on_muon=true: every 2D matrix uses Muon")
    if router_on_muon is not True and name.endswith("moe.router.weight"):
        return False
    return p.ndim == 2


WSD_KEYS = ("warmup_frac", "decay_frac", "final_lr_frac")


def lr_scale(step, total, o):
    """Learning-rate multiplier at 1-based step `step` of a `total`-step run (TSAI's recipe, 21 Nov: WSD).

    constant: 1.0 at every step. wsd ("warmup, stable, decay"): linear warmup from 0 over the first
    round(warmup_frac * total) steps, flat at 1.0, then linear decay over the last round(decay_frac * total) steps,
    ending at final_lr_frac on the last step. The same multiplier scales every optimizer's own peak rate
    (Muon's muon_lr and AdamW's lr), as TSAI described ("same WSD shape as AdamW"). It depends only on the step,
    so a resumed run continues the same curve without saving any schedule state.
    """
    if o.get("schedule", "constant") == "constant":
        return 1.0
    warm = round(o["warmup_frac"] * total)
    decay = round(o["decay_frac"] * total)
    if warm and step <= warm:
        return step / warm
    start = total - decay
    if decay and step > start:
        return 1.0 - (1.0 - o["final_lr_frac"]) * (step - start) / decay
    return 1.0


def set_lr_scale(optimizer, scale):
    """Set every parameter group's rate to its peak rate times `scale`; works for AdamW alone and for Optimizers.

    The peak rate is kept in the group as base_lr, so it travels with the optimizer state through checkpoints.
    """
    inner = [o for _, o in optimizer.named] if isinstance(optimizer, Optimizers) else [optimizer]
    for opt in inner:
        for group in opt.param_groups:
            group.setdefault("base_lr", group["lr"])
            group["lr"] = group["base_lr"] * scale


def uses_head_sgd(name, o):
    """The whole output head group (TSAI, 21 Nov: "the whole head group together ... don't split it"), when
    optim.head_sgd is on. All output-head parameters live under head.* (Team 5's convention, TSAI-approved)."""
    return bool(o.get("head_sgd", False)) and name.startswith("head.")


def build_optimizer(model, o):
    """The optimizer with base_lr (the peak) already in every group. A checkpoint restore loads only the keys the
    fresh optimizer has, so without it the saved peak was dropped and set_lr_scale took the restored current rate
    as the peak: a resume during warmup or decay kept that lower rate for the rest of the run (Team 07, Lab 5)."""
    optimizer = _build_optimizer(model, o)
    set_lr_scale(optimizer, 1.0)
    return optimizer


def _build_optimizer(model, o):
    adamw = lambda params: torch.optim.AdamW(
        params,
        lr=o["lr"],
        betas=tuple(o["betas"]),
        eps=o["eps"],
        weight_decay=o["weight_decay"],
    )
    _validate_muon_options(o)
    if o["name"] not in ["adamw", "muon"]:
        raise ValueError(
            "Unknown optimizer " + repr(o["name"]) + "; never replaced silently"
        )
    named = list(model.named_parameters())
    # Optional (TSAI recipe, 21 Nov): plain SGD with momentum on the head group only, off by default.
    head = [p for n, p in named if uses_head_sgd(n, o)]
    if o.get("head_sgd") and not head:
        raise ValueError("head_sgd is on but the model has no head.* parameters")
    sgd = (
        [("sgd", torch.optim.SGD(head, lr=o["head_sgd_lr"], momentum=o["head_sgd_momentum"]))]
        if head
        else []
    )
    if o["name"] == "adamw":
        if not sgd:
            return adamw(model.parameters())
        return Optimizers([("adamw", adamw([p for n, p in named if not uses_head_sgd(n, o)]))] + sgd)
    unsupported = [n for n, p in named if p.ndim > 2]
    if unsupported:
        raise ValueError("Muon supports only 2D matrices and 0D/1D AdamW parameters: " + str(unsupported))
    rom, abl = not router_on_adamw(o), router_on_adamw(o)
    muon = [p for n, p in named if uses_muon(n, p, rom, abl)]
    rest = [p for n, p in named if not uses_muon(n, p, rom, abl) and not uses_head_sgd(n, o)]
    if not muon or not rest:
        raise ValueError("Muon needs 2D matrices and 0D/1D AdamW parameters")
    return Optimizers(
        [
            (
                "muon",
                Muon(muon, lr=o["muon_lr"], weight_decay=0.0, **MUON,
                     skip_zero_grad=bool(o.get("skip_zero_grad", False)),
                     mask_idle_rows=_mask_mode(o.get("mask_idle_rows", False)),
                     row_mask_params=router_rows(named) if o.get("mask_idle_rows") == "exact" else None),
            ),
            ("adamw", adamw(rest)),
        ]
        + sgd
    )


def describe(model, o):
    """What the run really used, for the manifest."""
    _validate_muon_options(o)
    named = list(model.named_parameters())
    head_sgd = (
        {
            "head_sgd": True,
            "head_sgd_lr": o["head_sgd_lr"],
            "head_sgd_momentum": o["head_sgd_momentum"],
            "head_sgd_parameters": sum(p.numel() for n, p in named if uses_head_sgd(n, o)),
        }
        if o.get("head_sgd")
        else {"head_sgd": False}
    )
    if o["name"] == "adamw":
        return {"name": "adamw", "lr": o["lr"], "parameters": model.parameter_count(), **head_sgd}
    rom, abl = not router_on_adamw(o), router_on_adamw(o)
    return {
        "name": "muon",
        "source": "teams/06-performance/models/optim.py@0968eb8 (loop path)",
        "muon_lr": o["muon_lr"],
        "adamw_lr": o["lr"],
        **MUON,
        "ns_coefficients": list(NS_COEFFS),
        "router_on_muon": rom,
        "router_adamw_ablation": abl,
        "grouping": "all_2d_muon_0d_1d_adamw" if rom else "all_2d_muon_except_routers_0d_1d_and_routers_adamw",
        "muon_parameters": sum(p.numel() for n, p in named if uses_muon(n, p, rom, abl)),
        "adamw_parameters": sum(
            p.numel() for n, p in named if not uses_muon(n, p, rom, abl) and not uses_head_sgd(n, o)
        ),
        **head_sgd,
    }


def saved_router_optimizer(keys):
    """Which optimizer held the routers in a Team 7 checkpoint, from its manifest keys: "muon" (a Muon momentum
    buffer, `optim.state.<router>.buf`), "adamw" (`exp_avg`, `exp_avg_sq`), or None when no router state is saved."""
    names = [k for k in keys if k.startswith("optim.state.") and ".moe.router.weight." in k]
    if not names:
        return None
    return "muon" if any(k.endswith(".buf") for k in names) else "adamw"

