"""C16: grow a V5 MoE from `old` to `new` experts per block by copying parents, with the optimizer state carried.

Everything is state-dict surgery on the production layout (v5/optim/groups.py): expert stacks `<moe>.experts.W_gate`/`W_up` [E, d, h]
and `W_down` [E, h, d], router `<moe>.router.gate.weight` [E, d]. Child c copies parent `parent[c]` (default c % old, so experts
0..old-1 stay themselves) in the weights, in the Muon momentum (`buf` [E, ...] rows; ZeRO-1 `bufs[e]` entries) and in the AdamW moments
of the router (`exp_avg`, `exp_avg_sq` rows; `step` kept). Any other tensor under the MoE module with `old` rows (for example a router
bias buffer) is row-copied the same way and listed in the plan. Nothing is reset. The grown optimizer is a fresh production optimizer
(build_groups + build_optimizers) that loads the expanded state; the parameter order is checked first so state indices line up.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import torch

ROLES = ("gate", "up", "down")
ROLE_SUFFIX = {"gate": ".W_gate", "up": ".W_up", "down": ".W_down"}
ROUTER_SUFFIX = ".router.gate.weight"


@dataclass(frozen=True)
class MoELayer:
    prefix: str  # module path of the MoE block, e.g. "blocks.3.moe"
    experts: dict[str, str]  # role -> state-dict key of the 3-D stack
    router: str  # state-dict key of router.gate.weight
    extra: tuple[str, ...]  # other tensors under `prefix` with `old` rows; row-copied too

    def grown_keys(self) -> tuple[str, ...]:
        return (*(self.experts[r] for r in ROLES), self.router, *self.extra)


@dataclass(frozen=True)
class Plan:
    old: int
    new: int
    parent: tuple[int, ...]  # len new; parent[c] in [0, old); parent[c] == c for c < old
    layers: tuple[MoELayer, ...]

    def grown_keys(self) -> set[str]:
        return {k for lay in self.layers for k in lay.grown_keys()}


def parent_map(old: int, new: int, parent_of: Callable[[int], int] | None = None) -> tuple[int, ...]:
    if old < 1 or new <= old or new % old:
        raise ValueError(f"new expert count {new} must be a larger multiple of the old count {old}")
    f = parent_of or (lambda c: c % old)
    pm = tuple(int(f(c)) for c in range(new))
    if pm[:old] != tuple(range(old)):
        raise ValueError("experts 0..old-1 must stay themselves (parent_of(c) == c for c < old)")
    if any(not 0 <= p < old for p in pm):
        raise ValueError("every parent must be an existing expert id")
    return pm


def discover(model_state: dict, old: int) -> tuple[MoELayer, ...]:
    """Find every MoE block: three 3-D stacks with `old` experts plus the router under the nearest enclosing module."""
    stacks = [k for k in model_state if k.endswith(tuple(ROLE_SUFFIX.values())) and model_state[k].ndim == 3]
    if not stacks:
        raise ValueError("no 3-D expert stacks (*.W_gate / *.W_up / *.W_down) in the model state")
    by_experts: dict[str, dict[str, str]] = {}
    for k in stacks:
        mod, _, leaf = k.rpartition(".")
        role = next(r for r, s in ROLE_SUFFIX.items() if s == "." + leaf)
        by_experts.setdefault(mod, {})[role] = k
    layers = []
    for experts_mod, roles in sorted(by_experts.items()):
        if set(roles) != set(ROLES):
            raise ValueError(f"{experts_mod}: expected W_gate, W_up and W_down, found {sorted(roles)}")
        g, u, d = (model_state[roles[r]] for r in ROLES)
        if not (g.shape[0] == u.shape[0] == d.shape[0] == old):
            raise ValueError(
                f"{experts_mod}: expert stacks have {g.shape[0]}/{u.shape[0]}/{d.shape[0]} experts, expected {old}"
            )
        if g.shape != u.shape or d.shape != (old, g.shape[2], g.shape[1]):
            raise ValueError(
                f"{experts_mod}: W_gate/W_up must be [E, d, h] and W_down [E, h, d]; "
                f"got {tuple(g.shape)}, {tuple(u.shape)}, {tuple(d.shape)}"
            )
        # Production layout: the router sits directly under the MoE module, one level above `experts`. The walk-up tolerates deeper
        # nesting; `extra` then deliberately captures every other tensor under that module with `old` rows, so a per-expert buffer
        # is never left at the old size (the test asserts extra == () for the toy and the proof records it in the report).
        parts = experts_mod.split(".")
        for i in range(len(parts), 0, -1):
            prefix = ".".join(parts[:i])
            if prefix + ROUTER_SUFFIX in model_state:
                break
        else:
            raise ValueError(f"{experts_mod}: no router.gate.weight under any enclosing module")
        router = prefix + ROUTER_SUFFIX
        if model_state[router].shape != (old, g.shape[1]):
            raise ValueError(f"{router}: expected shape {(old, g.shape[1])}, got {tuple(model_state[router].shape)}")
        taken = {*roles.values(), router}
        extra = tuple(
            sorted(
                k
                for k, v in model_state.items()
                if k.startswith(prefix + ".") and k not in taken and v.ndim >= 1 and v.shape[0] == old
            )
        )
        layers.append(MoELayer(prefix, dict(roles), router, extra))
    return tuple(layers)


def make_plan(model_state: dict, old: int, new: int, parent_of: Callable[[int], int] | None = None) -> Plan:
    return Plan(old, new, parent_map(old, new, parent_of), discover(model_state, old))


def expand_rows(t: torch.Tensor, parent: tuple[int, ...]) -> torch.Tensor:
    """New tensor whose row c is row parent[c] of `t` (rows = dim 0)."""
    return t.index_select(0, torch.as_tensor(parent, device=t.device, dtype=torch.long)).contiguous()


def expand_model_state(model_state: dict, plan: Plan) -> dict:
    """Expanded copy of the model state: grown keys are row-copied new tensors, every other entry is the same object."""
    out = dict(model_state)
    for key in plan.grown_keys():
        out[key] = expand_rows(model_state[key], plan.parent)
    return out


def optimizer_param_names(model: torch.nn.Module, optimizers) -> dict[str, list[str]]:
    """Per optimizer ("muon", "adamw"): parameter names in the flat param_groups order, i.e. the index space of its state_dict()."""
    by_id = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for name, opt in optimizers.named:
        names = []
        for g in opt.param_groups:
            for p in g["params"]:
                if id(p) not in by_id:
                    raise ValueError(f"{name}: a parameter in the optimizer is not in the model")
                names.append(by_id[id(p)])
        out[name] = names
    return out


def expand_param_state(st: dict, plan: Plan, name: str) -> dict:
    """Expanded state of one grown parameter: rows copied parent -> child; 0-dim counters kept; ZeRO-1 `bufs[e]` entries copied."""
    if not st:
        raise ValueError(f"{name}: empty optimizer state; prime the optimizer with a real step before growing")
    out = {}
    for key, v in st.items():
        if key == "bufs" and isinstance(v, dict):
            missing = sorted(set(plan.parent) - set(v))
            if missing:
                raise ValueError(
                    f"{name}: ZeRO-1 layout is missing the buffers of parents {missing[:4]} on this rank; gather before expanding"
                )
            out[key] = {c: v[p].clone() for c, p in enumerate(plan.parent)}
        elif isinstance(v, (list, tuple, dict)):
            raise ValueError(
                f"{name}: state {key!r} has an unsupported layout ({type(v).__name__}); "
                "only tensors, 0-dim counters and the ZeRO-1 bufs dict are carried"
            )
        elif isinstance(v, torch.Tensor) and v.ndim >= 1:
            if v.shape[0] != plan.old:
                raise ValueError(f"{name}: state {key!r} has {v.shape[0]} rows, expected {plan.old}")
            out[key] = expand_rows(v, plan.parent)
        else:
            out[key] = v.clone() if isinstance(v, torch.Tensor) else v
    return out


def expand_optimizer_state(optim_state: dict, names: dict[str, list[str]], plan: Plan) -> dict:
    """Expanded copy of Optimizers.state_dict(): grown parameters get row-copied state (no tensor shared with the input).

    Untouched parameters' entries are the same objects as in the input, so callers that keep using the parent optimizer must
    deepcopy its state_dict() first (grow() does).
    """
    grown = plan.grown_keys()
    out = {}
    for opt_name, sd in optim_state.items():
        order = names.get(opt_name)
        if order is None:
            raise ValueError(f"{opt_name}: no parameter name order supplied for this optimizer")
        if len(order) != sum(len(g["params"]) for g in sd["param_groups"]):
            raise ValueError(
                f"{opt_name}: parameter name order has {len(order)} entries, the optimizer state has another count"
            )
        state = {}
        for idx, pname in enumerate(order):
            if idx in sd["state"]:
                state[idx] = expand_param_state(sd["state"][idx], plan, pname) if pname in grown else sd["state"][idx]
            elif pname in grown:
                raise ValueError(f"{pname}: no optimizer state; the optimizer was never primed for it")
        out[opt_name] = {"state": state, "param_groups": copy.deepcopy(sd["param_groups"])}
    return out


@dataclass
class Grown:
    model: torch.nn.Module
    optimizers: object  # production Optimizers
    plan: Plan
    names: dict[str, list[str]]
    report: dict


def _param_states(model: torch.nn.Module, optimizers) -> dict[str, dict]:
    """name -> live optimizer state dict (same tensors as the optimizer holds) for every parameter."""
    by_id = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for _, opt in optimizers.named:
        for g in opt.param_groups:
            for p in g["params"]:
                out[by_id[id(p)]] = opt.state.get(p, {})
    return out


def _expert_buf(state: dict, e: int) -> torch.Tensor | None:
    if "buf" in state:
        return state["buf"][e]
    if "bufs" in state and e in state["bufs"]:
        return state["bufs"][e]
    return None


def infer_old(model_state: dict) -> int:
    stacks = [v.shape[0] for k, v in model_state.items() if k.endswith(tuple(ROLE_SUFFIX.values())) and v.ndim == 3]
    if not stacks:
        raise ValueError("no 3-D expert stacks in the model state")
    if len(set(stacks)) != 1:
        raise ValueError(f"expert stacks disagree on the expert count: {sorted(set(stacks))}")
    return stacks[0]


def grow(
    parent_model,
    parent_optimizers,
    build_grown_model: Callable[[int], torch.nn.Module],
    opt_cfg: dict,
    *,
    new: int,
    parent_of: Callable[[int], int] | None = None,
    groups_mod,
    optim_mod,
) -> Grown:
    """Grow `parent_model` (left untouched) to `new` experts per block, carrying the optimizer state.

    build_grown_model(new) must return the same architecture with `new` experts (same parameter names and order). The grown
    optimizer is optim_mod.build_optimizers(groups_mod.build_groups(grown), opt_cfg) and loads the expanded state; the parameter
    order is checked first.
    """
    model_state = {k: v.detach().clone() for k, v in parent_model.state_dict().items()}
    optim_state = copy.deepcopy(parent_optimizers.state_dict())
    plan = make_plan(model_state, infer_old(model_state), new, parent_of)
    names = optimizer_param_names(parent_model, parent_optimizers)
    grown = build_grown_model(new)
    parent_params = dict(parent_model.named_parameters())
    for n, p in grown.named_parameters():  # a wrong builder fails here, before anything is copied
        q = parent_params.get(n)
        if q is not None and (p.device != q.device or p.dtype != q.dtype):
            raise ValueError(
                f"{n}: the grown parameter is {p.dtype} on {p.device}, the parent's is {q.dtype} on {q.device}; "
                "build_grown_model must return parameters on the parent's device and dtype"
            )
    expanded_optim = expand_optimizer_state(optim_state, names, plan)  # fails if the optimizer was never primed
    grown.load_state_dict(expand_model_state(model_state, plan), strict=True)
    optimizers = optim_mod.build_optimizers(groups_mod.build_groups(grown), opt_cfg)
    grown_names = optimizer_param_names(grown, optimizers)
    if grown_names != names:
        raise ValueError(
            "the grown optimizer orders parameters differently from the parent's; state indices would not line up"
        )
    fresh = _hyperparams(optimizers)
    optimizers.load_state_dict(
        expanded_optim
    )  # torch overwrites every param_group hyperparameter with the saved values
    loaded = _hyperparams(optimizers)
    diffs = [
        f"{opt_name}/{g.get('name', i)}: {sorted(k for k in set(f) | set(g) if f.get(k) != g.get(k))}"
        for opt_name in fresh
        for i, (f, g) in enumerate(zip(fresh[opt_name], loaded[opt_name], strict=True))
        if f != g
    ]
    if diffs:
        raise ValueError(
            "the grown optimizer must continue the parent's run: pass the parent's optimizer config "
            f"(differences: {'; '.join(diffs)})"
        )
    report = verify_expansion(parent_model, parent_optimizers, grown, optimizers, plan)
    return Grown(grown, optimizers, plan, names, report)


def _hyperparams(optimizers) -> dict[str, list[dict]]:
    """Per optimizer name: each param_group's hyperparameters (everything but "params"), in group order."""
    return {
        name: [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]
        for name, opt in optimizers.named
    }


def verify_expansion(parent_model, parent_optimizers, grown_model, grown_optimizers, plan: Plan) -> dict:
    """Read-only checks on the live grown model/optimizer against the parent.

    Returns {"checks": {name: {"pass", ...}}, "pass", "counts"}.
    """
    ps, gs = parent_model.state_dict(), grown_model.state_dict()
    pst, gst = _param_states(parent_model, parent_optimizers), _param_states(grown_model, grown_optimizers)
    grown_keys = plan.grown_keys()
    idx = torch.as_tensor(plan.parent, dtype=torch.long)
    checks: dict[str, dict] = {}

    def rows_equal(a: torch.Tensor, b: torch.Tensor) -> bool:  # b[c] == a[parent[c]] for every child
        return (
            a.dtype == b.dtype
            and tuple(b.shape) == (plan.new, *a.shape[1:])
            and torch.equal(b, a.index_select(0, idx.to(a.device)))
        )

    bad = [k for lay in plan.layers for k in lay.experts.values() if not rows_equal(ps[k], gs[k])]
    checks["expert_copies"] = {"pass": not bad, "failed": bad, "n": 3 * len(plan.layers)}
    bad = [k for lay in plan.layers for k in (lay.router, *lay.extra) if not rows_equal(ps[k], gs[k])]
    checks["router_copies"] = {"pass": not bad, "failed": bad, "n": sum(1 + len(lay.extra) for lay in plan.layers)}
    bad = [
        k
        for k in ps
        if k not in grown_keys and not (k in gs and ps[k].dtype == gs[k].dtype and torch.equal(ps[k], gs[k]))
    ]
    checks["untouched_weights"] = {
        "pass": not bad and set(ps) == set(gs),
        "failed": bad,
        "n": len(ps) - len(grown_keys),
    }

    bad, empty, aliased, noncontiguous = [], [], [], []
    for lay in plan.layers:
        for role in ROLES:
            k = lay.experts[role]
            whole = gst.get(k, {}).get("buf")
            if isinstance(whole, torch.Tensor) and not whole.is_contiguous():
                noncontiguous.append(k)  # the production CUDA-graph capture needs fixed, contiguous momentum buffers
            seen = set()
            for c, p in enumerate(plan.parent):
                a, b = _expert_buf(pst.get(k, {}), p), _expert_buf(gst.get(k, {}), c)
                if a is None or b is None or b.numel() == 0 or not torch.isfinite(b).all():
                    empty.append((k, c))
                elif a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
                    bad.append((k, c))
                else:
                    ptr = (b.untyped_storage().data_ptr(), b.storage_offset())
                    if ptr in seen:
                        aliased.append((k, c))
                    seen.add(ptr)
    checks["expert_momentum"] = {
        "pass": not bad and not empty and not aliased and not noncontiguous,
        "wrong": bad[:8],
        "empty": empty[:8],
        "aliased": aliased[:8],
        "noncontiguous": noncontiguous,
        "n": plan.new * 3 * len(plan.layers),
    }

    bad = []
    grown_params = dict(grown_model.named_parameters())
    for lay in plan.layers:
        for k in (lay.router, *lay.extra):
            if k not in grown_params:
                continue  # a per-expert buffer: no optimizer state; its row copy is covered by router_copies
            a, b = pst.get(k, {}), gst.get(k, {})
            if not a or set(a) != set(b):
                bad.append((k, "keys"))
                continue
            for key, v in a.items():
                w = b[key]
                if isinstance(v, torch.Tensor) and v.ndim >= 1:
                    if not rows_equal(v, w):
                        bad.append((k, key))
                elif isinstance(v, torch.Tensor):
                    if not torch.equal(v, w):
                        bad.append((k, key))
                elif v != w:
                    bad.append((k, key))
    checks["router_state"] = {"pass": not bad, "failed": bad[:8]}

    bad = []
    for k, a in pst.items():
        if k in grown_keys:
            continue
        b = gst.get(k)
        if (
            b is None
            or set(a) != set(b)
            or any(
                (isinstance(v, torch.Tensor) and not (isinstance(b[key], torch.Tensor) and torch.equal(v, b[key])))
                or (not isinstance(v, torch.Tensor) and v != b[key])
                for key, v in a.items()
            )
        ):
            bad.append(k)
    checks["untouched_state"] = {"pass": not bad, "failed": bad[:8], "n": len(pst) - len(grown_keys)}

    return {
        "checks": checks,
        "pass": all(c["pass"] for c in checks.values()),
        "counts": {
            "layers": len(plan.layers),
            "old": plan.old,
            "new": plan.new,
            "grown_tensors": len(grown_keys),
            "expert_matrices": plan.new * 3 * len(plan.layers),
            "router_rows": plan.new * len(plan.layers),
        },
    }


def carry_records(model, optimizers, layers: tuple[MoELayer, ...]):
    """Team 5 (#1396) record shape: experts[(layer, e, role)] = {"weight": view, "state": {"buf": view}};
    routers[layer] = {"weight", "state"}.

    Views into the live tensors (no clones), so the gate's storage-overlap checks see the real buffers. `layer` is the MoE
    module prefix.
    """
    params = dict(model.named_parameters())
    states = _param_states(model, optimizers)
    experts, routers = {}, {}
    for lay in layers:
        for role in ROLES:
            k = lay.experts[role]
            p, st = params[k], states.get(k, {})
            for e in range(p.shape[0]):
                buf = _expert_buf(st, e)
                experts[lay.prefix, e, role] = {"weight": p[e], "state": {} if buf is None else {"buf": buf}}
        routers[lay.prefix] = {"weight": params[lay.router], "state": dict(states.get(lay.router, {}))}
    return experts, routers
