"""Rollout routing replay (R3) for Team 5's MoE, with zero edits to Team 5's files.

What it does. The rollout copy (for example a quantized sampler) and the learner can pick different top-k experts for
the same token. Replay makes the learner run the rollout's expert CHOICE while keeping its own gate values and expert
weights, so the router (if trainable) and the experts get their normal gradients. Team 5's `MoE.forward`
(teams/05-architecture/harness/week2/model.py) chooses experts on `softmax(router(x)) + router_bias` when
`bias_gamma != 0` and on the plain softmax otherwise; in both cases the gate is the UNBIASED softmax renormalised over
the chosen experts. Replay keeps that split and swaps only the choice.

    with RouteReplay(sampler_model, "record") as rec:           # rollout copy, natural routes
        sampler_model(ids, valid)
    routes = rec.last_routes()                                    # {layer: [B, T, K] long}

    # learner: forward AND backward of each chunk inside its own binding
    def step(k):
        loss_k = loss_fn(learner(ids_chunks[k], valid_chunks[k]))
        loss_k.backward()
        return loss_k.detach()
    outs, rep = replay_chunks(learner, [routes_0, routes_1], step)
    rep.flip_stats()            # share of token-layer top-k sets the learner would have chosen differently

Contract (each rule fails loudly when broken):
  * One route dict per forward. `routes` is one dict (one chunk) or a list of dicts (one per chunk, in order). Inside a
    chunk each MoE layer may run ONE forward; a second forward of the same layer raises unless the chunk is advanced
    with `use_chunk(k)` / `next_chunk()` or `allow_reuse=True` says the caller is scoring the same rows again (for
    example a no-grad old-log-prob pass, then the gradient pass). Equal-shaped chunks can therefore never silently
    reuse chunk 0's routes.
  * Activation-checkpoint recompute is not a new forward. A forward that runs inside a backward pass (detected with
    the autograd engine's graph-task id, the same signal torch.utils.checkpoint uses) replays the bound chunk's routes
    and is not counted, so block checkpointing works inside the scope.
  * Backward runs inside the scope, with the chunk still bound. After `__exit__` the instance forward is gone, so a
    checkpoint recompute would run Team 5's natural routes and the gradient would belong to a different forward than
    the loss (silently, when `bias_gamma != 0`). Every replayed forward that requires grad registers a gradient hook
    that raises if its backward runs after the scope closed or while another chunk is bound. Limit: with
    `use_reentrant=True` checkpointing the first forward runs under no_grad, so no hook exists and that misuse cannot
    be detected; `replay_chunks` keeps backward inside the binding for every checkpoint flavour.
  * Padding. Without `valid`, every position must hold K distinct expert ids in range (pad with any K distinct ids,
    for example 0..K-1). With `valid` ([B, T] bool per chunk), positions where it is False are not validated at all
    (engine-style -1 is fine) and are replaced by 0..K-1; Team 5 multiplies padded rows by 0, so the value there never
    matters. A forward whose own `valid` marks such a position as a real token is reported at scope exit.
  * Route tensors are copied at construction (`long().clone()`), so editing the caller's tensors later cannot bypass
    the range and duplicate checks.

Speed (TSAI run gate). No host read during forward: flip counters are device tensors read once in `flip_stats()`;
routes move to each layer's device once in `__enter__`; replay keeps no per-forward records unless
`record_natural=True`; the Team 5 source hash is computed once per function object.

Not covered: #892's route sampling (A4), auxiliary balance loss (A5) and gate over the chosen logits (A7x): a module
with any of them on is refused at construction and at every scope entry; KV-cached decoding (Team 5's model recomputes
the prefix), expert-parallel or fused dispatch (Team 5 runs a dense einsum over all experts), and `_balance_load`
semantics under replay (it counts the experts actually run; the trainer keeps router_bias frozen during RL).
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path
from functools import lru_cache  # bare decorator: pr-guard reads '+@a.b' as an email
import types
from types import MethodType

import torch
from torch.nn import functional as F

# SHA-256 of inspect.getsource(MoE.forward) for the two Team 5 versions _team5_forward re-implements. Any other source
# makes RouteReplay refuse to attach.
#   current: lab main 0250c4f0 (#892, router-balance arms, all off by default)
#   pre-892: the version before it, which the dry run 2 run folder's sources match (lab main a685a439)
TEAM5_MOE_FORWARD_SHA256 = "12a237ec0ae62ee51498d1fd24972d9e21e20572e3be0a8cf1b1af4538d4b6ce"
TEAM5_MOE_FORWARD_SHA256_PRE_892 = "d8e789ba3f6583911a43b9cd319b4be794f4a64ab19a3a2921b98dc885d08e08"
#   a8: lab main 07fd2e1f (#1093, A8 router-drift log): adds an off-by-default block that keeps router inputs; the
#       routing, gate and expert maths are the same as "current"
TEAM5_MOE_FORWARD_SHA256_A8 = "d50b8fe9598ec38aa128ffab36118235f9829d7e3002a1470ec478900eefec3c"
TEAM5_MOE_FORWARD_SUPPORTED = (TEAM5_MOE_FORWARD_SHA256, TEAM5_MOE_FORWARD_SHA256_PRE_892, TEAM5_MOE_FORWARD_SHA256_A8)
# Team 5 #892 arms that change the choice, the gate rounding or add a loss term; _team5_forward implements none of them.
_UNSUPPORTED_ARMS = (("route_sample", False), ("aux_weight", 0.0), ("gate_over_chosen", False))
REPO = Path(__file__).resolve().parents[3]
TEAM5_MODEL_PY = REPO / "teams" / "05-architecture" / "harness" / "week2" / "model.py"


class RouteReplayError(RuntimeError):
    """Raised for any replay contract violation (shape, layer set, chunk misuse, changed Team 5 source)."""


def load_team5_model_module(model_py=TEAM5_MODEL_PY, name: str = "team5_week2_model_ro"):
    """Import Team 5's model.py by path, read-only (no bytecode written into Team 5's folder). Registered in
    sys.modules so inspect.getsource works on its classes."""
    if name in sys.modules:
        return sys.modules[name]
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    # model.py has relative imports (.arch_arms since #1196): load it as <name>_pkg.model, where <name>_pkg is a bare
    # package whose search path is Team 5's week2 folder, so those imports resolve to the files next to it.
    pkg_name, mod_name = f"{name}_pkg", f"{name}_pkg.model"
    try:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(Path(model_py).resolve().parent)]
        spec = importlib.util.spec_from_file_location(mod_name, str(model_py))
        mod = importlib.util.module_from_spec(spec)
        sys.modules.update({pkg_name: pkg, mod_name: mod, name: mod})
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            for n in [k for k in sys.modules if k == name or k == pkg_name or k.startswith(pkg_name + ".")]:
                del sys.modules[n]
            raise
    finally:
        sys.dont_write_bytecode = old
    return mod


@lru_cache(maxsize=None)
def _source_sha256(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def moe_forward_sha256(moe_cls) -> str:
    """Hash of the class's forward source; cached per function object (a patched forward is a new object)."""
    return _source_sha256(moe_cls.forward)


def _looks_like_moe(mod) -> bool:
    return (type(mod).__name__ == "MoE" and hasattr(mod, "router") and hasattr(mod, "experts")
            and hasattr(mod, "topk"))


def moe_modules(model, moe_cls=None) -> list:
    """Team 5 MoE modules in forward order (blocks[i].moe)."""
    mods, old = [], []
    for name, mod in model.named_modules():
        if moe_cls is not None:
            if isinstance(mod, moe_cls):
                mods.append((name, mod))
        elif _looks_like_moe(mod):
            (mods if hasattr(mod, "router_bias") else old).append((name, mod))
    if old:
        raise RouteReplayError(
            f"{old[0][0]}: Team 5 MoE without `router_bias` (an older model.py, before the loss-free balancer). "
            f"This wrapper re-implements MoE.forward sha256 "
            f"{' or '.join(h[:16] for h in TEAM5_MOE_FORWARD_SUPPORTED)} only; use a Team 5 checkout at or after "
            "saitej/g10-week5-post-training 0a5e4dc8")
    if not mods:
        raise RouteReplayError("no Team 5 MoE module found in model")
    return mods


def _check_arms(mods) -> None:
    """Refuse Team 5 #892 router-balance arms that _team5_forward does not reproduce (A4 sampled choice, A5 auxiliary
    loss, A7x gate over the chosen logits). Checked at construction and again at every scope entry, because Team 5's
    trainer switches route_sample on and off between steps."""
    for name, mod in mods:
        on = [arm for arm, off in _UNSUPPORTED_ARMS if getattr(mod, arm, off) != off]
        if on:
            raise RouteReplayError(f"{name}: Team 5 MoE arm(s) {on} are on; route replay re-implements the default "
                                   "forward only (route_sample off, aux_loss_weight 0, gate_over_chosen off)")


def _team5_forward(self, x, valid, override=None, want_natural=False):
    """Team 5 MoE.forward with one pluggable step, the expert CHOICE. Returns (output, natural_choice or None).

    override None: Team 5's own ops in Team 5's order (bit-identical output; natural choice returned for free).
    override [N, K] long: the gates are the softmax over the chosen experts' router LOGITS. In exact arithmetic that
    equals Team 5's gather-then-renormalise of the full softmax, but it cannot underflow: a replayed set need not hold
    the largest logit, and when it trails by about 104 the full fp32 softmax is exactly 0 there and 0/0 gives NaN.
    want_natural (override only): also return the top-k the learner would have chosen, detached, for flip counting.
    """
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    active = valid.reshape(-1)
    natural = None
    with torch.autocast(device_type=x.device.type, enabled=False):
        logits = F.linear(flat.float(), self.router.weight.float())
        if override is None:
            scores = logits.softmax(-1)
        else:
            gates = logits.gather(-1, override).softmax(-1)
    if override is None:
        if self.balance_gamma != 0.0:
            choice = (scores.detach() + self.router_bias.to(scores.dtype)).topk(self.topk, dim=-1).indices
            gates = scores.gather(-1, choice)
        else:
            gates, choice = scores.topk(self.topk, dim=-1)
        natural = choice
    else:
        choice = override
        if want_natural:
            sd = logits.detach().softmax(-1)
            if self.balance_gamma != 0.0:
                sd = sd + self.router_bias.to(sd.dtype)
            natural = sd.topk(self.topk, dim=-1).indices
    if self.balance_gamma != 0.0 and self.training:
        selected = torch.zeros_like(logits, dtype=torch.bool)
        selected.scatter_(-1, choice, True)
        counts = (selected & active[:, None]).sum(dim=0)
        self._balance_load = counts if self._balance_load is None else self._balance_load + counts
    if self.expert_load is not None and self.training:
        selected = torch.zeros_like(logits, dtype=torch.bool)
        selected.scatter_(-1, choice, True)
        self.expert_load.add_((selected & active[:, None]).sum(dim=0))
    if override is None:
        gates = gates / gates.sum(-1, keepdim=True)
    gate_dense = torch.zeros_like(logits).scatter(-1, choice, gates) * active[:, None]
    Wg = torch.stack([e.gate.weight for e in self.experts])
    Wu = torch.stack([e.up.weight for e in self.experts])
    Wd = torch.stack([e.down.weight for e in self.experts])
    dt = flat.dtype
    if torch.is_autocast_enabled():
        dt = torch.get_autocast_dtype("cuda")
    xe = flat.to(dt)
    hg = torch.einsum("td,ehd->teh", xe, Wg.to(dt))
    hu = torch.einsum("td,ehd->teh", xe, Wu.to(dt))
    y = torch.einsum("teh,edh->ted", F.silu(hg) * hu, Wd.to(dt))
    output = torch.einsum("te,ted->td", gate_dense.float(), y.float()).to(flat.dtype)
    for expert in self.shared:
        output = output + expert(flat) * active[:, None]
    return output.reshape(shape), natural


_GRAPH_TASK_ID = getattr(torch._C, "_current_graph_task_id", None)


def _in_backward() -> bool:
    """True while the autograd engine runs a backward pass on this thread (checkpoint recompute happens there).
    If a future torch drops the hook this returns False: a recompute then counts as a second forward and raises
    loudly (unless allow_reuse=True), never a silent reuse."""
    return _GRAPH_TASK_ID is not None and _GRAPH_TASK_ID() != -1


class RouteReplay:
    """Scoped record/replay of Team 5 MoE routes. A context manager; always restores Team 5's forward on exit.

    record   natural routes; stores the choice per layer per forward call (device tensors, no host copy)
    replay   runs the given routes; see the module docstring for the chunk, backward and padding contract
    """

    MODES = ("record", "replay")

    def __init__(self, model, mode: str, routes=None, *, valid=None, allow_reuse: bool = False,
                 count_flips: bool = True, record_natural: bool = False, moe_cls=None, check_source: bool = True):
        if mode not in self.MODES:
            raise RouteReplayError(f"mode must be one of {self.MODES}")
        if mode == "replay" and routes is None:
            raise RouteReplayError("replay mode needs routes")
        if mode == "record" and routes is not None:
            raise RouteReplayError("record mode takes no routes")
        self.model, self.mode = model, mode
        self.allow_reuse, self.count_flips, self.record_natural = allow_reuse, count_flips, record_natural
        self.mods = moe_modules(model, moe_cls)
        if check_source:
            for name, mod in self.mods:
                got = moe_forward_sha256(type(mod))
                if got not in TEAM5_MOE_FORWARD_SUPPORTED:
                    pinned = ", ".join(h[:16] for h in TEAM5_MOE_FORWARD_SUPPORTED)
                    raise RouteReplayError(
                        f"{name}: Team 5 MoE.forward source changed (sha256 {got[:16]} is not a pinned one: {pinned}); "
                        "re-check _team5_forward against it before replaying")
        _check_arms(self.mods)
        self._chunks, self._valid = [], []
        if routes is not None:
            chunks = [routes] if isinstance(routes, dict) else list(routes)
            if not chunks or not all(isinstance(c, dict) for c in chunks):
                raise RouteReplayError("routes must be a dict {layer: [B, T, K]} or a non-empty list of such dicts")
            if valid is None:
                valids = [None] * len(chunks)
            elif isinstance(valid, torch.Tensor):
                valids = [valid]
            else:
                valids = list(valid)
            if len(valids) != len(chunks):
                raise RouteReplayError(f"{len(chunks)} route chunks but {len(valids)} valid masks")
            for k, (c, v) in enumerate(zip(chunks, valids)):
                r, v = self._validate_chunk(c, v, k)
                self._chunks.append(r)
                self._valid.append(v)
        self.records: list[dict[int, torch.Tensor]] = []
        self._active = False
        self._scope = 0
        self._cur = 0
        self._flip_tok = self._flip_n = None

    # -- construction ------------------------------------------------------------------------------------------
    def _validate_chunk(self, routes: dict, valid, k: int):
        n = len(self.mods)
        if set(routes) != set(range(n)):
            raise RouteReplayError(f"chunk {k}: routes must have exactly layers 0..{n - 1}, got {sorted(routes)}")
        if valid is not None:
            if not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool or valid.dim() != 2:
                raise RouteReplayError(f"chunk {k}: valid must be a bool [B, T] tensor")
            valid = valid.detach().cpu().clone()
        out, shape = {}, None
        for i, (name, mod) in enumerate(self.mods):
            r = routes[i]
            if not isinstance(r, torch.Tensor) or r.dtype not in (torch.int64, torch.int32) or r.dim() != 3:
                raise RouteReplayError(f"chunk {k} layer {i}: routes must be an int [B, T, K] tensor")
            if r.shape[-1] != mod.topk:
                raise RouteReplayError(f"chunk {k} layer {i}: K={r.shape[-1]} but the module routes top-{mod.topk}")
            if shape is None:
                shape = tuple(r.shape[:2])
            elif tuple(r.shape[:2]) != shape:
                raise RouteReplayError(f"chunk {k} layer {i}: shape {tuple(r.shape[:2])} differs from layer 0 {shape}")
            r = r.detach().cpu().long().clone()          # a copy: later edits to the caller's tensor change nothing
            if valid is not None:
                if tuple(valid.shape) != shape:
                    raise RouteReplayError(f"chunk {k}: valid {tuple(valid.shape)} vs routes {shape}")
                r[~valid] = torch.arange(mod.topk)       # padded slots: any distinct ids, multiplied by 0 anyway
            e = len(mod.experts)
            if r.numel() and (int(r.min()) < 0 or int(r.max()) >= e):
                raise RouteReplayError(f"chunk {k} layer {i}: expert index outside [0, {e})")
            s = r.sort(-1).values
            if bool((s[..., 1:] == s[..., :-1]).any()):
                raise RouteReplayError(f"chunk {k} layer {i}: duplicate expert in one token's top-k")
            out[i] = r
        return out, valid

    # -- the patched forward -----------------------------------------------------------------------------------
    def _make_forward(self, i, mod):
        rr = self

        def fwd(this, x, valid):
            if not rr._active or this is not mod:        # a deepcopy taken in scope, or a scope that has closed
                return type(this).forward(this, x, valid)
            in_bwd = _in_backward()
            if rr.mode == "record":
                out, natural = _team5_forward(this, x, valid)
                if not in_bwd:
                    rr._store(i, natural, x.shape)
                return out
            k = rr._cur
            B, T = rr._shapes[k]
            if x.shape[0] != B or x.shape[1] != T:
                raise RouteReplayError(f"layer {i}: chunk {k} routes are {(B, T)} but the input is "
                                       f"{tuple(x.shape[:2])}")
            if not in_bwd:
                if rr._fwd_count[i] and not rr.allow_reuse:
                    raise RouteReplayError(
                        f"layer {i}: second forward in chunk {k}. Advance with use_chunk()/next_chunk() for new rows, "
                        "or pass allow_reuse=True if this forward scores the same rows again")
                rr._fwd_count[i] += 1
            want = (rr.count_flips or rr.record_natural) and not in_bwd
            out, natural = _team5_forward(this, x, valid, rr._dev[k][i], want)
            if want:
                act = valid.reshape(-1)
                if rr.count_flips:
                    diff = (natural.sort(-1).values != rr._dev_sorted[k][i]).any(-1) & act
                    rr._flip_tok[i].add_(diff.sum())
                    rr._flip_n[i].add_(act.sum())
                if rr.record_natural:
                    rr._store(i, natural, x.shape)
            if rr._dev_valid[k] is not None and not in_bwd:
                rr._pad_bad[i] |= (valid.reshape(-1) & ~rr._dev_valid[k][i]).any()
            if out.requires_grad and not in_bwd:
                out.register_hook(functools.partial(rr._on_grad, i, k, rr._scope))
            return out

        fwd._route_replay_owner = rr
        return MethodType(fwd, mod)

    def _store(self, i, choice, shape):
        call = self._rec_calls[i]
        while len(self.records) <= call:
            self.records.append({})
        self.records[call][i] = choice.detach().reshape(shape[0], shape[1], -1)
        self._rec_calls[i] += 1

    def _on_grad(self, i, k, scope, grad):
        if not self._active or scope != self._scope:
            raise RouteReplayError(
                f"layer {i}: backward through a replayed forward ran after its RouteReplay scope closed. Run "
                "backward inside the scope (replay_chunks does): a checkpoint recompute outside it uses Team 5's "
                "natural routes and the gradient would not match the loss")
        if k != self._cur:
            raise RouteReplayError(
                f"layer {i}: backward of chunk {k} ran while chunk {self._cur} is bound; a checkpoint recompute "
                "would replay the wrong chunk. Run each chunk's backward before use_chunk()/next_chunk()")
        return None

    # -- scope -------------------------------------------------------------------------------------------------
    def __enter__(self):
        if self._active:
            raise RouteReplayError("RouteReplay is not re-entrant")
        _check_arms(self.mods)
        n = len(self.mods)
        devs = [mod.router.weight.device for _, mod in self.mods]
        # routes move to each layer's device once here, flattened to [N, K] (and pre-sorted for flip counting)
        self._dev = [[c[i].to(devs[i]).reshape(-1, c[i].shape[-1]) for i in range(n)] for c in self._chunks]
        self._dev_sorted = ([[r.sort(-1).values for r in ch] for ch in self._dev] if self.count_flips
                            else [None] * len(self._dev))
        self._dev_valid = [None if v is None else [v.reshape(-1).to(devs[i]) for i in range(n)] for v in self._valid]
        self._shapes = [tuple(c[0].shape[:2]) for c in self._chunks]
        self._flip_tok = [torch.zeros((), dtype=torch.long, device=d) for d in devs]
        self._flip_n = [torch.zeros((), dtype=torch.long, device=d) for d in devs]
        self._pad_bad = [torch.zeros((), dtype=torch.bool, device=d) for d in devs]
        self._fwd_count = [0] * n
        self._rec_calls = [0] * n
        self._cur = 0
        self._saved = []
        try:
            for i, (name, mod) in enumerate(self.mods):
                cur = mod.__dict__.get("forward")
                if cur is not None:
                    owner = getattr(getattr(cur, "__func__", None), "_route_replay_owner", None)
                    stale = owner is not None and (not owner._active or
                                                   all(m is not mod for _, m in owner.mods))
                    if not stale:
                        raise RouteReplayError(f"{name} already has an instance forward (nested replay?)")
                    del mod.__dict__["forward"]          # left on a deepcopy by an earlier scope: inert, remove it
                mod.forward = self._make_forward(i, mod)
                self._saved.append(mod)
        except BaseException:
            self._restore()
            raise
        self._scope += 1
        self._active = True
        return self

    def _restore(self):
        for mod in getattr(self, "_saved", []):
            mod.__dict__.pop("forward", None)
        self._saved = []
        self._active = False

    def __exit__(self, exc_type, exc, tb):
        self._restore()
        if exc_type is None and any(v is not None for v in self._valid):
            bad = [i for i, f in enumerate(self._pad_bad) if bool(f)]     # one host read per scope, not per forward
            if bad:
                raise RouteReplayError(f"layers {bad}: a position with valid=False in the routes ran as a real "
                                       "token (the forward's valid mask differs from the one given with the routes)")
        return False

    # -- chunks ------------------------------------------------------------------------------------------------
    @property
    def n_chunks(self) -> int:
        return len(self._chunks)

    @property
    def current_chunk(self) -> int:
        return self._cur

    def use_chunk(self, k: int):
        if self.mode != "replay" or not self._active:
            raise RouteReplayError("use_chunk needs an active replay scope")
        if not 0 <= k < len(self._chunks):
            raise RouteReplayError(f"chunk {k} out of range (have {len(self._chunks)})")
        self._cur = k
        self._fwd_count = [0] * len(self.mods)

    def next_chunk(self):
        self.use_chunk(self._cur + 1)

    # -- results -----------------------------------------------------------------------------------------------
    def last_routes(self) -> dict[int, torch.Tensor]:
        if not self.records:
            raise RouteReplayError("nothing recorded")
        rec = self.records[-1]
        if set(rec) != set(range(len(self.mods))):
            raise RouteReplayError("last forward call did not reach every MoE layer")
        return rec

    def flip_stats(self) -> dict:
        """Share of token-layer top-k SETS the learner would have chosen differently (replay, count_flips=True).
        The only host read of the counters."""
        if self._flip_tok is None:
            raise RouteReplayError("flip_stats needs a replay scope that has been entered")
        tok = torch.stack([t.cpu() for t in self._flip_tok]).double()
        n = torch.stack([t.cpu() for t in self._flip_n]).double()
        return {"per_layer": (tok / n.clamp_min(1)).tolist(), "overall": float(tok.sum() / n.sum().clamp_min(1)),
                "tokens": int(n.sum())}


def replay_chunks(model, chunks, step, *, valid=None, **kw):
    """Run `step(k)` for every route chunk k inside one replay scope with chunk k bound. `step` must do the chunk's
    forward AND backward (so a checkpoint recompute replays the right routes). Returns ([step results], RouteReplay)."""
    chunks = [chunks] if isinstance(chunks, dict) else list(chunks)
    outs = []
    with RouteReplay(model, "replay", chunks, valid=valid, **kw) as rep:
        for k in range(len(chunks)):
            rep.use_chunk(k)
            outs.append(step(k))
    return outs, rep


def route_set_flip_rate(a: dict, b: dict, valid: torch.Tensor | None = None) -> dict:
    """Share of token-layer top-k SETS that differ between two route dicts (order inside top-k ignored)."""
    per = []
    for i in sorted(a):
        x, y = a[i].sort(-1).values, b[i].to(a[i].device).sort(-1).values
        d = (x != y).any(-1)
        if valid is not None:
            d = d[valid.to(d.device).bool()]
        per.append(float(d.float().mean()))
    return {"per_layer": per, "overall": sum(per) / len(per)}
