"""V5 optimizers: hybrid Muon + AdamW built from v5/optim/groups.py.  [v5prod/v5/optim/optim.py]

SOURCES: lab harness/week2/optim.py (repo_bal; Muon batched path, `zeropower_batched`, NS coefficients (3.4445, -4.7750, 2.0315), momentum 0.95 Nesterov, 5 NS steps; read-only copy
in tests/ref/lab_optim.py) and T6 `newton_schulz_fast.py` (copied unchanged to v5/optim/ns_fast.py; chunked Newton-Schulz, NOT landed in the lab repo: used only behind ns_impl="chunked").
CHANGES vs lab: (1) param groups come from groups.py (one Muon or AdamW optimizer per kind, each torch param group carrying its own lr multiplier, weight decay and eps).
(2) Muon accepts 3-D routed-expert tensors [E, d, h]: each expert matrix is orthogonalised separately (batched NS over dim 0), momentum is kept per tensor, the scale rule is applied per
slice with that slice's (rows, cols). A step on [E,d,h] equals E separate 2-D steps (gate). (3) `ns_dtype`: "auto" (lab rule: bf16 where native, else fp32; CPU = bf16) or "fp32".
(4) `ns_impl`: "stock" (whole stack at once, exactly the lab code) or "chunked" (T6: `chunk` matrices per batched matmul with the update added chunk by chunk; same maths, lower peak memory).
Default stock. (5) decoupled weight decay on Muon groups with weight_decay > 0 (lab: none); AdamW groups use the group's decay flag. (6) lr is set per step by v5.sched.lr.LRPeaks.apply (WSD multiplier); the peak is held by LRPeaks, never in a param group.

UPDATE SCALE RULE (cfg scale_rule): "lab" (default) = lr * max(1, rows/cols)**0.5, rows/cols of the matrix (or expert slice) as stored; this is the lab rule and the V4/V5 5-seed results used it.
"moonlight" = lr * 0.2 * max(rows, cols)**0.5 (Moonlight, arXiv 2502.16982: matches AdamW update RMS 0.2, so one lr serves Muon and AdamW); an X25 arm, off by default.
The Newton-Schulz transposition (work on the wide side) is applied inside NS, so rows/cols in the rule are the stored shape, as in the lab.
Weight decay values and learning rates are NOT decided here: they come from cfg (X25 sweeps them).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from v5.optim import ns_fast
from v5.optim.groups import Group

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _native_bf16(t: torch.Tensor) -> bool:
    if not t.is_cuda:
        return True
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.get_device_capability()[0] >= 8


def zeropower_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7, ns_dtype: str = "auto") -> torch.Tensor:
    """lab zeropower_batched for a stack G[n, rows, cols] (identical maths; ns_dtype='fp32' forces float32)."""
    a, b, c = NS_COEFFS
    X = G.to(torch.float32 if (ns_dtype == "fp32" or not _native_bf16(G)) else torch.bfloat16)
    transpose = X.size(1) > X.size(2)
    if transpose:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + eps)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.transpose(1, 2) if transpose else X


def update_alpha(lr: float, rows: int, cols: int, rule: str) -> float:
    if rule == "lab":
        return -lr * max(1.0, rows / cols) ** 0.5
    if rule == "moonlight":
        return -lr * 0.2 * max(rows, cols) ** 0.5
    raise ValueError(f"scale_rule {rule!r}")




# IDLE-EXPERT GUARD (the lead 30 Nov, student review; Team 5 #875/#919 MUON_IDLE_GUARD). A matrix slice (one expert of a [E, r, c] stack, or a whole 2-D matrix) whose
# gradient is exactly zero this step (no tokens routed) gets NO momentum update, NO Newton-Schulz update and NO weight decay. Before: the Nesterov lerp gave
# beta * buf for the idle slice and NS rescaled that to a full-size update (probe: an idle expert moved 0.78 of its norm in 5 idle steps, an active one 0.58).
# Branch-free and sync-free (torch.where on a device mask, no .item()), so the GraphMuon capture stays valid. Active slices are bit-identical to the old
# kernels (torch.lerp / torch.where pick the same values as _foreach_lerp; gate tests/gates/test_muon_idle_guard.py). A zero NS input gives an exact zero NS
# output (Frobenius normalisation 0 / (0 + eps), then odd polynomials), so masking the NS input is enough.
# INTENDED (the lead 30 Nov, Team 5 #919 rule): an idle slice keeps its old momentum unchanged until it is active again (no decay while idle); gate G1 locks it.
def slice_active(gr: torch.Tensor) -> torch.Tensor:
    """bool mask, [E, 1, 1] for a 3-D stack, [1, 1] for a 2-D matrix: True where the slice has any non-zero gradient"""
    return gr.ne(0).flatten(-2).any(-1)[..., None, None]


def guarded_momentum_(bufs, grads, momentum, nesterov):
    """momentum update in place on bufs (idle slices untouched); returns the NS inputs (zero on idle slices)"""
    out = []
    for b, gr in zip(bufs, grads):
        m = slice_active(gr)
        b.copy_(torch.where(m, torch.lerp(b, gr, 1 - momentum), b))
        out.append(torch.where(m, torch.lerp(gr, b, momentum) if nesterov else b, 0.0))
    return out


def guarded_decay_(ps, factor):
    """decoupled weight decay p *= factor on active slices only (idle slices untouched)"""
    for p in ps:
        p.mul_(torch.where(slice_active(p.grad), factor, 1.0).to(p.dtype))


class _GraphCompute:
    """X37 port to v5prod (the lead 30 Nov, the lead "I need muon and that should be fast"): GraphMuon. The Muon update is split into
    compute (momentum lerps + Newton-Schulz: reads only gradients and momentum buffers, no lr, no parameter, no host sync, so it is graph-capturable) and an
    eager apply (weight decay, the lr-scaled add, and for ZeroMuon the all_gather). On CUDA, WARM eager steps run, then compute is captured once in a CUDA graph
    and replayed every step; a recapture happens when an input address, the set of inputs or a baked hyper-parameter (momentum, nesterov, ns_steps, ns_dtype)
    changes. On CPU the split path runs eagerly (gate: bit-exact to the eager step). Gradients must keep fixed addresses: zero_grad keeps the Muon gradients
    as zero tensors (set_to_none=False) while the graph impl is active. A Muon parameter that gets no gradient in a step keeps a zero
    gradient; the IDLE-EXPERT GUARD (slice_active above, the lead 30 Nov) then leaves its weights, momentum and decay untouched, per expert slice, branch-free. Cost: the Muon gradients stay resident through the forward (peak memory + their size) and the graph pool keeps the
    NS workspace. impl "eager" (the flag) is the previous step exactly.
    GPU gate (tests/gpu/gpu_muon_graph_v5.py, 30 Nov, a consumer GPU): bit-exact to eager at all 8 steps; median step at d 4096 shapes Muon eager 92.2 ms vs
    graph 87.0 ms (-5.6%), ZeroMuon 94.0 vs 87.6 ms (-6.8%). The bench proxy's larger gain came from its small matrices, where launch overhead dominates."""
    WARM = 3
    _GRAPH_OK = False

    def _gc_init(self, impl):
        if impl not in ("graph", "eager"):
            raise ValueError("muon impl in {graph, eager}")
        self.muon_impl = impl
        self._gc_reset(); self._gc_said = set()

    def _gc_reset(self):
        self._gc_n, self._gc_graph, self._gc_key, self._gc_s, self._gc_U = 0, None, None, None, None

    def _gc_active(self) -> bool:
        return self._GRAPH_OK and getattr(self, "muon_impl", "eager") == "graph"

    def _gc_note(self, why):
        if why not in self._gc_said:
            self._gc_said.add(why); print(f"{type(self).__name__}: graph impl, eager compute ({why})", flush=True)

    def _gc_hyper(self):
        return tuple((g["momentum"], g["nesterov"], g["ns_steps"], g["ns_dtype"]) for g in self.param_groups)

    def _gc_run(self, compute, inputs, dev):
        if dev.type != "cuda":
            self._gc_note("not on CUDA"); return compute()
        self._gc_n += 1
        if self._gc_n < self.WARM:
            return compute()
        if self._gc_n == self.WARM:                     # last warm step on the capture stream (cuBLAS workspace for that stream), a real eager step
            self._gc_s = torch.cuda.Stream(); self._gc_s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._gc_s):
                U = compute()
            torch.cuda.current_stream().wait_stream(self._gc_s); return U
        sig = (self._gc_hyper(), tuple((t.data_ptr(), tuple(t.shape), t.dtype) for t in inputs))
        if self._gc_graph is None or sig != self._gc_key:
            if self._gc_graph is not None:
                print(f"{type(self).__name__}: graph inputs changed: recapture", flush=True)
            s = self._gc_s; s.wait_stream(torch.cuda.current_stream())
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):         # records only; the replay below is this step's real compute
                self._gc_U = compute()
            torch.cuda.current_stream().wait_stream(s)
            self._gc_graph, self._gc_key = g, sig
            print(f"{type(self).__name__}: captured the Muon compute ({len(inputs) // 2} gradient/momentum pairs)", flush=True)
        self._gc_graph.replay()
        return self._gc_U

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=False if self._gc_active() else set_to_none)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict); self._gc_reset()     # new momentum tensors: warm again, then recapture


class Muon(_GraphCompute, torch.optim.Optimizer):
    _GRAPH_OK = True

    def __init__(self, params, lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0, scale_rule="lab", ns_impl="stock", ns_dtype="auto", chunk=8, impl="graph"):
        if ns_impl not in ("stock", "chunked") or scale_rule not in ("lab", "moonlight") or ns_dtype not in ("auto", "fp32"):
            raise ValueError("ns_impl in {stock, chunked}; scale_rule in {lab, moonlight}; ns_dtype in {auto, fp32}")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay, scale_rule=scale_rule,
                                      ns_impl=ns_impl, ns_dtype=ns_dtype, chunk=chunk))
        self._gc_init(impl)              # X37 port: "graph" (default) | "eager" (the previous step, the flag)

    @torch.no_grad()
    def step(self, closure=None):
        if not self._gc_active():
            return self._step_eager()
        if any(g["ns_impl"] != "stock" for g in self.param_groups):
            self._gc_note("ns_impl chunked: not graph-split"); return self._step_eager()
        plan = []
        for g in self.param_groups:
            by_shape: Dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is None:
                    continue
                if p.ndim not in (2, 3):
                    raise ValueError(f"Muon parameter must be 2-D or 3-D, got {tuple(p.shape)}")
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            plan += [(g, shape, ps) for (shape, _), ps in by_shape.items()]
        if not plan:
            return

        def compute():                                   # the eager step's kernels, in its order, without lr / weight decay / the add
            out = []
            for g, shape, ps in plan:
                bufs = [self.state[p]["buf"] for p in ps]; grads = [p.grad for p in ps]
                gs = guarded_momentum_(bufs, grads, g["momentum"], g["nesterov"])   # idle-expert guard
                if len(shape) == 3:
                    out += [zeropower_batched(gr, g["ns_steps"], ns_dtype=g["ns_dtype"]) for gr in gs]
                else:
                    out.append(zeropower_batched(torch.stack(gs), g["ns_steps"], ns_dtype=g["ns_dtype"]))
            return out
        Us = self._gc_run(compute, [t for _, _, ps in plan for p in ps for t in (p.grad, self.state[p]["buf"])], plan[0][2][0].device)
        k = 0
        for g, shape, ps in plan:                        # eager apply: weight decay, then p += alpha * U (as _apply, stock)
            if g["weight_decay"]:
                guarded_decay_(ps, 1 - g["lr"] * g["weight_decay"])
            rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])
            alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
            if len(shape) == 3:
                for p in ps:
                    p.add_(Us[k].to(p.dtype), alpha=alpha); k += 1
            else:
                U = Us[k]; k += 1
                torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)

    @torch.no_grad()
    def _step_eager(self, closure=None):
        for g in self.param_groups:
            by_shape: Dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is None:                      # like AdamW: no gradient, no update, momentum kept
                    continue
                if p.ndim not in (2, 3):
                    raise ValueError(f"Muon parameter must be 2-D or 3-D, got {tuple(p.shape)}")
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for (shape, _), ps in by_shape.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                gs = guarded_momentum_(bufs, grads, g["momentum"], g["nesterov"])   # idle-expert guard
                if g["weight_decay"]:
                    guarded_decay_(ps, 1 - g["lr"] * g["weight_decay"])
                rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])   # red-team H4: experts are stored [E, in, out]; the rule uses the nn.Linear [out, in] view
                alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
                self._apply(ps, gs, shape, alpha, g)

    @staticmethod
    def _apply(ps, gs, shape, alpha, g):
        steps, nsd = g["ns_steps"], g["ns_dtype"]
        t6dt = "fp32" if nsd == "fp32" else None
        if len(shape) == 3:                              # one tensor = a stack of E matrices; each tensor is its own stack
            for p, gr in zip(ps, gs):
                if g["ns_impl"] == "stock":
                    p.add_(zeropower_batched(gr, steps, ns_dtype=nsd).to(p.dtype), alpha=alpha)
                else:                                    # T6: orthogonalise `chunk` experts at a time and add them in
                    for i in range(0, gr.size(0), g["chunk"]):
                        p[i:i + g["chunk"]].add_(ns_fast.zeropower_batched(gr[i:i + g["chunk"]], steps, dtype=t6dt).to(p.dtype), alpha=alpha)
            return
        if g["ns_impl"] == "stock":
            U = zeropower_batched(torch.stack(gs), steps, ns_dtype=nsd)
            torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)
        else:
            ns_fast.muon_update(gs, ps, alpha, steps=steps, chunk=g["chunk"], dtype=t6dt)


class Optimizers:
    """Muon and AdamW behind one zero_grad()/step()/state_dict()/load_state_dict()."""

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

    @property
    def param_groups(self):
        return [pg for _, o in self.named for pg in o.param_groups]


def build_optimizers(groups: Dict[str, Group], cfg: dict) -> Optimizers:
    """cfg keys: zero1 (X38.3, default False), overlap (X38.3b, default False), muon_lr, adamw_lr, betas, eps, weight_decay (AdamW decay groups), muon_wd (default 0), scale_rule, ns_impl, ns_dtype, chunk, mhc_eps (None = the group's 1e-8).
    One torch param group per non-empty Group, named, with lr = peak * group.lr_mult. The peak rate is NOT stored in the param groups: v5/sched/lr.py LRPeaks holds it (the base_lr-in-param_group pattern is the resume bug of arch doc section 6)."""
    mg, ag = [], []
    for g in groups.values():
        if not g.params:
            continue
        if g.optimizer == "muon":
            frozen = [n for n, p in g.params if not p.requires_grad]
            if frozen:                                                         # the lead 30 Nov: GraphMuon gives a param without a grad a zero-grad step
                raise ValueError(f"Muon group {g.name} holds requires_grad=False parameters {frozen[:4]}: a frozen parameter must not be in a Muon group")
            if "muon_wd" not in cfg:
                raise ValueError("cfg needs an explicit muon_wd (red-team M7: Muon weight decay must be a decision, not a silent 0)")
            mg.append(dict(params=[p for _, p in g.params], name=g.name, lr=cfg["muon_lr"] * g.lr_mult,
                           weight_decay=cfg["muon_wd"] if g.weight_decay else 0.0, in_out=bool(g.batched)))
        else:
            eps = cfg["eps"] if g.eps is None else cfg.get("mhc_eps", g.eps) or g.eps
            ag.append(dict(params=[p for _, p in g.params], name=g.name, lr=cfg["adamw_lr"] * g.lr_mult, eps=eps,
                           weight_decay=cfg["weight_decay"] if g.weight_decay else 0.0))
    named = []
    if mg:
        MuonCls = Muon
        if cfg.get("zero1", False):                                            # X38.3: ZeRO-1 (owner-only Muon momentum, partitioned AdamW state)
            from v5.optim.muon_zero import ZeroMuon as MuonCls
        if cfg.get("overlap", False):                                          # X38.3b: momentum + owned NS in the DDP comm hook (call opt.named muon .attach(ddp))
            if cfg.get("zero1", False):
                from v5.optim.muon_zero import ZeroOverlapMuon as MuonCls
            else:
                from v5.optim.muon_overlap import OverlapMuon as MuonCls
        named.append(("muon", MuonCls(mg, lr=cfg["muon_lr"], scale_rule=cfg.get("scale_rule", "lab"), ns_impl=cfg.get("ns_impl", "stock"),
                                   ns_dtype=cfg.get("ns_dtype", "auto"), chunk=cfg.get("chunk", 8), impl=cfg.get("muon_impl", "graph"))))   # X37 port: graph default, eager flag
    if ag:
        AdamCls = torch.optim.AdamW
        if cfg.get("zero1", False):
            from v5.optim.muon_zero import ZeroAdamW as AdamCls
        named.append(("adamw", AdamCls(ag, lr=cfg["adamw_lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"], weight_decay=cfg["weight_decay"])))
    return Optimizers(named)


def set_lr_scale(opt, scale):
    raise RuntimeError("removed: use v5.sched.lr.LRPeaks.apply(opt, scale); the peak must not live in the param groups (arch doc section 6)")
