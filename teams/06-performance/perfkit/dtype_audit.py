"""T06 R4: bf16 dtype audit of one training step: every fp32 island, per component.

    report = audit_step(model, step, optimizers=[opt])       # step(region) runs ONE full training step
    print(report.markdown())

`step` is the caller's own training step (forward, loss, backward, optimizer step), so the audit runs on whatever
step the config builds; nothing here knows the model. It is called once, as `step(region)`. Ops after backward and
outside every module are labelled after_backward (the optimizer step, clipping, the copy back to bf16); a step that
wants finer labels wraps parts in `with region("name"):`.

What is recorded, for every aten op of that one step (TorchDispatchMode, so the ops inside composite and custom
autograd ops are seen too):
  - the phase: forward | backward | after_backward | a region name
  - the component: the module whose forward is running (forward), or whose forward created the autograd node that
    is running (backward, via torch._C._current_autograd_node); "<outside>" for ops of no module (e.g. a loss
    computed outside the model)
  - the output dtype and the input float dtypes, the op count and the output elements
An fp32 island is an op whose floating output is wider than `compute_dtype` (fp32 or fp64 when compute is bf16).
Casts (`_to_copy`, `copy_`) are marked up (to a wider float), down, or same; views (detach, t, expand, ...) are
marked view and are not islands.

Plus the state the step keeps: each parameter's dtype and its gradient's dtype (taken at the first op after
backward, i.e. what the optimizer reads) and every floating tensor in each optimizer's state.

Components are module paths with layer indices folded (`layers.3.attn` -> `layers.*.attn`), so a layer type is one
row; `component=` takes another mapping.
"""
from __future__ import annotations

import contextlib
import re
from collections import defaultdict
from dataclasses import dataclass, field

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

CASTS = {"aten._to_copy.default", "aten.copy_.default", "aten._to_copy", "aten.copy_"}
_WIDTH = {torch.float64: 64, torch.float32: 32, torch.bfloat16: 16, torch.float16: 16}


def fold_indices(path: str) -> str:
    """'body.layers.3.attn.q' -> 'body.layers.*.attn.q' (one row per layer type)."""
    return re.sub(r"\.\d+(?=\.|$)", ".*", path) if path else path


def _floats(xs):
    return [x for x in tree_flatten(xs)[0] if isinstance(x, torch.Tensor) and x.is_floating_point()]


@dataclass
class OpRow:
    phase: str
    component: str
    module: str              # class name of the innermost module ('' outside)
    op: str
    out_dtype: str
    in_dtypes: str
    cast: str                # '' | up | down | same
    count: int = 0
    elements: int = 0


@dataclass
class DtypeReport:
    compute_dtype: str
    ops: list = field(default_factory=list)             # OpRow
    params: list = field(default_factory=list)          # dict(name, component, shape, dtype, grad_dtype)
    opt_state: list = field(default_factory=list)       # dict(optimizer, param, key, dtype, shape)

    def islands(self):
        """Ops with a floating output wider than the compute dtype (views such as detach / t / expand excluded:
        they compute nothing and only carry the dtype of the op that made their input)."""
        w = _WIDTH[getattr(torch, self.compute_dtype)]
        return [r for r in self.ops if r.cast != "view" and _WIDTH.get(getattr(torch, r.out_dtype, None), 0) > w]

    def summary(self):
        """Per (phase, component): ops, island ops, island output elements, all output elements."""
        islands = {id(r) for r in self.islands()}
        agg = defaultdict(lambda: [0, 0, 0, 0])
        for r in self.ops:
            a = agg[(r.phase, r.component)]
            a[0] += r.count
            a[3] += r.elements
            if id(r) in islands:
                a[1] += r.count
                a[2] += r.elements
        return {k: dict(ops=v[0], island_ops=v[1], island_elements=v[2], elements=v[3]) for k, v in agg.items()}

    def to_dict(self):
        return {"compute_dtype": self.compute_dtype, "ops": [r.__dict__ for r in self.ops],
                "params": self.params, "opt_state": self.opt_state,
                "summary": [dict(phase=p, component=c, **v) for (p, c), v in sorted(self.summary().items())]}

    def markdown(self, max_island_rows=200):
        lines = [f"compute dtype: {self.compute_dtype}", "",
                 "| phase | component | ops | fp32 ops | fp32 out elements | share of out elements |", "|---|---|---|---|---|---|"]
        for (p, c), v in sorted(self.summary().items(), key=lambda kv: (kv[0][0], -kv[1]["island_elements"])):
            share = v["island_elements"] / v["elements"] if v["elements"] else 0.0
            lines.append(f"| {p} | {c or '<root>'} | {v['ops']} | {v['island_ops']} | {v['island_elements']} | {share:.3f} |")
        lines += ["", "| phase | component | module | op | out | in | cast | count | out elements |", "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(self.islands(), key=lambda r: (r.phase, r.component, -r.elements))[:max_island_rows]:
            lines.append(f"| {r.phase} | {r.component or '<root>'} | {r.module} | {r.op} | {r.out_dtype} | {r.in_dtypes} "
                         f"| {r.cast} | {r.count} | {r.elements} |")
        by = defaultdict(lambda: [0, 0])
        for p in self.params:
            k = (p["dtype"], p["grad_dtype"])
            by[k][0] += 1
            by[k][1] += p["numel"]
        lines += ["", "| param dtype | grad dtype | tensors | elements |", "|---|---|---|---|"]
        lines += [f"| {d} | {g} | {n} | {e} |" for (d, g), (n, e) in sorted(by.items())]
        st = defaultdict(lambda: [0, 0])
        for s in self.opt_state:
            k = (s["optimizer"], s["key"], s["param_dtype"], s["dtype"])
            st[k][0] += 1
            st[k][1] += s["numel"]
        lines += ["", "| optimizer | state | param dtype | state dtype | tensors | elements |", "|---|---|---|---|---|---|"]
        lines += [f"| {o} | {k} | {pd} | {d} | {n} | {e} |" for (o, k, pd, d), (n, e) in sorted(st.items())]
        return "\n".join(lines)


class _Recorder(TorchDispatchMode):
    def __init__(self, audit):
        super().__init__()
        self.a = audit

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        a = self.a
        if a.paused:
            return out
        outs = _floats(out)
        if not outs:
            return out
        node = torch._C._current_autograd_node()
        if node is not None:
            phase = "backward"
            a.seen_backward = True
            path = a.node_path.get(node, "<outside>")
        else:
            if a.seen_backward and not a.stack:
                a.snapshot_grads()          # backward is over: the gradients the optimizer will read
            phase = a.regions[-1] if a.regions else ("after_backward" if a.seen_backward and not a.stack else "forward")
            path = a.stack[-1] if a.stack else "<outside>"
        ins = sorted({str(t.dtype).replace("torch.", "") for t in _floats((args, kwargs))})
        name = str(func)
        for o in outs[:1]:      # ops with several float outputs: the first one carries the dtype decision
            od = str(o.dtype).replace("torch.", "")
            cast = "view" if getattr(func, "is_view", False) else ""
            if name in CASTS:
                src = [t for t in _floats(args)[:1]] if name.startswith("aten._to_copy") else _floats(args)[1:2]
                if src:
                    wi, wo = _WIDTH.get(src[0].dtype, 0), _WIDTH.get(o.dtype, 0)
                    cast = "up" if wo > wi else "down" if wo < wi else "same"
            comp = a.component(path) if path not in ("<outside>",) else path
            key = (phase, comp, a.cls.get(path, ""), name, od, ",".join(ins), cast)
            row = a.rows.get(key)
            if row is None:
                row = a.rows[key] = OpRow(*key)
            row.count += 1
            row.elements += o.numel()
        return out


class _Audit:
    def __init__(self, model, component):
        self.model, self.component = model, component
        self.stack, self.regions, self.rows, self.node_path, self.paused = [], [], {}, {}, False
        self.names = {m: n for n, m in model.named_modules()}
        self.cls = {n: type(m).__name__ for n, m in model.named_modules()}
        self.grad_dtypes = None
        self.seen_backward = False
        self.seq0 = []                 # per open module call: the autograd sequence number when its forward began

    def _seq_now(self):
        """The next autograd sequence number on this thread (a throwaway one-op graph, not recorded)."""
        if not torch.is_grad_enabled():
            return None
        self.paused = True
        try:
            with torch.enable_grad():
                return (torch.zeros(1, requires_grad=True) * 1).grad_fn._sequence_nr()
        finally:
            self.paused = False

    def snapshot_grads(self):
        if self.grad_dtypes is None:
            self.grad_dtypes = {id(p): (str(p.grad.dtype).replace("torch.", "") if p.grad is not None else "none")
                                for p in self.model.parameters()}

    def pre(self, mod, args):
        name = self.names.get(mod)
        if name is not None:
            self.stack.append(name)
            self.seq0.append(self._seq_now())

    def post(self, mod, args, out):
        name = self.names.get(mod)
        if name is None:
            return
        # claim the autograd nodes this module's forward created: walk back from its outputs, stopping at nodes an
        # inner module already claimed and at nodes created before this forward began (the inputs' history)
        seq0 = self.seq0.pop() if self.seq0 else None
        # Walk back from the outputs to the nodes this call's forward created (sequence number >= seq0). A node a
        # child module already claimed keeps its (innermost) owner, but the walk goes through it to reach the
        # parent's own nodes behind it.
        todo, seen = [t.grad_fn for t in _floats(out) if t.grad_fn is not None], set()
        while todo:
            n = todo.pop()
            if n is None or n in seen:
                continue
            seen.add(n)
            if seq0 is not None and type(n).__name__ != "AccumulateGrad" and n._sequence_nr() < seq0:
                continue
            self.node_path.setdefault(n, name)
            todo.extend(f for f, _ in n.next_functions if f is not None)
        if self.stack and self.stack[-1] == name:
            self.stack.pop()

    @contextlib.contextmanager
    def region(self, label):
        if self.seen_backward:
            self.snapshot_grads()
        self.regions.append(label)
        try:
            yield
        finally:
            self.regions.pop()


def audit_step(model, step, *, optimizers=(), compute_dtype=torch.bfloat16, component=fold_indices) -> DtypeReport:
    """Run step(region) once under the recorder and return the report (see the module docstring)."""
    a = _Audit(model, component)
    h1 = torch.nn.modules.module.register_module_forward_pre_hook(a.pre)
    h2 = torch.nn.modules.module.register_module_forward_hook(a.post)
    try:
        with _Recorder(a):
            step(a.region)
    finally:
        h1.remove()
        h2.remove()
    rep = DtypeReport(str(compute_dtype).replace("torch.", ""), ops=list(a.rows.values()))
    grads = a.grad_dtypes or {}
    for n, p in model.named_parameters():
        mod = n.rsplit(".", 1)[0] if "." in n else ""
        rep.params.append(dict(name=n, component=component(mod), shape=list(p.shape), numel=p.numel(),
                               dtype=str(p.dtype).replace("torch.", ""), grad_dtype=grads.get(id(p), "not taken")))
    pname = {id(p): n for n, p in model.named_parameters()}
    for i, opt in enumerate(optimizers):
        oname = type(opt).__name__
        for p, st in opt.state.items():
            for k, v in st.items():
                if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dim() > 0:
                    rep.opt_state.append(dict(optimizer=f"{i}:{oname}", param=pname.get(id(p), "?"), key=k,
                                              param_dtype=str(p.dtype).replace("torch.", ""),
                                              dtype=str(v.dtype).replace("torch.", ""), shape=list(v.shape),
                                              numel=v.numel()))
    return rep


# ------------------------------------------------------------------------------ profile per component

class _Labeller(TorchDispatchMode):
    """Wraps every aten op in a profiler range 'R4|phase|component' (the same attribution as the audit)."""

    def __init__(self, audit):
        super().__init__()
        self.a = audit

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        a = self.a
        if a.paused:
            return func(*args, **(kwargs or {}))
        node = torch._C._current_autograd_node()
        if node is not None:
            a.seen_backward = True
            label = f"R4|backward|{a.component(a.node_path.get(node, '<outside>')) if node in a.node_path else '<outside>'}"
        else:
            if a.regions:
                phase = a.regions[-1]
            else:
                phase = "after_backward" if a.seen_backward and not a.stack else "forward"
            path = a.stack[-1] if a.stack else "<outside>"
            label = f"R4|{phase}|{a.component(path) if path != '<outside>' else path}"
        with torch.autograd.profiler.record_function(label):
            return func(*args, **(kwargs or {}))


def profile_step(model, step, *, component=fold_indices, device=None) -> list:
    """Time per (phase, component) of one call of step(region), from torch.profiler.

    Each aten op runs inside a range named by its phase and component (as in audit_step), and each module forward
    inside 'R4|forward|<component>' too, so kernels launched outside aten (Triton, fla) in a module's forward are
    still that module's. A kernel's time goes to its nearest labelled ancestor; backward kernels with no aten op
    above them go to their autograd node ('backward|node:<Name>'); the rest is 'unlabelled'.
    On CUDA the time is kernel time from the profiler trace: each kernel (and memcpy / memset) is matched to the CPU
    launch call with the same correlation id, and that call to the innermost labelled range around it on its thread;
    every kernel is counted once, so the rows add up to the step's kernel time. On CPU it is the self time of aten ops
    (a smoke check only, not a profile). Returns rows sorted by time: phase, component, ms, share."""
    from torch.profiler import ProfilerActivity, profile

    device = device or next(model.parameters()).device
    cuda = device.type == "cuda"
    a = _Audit(model, component)
    ranges = []

    def pre(mod, args):
        name = a.names.get(mod)
        if name is None:
            return
        a.pre(mod, args)
        r = torch.autograd.profiler.record_function(f"R4|forward|{component(name)}")
        r.__enter__()
        ranges.append(r)

    def post(mod, args, out):
        name = a.names.get(mod)
        if name is None:
            return
        a.post(mod, args, out)                  # claims autograd nodes, pops the stack
        if ranges:
            ranges.pop().__exit__(None, None, None)

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    h1 = torch.nn.modules.module.register_module_forward_pre_hook(pre)
    h2 = torch.nn.modules.module.register_module_forward_hook(post)
    try:
        with profile(activities=acts) as prof:
            with _Labeller(a):
                step(a.region)
            if cuda:
                torch.cuda.synchronize(device)
    finally:
        h1.remove()
        h2.remove()

    tot = _attribute_cuda(prof) if cuda else _attribute_cpu(prof)
    total = sum(tot.values()) or 1.0
    rows = []
    for k, us in sorted(tot.items(), key=lambda kv: -kv[1]):
        phase, comp = k.split("|", 1)
        rows.append(dict(phase=phase, component=comp, ms=us / 1e3, share=us / total))
    return rows


def _attribute_cpu(prof):
    def owner(e):
        p = e
        while p is not None:
            if p.name.startswith("R4|"):
                return p.name[3:]
            p = p.cpu_parent
        return "unlabelled|"
    tot = defaultdict(float)
    for e in prof.events():
        if e.name.startswith("aten::") and (e.self_cpu_time_total or 0) > 0:
            tot[owner(e)] += e.self_cpu_time_total
    return tot


def _attribute_cuda(prof):
    """Kernel time per label from the chrome trace: kernel -> launch call (same correlation id) -> innermost
    'R4|...' range (else the autograd node range) that contains the launch on the same thread."""
    import bisect
    import json
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        prof.export_chrome_trace(path)
        with open(path) as f:
            trace = json.load(f)
    finally:
        os.unlink(path)
    evs = trace["traceEvents"] if isinstance(trace, dict) else trace
    ranges = defaultdict(list)                 # tid -> [(ts, end, label)]
    launch = {}                                # correlation -> (tid, ts)
    kernels = []                               # (correlation, dur)
    for e in evs:
        if e.get("ph") != "X":
            continue
        cat, name, args = e.get("cat", ""), e.get("name", ""), e.get("args", {}) or {}
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append((args.get("correlation"), float(e.get("dur", 0))))
        elif cat in ("cuda_runtime", "cuda_driver"):
            if args.get("correlation") is not None:
                launch[args["correlation"]] = (e.get("tid"), float(e["ts"]))
        elif name.startswith("R4|") or name.startswith("autograd::engine::evaluate_function: "):
            label = name[3:] if name.startswith("R4|") else "backward|node:" + name.split(": ", 1)[1]
            ranges[e.get("tid")].append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), label))
    for tid in ranges:
        ranges[tid].sort(key=lambda r: (r[0], -r[1]))
    starts = {tid: [r[0] for r in rs] for tid, rs in ranges.items()}

    def owner(tid, ts):
        rs = ranges.get(tid)
        if not rs:
            return "unlabelled|"
        i = bisect.bisect_right(starts[tid], ts)
        for j in range(i - 1, -1, -1):            # innermost containing range: the latest start that contains ts
            r = rs[j]
            if r[0] <= ts <= r[1]:
                return r[2]
            if ts - r[0] > 60e6:                   # ranges longer than a minute: stop scanning
                break
        return "unlabelled|"

    tot = defaultdict(float)
    for corr, dur in kernels:
        where = launch.get(corr)
        tot[owner(*where) if where else "unlabelled|kernels without a launch call"] += dur
    return tot


def profile_markdown(rows, top=40) -> str:
    lines = ["| phase | component | ms | share |", "|---|---|---|---|"]
    lines += [f"| {r['phase']} | {r['component'] or '<root>'} | {r['ms']:.3f} | {r['share']:.3f} |" for r in rows[:top]]
    return "\n".join(lines)
