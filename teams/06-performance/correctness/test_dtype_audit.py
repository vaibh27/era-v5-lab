"""perfkit/dtype_audit.py (T06 R4), on CPU: an explicit fp32 island is found and attributed to its module in forward and
backward; views are not islands; ops after backward are the optimizer's; parameter, gradient and optimizer-state dtypes
are listed; and the bench's own training step runs under the audit from a config (any config: pass another path)."""
import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.optim import MuonAdamW
from perfkit.dtype_audit import audit_step, fold_indices

CONFIG = os.environ.get("G6_DTYPE_AUDIT_CONFIG", "configs/tiny_cpu.yaml")


class Island(nn.Module):
    """An RMS norm with fp32 statistics: the kind of island the audit must find."""
    def forward(self, x):
        xf = x.float()
        return (xf * xf.pow(2).mean(-1, keepdim=True).rsqrt()).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm, self.fc = Island(), nn.Linear(d, d, bias=False)

    def forward(self, x):
        return x + self.fc(self.norm(x))


class Toy(nn.Module):
    def __init__(self, d=8, v=5, n=2):
        super().__init__()
        self.layers = nn.ModuleList([Block(d) for _ in range(n)])
        self.head = nn.Linear(d, v, bias=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _muon(params):
    return MuonAdamW([{"params": list(params), "kind": "muon", "lr": 0.02, "momentum": 0.95, "beta2": 0.95,
                       "ns_steps": 5, "weight_decay": 0.0, "impl": "loop"}])


def _toy_report(param_dtype):
    torch.manual_seed(0)
    model = Toy().to(param_dtype)
    opt = _muon(model.parameters())
    x, y = torch.randn(4, 8, dtype=param_dtype), torch.randint(0, 5, (4,))

    def step(region):
        loss = F.cross_entropy(model(x).float(), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return audit_step(model, step, optimizers=[opt])


def test_fold_indices():
    assert fold_indices("body.layers.3.attn.q") == "body.layers.*.attn.q"
    assert fold_indices("blocks.10") == "blocks.*" and fold_indices("") == ""


def test_island_is_found_in_forward_and_backward_of_its_module():
    rep = _toy_report(torch.bfloat16)
    isl = rep.islands()
    fwd = {(r.component, r.op, r.cast) for r in isl if r.phase == "forward"}
    assert ("layers.*.norm", "aten._to_copy.default", "up") in fwd               # x.float()
    assert ("layers.*.norm", "aten.rsqrt.default", "") in fwd                    # fp32 statistics
    assert {r.component for r in isl if r.phase == "backward"} >= {"layers.*.norm"}
    # the bf16 linears are not islands, in either direction
    assert not [r for r in isl if r.component in ("layers.*.fc", "head")]
    # the fp32 loss outside the model is reported as such
    assert any(r.component == "<outside>" and r.phase == "forward" and "log_softmax" in r.op for r in isl)
    assert all(r.cast != "view" for r in isl)
    s = rep.summary()
    assert s[("forward", "layers.*.norm")]["island_ops"] > 0 and s[("forward", "layers.*.fc")]["island_ops"] == 0


def test_optimizer_ops_and_state_dtypes():
    rep = _toy_report(torch.bfloat16)
    assert any(r.phase == "after_backward" for r in rep.ops)
    assert {p["dtype"] for p in rep.params} == {"bfloat16"} and {p["grad_dtype"] for p in rep.params} == {"bfloat16"}
    # MuonAdamW keeps its buffers in the parameter dtype (models/optim.py _muon_step): bf16 weights -> bf16 state
    st = {(s["key"], s["dtype"]) for s in rep.opt_state}
    assert ("momentum_buffer", "bfloat16") in st and ("second_momentum_buffer", "bfloat16") in st
    rep32 = _toy_report(torch.float32)
    assert {s["dtype"] for s in rep32.opt_state} == {"float32"}
    assert "| 0:MuonAdamW | momentum_buffer | bfloat16 | bfloat16 |" in rep.markdown()


def test_bench_step_from_config():
    from models.config import load_config
    from perfkit.bench import build, train_step

    cfg = load_config(CONFIG, ["data.source=synthetic", "run.device=cpu", "optim.name=polar_muon_adamw"])
    s = build(cfg, torch.device("cpu"))
    rep = audit_step(s.core, lambda region: train_step(s), optimizers=[o for _, o in s.opt.named])
    phases = {r.phase for r in rep.ops}
    assert {"forward", "backward", "after_backward"} <= phases
    named = {n for n, _ in s.core.named_parameters()}
    assert {p["name"] for p in rep.params} == named
    assert rep.opt_state and all(s_["dtype"] == s_["param_dtype"] for s_ in rep.opt_state
                                 if s_["key"] in ("momentum_buffer", "second_momentum_buffer"))
    assert rep.to_dict()["summary"]


def test_profile_rows_cover_the_step_on_cpu():
    from perfkit.dtype_audit import profile_markdown, profile_step

    torch.manual_seed(0)
    model = Toy(d=32, v=20).to(torch.bfloat16)
    opt = _muon(model.parameters())
    x, y = torch.randn(64, 32, dtype=torch.bfloat16), torch.randint(0, 20, (64,))

    def step(region):
        F.cross_entropy(model(x).float(), y).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    rows = profile_step(model, step)
    keys = {(r["phase"], r["component"]) for r in rows}
    assert {("forward", "layers.*.norm"), ("forward", "layers.*.fc"), ("backward", "head")} <= keys
    assert any(p == "after_backward" for p, _ in keys)
    assert abs(sum(r["share"] for r in rows) - 1.0) < 1e-6
    assert profile_markdown(rows).startswith("| phase | component | ms | share |")


def test_gpu_attribution_from_a_trace():
    """The CUDA path, on a hand-made trace: kernel -> launch call (correlation) -> innermost labelled range."""
    import json

    from perfkit.dtype_audit import _attribute_cuda

    def x(cat, name, ts, dur, tid, corr=None):
        return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "tid": tid,
                "args": {} if corr is None else {"correlation": corr}}
    trace = {"traceEvents": [
        x("user_annotation", "R4|forward|layers.*.attn", 0, 100, 1),
        x("user_annotation", "R4|forward|layers.*.attn.q", 10, 20, 1),
        x("cuda_runtime", "cudaLaunchKernel", 15, 1, 1, 7),          # inside the inner range
        x("cuda_driver", "cuLaunchKernel", 50, 1, 1, 8),             # a Triton launch: only the module range
        x("cpu_op", "autograd::engine::evaluate_function: FooBackward", 200, 50, 2),
        x("cuda_runtime", "cudaLaunchKernel", 210, 1, 2, 9),         # backward with no labelled op above it
        x("kernel", "k", 20, 5, 7, 7), x("kernel", "triton", 60, 3, 7, 8), x("kernel", "bwd", 220, 4, 7, 9),
        x("kernel", "orphan", 300, 2, 7, 99)]}

    class Prof:
        def export_chrome_trace(self, path):
            with open(path, "w") as f:
                json.dump(trace, f)
    got = dict(_attribute_cuda(Prof()))
    assert got == {"forward|layers.*.attn.q": 5.0, "forward|layers.*.attn": 3.0,
                   "backward|node:FooBackward": 4.0, "unlabelled|kernels without a launch call": 2.0}


def test_backward_of_a_parents_own_op_is_not_given_to_its_child():
    """A module's backward nodes are those its forward created: an op the parent runs before calling a child stays
    the parent's in backward, even though the walk back from the child's output passes through it."""
    class Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.child(x.float().exp().to(x.dtype))      # exp: the parent's own fp32 op

    torch.manual_seed(0)
    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = Parent()

        def forward(self, x):
            return self.p(x)

    model = Wrap().to(torch.bfloat16)
    x = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)

    def step(region):
        model(x).float().sum().backward()
    rep = audit_step(model, step)
    exp_bwd = {r.component for r in rep.ops if r.phase == "backward" and r.op.startswith("aten.mul")
               and r.out_dtype == "float32"}
    assert exp_bwd == {"p"}, exp_bwd                         # exp's backward (grad * exp(x)) is the parent's
    assert {r.component for r in rep.ops if r.phase == "backward" and r.op == "aten.mm.default"} == {"p.child"}
    assert not [r for r in rep.islands() if r.phase == "backward" and r.component == "p.child"]
