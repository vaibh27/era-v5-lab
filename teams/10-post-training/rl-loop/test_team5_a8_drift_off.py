"""T5-1: Team 5's A8 router-drift block in `MoE.forward` does nothing when it is off, and changes no number when it is on.

    python -m pytest teams/10-post-training/rl-loop/test_team5_a8_drift_off.py -q -p no:cacheprovider

The block (Team 5 #1093, `teams/05-architecture/harness/week2/model.py`) is

    if self.keep_drift_inputs and self.training:
        real = flat[active].detach()
        self.drift_inputs = real[: self.DRIFT_SAMPLE].float().clone()

`keep_drift_inputs` is False after `__init__`. These tests build a small MoE from Team 5's own class and check, with exact (bitwise) equality
on the CPU: (1) off by default and nothing is stored; (2) forward output, input gradient and every parameter gradient are identical with the
flag off and on; (3) when on in training, the stored tensor is the first DRIFT_SAMPLE real (non-padding) router inputs, detached; (4) eval keeps
nothing even when on. They do not pin Team 5's source hash (that pin is `TEAM5_MOE_FORWARD_SHA256_A8`, #246). Team 5's folder is read only.
Set G10_TEAM5_HARNESS to another `harness` folder to run against it.
"""
import importlib
import inspect
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
HARNESS = Path(os.environ.get("G10_TEAM5_HARNESS") or HERE.parents[1] / "05-architecture" / "harness")
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
g5 = importlib.import_module("week2.model")      # as a package: model.py has relative imports (arch_arms, Team 5 #1196)

W, B, T = 16, 3, 5


def moe(seed=0):
    torch.manual_seed(seed)
    return g5.MoE({"n_embd": W, "moe": {"ffn_hidden": 24, "top_k": 2, "num_experts": 4, "bias": False, "num_shared": 1}})


def batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, W, generator=g)
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[0, 3:] = False                          # padding rows
    valid[2, 4] = False
    return x, valid


def run(m, x, valid, train=True):
    m.train(train)
    x = x.clone().requires_grad_(True)
    out = m(x, valid)
    (out.float() ** 2).sum().backward()
    return out.detach(), x.grad.clone(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def test_the_flag_is_off_after_init_and_nothing_is_stored_by_a_training_forward():
    m = moe()
    x, valid = batch()
    assert m.keep_drift_inputs is False and m.drift_inputs is None
    run(m, x, valid, train=True)
    assert m.drift_inputs is None


def test_output_and_every_gradient_are_bit_identical_with_the_flag_off_and_on():
    x, valid = batch()
    off, on = moe(), moe()
    on.load_state_dict(off.state_dict())
    on.keep_drift_inputs = True
    o0, gx0, g0 = run(off, x, valid)
    o1, gx1, g1 = run(on, x, valid)
    assert torch.equal(o0, o1) and torch.equal(gx0, gx1)
    assert g0.keys() == g1.keys() and len(g0) > 0
    assert all(torch.equal(g0[k], g1[k]) for k in g0)
    assert off.drift_inputs is None and on.drift_inputs is not None


def test_when_on_in_training_it_keeps_the_first_real_rows_detached():
    x, valid = batch()
    m = moe()
    m.keep_drift_inputs = True
    run(m, x, valid)
    want = x.reshape(-1, W)[valid.reshape(-1)]
    assert m.drift_inputs.dtype == torch.float32 and not m.drift_inputs.requires_grad
    assert m.drift_inputs.shape == want.shape and torch.equal(m.drift_inputs, want)
    m2 = moe()
    m2.keep_drift_inputs = True
    m2.DRIFT_SAMPLE = 4                            # the cap: only the first 4 real rows
    run(m2, x, valid)
    assert torch.equal(m2.drift_inputs, want[:4])


def test_eval_keeps_nothing_even_when_on():
    x, valid = batch()
    m = moe()
    m.keep_drift_inputs = True
    run(m, x, valid, train=False)
    assert m.drift_inputs is None


def test_the_block_is_guarded_by_the_flag_and_training_in_the_source():
    src = inspect.getsource(g5.MoE.forward)
    assert "if self.keep_drift_inputs and self.training:" in src
    assert src.count("drift_inputs") == 2          # the guard line and the one assignment: no other use in forward
