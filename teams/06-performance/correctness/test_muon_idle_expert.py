"""Muon on idle experts (#1054): an all-zero gradient is no update, on every Muon path. CPU only.

dispatch="sorted" gives an expert that received no tokens a dense zero gradient where "loop" leaves None (models/moe.py).
Muon normalises its update, so without a guard the stale momentum buffer gave that expert a full-size step every step:
#875 measured 2.78x weight-norm growth after 50 zero-gradient steps. Team 5 fixed its optimizer in #919; this is the
same guard for Team 6's Muon (loop and batched) and MuonAdamW (loop and batched).
"""
import pytest
import torch

from models.moe import SparseMoE, replay_routing
from models.optim import Muon, MuonAdamW, idle, live

SHAPE = (16, 16)


def make(kind, impl, params):
    if kind == "Muon":
        return Muon(params, lr=0.02, momentum=0.95, nesterov=True, impl=impl)
    return MuonAdamW([{"params": params, "kind": "muon", "lr": 0.02, "momentum": 0.95, "beta2": 0.95,
                       "ns_steps": 5, "weight_decay": 0.0, "impl": impl}])


def momentum(opt, p):
    s = opt.state[p]
    return {k: v.clone() for k, v in s.items() if torch.is_tensor(v)}


@pytest.mark.parametrize("kind", ["Muon", "MuonAdamW"])
@pytest.mark.parametrize("impl", ["loop", "batched"])
def test_zero_gradient_moves_nothing_and_keeps_momentum(kind, impl):
    """One real step for both matrices, then 50 steps where one gets real gradients and the other zeros (same shape,
    so the batched path stacks them together). The idle one stays bit-exact, weights and momentum."""
    g = torch.Generator().manual_seed(0)
    busy = torch.nn.Parameter(torch.randn(*SHAPE, generator=g))
    quiet = torch.nn.Parameter(torch.randn(*SHAPE, generator=g))
    opt = make(kind, impl, [busy, quiet])
    busy.grad, quiet.grad = torch.randn(*SHAPE, generator=g), torch.randn(*SHAPE, generator=g)
    opt.step()
    w0, m0, b0 = quiet.detach().clone(), momentum(opt, quiet), busy.detach().clone()
    assert m0, "the real step made a momentum buffer"
    for _ in range(50):
        busy.grad, quiet.grad = torch.randn(*SHAPE, generator=g), torch.zeros(*SHAPE)
        opt.step()
    assert torch.equal(quiet.detach(), w0)
    for k, v in momentum(opt, quiet).items():
        assert torch.equal(v, m0[k]), k
    assert not torch.equal(busy.detach(), b0), "a matrix with gradients still trains"


@pytest.mark.parametrize("kind", ["Muon", "MuonAdamW"])
@pytest.mark.parametrize("impl", ["loop", "batched"])
def test_none_gradient_is_unchanged_control(kind, impl):
    p = torch.nn.Parameter(torch.randn(*SHAPE))
    opt = make(kind, impl, [p])
    p.grad = torch.randn(*SHAPE)
    opt.step()
    w0 = p.detach().clone()
    p.grad = None
    opt.step()
    assert torch.equal(p.detach(), w0)


def test_idle_and_live():
    a, b, c = (torch.nn.Parameter(torch.ones(2, 2)) for _ in range(3))
    a.grad, b.grad, c.grad = torch.zeros(2, 2), torch.tensor([[0.0, 1e-30], [0.0, 0.0]]), None
    assert idle(a) and not idle(b) and idle(c)                 # no near-zero threshold: 1e-30 is a gradient
    assert live([a, b, c]) == [b]


@pytest.mark.parametrize("impl", ["loop", "batched"])
def test_sorted_dispatch_idle_expert_does_not_move(impl):
    """End to end on the dispatch the issue names: every expert trains once, then all tokens go to expert 0, so
    experts 1-3 get dense zero gradients from the sorted path. Their weights stay exact; expert 0 trains."""
    torch.manual_seed(0)
    moe = SparseMoE(8, num_experts=4, top_k=1, expert_hidden=16, dispatch="sorted", activation="swiglu")
    mats = [p for p in moe.parameters() if p.ndim == 2]
    opt = make("MuonAdamW", impl, mats)
    x = torch.randn(32, 8)
    with replay_routing(moe, torch.arange(32).remainder(4)[:, None]):
        moe(x).square().mean().backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    before = {e: [p.detach().clone() for p in moe.experts[e].parameters()] for e in range(4)}
    with replay_routing(moe, torch.zeros(32, 1, dtype=torch.long)):
        moe(x).square().mean().backward()
    for e in (1, 2, 3):
        for p in moe.experts[e].parameters():
            assert p.grad is not None and p.grad.count_nonzero() == 0, "sorted gives idle experts zeros, not None"
    opt.step()
    for e in (1, 2, 3):
        for p, w in zip(moe.experts[e].parameters(), before[e]):
            assert torch.equal(p.detach(), w)
    assert any(not torch.equal(p.detach(), w) for p, w in zip(moe.experts[0].parameters(), before[0]))
