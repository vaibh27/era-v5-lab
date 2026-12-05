"""CPU tests for team5_route_replay.py on Team 5's own MoE / LanguageModel classes (this repo's model.py, imported
read-only by path; tiny random models, no checkpoint or tokenizer needed).

    PYTHONDONTWRITEBYTECODE=1 python -m pytest teams/10-post-training/rl-loop/test_team5_route_replay.py -q -p no:cacheprovider

The float64 reference is independent of the wrapper: gates = softmax over the chosen experts' router logits, experts
applied one at a time from their own modules, all in float64.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import team5_route_replay as R  # noqa: E402

parametrize = pytest.mark.parametrize  # bare decorator: pr-guard reads '+@a.b' as an email
torch.set_num_threads(2)
T5 = R.load_team5_model_module()
# b_small's config (4 layers, 16 experts top-2 + 1 shared), shrunk in width, ffn and vocabulary
SPEC = {"activation": "swiglu", "position": "rope", "rope_theta": 10000.0, "rotary_fraction": 1.0, "norm_eps": 1e-05,
        "mtp_weight": 0.0, "moe": {"bias": False, "bias_gamma": 0.0, "num_experts": 8, "top_k": 2, "num_shared": 1,
                                   "dispatch": "loop", "ffn_hidden": 32},
        "embedding": "ke1", "attn_impl": "eager", "mtp": False, "reversible": False, "ce_impl": "torch",
        "vocab_size": 64, "block_size": 32, "n_layer": 4, "n_head": 4, "n_kv_head": 2, "n_embd": 32, "ke_max_pos": 32}
E, K = 8, 2


def tiny_model(gamma=0.0, seed=0):
    m = copy.deepcopy(SPEC)
    m["moe"]["bias_gamma"] = gamma
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, 255, (64, 8), generator=g).to(torch.uint8)
    lengths = torch.randint(1, 9, (64,), generator=g)
    torch.manual_seed(seed)
    model = T5.LanguageModel(m, rows, lengths)
    if gamma:
        with torch.no_grad():
            for _, moe in R.moe_modules(model):
                moe.router_bias.copy_(0.3 * torch.randn(E, generator=g))
    return model.eval()


def make_moe(gamma=0.0, seed=0, d=16):
    torch.manual_seed(seed)
    moe = T5.MoE({"n_embd": d, "moe": {"ffn_hidden": 24, "top_k": K, "num_experts": E, "num_shared": 1,
                                       "bias": False, "bias_gamma": gamma}})
    if gamma:
        with torch.no_grad():
            moe.router_bias.copy_(0.5 * torch.randn(E))
    return moe


class Holder(torch.nn.Module):
    """A stack of Team 5 MoE layers with residuals, optionally checkpointed per layer."""

    def __init__(self, moes, ckpt=None):
        super().__init__()
        self.moes = torch.nn.ModuleList(moes)
        self.ckpt = ckpt            # None | "nonreentrant" | "reentrant"

    def forward(self, x, valid):
        for moe in self.moes:
            if self.ckpt is None:
                x = x + moe(x, valid)
            else:
                x = x + checkpoint(moe, x, valid, use_reentrant=self.ckpt == "reentrant")
        return x


def reference(moe, x, valid, choice):
    d = torch.float64
    xf = x.reshape(-1, x.shape[-1]).to(d)
    act = valid.reshape(-1).to(d)
    logits = xf @ moe.router.weight.to(d).T
    ch = choice.reshape(-1, choice.shape[-1])
    g = logits.gather(-1, ch).softmax(-1)
    out = torch.zeros_like(xf)
    for e, ex in enumerate(moe.experts):
        y = (F.silu(xf @ ex.gate.weight.to(d).T) * (xf @ ex.up.weight.to(d).T)) @ ex.down.weight.to(d).T
        out = out + (g * (ch == e).to(d)).sum(-1)[:, None] * y
    out = out * act[:, None]
    for ex in moe.shared:
        y = (F.silu(xf @ ex.gate.weight.to(d).T) * (xf @ ex.up.weight.to(d).T)) @ ex.down.weight.to(d).T
        out = out + y * act[:, None]
    return out.reshape(x.shape)


def reference_stack(holder, x, valid, routes):
    x = x.double()
    for i, moe in enumerate(holder.moes):
        x = x + reference(moe, x, valid, routes[i])
    return x


def rand_routes(B, T, seed, n_layers=4):
    g = torch.Generator().manual_seed(seed)
    return {i: torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(B * T)]).reshape(B, T, K)
            for i in range(n_layers)}


def ids_valid(B=2, T=8, seed=0):
    ids = torch.randint(0, 64, (B, T), generator=torch.Generator().manual_seed(seed))
    return ids, torch.ones_like(ids, dtype=torch.bool)


def rel(a, b):
    return float((a.detach().double() - b.detach().double()).norm() / b.detach().double().norm().clamp_min(1e-300))


def grads(loss, params):
    return [g if g is not None else torch.zeros_like(p)
            for g, p in zip(torch.autograd.grad(loss, params, allow_unused=True), params)]


def loss_of(h):
    w = torch.linspace(-1, 1, h.shape[-1], dtype=h.dtype)
    return (h * w).sum() / h.shape[1]


# ---------------------------------------------------------------------------------------------------------------------
# attach, restore, source pin
# ---------------------------------------------------------------------------------------------------------------------
def test_pinned_hash_matches_this_repos_team5_forward():
    assert R.moe_forward_sha256(T5.MoE) in (R.TEAM5_MOE_FORWARD_SHA256, R.TEAM5_MOE_FORWARD_SHA256_A8)


def test_changed_team5_source_is_refused(monkeypatch):
    model = tiny_model()

    def other_forward(self, x, valid):
        return x

    monkeypatch.setattr(T5.MoE, "forward", other_forward)
    with pytest.raises(R.RouteReplayError, match="source changed"):
        R.RouteReplay(model, "record")


def test_older_moe_without_router_bias_is_refused_with_a_clear_message():
    class MoE(torch.nn.Module):                    # the pre-balancer Team 5 MoE: same attributes minus router_bias
        def __init__(self):
            super().__init__()
            self.topk, self.router, self.experts = 2, torch.nn.Linear(4, 4), torch.nn.ModuleList()

    with pytest.raises(R.RouteReplayError, match="without `router_bias`"):
        R.RouteReplay(torch.nn.Sequential(MoE()), "record")


def test_source_hash_is_computed_once(monkeypatch):
    model = tiny_model()
    R.RouteReplay(model, "record")

    def boom(*a, **k):
        raise AssertionError("getsource called again")

    monkeypatch.setattr(R.inspect, "getsource", boom)
    R.RouteReplay(model, "record")                 # cached by function object


@parametrize("gamma", [0.0, 0.3])
@parametrize("train", [False, True])
def test_passthrough_is_bit_identical_to_team5(gamma, train):
    model = tiny_model(gamma).train(train)
    ids, valid = ids_valid()
    valid[1, -2:] = False
    params = [p for p in model.parameters()]
    ref = model.hidden(ids, valid)
    g_ref = grads(loss_of(ref), params)
    with R.RouteReplay(model, "record") as rec:
        got = model.hidden(ids, valid)
        g_got = grads(loss_of(got), params)
    assert torch.equal(ref, got)
    assert all(torch.equal(a, b) for a, b in zip(g_ref, g_got))
    assert set(rec.last_routes()) == set(range(4)) and rec.last_routes()[0].shape == (2, 8, K)


def test_pre_892_team5_forward_is_still_accepted(monkeypatch):
    """The dry run 2 run folder records the sources from before #892: its MoE has none of the new attributes."""
    holder = Holder([make_moe(gamma=0.3, seed=s) for s in range(3)]).train()
    x = torch.randn(2, 6, 16, generator=torch.Generator().manual_seed(1))
    valid = torch.ones(2, 6, dtype=torch.bool)
    want = holder(x, valid)                          # the new arms are off, so this equals the pre-892 values
    for _, moe in R.moe_modules(holder):
        del moe.route_sample, moe.aux_weight, moe.gate_over_chosen
    monkeypatch.setattr(R, "moe_forward_sha256", lambda cls: R.TEAM5_MOE_FORWARD_SHA256_PRE_892)
    with R.RouteReplay(holder, "record"):
        assert torch.equal(holder(x, valid), want)


@parametrize(("arm", "value"), [("route_sample", True), ("aux_weight", 0.01), ("gate_over_chosen", True)])
@parametrize("mode", ["record", "replay"])
def test_team5_892_arms_are_refused_at_construction_and_at_scope_entry(mode, arm, value):
    holder = Holder([make_moe(seed=0)])
    moe = R.moe_modules(holder)[0][1]
    routes = rand_routes(2, 4, 3, n_layers=1) if mode == "replay" else None
    scope = R.RouteReplay(holder, mode, routes)      # default arms: accepted
    default = getattr(moe, arm)
    setattr(moe, arm, value)                         # Team 5's trainer switches route_sample on between steps
    for attempt in (lambda: R.RouteReplay(holder, mode, routes), scope.__enter__):
        with pytest.raises(R.RouteReplayError, match=arm):
            attempt()
        assert "forward" not in moe.__dict__          # refused before anything is patched
    setattr(moe, arm, default)
    x, valid = torch.randn(2, 4, 16), torch.ones(2, 4, dtype=torch.bool)
    with torch.no_grad(), scope:
        holder(x, valid)


def test_recorded_routes_are_team5s_topk():
    moe = make_moe(gamma=0.3)
    x, valid = torch.randn(2, 5, 16), torch.ones(2, 5, dtype=torch.bool)
    with torch.no_grad(), R.RouteReplay(Holder([moe]), "record") as rec:
        moe(x, valid)
        scores = F.linear(x.reshape(-1, 16), moe.router.weight).softmax(-1)
    want = (scores + moe.router_bias).topk(K, dim=-1).indices.reshape(2, 5, K)
    assert torch.equal(rec.last_routes()[0], want)


def test_restored_on_exception_and_nested_refused():
    model = tiny_model()
    with pytest.raises(ValueError):
        with R.RouteReplay(model, "record"):
            raise ValueError("x")
    assert all("forward" not in m.__dict__ for _, m in R.moe_modules(model))
    with R.RouteReplay(model, "record"):
        with pytest.raises(R.RouteReplayError, match="already has an instance forward"):
            with R.RouteReplay(model, "record"):
                pass
    assert all("forward" not in m.__dict__ for _, m in R.moe_modules(model))


def test_route_validation_fails_loudly():
    model = tiny_model()
    good = rand_routes(2, 8, 0)
    with pytest.raises(R.RouteReplayError, match="exactly layers"):
        R.RouteReplay(model, "replay", {i: good[i] for i in range(3)})
    with pytest.raises(R.RouteReplayError, match="top-2"):
        R.RouteReplay(model, "replay", {i: torch.cat([r, r[..., :1]], -1) for i, r in good.items()})
    with pytest.raises(R.RouteReplayError, match="outside"):
        R.RouteReplay(model, "replay", {i: r + E for i, r in good.items()})
    with pytest.raises(R.RouteReplayError, match="duplicate"):
        R.RouteReplay(model, "replay", {i: r[..., :1].repeat(1, 1, 2) for i, r in good.items()})
    with pytest.raises(R.RouteReplayError, match="int"):
        R.RouteReplay(model, "replay", {i: r.float() for i, r in good.items()})
    with pytest.raises(R.RouteReplayError, match="needs routes"):
        R.RouteReplay(model, "replay")
    with pytest.raises(R.RouteReplayError, match="differs from layer 0"):
        R.RouteReplay(model, "replay", {**good, 3: good[3][:1]})
    ids, valid = ids_valid(B=1)
    with pytest.raises(R.RouteReplayError, match="routes are"):
        with torch.no_grad(), R.RouteReplay(model, "replay", good):
            model.hidden(ids, valid)


# ---------------------------------------------------------------------------------------------------------------------
# replay maths against the float64 reference
# ---------------------------------------------------------------------------------------------------------------------
@parametrize("gamma", [0.0, 0.3])
@parametrize("train", [False, True])
def test_replay_matches_float64_reference(gamma, train):
    holder = Holder([make_moe(gamma, seed=s) for s in range(3)]).train(train)
    x = torch.randn(2, 6, 16, generator=torch.Generator().manual_seed(1)).requires_grad_(True)
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[0, -1] = False
    routes = rand_routes(2, 6, 3, n_layers=3)
    params = [x] + list(holder.parameters())
    with R.RouteReplay(holder, "replay", routes) as rep:
        y = holder(x, valid)
        g = grads(loss_of(y), params)
    y_ref = reference_stack(holder, x, valid, routes)
    g_ref = grads(loss_of(y_ref), params)
    assert rel(y, y_ref) < 1e-6
    for a, b in zip(g, g_ref):
        if b.abs().sum() > 0:
            assert rel(a, b) < 1e-6
        else:
            assert torch.equal(a, torch.zeros_like(a))
    assert rep.flip_stats()["overall"] > 0.5          # the replayed routes really differ from the natural ones


def test_large_logit_gap_stays_finite_and_exact():
    """B1. The replayed experts trail the top logit by >= 120: the full fp32 softmax underflows to 0 there."""
    moe = make_moe(seed=2)
    g = torch.Generator().manual_seed(4)
    u = torch.randn(16, generator=g)
    u = u / u.norm()
    x = (u + 0.05 * torch.randn(1, 4, 16, generator=g)).requires_grad_(True)
    with torch.no_grad():
        moe.router.weight.mul_(0.1)
        moe.router.weight[0] = 130.0 * u
    valid = torch.ones(1, 4, dtype=torch.bool)
    choice = torch.tensor([1, 2]).expand(1, 4, K).contiguous()
    logits = F.linear(x.detach().reshape(-1, 16), moe.router.weight.detach())
    gap = float((logits[:, 0] - logits[:, 1:3].max(-1).values).min())
    assert gap >= 120.0, gap
    full = logits.softmax(-1).gather(-1, choice.reshape(-1, K))
    assert not torch.isfinite(full / full.sum(-1, keepdim=True)).all()   # the old formula is NaN at this gap
    holder = Holder([moe])
    params = [x] + list(holder.parameters())
    with R.RouteReplay(holder, "replay", {0: choice}):
        y = holder(x, valid)
        gr = grads(loss_of(y), params)
    y_ref = reference_stack(holder, x, valid, {0: choice})
    g_ref = grads(loss_of(y_ref), params)
    assert torch.isfinite(y).all() and all(torch.isfinite(t).all() for t in gr)
    assert rel(y, y_ref) < 1e-6
    for a, b in zip(gr, g_ref):
        if b.abs().sum() > 0:
            assert rel(a, b) < 1e-6


def test_replaying_own_routes_matches_natural():
    model = tiny_model(0.3)
    ids, valid = ids_valid()
    params = list(model.parameters())
    with R.RouteReplay(model, "record") as rec:
        nat = model.hidden(ids, valid)
        g_nat = grads(loss_of(nat), params)
    with R.RouteReplay(model, "replay", rec.last_routes()) as rep:
        rp = model.hidden(ids, valid)
        g_rp = grads(loss_of(rp), params)
    assert rel(rp, nat) < 1e-6
    assert all(rel(a, b) < 1e-5 for a, b in zip(g_rp, g_nat) if b.abs().sum() > 0)
    assert rep.flip_stats()["overall"] == 0.0


def test_unused_experts_zero_grad_and_padded_tokens_zero_input_grad():
    holder = Holder([make_moe(seed=s) for s in range(2)])
    x = torch.randn(2, 6, 16).requires_grad_(True)
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[1, 3:] = False
    routes = {i: torch.tensor([[0, 1], [2, 3], [0, 2]]).repeat(2, 2, 1) for i in range(2)}
    with R.RouteReplay(holder, "replay", routes):
        y = holder(x, valid)
        y.retain_grad()
        loss_of(y).backward()
    used = {0, 1, 2, 3}
    for moe in holder.moes:
        for e, ex in enumerate(moe.experts):
            gn = sum(float(p.grad.abs().sum()) for p in ex.parameters())
            assert (gn > 0) == (e in used), (e, gn)
    # padded rows: the MoE adds exactly 0, so their input gradient is the residual path's 1 * dL/dy only
    assert torch.equal(x.grad[1, 3:], y.grad[1, 3:]) and x.grad[1, 3:].abs().sum() > 0


def test_flip_stats_match_recorded_natural_routes_on_real_tokens_only():
    model = tiny_model(0.3)
    ids, valid = ids_valid()
    valid[0, -3:] = False
    routes = rand_routes(2, 8, 7)
    with torch.no_grad(), R.RouteReplay(model, "replay", routes, record_natural=True) as rep:
        model.hidden(ids, valid)
    st = rep.flip_stats()
    want = R.route_set_flip_rate(rep.records[0], routes, valid)
    assert st["per_layer"] == pytest.approx(want["per_layer"], abs=1e-6)
    assert st["tokens"] == 4 * 13
    # own routes on real tokens, different ones on the padded tail (causal: the tail cannot reach real tokens)
    with torch.no_grad(), R.RouteReplay(model, "record") as rec:
        model.hidden(ids, valid)
    own = {i: r.clone() for i, r in rec.last_routes().items()}
    for i, r in own.items():
        r[0, -3:] = (r[0, -3:] + 1) % E
    with torch.no_grad(), R.RouteReplay(model, "replay", own) as rep:
        model.hidden(ids, valid)
    assert rep.flip_stats()["overall"] == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# B2: chunks
# ---------------------------------------------------------------------------------------------------------------------
def test_second_forward_in_one_chunk_raises():
    model = tiny_model()
    ids0, valid = ids_valid(seed=0)
    ids1, _ = ids_valid(seed=1)
    with torch.no_grad():
        with pytest.raises(R.RouteReplayError, match="second forward in chunk 0"):
            with R.RouteReplay(model, "replay", [rand_routes(2, 8, 0), rand_routes(2, 8, 1)]):
                model.hidden(ids0, valid)
                model.hidden(ids1, valid)              # equal shape, chunk not advanced: must not reuse chunk 0
        with pytest.raises(R.RouteReplayError, match="second forward in chunk 0"):
            with R.RouteReplay(model, "replay", rand_routes(2, 8, 0)):
                model.hidden(ids0, valid)
                model.hidden(ids1, valid)
        with R.RouteReplay(model, "replay", rand_routes(2, 8, 0), allow_reuse=True):
            a = model.hidden(ids0, valid)              # explicit opt-in: the same rows scored twice
            b = model.hidden(ids0, valid)
        assert torch.equal(a, b)
    with R.RouteReplay(model, "replay", rand_routes(2, 8, 0)) as rep:
        with pytest.raises(R.RouteReplayError, match="out of range"):
            rep.next_chunk()


def test_equal_shaped_chunks_each_replay_their_own_routes():
    model = tiny_model(0.3)
    chunks = [ids_valid(seed=s) for s in range(3)]
    routes = [rand_routes(2, 8, 10 + s) for s in range(3)]
    params = list(model.parameters())
    sep_h, sep_g = [], [torch.zeros_like(p) for p in params]
    for (ids, valid), r in zip(chunks, routes):
        with R.RouteReplay(model, "replay", r):
            h = model.hidden(ids, valid)
            sep_h.append(h.detach())
            for acc, g in zip(sep_g, grads(loss_of(h), params)):
                acc += g
    model.zero_grad(set_to_none=True)

    def step(k):
        h = model.hidden(*chunks[k])
        loss_of(h).backward()
        return h.detach()

    outs, rep = R.replay_chunks(model, routes, step)
    for k in range(3):
        assert torch.equal(outs[k], sep_h[k])
    for p, g in zip(params, sep_g):
        torch.testing.assert_close(p.grad if p.grad is not None else torch.zeros_like(p), g, rtol=1e-5, atol=1e-7)
    with torch.no_grad(), R.RouteReplay(model, "replay", routes[0]):
        stale = model.hidden(*chunks[1])                # what the old static-dict scope silently computed
    assert rel(stale, outs[1]) > 1e-3


# ---------------------------------------------------------------------------------------------------------------------
# B3: checkpoint recompute and backward placement
# ---------------------------------------------------------------------------------------------------------------------
@parametrize("ckpt", ["nonreentrant", "reentrant"])
def test_block_checkpoint_backward_inside_scope_matches_float64(ckpt):
    holder = Holder([make_moe(0.3, seed=s) for s in range(3)], ckpt=ckpt).train()
    x = torch.randn(2, 6, 16, generator=torch.Generator().manual_seed(2)).requires_grad_(True)
    valid = torch.ones(2, 6, dtype=torch.bool)
    chunks = [rand_routes(2, 6, 20, 3), rand_routes(2, 6, 21, 3)]
    params = [x] + list(holder.parameters())

    def step(k):                                               # forward and backward inside the binding
        for p in params:
            p.grad = None
        loss_of(holder(x, valid)).backward()                   # .backward(): reentrant checkpoint refuses .grad()
        return [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in params]

    got, rep = R.replay_chunks(holder, chunks, step)
    for k in range(2):
        g_ref = grads(loss_of(reference_stack(holder, x, valid, chunks[k])), params)
        for a, b in zip(got[k], g_ref):
            if b.abs().sum() > 0:
                assert rel(a, b) < 1e-6
            else:
                assert torch.equal(a, torch.zeros_like(a))


def test_full_model_block_checkpoint_equals_no_checkpoint_in_scope():
    model = tiny_model(0.3).train()
    ids, valid = ids_valid()
    routes = rand_routes(2, 8, 30)
    params = list(model.parameters())

    def hidden(use_ckpt):
        x = model.embedding(ids)
        for blk in model.blocks:
            x = checkpoint(blk, x, valid, use_reentrant=False) if use_ckpt else blk(x, valid)
        return model.norm(x)

    with R.RouteReplay(model, "replay", routes):
        g_plain = grads(loss_of(hidden(False)), params)
    with R.RouteReplay(model, "replay", routes):
        g_ckpt = grads(loss_of(hidden(True)), params)
    for a, b in zip(g_ckpt, g_plain):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)


@parametrize("ckpt", [None, "nonreentrant"])
def test_backward_after_scope_raises(ckpt):
    holder = Holder([make_moe(0.3, seed=s) for s in range(2)], ckpt=ckpt).train()
    x = torch.randn(2, 6, 16).requires_grad_(True)
    valid = torch.ones(2, 6, dtype=torch.bool)
    with R.RouteReplay(holder, "replay", rand_routes(2, 6, 40, 2)):
        loss = loss_of(holder(x, valid))
    with pytest.raises(R.RouteReplayError, match="after its RouteReplay scope closed"):
        loss.backward()


def test_backward_of_an_earlier_chunk_after_advancing_raises():
    holder = Holder([make_moe(0.3, seed=s) for s in range(2)], ckpt="nonreentrant").train()
    x = torch.randn(2, 6, 16).requires_grad_(True)
    valid = torch.ones(2, 6, dtype=torch.bool)
    with R.RouteReplay(holder, "replay", [rand_routes(2, 6, 41, 2), rand_routes(2, 6, 42, 2)]) as rep:
        loss0 = loss_of(holder(x, valid))
        rep.next_chunk()
        loss1 = loss_of(holder(x, valid))
        with pytest.raises(R.RouteReplayError, match="backward of chunk 0 ran while chunk 1"):
            (loss0 + loss1).backward()


# ---------------------------------------------------------------------------------------------------------------------
# B4, B5
# ---------------------------------------------------------------------------------------------------------------------
def test_caller_edits_after_construction_change_nothing():
    holder = Holder([make_moe(seed=s) for s in range(2)])
    x, valid = torch.randn(2, 6, 16), torch.ones(2, 6, dtype=torch.bool)
    routes = rand_routes(2, 6, 50, 2)
    keep = {i: r.clone() for i, r in routes.items()}
    rep = R.RouteReplay(holder, "replay", routes)
    for r in routes.values():
        r[..., 1] = r[..., 0]                            # duplicates after validation
    with torch.no_grad(), rep:
        y = holder(x, valid)
    with torch.no_grad(), R.RouteReplay(holder, "replay", keep):
        y_keep = holder(x, valid)
    assert torch.equal(y, y_keep)


def test_deepcopy_inside_scope_does_not_replay_stale_routes():
    model = tiny_model()
    ids, valid = ids_valid()
    with torch.no_grad():
        nat = model.hidden(ids, valid)
        with R.RouteReplay(model, "replay", rand_routes(2, 8, 60)):
            rep = model.hidden(ids, valid)
            clone = copy.deepcopy(model)
            inside = clone.hidden(ids, valid)            # the clone is not the patched module: natural routes
        after = clone.hidden(ids, valid)
        assert torch.equal(inside, nat) and torch.equal(after, nat) and not torch.equal(rep, nat)
        assert torch.equal(model.hidden(ids, valid), nat)
        with R.RouteReplay(clone, "record") as rec:      # the inert leftover is replaced, not refused
            clone.hidden(ids, valid)
    assert all("forward" not in m.__dict__ for _, m in R.moe_modules(clone))
    assert len(rec.records) == 1


def test_bound_forward_kept_past_the_scope_runs_team5s_forward():
    moe = make_moe(0.3)
    x, valid = torch.randn(2, 5, 16), torch.ones(2, 5, dtype=torch.bool)
    with torch.no_grad():
        nat = moe(x, valid)
        with R.RouteReplay(Holder([moe]), "replay", {0: rand_routes(2, 5, 61, 1)[0]}):
            held = moe.forward                           # a caller (or hook) that keeps the bound method
            rep = held(x, valid)
        assert not torch.equal(rep, nat)
        assert torch.equal(held(x, valid), nat)


# ---------------------------------------------------------------------------------------------------------------------
# B6: no host reads during forward, no unbounded records
# ---------------------------------------------------------------------------------------------------------------------
HOST_READS = ("item", "tolist", "numpy", "__int__", "__float__", "__bool__", "__index__")


def count_host_reads(monkeypatch):
    n = {"n": 0}
    for name in HOST_READS:
        orig = getattr(torch.Tensor, name)

        def wrapped(self, *a, _orig=orig, **k):
            n["n"] += 1
            return _orig(self, *a, **k)

        monkeypatch.setattr(torch.Tensor, name, wrapped)
    return n


def test_no_host_reads_during_replay_or_record_forward(monkeypatch):
    model = tiny_model(0.3).train()
    ids, valid = ids_valid()
    pad = valid.clone()
    pad[1, -2:] = False
    routes = rand_routes(2, 8, 70)
    rep = R.RouteReplay(model, "replay", routes, valid=pad)
    rec = R.RouteReplay(model, "record")
    n = count_host_reads(monkeypatch)
    with rep:
        n["n"] = 0
        loss_of(model.hidden(ids, pad)).backward()
        replay_reads = n["n"]
    with torch.no_grad(), rec:
        n["n"] = 0
        model.hidden(ids, pad)
        record_reads = n["n"]
    monkeypatch.undo()
    assert replay_reads == 0 and record_reads == 0
    assert rep.flip_stats()["tokens"] == 4 * 14


def test_replay_keeps_no_records_unless_asked():
    model = tiny_model()
    ids, valid = ids_valid()
    routes = rand_routes(2, 8, 80)
    with torch.no_grad():
        with R.RouteReplay(model, "replay", routes, allow_reuse=True) as rep:
            for _ in range(5):
                model.hidden(ids, valid)
        assert rep.records == []
        with R.RouteReplay(model, "replay", routes, allow_reuse=True, record_natural=True) as rep:
            for _ in range(5):
                model.hidden(ids, valid)
        assert len(rep.records) == 5
    assert rep._dev[0][0].shape == (16, K)               # routes flattened and placed once at __enter__


# ---------------------------------------------------------------------------------------------------------------------
# B7: padding
# ---------------------------------------------------------------------------------------------------------------------
def test_padding_with_valid_mask_accepts_engine_style_minus_one():
    model = tiny_model(0.3)
    ids, _ = ids_valid()
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[1, 5:] = False
    routes = rand_routes(2, 8, 90)
    eng = {i: r.clone() for i, r in routes.items()}
    filled = {i: r.clone() for i, r in routes.items()}
    for i in routes:
        eng[i][1, 5:] = -1
        filled[i][1, 5:] = torch.arange(K)
    with torch.no_grad():
        with R.RouteReplay(model, "replay", eng, valid=valid):
            a = model.hidden(ids, valid)
        with R.RouteReplay(model, "replay", filled):     # no mask: pad with any K distinct ids
            b = model.hidden(ids, valid)
    assert torch.equal(a, b)
    with pytest.raises(R.RouteReplayError, match="outside"):
        R.RouteReplay(model, "replay", eng)               # without the mask -1 is an error
    bad = {i: r.clone() for i, r in eng.items()}
    bad[2][0, 0] = E                                      # a real position is still checked under the mask
    with pytest.raises(R.RouteReplayError, match="outside"):
        R.RouteReplay(model, "replay", bad, valid=valid)
    dup = {i: r.clone() for i, r in routes.items()}
    dup[0][1, 6] = 0                                      # repeated 0 at a padded slot: error without the mask
    with pytest.raises(R.RouteReplayError, match="duplicate"):
        R.RouteReplay(model, "replay", dup)
    R.RouteReplay(model, "replay", dup, valid=valid)      # fine with it
    with pytest.raises(R.RouteReplayError, match="valid"):
        R.RouteReplay(model, "replay", routes, valid=valid[:, :4])


def test_padded_slot_run_as_real_token_is_reported_at_exit():
    model = tiny_model()
    ids, all_valid = ids_valid()
    valid = all_valid.clone()
    valid[0, -1] = False
    eng = rand_routes(2, 8, 91)
    for r in eng.values():
        r[0, -1] = -1
    with pytest.raises(R.RouteReplayError, match="valid=False in the routes ran as a real token"):
        with torch.no_grad(), R.RouteReplay(model, "replay", eng, valid=valid):
            model.hidden(ids, all_valid)
    assert all("forward" not in m.__dict__ for _, m in R.moe_modules(model))
