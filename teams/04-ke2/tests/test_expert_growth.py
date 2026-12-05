"""T04 C16: 96 to 384 expert expansion with optimizer carry (teams/04-ke2/expert_growth/).

Sizes are inputs: KE2_GROWTH_OLD / KE2_GROWTH_NEW (defaults 96 / 384, the real counts), KE2_GROWTH_D_MODEL, KE2_GROWTH_HIDDEN,
KE2_GROWTH_BLOCKS, KE2_GROWTH_STEPS (carried updates in the end-to-end test; default 5 keeps the suite fast, the proof uses 200).
KE2_V5_REVIEW_T05 points at a Team 5 review checkout; without it the pinned optimizer copy (a1591b6) runs.
"""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expert_growth"))

import expand_experts as eg
import expert_growth_check
import source
import toy_moe
from expert_growth_check import GATED, CheckConfig, run
from toy_moe import ToyConfig, ToyMoE, loss_sum, make_batches, optimizer_config, train_step

pytestmark = pytest.mark.no_kronecker

CLOSURE = Path(__file__).resolve().parents[2] / "05-architecture" / "lab5" / "readiness_r2" / "expert_closure.py"


def test_pinned_source_matches_pin_json():
    root, kind = source.resolve_source(None)
    info = source.source_info(root, kind)
    assert info["matches_pin"], info
    groups, optim = source.load_optim(root)
    assert callable(groups.build_groups) and callable(optim.build_optimizers)
    assert hasattr(optim, "Muon")


def small_cfg(**over) -> ToyConfig:
    base = dict(
        vocab=64,
        d_model=int(os.environ.get("KE2_GROWTH_D_MODEL", "16")),
        hidden=int(os.environ.get("KE2_GROWTH_HIDDEN", "8")),
        n_blocks=int(os.environ.get("KE2_GROWTH_BLOCKS", "2")),
        n_experts=int(os.environ.get("KE2_GROWTH_OLD", "96")),
        top_k=2,
        seq=8,
        batch=4,
    )
    base.update(over)
    return ToyConfig(**base)


def test_toy_moe_matches_production_groups():
    root, _ = source.resolve_source(None)
    groups_mod, _ = source.load_optim(root)
    torch.manual_seed(0)
    cfg = small_cfg()
    model = ToyMoE(cfg)
    groups = groups_mod.build_groups(model)
    groups_mod.check_partition(model, groups)
    experts = sorted(n for n, _ in groups["muon_experts"].params)
    gates = sorted(n for n, _ in groups["adamw_gates"].params)
    assert experts == sorted(
        f"blocks.{b}.moe.experts.{w}" for b in range(cfg.n_blocks) for w in ("W_gate", "W_up", "W_down")
    )
    assert gates == [f"blocks.{b}.moe.router.gate.weight" for b in range(cfg.n_blocks)]
    assert all(p.ndim == 3 and p.shape[0] == cfg.n_experts for _, p in groups["muon_experts"].params)
    assert all(p.shape == (cfg.n_experts, cfg.d_model) for _, p in groups["adamw_gates"].params)
    assert sorted(n for n, _ in groups["muon"].params) == ["embed", "head"]
    assert sorted(n for n, _ in groups["adamw_nodecay"].params) == [f"blocks.{b}.norm" for b in range(cfg.n_blocks)]


def test_toy_moe_loss_and_one_production_step():
    root, _ = source.resolve_source(None)
    groups_mod, optim_mod = source.load_optim(root)
    torch.manual_seed(0)
    cfg = small_cfg()
    model = ToyMoE(cfg)
    batches = make_batches(cfg, n=2, seed=1)
    assert batches[0]["x"].shape == (4, 8) and batches[0]["y"].shape == (4, 8)
    assert int((batches[0]["y"] == -100).sum()) == 4  # last position of every row is not scored
    loss = loss_sum(model, batches[0])
    assert torch.isfinite(loss) and loss.ndim == 0
    opt = optim_mod.build_optimizers(groups_mod.build_groups(model), optimizer_config())
    train_step(model, opt, batches[0])
    muon = dict(opt.named)["muon"]
    for name, p in model.named_parameters():
        if p.ndim == 3:
            assert "buf" in muon.state[p] and muon.state[p]["buf"].shape == p.shape, name
    adamw = dict(opt.named)["adamw"]
    routers = [p for n, p in model.named_parameters() if n.endswith(".router.gate.weight")]
    assert len(routers) == cfg.n_blocks
    for p in routers:
        assert {"exp_avg", "exp_avg_sq", "step"} <= set(adamw.state[p])


def fake_state(old=4, d=3, h=2, blocks=2, extra=False):
    st = {"embed": torch.randn(10, d), "head": torch.randn(10, d)}
    for b in range(blocks):
        st[f"blocks.{b}.norm"] = torch.ones(d)
        st[f"blocks.{b}.moe.router.gate.weight"] = torch.randn(old, d)
        st[f"blocks.{b}.moe.experts.W_gate"] = torch.randn(old, d, h)
        st[f"blocks.{b}.moe.experts.W_up"] = torch.randn(old, d, h)
        st[f"blocks.{b}.moe.experts.W_down"] = torch.randn(old, h, d)
        if extra:
            st[f"blocks.{b}.moe.router.expert_bias"] = torch.randn(old)
    return st


def test_parent_map_rule():
    assert eg.parent_map(4, 8) == (0, 1, 2, 3, 0, 1, 2, 3)
    assert eg.parent_map(96, 384)[:96] == tuple(range(96)) and eg.parent_map(96, 384)[100] == 4
    with pytest.raises(ValueError):
        eg.parent_map(4, 6)  # not a multiple
    with pytest.raises(ValueError):
        eg.parent_map(4, 4)  # no growth
    with pytest.raises(ValueError):
        eg.parent_map(4, 8, parent_of=lambda c: 0)  # existing experts must stay themselves
    with pytest.raises(ValueError):
        eg.parent_map(4, 8, parent_of=lambda c: c if c < 4 else 7)  # parent out of range


def test_discover_finds_layers_and_extra_rows():
    layers = eg.discover(fake_state(extra=True), old=4)
    assert [lay.prefix for lay in layers] == ["blocks.0.moe", "blocks.1.moe"]
    lay = layers[0]
    assert lay.experts == {
        "gate": "blocks.0.moe.experts.W_gate",
        "up": "blocks.0.moe.experts.W_up",
        "down": "blocks.0.moe.experts.W_down",
    }
    assert lay.router == "blocks.0.moe.router.gate.weight"
    assert lay.extra == ("blocks.0.moe.router.expert_bias",)
    assert eg.discover(fake_state(), old=4)[0].extra == ()


@pytest.mark.parametrize(
    "damage", ["no_router", "missing_role", "wrong_count", "down_not_transposed", "router_shape", "no_experts"]
)
def test_discover_rejects_inconsistent_layouts(damage):
    st = fake_state()
    if damage == "no_router":
        del st["blocks.0.moe.router.gate.weight"]
    elif damage == "missing_role":
        del st["blocks.1.moe.experts.W_up"]
    elif damage == "wrong_count":
        st["blocks.0.moe.experts.W_down"] = torch.randn(5, 2, 3)
    elif damage == "down_not_transposed":
        st["blocks.0.moe.experts.W_down"] = torch.randn(4, 3, 2)  # [old, d, h]; W_down must be [old, h, d]
    elif damage == "router_shape":
        st["blocks.1.moe.router.gate.weight"] = torch.randn(4, 4)  # [old, d + 1]
    else:
        st = {"embed": torch.randn(10, 3)}
    with pytest.raises(ValueError):
        eg.discover(st, old=4)


def test_expand_model_state_copies_parents_and_leaves_the_rest():
    st = fake_state(extra=True)
    plan = eg.make_plan(st, old=4, new=8)
    out = eg.expand_model_state(st, plan)
    assert set(out) == set(st)
    for key in (
        "blocks.0.moe.experts.W_gate",
        "blocks.1.moe.experts.W_down",
        "blocks.0.moe.router.gate.weight",
        "blocks.1.moe.router.expert_bias",
    ):
        assert out[key].shape[0] == 8 and out[key].shape[1:] == st[key].shape[1:]
        for child, parent in enumerate(plan.parent):
            assert torch.equal(out[key][child], st[key][parent]), (key, child)
        assert out[key].data_ptr() != st[key].data_ptr()
    for key in ("embed", "head", "blocks.0.norm"):
        assert out[key] is st[key]


def fake_optim_state(st, old=4):
    """A production-shaped Optimizers.state_dict() for fake_state(): Muon over embed, head and the stacks; AdamW over norms and routers."""
    muon_names = ["embed", "head"] + [k for k in st if k.endswith((".W_gate", ".W_up", ".W_down"))]
    adamw_names = [k for k in st if k.endswith(".norm")] + [k for k in st if k.endswith(".router.gate.weight")]
    muon = {
        "state": {i: {"buf": torch.randn_like(st[n])} for i, n in enumerate(muon_names)},
        "param_groups": [{"params": list(range(len(muon_names))), "lr": 0.02}],
    }
    adamw = {
        "state": {
            i: {"step": torch.tensor(3.0), "exp_avg": torch.randn_like(st[n]), "exp_avg_sq": torch.rand_like(st[n])}
            for i, n in enumerate(adamw_names)
        },
        "param_groups": [{"params": list(range(len(adamw_names))), "lr": 1e-3}],
    }
    return {"muon": muon, "adamw": adamw}, {"muon": muon_names, "adamw": adamw_names}


def test_expand_optimizer_state_copies_rows_and_keeps_counters():
    st = fake_state()
    plan = eg.make_plan(st, old=4, new=8)
    optim_state, names = fake_optim_state(st)
    out = eg.expand_optimizer_state(optim_state, names, plan)
    assert set(out) == {"muon", "adamw"} and out["muon"]["param_groups"] == optim_state["muon"]["param_groups"]
    for opt in ("muon", "adamw"):
        for idx, name in enumerate(names[opt]):
            before, after = optim_state[opt]["state"][idx], out[opt]["state"][idx]
            if name in plan.grown_keys():
                for key, v in before.items():
                    if v.ndim == 0:
                        assert torch.equal(after[key], v)  # step counter kept
                    else:
                        assert after[key].shape == (8, *v.shape[1:])
                        for child, parent in enumerate(plan.parent):
                            assert torch.equal(after[key][child], v[parent])
            else:
                assert after is before


def test_expand_optimizer_state_handles_zero1_bufs_layout():
    st = fake_state()
    plan = eg.make_plan(st, old=4, new=8)
    optim_state, names = fake_optim_state(st)
    key = names["muon"].index("blocks.0.moe.experts.W_gate")
    per_expert = {e: torch.randn(3, 2) for e in range(4)}
    optim_state["muon"]["state"][key] = {"bufs": per_expert}
    out = eg.expand_optimizer_state(optim_state, names, plan)
    bufs = out["muon"]["state"][key]["bufs"]
    assert sorted(bufs) == list(range(8))
    for child, parent in enumerate(plan.parent):
        assert torch.equal(bufs[child], per_expert[parent]) and bufs[child].data_ptr() != per_expert[parent].data_ptr()
    del optim_state["muon"]["state"][key]["bufs"][2]  # a rank that does not own every parent cannot expand locally
    with pytest.raises(ValueError):
        eg.expand_optimizer_state(optim_state, names, plan)


def test_expand_optimizer_state_refuses_empty_or_misshapen_state():
    st = fake_state()
    plan = eg.make_plan(st, old=4, new=8)
    optim_state, names = fake_optim_state(st)
    key = names["muon"].index("blocks.1.moe.experts.W_up")
    optim_state["muon"]["state"][key] = {}
    with pytest.raises(ValueError, match="empty"):
        eg.expand_optimizer_state(optim_state, names, plan)
    optim_state["muon"]["state"][key] = {"buf": torch.zeros(5, 3, 2)}
    with pytest.raises(ValueError, match="rows"):
        eg.expand_optimizer_state(optim_state, names, plan)
    del optim_state["muon"]["state"][key]  # a grown parameter with no state at all: the optimizer was never primed
    with pytest.raises(ValueError, match="primed"):
        eg.expand_optimizer_state(optim_state, names, plan)
    with pytest.raises(ValueError, match="order"):
        eg.expand_optimizer_state(optim_state, {"muon": names["muon"][:-1], "adamw": names["adamw"]}, plan)


def test_expand_optimizer_state_rejects_unknown_layouts_and_missing_name_orders():
    st = fake_state()
    plan = eg.make_plan(st, old=4, new=8)
    optim_state, names = fake_optim_state(st)
    key = names["muon"].index("blocks.0.moe.experts.W_up")
    optim_state["muon"]["state"][key] = {"bufs": [torch.randn(3, 2) for _ in range(4)]}  # a list, not the ZeRO-1 dict
    with pytest.raises(ValueError, match="unsupported layout"):
        eg.expand_optimizer_state(optim_state, names, plan)
    optim_state, names = fake_optim_state(st)
    with pytest.raises(ValueError, match="no parameter name order"):
        eg.expand_optimizer_state(optim_state, {"muon": names["muon"]}, plan)


def test_optimizer_param_names_follow_the_flat_group_order():
    root, _ = source.resolve_source(None)
    groups_mod, optim_mod = source.load_optim(root)
    torch.manual_seed(0)
    model = ToyMoE(small_cfg())
    opt = optim_mod.build_optimizers(groups_mod.build_groups(model), optimizer_config())
    names = eg.optimizer_param_names(model, opt)
    assert set(names) == {"muon", "adamw"}
    flat = [n for n, _ in model.named_parameters()]
    assert sorted(names["muon"] + names["adamw"]) == sorted(flat)
    muon = dict(opt.named)["muon"]
    by_id = {id(p): n for n, p in model.named_parameters()}
    assert names["muon"] == [by_id[id(p)] for g in muon.param_groups for p in g["params"]]


def primed_parent(seed=0, prime_steps=3):
    root, _ = source.resolve_source(None)
    groups_mod, optim_mod = source.load_optim(root)
    torch.manual_seed(seed)
    cfg = small_cfg()
    model = ToyMoE(cfg)
    opt = optim_mod.build_optimizers(groups_mod.build_groups(model), optimizer_config())
    batches = make_batches(cfg, n=4, seed=seed + 1)
    for i in range(prime_steps):
        train_step(model, opt, batches[i % len(batches)])
    return cfg, model, opt, batches, groups_mod, optim_mod


def test_grow_copies_everything_and_verifies():
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    new = int(os.environ.get("KE2_GROWTH_NEW", "384"))
    before = {k: v.clone() for k, v in parent.state_dict().items()}
    grown = eg.grow(
        parent,
        opt,
        lambda n: ToyMoE(replace(cfg, n_experts=n)),
        optimizer_config(),
        new=new,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    assert grown.report["pass"], {k: v for k, v in grown.report["checks"].items() if not v["pass"]}
    assert grown.plan.new == new and len(grown.plan.layers) == cfg.n_blocks
    assert all(lay.extra == () for lay in grown.plan.layers)  # the toy has no extra per-expert tensors
    assert all(torch.equal(before[k], v) for k, v in parent.state_dict().items())  # the parent is untouched
    gm = grown.model.state_dict()
    muon_new = dict(grown.optimizers.named)["muon"]
    muon_old = dict(opt.named)["muon"]
    pold = dict(parent.named_parameters())
    pnew = dict(grown.model.named_parameters())
    for lay in grown.plan.layers:
        for role in eg.ROLES:
            key = lay.experts[role]
            buf_old = muon_old.state[pold[key]]["buf"]
            buf_new = muon_new.state[pnew[key]]["buf"]
            assert gm[key].shape[0] == new and buf_new.shape == gm[key].shape
            for child, par in enumerate(grown.plan.parent):
                assert torch.equal(gm[key][child], before[key][par]) and torch.equal(buf_new[child], buf_old[par])
    adam_new = dict(grown.optimizers.named)["adamw"]
    adam_old = dict(opt.named)["adamw"]
    for lay in grown.plan.layers:
        s_old = adam_old.state[pold[lay.router]]
        s_new = adam_new.state[pnew[lay.router]]
        assert torch.equal(s_new["step"], s_old["step"])
        assert torch.equal(s_new["exp_avg"], s_old["exp_avg"][list(grown.plan.parent)])


def test_grow_refuses_an_unprimed_optimizer():
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent(prime_steps=0)
    with pytest.raises(ValueError, match="primed"):
        eg.grow(
            parent,
            opt,
            lambda n: ToyMoE(replace(cfg, n_experts=n)),
            optimizer_config(),
            new=2 * cfg.n_experts,
            groups_mod=groups_mod,
            optim_mod=optim_mod,
        )


def test_verify_expansion_catches_tampering():
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    grown = eg.grow(
        parent,
        opt,
        lambda n: ToyMoE(replace(cfg, n_experts=n)),
        optimizer_config(),
        new=2 * cfg.n_experts,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    lay = grown.plan.layers[0]
    p = dict(grown.model.named_parameters())[lay.experts["gate"]]
    with torch.no_grad():
        p[-1].add_(1.0)
    report = eg.verify_expansion(parent, opt, grown.model, grown.optimizers, grown.plan)
    assert not report["pass"] and not report["checks"]["expert_copies"]["pass"]
    with torch.no_grad():
        p[-1].sub_(1.0)
    dict(grown.optimizers.named)["muon"].state[p]["buf"][-1].add_(1.0)
    report = eg.verify_expansion(parent, opt, grown.model, grown.optimizers, grown.plan)
    assert not report["pass"] and not report["checks"]["expert_momentum"]["pass"]


def test_carry_records_have_the_team5_shape_and_are_views():
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    new = 2 * cfg.n_experts
    grown = eg.grow(
        parent,
        opt,
        lambda n: ToyMoE(replace(cfg, n_experts=n)),
        optimizer_config(),
        new=new,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    src_e, src_r = eg.carry_records(parent, opt, grown.plan.layers)
    dst_e, dst_r = eg.carry_records(grown.model, grown.optimizers, grown.plan.layers)
    layers = [lay.prefix for lay in grown.plan.layers]
    assert set(src_e) == {(lay, e, r) for lay in layers for e in range(cfg.n_experts) for r in eg.ROLES}
    assert set(dst_e) == {(lay, e, r) for lay in layers for e in range(new) for r in eg.ROLES}
    assert set(src_r) == set(layers) and src_r[layers[0]]["weight"].shape == (cfg.n_experts, cfg.d_model)
    rec = dst_e[layers[0], new - 1, "down"]
    assert set(rec) == {"weight", "state"} and set(rec["state"]) == {"buf"}
    assert rec["weight"].shape == rec["state"]["buf"].shape == (cfg.hidden, cfg.d_model)
    stack = dict(grown.model.named_parameters())[grown.plan.layers[0].experts["down"]]
    assert rec["weight"].data_ptr() == stack[new - 1].data_ptr()  # a view into the live stack, not a clone
    assert set(dst_r) == set(layers) and dst_r[layers[0]]["weight"].shape == (new, cfg.d_model)
    assert {"step", "exp_avg", "exp_avg_sq"} <= set(dst_r[layers[0]]["state"])


@pytest.mark.skipif(not CLOSURE.exists(), reason="Team 5's expert_closure.py (#1396) is not in this checkout")
def test_team5_gate_accepts_the_carry():
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    new = int(os.environ.get("KE2_GROWTH_NEW", "384"))
    grown = eg.grow(
        parent,
        opt,
        lambda n: ToyMoE(replace(cfg, n_experts=n)),
        optimizer_config(),
        new=new,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    spec = importlib.util.spec_from_file_location("expert_closure", CLOSURE)
    closure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(closure)
    src_e, src_r = eg.carry_records(parent, opt, grown.plan.layers)
    dst_e, dst_r = eg.carry_records(grown.model, grown.optimizers, grown.plan.layers)
    maps = {lay.prefix: list(grown.plan.parent) for lay in grown.plan.layers}
    result = closure.verify_expert_carry(src_e, dst_e, src_r, dst_r, maps, source_count=cfg.n_experts, target_count=new)
    assert result["interface_contract_verified"] and result["copied_expert_muon_states"] == new * 3 * cfg.n_blocks
    assert closure.inspect_expert_state(dst_e, target_count=new)["all_expert_states_present"]


def test_grow_row_copies_a_per_expert_buffer_without_optimizer_state(monkeypatch):
    class BiasRouter(toy_moe.Router):
        def __init__(self, d: int, n_experts: int):
            super().__init__(d, n_experts)
            self.register_buffer("expert_bias", torch.zeros(n_experts))

    monkeypatch.setattr(toy_moe, "Router", BiasRouter)
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    key = "blocks.0.moe.router.expert_bias"
    with torch.no_grad():
        parent.state_dict()[key].copy_(torch.arange(cfg.n_experts, dtype=torch.float32))
    new = 2 * cfg.n_experts
    grown = eg.grow(
        parent,
        opt,
        lambda n: ToyMoE(replace(cfg, n_experts=n)),
        optimizer_config(),
        new=new,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    assert grown.plan.layers[0].extra == (key,)
    assert grown.report["pass"], {k: v for k, v in grown.report["checks"].items() if not v["pass"]}
    bias = grown.model.state_dict()[key]
    assert bias.shape == (new,) and torch.equal(bias, parent.state_dict()[key][list(grown.plan.parent)])


def test_grow_refuses_a_changed_optimizer_config():
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    build = lambda n: ToyMoE(replace(cfg, n_experts=n))  # noqa: E731
    with pytest.raises(ValueError, match="parent's optimizer config"):
        eg.grow(
            parent,
            opt,
            build,
            {**optimizer_config(), "muon_lr": 0.5},
            new=2 * cfg.n_experts,
            groups_mod=groups_mod,
            optim_mod=optim_mod,
        )
    grown = eg.grow(
        parent, opt, build, optimizer_config(), new=2 * cfg.n_experts, groups_mod=groups_mod, optim_mod=optim_mod
    )
    old_groups = dict(opt.named)["muon"].param_groups
    new_groups = dict(grown.optimizers.named)["muon"].param_groups
    assert [g["name"] for g in new_groups] == [g["name"] for g in old_groups]
    for a, b in zip(old_groups, new_groups, strict=True):
        assert (b["lr"], b["momentum"], b["in_out"]) == (a["lr"], a["momentum"], a["in_out"])


def test_grow_refuses_a_different_parameter_order():
    class HeadFirst(ToyMoE):
        """Same parameters, but `head` registered before `embed`: the fresh optimizer would index the state differently."""

        def __init__(self, cfg):
            super().__init__(cfg)
            head, embed = self.head, self.embed
            del self.head, self.embed
            self.head, self.embed = head, embed

    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    assert [n for n, _ in HeadFirst(cfg).named_parameters()] != [n for n, _ in parent.named_parameters()]
    with pytest.raises(ValueError, match="orders parameters differently"):
        eg.grow(
            parent,
            opt,
            lambda n: HeadFirst(replace(cfg, n_experts=n)),
            optimizer_config(),
            new=2 * cfg.n_experts,
            groups_mod=groups_mod,
            optim_mod=optim_mod,
        )


def test_grow_refuses_a_different_device_or_dtype():
    cfg, parent, opt, _, groups_mod, optim_mod = primed_parent()
    with pytest.raises(ValueError, match="device and dtype"):
        eg.grow(
            parent,
            opt,
            lambda n: ToyMoE(replace(cfg, n_experts=n)).to(torch.float64),
            optimizer_config(),
            new=2 * cfg.n_experts,
            groups_mod=groups_mod,
            optim_mod=optim_mod,
        )


def _same(a, b) -> bool:
    """Deep equality for state dicts: tensors with torch.equal (same dtype), containers element-wise, the rest with ==."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def test_training_the_grown_model_leaves_the_parent_and_its_optimizer_alone():
    cfg, parent, opt, batches, groups_mod, optim_mod = primed_parent()
    model_before = copy.deepcopy(parent.state_dict())
    optim_before = copy.deepcopy(opt.state_dict())
    grown = eg.grow(
        parent,
        opt,
        lambda n: ToyMoE(replace(cfg, n_experts=n)),
        optimizer_config(),
        new=2 * cfg.n_experts,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    grown_before = copy.deepcopy(grown.model.state_dict())
    for i in range(3):
        train_step(grown.model, grown.optimizers, batches[i % len(batches)])
    assert not _same(grown_before, grown.model.state_dict())  # the grown model did move
    assert _same(model_before, parent.state_dict())
    assert _same(optim_before, opt.state_dict())


def test_expert_growth_check_passes_at_small_size():
    cfg = CheckConfig(
        old=int(os.environ.get("KE2_GROWTH_OLD", "96")),
        new=int(os.environ.get("KE2_GROWTH_NEW", "384")),
        d_model=int(os.environ.get("KE2_GROWTH_D_MODEL", "16")),
        hidden=int(os.environ.get("KE2_GROWTH_HIDDEN", "8")),
        n_blocks=int(os.environ.get("KE2_GROWTH_BLOCKS", "2")),
        steps=int(os.environ.get("KE2_GROWTH_STEPS", "5")),
        prime_steps=2,
    )
    report = run(cfg)
    failed = {k: report[k] for k in GATED if k in report and report[k]["pass"] is False}
    assert not failed, failed
    assert report["overall"]["pass"]
    cont = report["continuation"]
    assert (
        cont["completed_updates"] == cfg.steps and cont["muon_buf_addresses_stable"] and cont["muon_buf_values_changed"]
    )
    assert report["step0"]["parent_loss"] > 0 and "grown_loss" in report["step0"]
    assert len(report["recovery"]["observations"]) == cfg.steps + 1
    assert "/Users/" not in str(report) and "/home/" not in str(report)


def test_expert_growth_check_hides_absolute_paths_and_reports_a_missing_closure():
    cfg = CheckConfig(
        old=4,
        new=8,
        d_model=8,
        hidden=4,
        n_blocks=1,
        steps=2,
        prime_steps=1,
        train_batches=4,
        closure="/nonexistent/lab/expert_closure.py",  # does not exist: the gate was asked for and cannot run
    )
    report = run(cfg)
    assert report["team5_gate"]["pass"] is False and "does not exist" in report["team5_gate"]["error"]
    assert report["overall"]["failed"] == ["team5_gate"]
    assert report["config"]["closure"] == "expert_closure.py"
    assert "/Users/" not in str(report) and "/home/" not in str(report)
    assert report["parent_unchanged"] == {"pass": True, "model_unchanged": True, "optimizer_unchanged": True}
    cont = report["continuation"]
    assert cont["pass"] and cont["muon_buf_addresses_stable"] and cont["muon_buf_values_changed"]
    assert cont["muon_buf_stacks_witnessed"] == 3
    routing = report["routing"]
    assert routing["fraction_topk_within_one_parent"]["step0"] == 1.0  # new/old = 2 >= top_k = 2: every top-k ties
    assert routing["distinct_expert_matrices_at_step0"] == routing["expected_if_symmetry_held"] == 4
    assert {"min_loss", "min_step", "steps_above_parent", "first_above_parent_step"} <= set(report["recovery"])


def test_routing_diagnostics_runs_at_a_tiny_size_and_sees_zero_router_gradient():
    import routing_diagnostics

    cfg = CheckConfig(old=8, new=32, d_model=8, hidden=4, n_blocks=1, steps=3, prime_steps=1, train_batches=4)
    report = routing_diagnostics.run(cfg)
    assert {"config", "torch", "hardware_type", "source", "router_grad_max_first_batch", "blocks", "totals"} <= set(
        report
    )
    assert set(report["blocks"]) == {"blocks.0.moe"}
    block = report["blocks"]["blocks.0.moe"]
    assert {
        "groups",
        "moved_slot_patterns",
        "moved_pairs_bit_identical",
        "unmoved_copies_of_moved_groups_identical_to_snapshot",
        "groups_never_routed_to",
        "router_rows_moved",
        "copies_of_a_parent_share_one_router_row",
    } <= set(block)
    assert block["groups"]["zero_copies_moved"] + block["groups"]["two_copies_moved"] + block["groups"]["other"] == 8
    grad = report["router_grad_max_first_batch"]
    assert (
        grad["grown"]["blocks.0.moe"] == 0.0
    )  # growth factor 4 >= top_k 2: both selected experts are identical copies
    assert grad["parent"]["blocks.0.moe"] > 0.0
    totals = report["totals"]
    assert totals["growth_factor"] == 4 and totals["carried_updates"] == 3 and totals["max_distinct"] == 32
    assert report["hardware_type"].startswith("cpu, ")
    assert "/Users/" not in str(report) and "/home/" not in str(report)


def test_perturbation_breaks_the_copy_symmetry_within_tolerance():
    base = dict(
        old=int(os.environ.get("KE2_GROWTH_OLD", "96")),
        new=int(os.environ.get("KE2_GROWTH_NEW", "384")),
        d_model=int(os.environ.get("KE2_GROWTH_D_MODEL", "16")),
        hidden=int(os.environ.get("KE2_GROWTH_HIDDEN", "8")),
        n_blocks=int(os.environ.get("KE2_GROWTH_BLOCKS", "2")),
        steps=int(os.environ.get("KE2_GROWTH_STEPS", "20")),
        prime_steps=10,
    )
    exact = run(CheckConfig(**base))
    pert = run(CheckConfig(**base, perturb_eps=0.05, perturb_atol=0.1, perturb_rtol=0.0))
    assert exact["perturbation"]["pass"] is None and exact["perturbation"]["eps"] == 0.0
    assert exact["step0"] == pert["step0"]  # exact-copy parity is measured before the perturbation, unchanged
    assert pert["perturbation"]["pass"] is True
    assert pert["perturbation"]["rows_perturbed"] == (base["new"] - base["old"]) * base["n_blocks"]
    assert pert["perturbation"]["seed"] == CheckConfig.seed + CheckConfig.perturb_seed_offset
    assert abs(pert["perturbation"]["change_vs_exact_copy"]) <= 0.1
    assert pert["perturbation"]["tolerance"] == {"atol": 0.1, "rtol": 0.0}
    assert exact["routing"]["fraction_topk_within_one_parent"]["after_training"] == 1.0
    assert exact["routing"]["groups_with_distinct_routing_among_copies"]["after_training"] == 0
    assert pert["routing"]["fraction_topk_within_one_parent"]["step0"] == 1.0  # step 0 is the exact copy in both runs
    assert pert["routing"]["fraction_topk_within_one_parent"]["after_training"] < 1.0
    assert (
        pert["routing"]["groups_with_distinct_routing_among_copies"]["after_training"]
        > exact["routing"]["groups_with_distinct_routing_among_copies"]["after_training"]
    )
    assert pert["routing"]["symmetry_broken"] is True and exact["routing"]["symmetry_broken"] is False
    assert pert["overall"]["pass"]
    assert "/Users/" not in str(pert) and "/home/" not in str(pert)


def test_routing_diagnostics_with_perturbation_snapshots_after_the_noise():
    import routing_diagnostics

    cfg = CheckConfig(
        old=8, new=32, d_model=8, hidden=4, n_blocks=1, steps=0, prime_steps=1, train_batches=4, perturb_eps=0.05
    )
    report = routing_diagnostics.run(cfg)
    pert = report["perturbation"]
    assert pert["eps"] == 0.05 and pert["seed"] == cfg.seed + 3 and pert["rows_perturbed"] == 24
    assert report["config"]["perturb_eps"] == 0.05 and report["config"]["perturb_seed_offset"] == 3
    block = report["blocks"]["blocks.0.moe"]
    assert block["router_rows_moved"] == 0  # snapshot taken after the perturbation: with no update nothing "moved"
    assert block["groups"]["zero_copies_moved"] == 8 and block["groups_with_three_or_four_copies_moved"] == 0
    assert block["copies_of_a_parent_share_one_router_row"] is False  # the noise did land on the children's rows
    assert report["totals"]["carried_updates"] == 0 and report["totals"]["groups_with_three_or_four_copies_moved"] == 0
    exact = routing_diagnostics.run(replace(cfg, perturb_eps=0.0))
    assert exact["perturbation"]["eps"] == 0.0 and "seed" not in exact["perturbation"]
    assert exact["blocks"]["blocks.0.moe"]["copies_of_a_parent_share_one_router_row"] is True
    assert "/Users/" not in str(report) and "/home/" not in str(report)


@pytest.mark.parametrize("eps", [-0.01, float("nan")])
def test_a_bad_perturb_eps_is_rejected_not_read_as_off(eps, capsys):
    import routing_diagnostics

    cfg = CheckConfig(old=4, new=8, d_model=8, hidden=4, n_blocks=1, steps=1, prime_steps=1, train_batches=4)
    with pytest.raises(ValueError):
        run(replace(cfg, perturb_eps=eps))
    with pytest.raises(ValueError):
        routing_diagnostics.run(replace(cfg, perturb_eps=eps))
    args = ["--old", "4", "--new", "8", "--d-model", "8", "--hidden", "4", "--n-blocks", "1", "--steps", "1"]
    assert (
        expert_growth_check.main([*args, "--prime-steps", "1", "--train-batches", "4", "--perturb-eps", str(eps)]) == 2
    )
    assert capsys.readouterr().out.startswith("error: eps must be a finite, non-negative number")
    assert (
        routing_diagnostics.main([*args, "--prime-steps", "1", "--train-batches", "4", "--perturb-eps", str(eps)]) == 2
    )
    assert capsys.readouterr().out.startswith("error: eps must be a finite, non-negative number")


def test_symmetry_broken_is_not_claimed_when_the_growth_factor_is_below_top_k():
    # factor 2 < top_k 4: every token's top-4 must span at least two parents, so the fraction within one parent is 0 by
    # geometry; with exact copies kept (eps 0) that must not read as a broken symmetry
    cfg = CheckConfig(old=8, new=16, top_k=4, d_model=8, hidden=4, n_blocks=1, steps=2, prime_steps=1, train_batches=4)
    report = run(cfg)
    routing = report["routing"]
    assert report["step0"]["growth_factor"] == 2 and routing["fraction_topk_within_one_parent"]["after_training"] == 0.0
    assert routing["groups_with_distinct_routing_among_copies"]["after_training"] == 0
    assert routing["symmetry_broken"] is False
