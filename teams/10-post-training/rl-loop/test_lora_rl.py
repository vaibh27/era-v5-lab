"""LoRA as the RL method (train.lora): only lora_A / lora_B train, base weights never change, the sampler gets the
merged weights under the Hugging Face names, and state resumes.

Toy task, tiny random OLMoE, CPU. Fixtures, not training data.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train  # noqa: E402

TIMING = {"times_s", "step_s", "seconds", "rollout_tokens_per_s", "peak_torch_gb", "gpu_used_gb", "gpu_total_gb",
          "optim_step_s", "quant_refresh_s"}


PROTOCOL = {"test_fixture": True}  # state_identity needs the resolved protocol (PT-013)


def cfg_lora(out: Path, steps: int, **lora) -> dict:
    cfg = yaml.safe_load((HERE / "config" / "smoke_objective_v1.yaml").read_text())
    cfg["out_dir"] = str(out)
    cfg["verbose"] = False
    cfg["train"].update(steps=steps, eval_every=4, state_every=2, state_dir=str(out / "state"), ppo_epochs=1, lr=0.01,
                        lora={"r": 4, "alpha": 8.0, **lora})
    return cfg


def rows(out: Path, name: str) -> list[dict]:
    return [{k: v for k, v in json.loads(line).items() if k not in TIMING}
            for line in (out / name).read_text().splitlines()]


def final_state(out: Path) -> dict:
    latest = json.loads((out / "state" / "LATEST.json").read_text())
    return torch.load(out / "state" / latest["file"], map_location="cpu", weights_only=False)


def test_lora_trains_only_adapters_and_reports_size(tmp_path):
    s = train.train(cfg_lora(tmp_path / "run", 8))
    lo = s["lora"]
    assert lo["method"] == "lora" and lo["r"] == 4 and lo["alpha"] == 8.0 and lo["wrapped_modules"] > 0
    assert lo["adapter_bytes_fp32"] == 4 * lo["trainable"] > 0
    st = final_state(tmp_path / "run")
    assert st["trainable"] and all(n.endswith((".lora_A", ".lora_B")) for n in st["trainable"])
    assert sum(v.numel() for v in st["trainable"].values()) == lo["trainable"]
    assert s["router_unchanged"]
    assert s["trainable_weight_change"]["share_changed"] > 0  # the adapters did move


def test_lora_base_weights_and_router_are_bitwise_unchanged(tmp_path, monkeypatch):
    seen = {}
    bench = train.load_bench()
    real_apply = bench.apply_method

    def spy(model, method, args):
        seen["before"] = {n: p.detach().clone() for n, p in model.named_parameters()}
        seen["model"] = model
        return real_apply(model, method, args)

    monkeypatch.setattr(bench, "apply_method", spy)
    monkeypatch.setattr(train, "load_bench", lambda: bench)
    train.train(cfg_lora(tmp_path / "run", 6))
    after = {n.replace(".base.", "."): p for n, p in seen["model"].named_parameters()
             if not n.endswith((".lora_A", ".lora_B"))}
    assert set(after) == set(seen["before"])  # wrapping renames x.q_proj.weight to x.q_proj.base.weight, nothing else
    for n, p in seen["before"].items():
        assert torch.equal(p, after[n].detach()), n  # every pretrained tensor, routers included


def _wrapped_block(r=2, alpha=4.0):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 3, bias=False)
            self.gate = torch.nn.Linear(4, 2, bias=False)  # a router-like name: must not be wrapped
    torch.manual_seed(0)
    net = torch.nn.Module()
    net.blk = Block()
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    bench = train.load_bench()
    info = bench.apply_method(net, "lora", argparse.Namespace(lora_r=r, lora_alpha=alpha, seed=0))
    return bench, net, before, info


def test_merged_weights_keep_hf_names_and_equal_w_plus_scaled_ba():
    bench, net, before, info = _wrapped_block()
    assert info["wrapped_modules"] == 1
    m = net.blk.q_proj
    named = train.lora_merged_weights(net, bench.LoRALinear)
    assert [n for n, _ in named] == ["blk.q_proj.weight"]
    assert torch.equal(named[0][1], before["blk.q_proj.weight"])  # B = 0 at the start: the sampler holds the base
    with torch.no_grad():
        m.lora_B.copy_(torch.arange(6.0).reshape(3, 2))
    named = train.lora_merged_weights(net, bench.LoRALinear)
    expected = before["blk.q_proj.weight"] + 2.0 * (m.lora_B @ m.lora_A)  # alpha / r = 4 / 2
    assert torch.allclose(named[0][1], expected)
    x = torch.randn(5, 4)
    assert torch.allclose(m(x), x @ expected.t(), atol=1e-6)  # what the trainer applies is what the sampler gets


def test_lora_refuses_dt_and_trainable_patterns(tmp_path):
    cfg = cfg_lora(tmp_path / "a", 2)
    cfg["train"]["dt"] = {"targets": "attn", "alpha_steps": 2}
    with pytest.raises(ValueError, match="train.lora"):
        train.train(cfg)
    cfg = cfg_lora(tmp_path / "b", 2)
    cfg["train"]["trainable"] = ["attn"]
    with pytest.raises(ValueError, match="train.lora"):
        train.train(cfg)


def test_lora_stop_and_continue_equals_uninterrupted(tmp_path):
    train.train(cfg_lora(tmp_path / "whole", 8))
    cfg = cfg_lora(tmp_path / "split", 8)
    cfg["train"]["max_steps_this_call"] = 3
    assert train.train(copy.deepcopy(cfg))["status"] == "PAUSED_AT_DEADLINE"
    del cfg["train"]["max_steps_this_call"]
    done = train.train(copy.deepcopy(cfg))
    assert done["status"] == "COMPLETE" and done["resumed_from_step"] == 3
    assert rows(tmp_path / "whole", "metrics.jsonl") == rows(tmp_path / "split", "metrics.jsonl")
    a, b = final_state(tmp_path / "whole"), final_state(tmp_path / "split")
    for n in a["trainable"]:
        assert torch.equal(a["trainable"][n], b["trainable"][n]), n


def test_resume_refuses_different_lora_settings(tmp_path):
    # alpha changes no tensor shape, so only train.lora in the state identity can catch it
    cfg = cfg_lora(tmp_path / "run", 8)
    cfg["train"]["max_steps_this_call"] = 2
    train.train(copy.deepcopy(cfg))
    cfg["train"]["lora"]["alpha"] = 16.0
    del cfg["train"]["max_steps_this_call"]
    with pytest.raises(RuntimeError, match=r"different run \(differs in \['train'\]\)"):
        train.train(cfg)


def test_lora_refuses_the_quant_sampler(tmp_path):
    cfg = cfg_lora(tmp_path / "q", 2)
    cfg["train"].update(sampler="quant", quant={"scheme": "w8a8_sim"})  # would quantize the base and drop the adapter
    with pytest.raises(ValueError, match="train.lora"):
        train.train(cfg)


# --- the vLLM branch on CPU: FakeEngine (test_sampler_branches.py) is a second model that changes only through sync()

def run_engine(monkeypatch, out: Path, steps: int, extra: dict | None = None):
    from test_sampler_branches import FakeEngine  # noqa: PLC0415
    fake = FakeEngine()
    real_build = train.build_model

    def build(mcfg, device):
        policy, tok = real_build(mcfg, device)
        fake.engine = copy.deepcopy(policy.model)  # the engine loads the base checkpoint, before LoRA is applied
        fake.base = {n: p.detach().clone() for n, p in policy.model.named_parameters()}
        return policy, tok

    monkeypatch.setattr(train, "build_model", build)
    monkeypatch.setattr(train.rollout, "VLLMSampler", lambda path, **kw: fake)
    monkeypatch.setattr(train.rollout, "make_sampler", lambda kind, policy, vllm, pad: vllm)
    cfg = cfg_lora(out, steps)
    cfg["model"]["path"] = "fake"
    cfg["train"].update({"eval_every": 3, "state_every": 3, "sampler": "vllm", "verify_sync": False, **(extra or {})})
    return train.train(cfg), fake


def lora_names(fake) -> set[str]:
    """The Hugging Face names of every Linear apply_method wraps (q/k/v/o/gate/up/down_proj)."""
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    return {f"{n}.weight" for n, m in fake.engine.named_modules()
            if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in targets}


def test_lora_engine_gets_the_merged_weights_under_hf_names(monkeypatch, tmp_path):
    s, fake = run_engine(monkeypatch, tmp_path / "run", 6)
    assert s["status"] == "COMPLETE" and fake.syncs
    want = lora_names(fake)
    assert want and all(set(names) == want for names in fake.syncs)  # every wrapped layer, nothing else
    recs = rows(tmp_path / "run", "metrics.jsonl")
    assert any(r.get("optimizer_stepped") for r in recs)
    # the engine holds bf16(W + (alpha / r) B A): k3 is bf16 rounding only, logged to 6 decimals
    assert max(r["mismatch_k3"] for r in recs if r["groups_used"]) < 1e-6
    # after the last update the engine holds bf16(base W + (alpha / r) B A) of the final adapters (alpha 8, r 4): the
    # sync streams the bf16 cast that rollout.VLLMSampler.sync would make, and this fake engine stores it in fp32
    st = final_state(tmp_path / "run")
    eng = dict(fake.engine.named_parameters())
    moved = 0
    for n in want:
        mod = n[:-len(".weight")]
        delta = 2.0 * (st["trainable"][mod + ".lora_B"] @ st["trainable"][mod + ".lora_A"])
        assert torch.equal(eng[n], (fake.base[n] + delta).to(torch.bfloat16).to(eng[n].dtype)), n
        moved += int(delta.abs().max() > 0)
    assert moved > 0  # the adapters did train, so the synced weights are not the base


def test_lora_restore_syncs_the_merged_weights_before_sampling(monkeypatch, tmp_path):
    out = tmp_path / "run"
    first, _ = run_engine(monkeypatch, out, 6, {"max_steps_this_call": 3})
    assert first["status"] == "PAUSED_AT_DEADLINE"
    done, fake = run_engine(monkeypatch, out, 6)  # a NEW engine at base weights, as after a container restart
    assert done["status"] == "COMPLETE" and done["resumed_from_step"] == 3
    assert set(fake.syncs[0]) == lora_names(fake)  # the first thing after the restore is a full merged sync
    late = [r["mismatch_k3"] for r in rows(out, "metrics.jsonl")[3:] if r["groups_used"]]
    assert late and max(late) < 1e-6  # bf16 rounding only, as above


def _sync_check_setup():
    from test_sampler_branches import FakeEngine  # noqa: PLC0415
    cfg = yaml.safe_load((HERE / "config" / "smoke_objective_v1.yaml").read_text())
    policy, _ = train.build_model(cfg["model"], "cpu")
    fake = FakeEngine()
    fake.engine = copy.deepcopy(policy.model)
    bench = train.load_bench()
    bench.apply_method(policy.model, "lora", argparse.Namespace(lora_r=4, lora_alpha=8.0, seed=0))
    prompts = [list(range(3, 9)), list(range(5, 12))]
    return policy, fake, bench.LoRALinear, prompts


def test_lora_sync_check_passes_with_a_working_sync_and_fails_without():
    policy, fake, lora_cls, prompts = _sync_check_setup()
    before = {n: p.detach().clone() for n, p in policy.model.named_parameters()}
    ok = train.check_vllm_sync_lora(policy, fake, prompts, policy.model, lora_cls, max_new=8)
    assert ok["ok"] and ok["perturbed_unsynced_k3"] > 10 * ok["perturbed_synced_k3"]
    for n, p in policy.model.named_parameters():  # the check puts every adapter back (B = 0), or training would start
        assert torch.equal(p, before[n]), n       # from a random B in the first block
    fake.sync = lambda named: 0  # an engine that never takes the new weights
    bad = train.check_vllm_sync_lora(policy, fake, prompts, policy.model, lora_cls, max_new=8)
    assert not bad["ok"]


def test_the_loop_runs_the_lora_sync_check(monkeypatch, tmp_path):
    s, _ = run_engine(monkeypatch, tmp_path / "run", 2, {"verify_sync": True})
    c = s["vllm_sync_check"]
    assert c["ok"] and c["perturbed_layer"].endswith("layers)")  # the LoRA variant, not the generic zeroing check


def _bf16_block(n=256, seed=0):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(n, n, bias=False)
    torch.manual_seed(seed)
    net = torch.nn.Module()
    net.blk = Block()
    with torch.no_grad():
        net.blk.q_proj.weight.copy_(0.02 * torch.randn(n, n))  # the scale of a real projection
    net.to(torch.bfloat16)
    bench = train.load_bench()
    bench.apply_method(net, "lora", argparse.Namespace(lora_r=4, lora_alpha=8.0, seed=0))
    return bench, net


def test_retained_share_falls_when_the_update_is_below_bf16_rounding():
    bench, net = _bf16_block()
    m = net.blk.q_proj
    assert train.lora_sync_retained(net, bench.LoRALinear)["retained"] is None  # B = 0: nothing to keep
    out = {}
    for size in (1e-6, 1e-2):
        with torch.no_grad():
            m.lora_B.copy_(size * torch.randn(m.lora_B.shape, generator=torch.Generator().manual_seed(1)))
        out[size] = train.lora_sync_retained(net, bench.LoRALinear)
        w = m.base.weight.detach().double()  # an independent float64 reading of the same definition
        delta = m.scale * (m.lora_B.detach().double() @ m.lora_A.detach().double())
        got = (w + delta).float().to(torch.bfloat16).double() - w
        want = float((got * delta).sum() / (delta * delta).sum())
        assert abs(out[size]["retained"] - want) < 1e-3, (size, out[size]["retained"], want)
    assert out[1e-6]["retained"] < 0.2 and out[1e-6]["changed"] < 0.2    # rounds back to W: the sampler keeps little
    assert out[1e-2]["retained"] > 0.95 and out[1e-2]["changed"] > 0.9   # well above the step: the sampler keeps it


def test_retained_share_is_right_for_an_fp32_base():
    # the review of #209: a base trained and stored in fp32 is off the bf16 grid, so the sampler gets
    # bf16(W + delta) and holds about the whole update. The share must say so, not round W to bf16 first.
    torch.manual_seed(0)
    net = torch.nn.Module()
    net.blk = torch.nn.Module()
    net.blk.q_proj = torch.nn.Linear(256, 256, bias=False)
    with torch.no_grad():
        net.blk.q_proj.weight.copy_(0.02 * torch.randn(256, 256))  # fp32, off the bf16 grid
    bench = train.load_bench()
    bench.apply_method(net, "lora", argparse.Namespace(lora_r=4, lora_alpha=8.0, seed=0))
    m = net.blk.q_proj
    with torch.no_grad():
        m.lora_B.copy_(7.92e-5 * torch.randn(m.lora_B.shape, generator=torch.Generator().manual_seed(1)))
    got = train.lora_sync_retained(net, bench.LoRALinear)
    w = m.base.weight.detach().float()
    delta = m.scale * (m.lora_B.detach().float() @ m.lora_A.detach().float())
    held = ((w + delta).to(torch.bfloat16).float() - w.to(torch.bfloat16).float()).double()
    want = float((held * delta.double()).sum() / (delta.double() ** 2).sum())
    assert want > 0.9 and abs(got["retained"] - want) < 1e-3, (got, want)
    assert got["changed"] == round(float((held != 0).double().mean()), 6), got


def test_the_loop_logs_the_retained_share_and_warns_below_the_floor(monkeypatch, tmp_path, capsys):
    from test_sampler_branches import FakeEngine  # noqa: PLC0415
    res = {}
    real_build = train.build_model  # once: the patched build below must call the original, not itself
    for name, lr, floor in (("low", 1e-7, None), ("high", 1e-2, None), ("low_no_floor", 1e-7, 0.0)):
        fake = FakeEngine()

        def build(mcfg, device, fake=fake):
            policy, tok = real_build(mcfg, device)
            with torch.no_grad():  # base weights on the bf16 grid, as when they come from a bf16 checkpoint
                for p in policy.model.parameters():
                    p.copy_(p.to(torch.bfloat16).to(p.dtype))
            fake.engine = copy.deepcopy(policy.model).to(torch.bfloat16)  # a bf16 engine, as vLLM holds the weights
            fake.base = {n: p.detach().clone() for n, p in fake.engine.named_parameters()}
            return policy, tok

        monkeypatch.setattr(train, "build_model", build)
        monkeypatch.setattr(train.rollout, "VLLMSampler", lambda path, **kw: fake)
        monkeypatch.setattr(train.rollout, "make_sampler", lambda kind, policy, vllm, pad: vllm)
        cfg = cfg_lora(tmp_path / name, 4, **({} if floor is None else {"min_retained": floor}))
        cfg["model"]["path"] = "fake"
        cfg["train"].update({"eval_every": 4, "state_every": 4, "sampler": "vllm", "verify_sync": False, "lr": lr})
        capsys.readouterr()
        s = train.train(cfg)
        # the share the bf16 engine really holds after the last sync, from its weights and the final adapters
        st = final_state(tmp_path / name)["trainable"]
        eng = {n: p.detach() for n, p in fake.engine.named_parameters()}
        num = den = 0.0
        for k in st:
            if k.endswith(".lora_A"):
                mod = k[:-len(".lora_A")]
                d = 2.0 * (st[mod + ".lora_B"].double() @ st[k].double())  # alpha 8 / r 4
                got = eng[mod + ".weight"].double() - fake.base[mod + ".weight"].double()
                num, den = num + float((got * d).sum()), den + float((d * d).sum())
        res[name] = (s, rows(tmp_path / name, "metrics.jsonl"), capsys.readouterr().out, num / den)
    for name, (s, recs, out, engine_share) in res.items():
        steps = [r for r in recs if "groups_used" in r]
        shares = [r["lora_sync_retained"] for r in steps if r.get("lora_sync_retained") is not None]
        assert len(shares) == sum(1 for r in steps if r["groups_used"]) > 0, name  # one share per synced step
        assert s["lora"]["sync_retained"] == {"first": shares[0], "last": shares[-1], "min": min(shares),
                                              "floor": 0.0 if name == "low_no_floor" else 0.5}, name
        assert abs(shares[-1] - engine_share) < 2e-4, (name, shares[-1], engine_share)  # logged = what the engine holds
    s, recs, out, _ = res["low"]
    assert max(r["lora_sync_retained"] for r in recs if r.get("lora_sync_retained") is not None) < 0.5
    assert "the bf16 sampler's weights hold only" in out and out.count("the bf16 sampler's weights hold only") == 1  # warned once
    s, recs, out, _ = res["high"]
    assert s["lora"]["sync_retained"]["min"] > 0.9 and "the bf16 sampler's weights hold only" not in out
    s, recs, out, _ = res["low_no_floor"]  # the low-lr run with lora.min_retained 0: the floor comes from the config
    assert s["lora"]["sync_retained"]["min"] < 0.5 and "the bf16 sampler's weights hold only" not in out


def test_min_retained_does_not_change_the_resume_identity(tmp_path):
    cfg = cfg_lora(tmp_path / "run", 2)
    before = train.state_identity(cfg, [], protocol=PROTOCOL)
    cfg["train"]["lora"] = {**cfg["train"]["lora"], "min_retained": 0.9}  # only sets when to warn
    assert train.state_identity(cfg, [], protocol=PROTOCOL) == before
    cfg["train"]["lora"]["r"] = 8  # another adapter is another run
    assert train.state_identity(cfg, [], protocol=PROTOCOL) != before
