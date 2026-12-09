"""The Lab 5 RL guards wired into train.py: #204 (decoupled_objective_v1, per-step mask-starvation audit), #201 (GSPO
clip check and sequence-ratio stats, completion lengths) and #207 (Team 5 route replay, opt-in).

    PYTHONDONTWRITEBYTECODE=1 python -m pytest teams/10-post-training/rl-loop/test_train_lab5_wiring.py -q -p no:cacheprovider

Every case runs train.train itself (real advantage function, real chunked backward, real AdamW) on a tiny random
OLMoE or a tiny model of Team 5's own classes, with scripted rewards or the toy task: test fixtures only, no text.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import warnings
import weakref
from pathlib import Path

import pytest
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import grpo  # noqa: E402
import quant_objective  # noqa: E402
import rollout  # noqa: E402
import team5_route_replay as t5rr  # noqa: E402
import train  # noqa: E402
from policy import completion_logprobs  # noqa: E402
from test_objective_v1_trainer import _run_v1  # noqa: E402
from test_rl_loop import ALL_PASS, MIXED, MIXED_B, _TINY, _uneven_group  # noqa: E402

V1, DEC = grpo.OBJECTIVE_V1, train.DECOUPLED_V1
SCRIPTS = {MIXED: [0, 1, 0, 1], MIXED_B: [1, 0, 0, 1]}
SHIFT1 = torch.tensor([math.log(1.5), 0.0, 0.0])  # sampler log-prob of token 0 above the trainer's: ratio 1/1.5
SHIFT_ALL = torch.full((3,), math.log(1.5))       # every token outside the closed band [0.8, 1.2]
# state_identity's train keys at db1862fc for a config that sets none of the optional keys
BASE_KEYS = {"algo", "k", "max_new", "temperature", "lr", "prompts_per_step", "ppo_epochs", "trainable", "tr_epsilon",
             "micro_rows", "weight_decay", "fp32_master", "sampler", "clip_eps", "kl_coef", "grad_clip", "screen"}


PROTOCOL = {"test_fixture": True}  # state_identity needs the resolved protocol (PT-013)


def _params(opt):
    return [p.detach().clone() for p in opt.params()]


# --- #204: decoupled_objective_v1 in the trainer ----------------------------------------------------------------------
def test_decoupled_is_objective_v1_bit_for_bit_on_policy(monkeypatch, tmp_path):
    # ppo_epochs 3 at a large lr so later epochs mask tokens: the learner mask must match objective_v1's there too
    kw = dict(ppo_epochs=3, lr=0.3, grad_clip=100.0, steps=2)
    s0, o0, r0, _ = _run_v1(monkeypatch, tmp_path, "v1", dict(SCRIPTS), **kw)
    s1, o1, r1, _ = _run_v1(monkeypatch, tmp_path, "dec", dict(SCRIPTS), algo=DEC, **kw)
    assert max(e["masked_frac"] for e in r0[0]["epochs"][1:]) > 0  # the case exercises the mask
    for a, b in zip(r0, r1):
        assert a["loss"] == b["loss"] and a["ratio_source"] == b["ratio_source"] == "old_lp"
        for ea, eb in zip(a["epochs"], b["epochs"]):
            assert ea["loss"] == eb["loss"] and ea["tokens_inside"] == eb["tokens_inside"]
            assert eb["sampler_outside_frac"] == 0.0 and eb["tis_mean"] == 1.0 and eb["tis_clipped_frac"] == 0.0
    for p0, p1 in zip(o0.params(), o1.params()):
        assert torch.equal(p0, p1)
    assert s1["objective"]["name"] == DEC and s1["objective"]["tis_clip"] == 2.0
    assert s1["objective"]["tis_mode"] == "truncate" and s0["objective"]["name"] == V1
    assert "tis_clip" not in s0["objective"] and s0["objective"]["reference_kl"] == "none (not in the contract)"


def test_decoupled_keeps_the_gradient_objective_v1_starves(monkeypatch, tmp_path):
    # every token's sampler ratio is outside the band: stock objective_v1 masks all of them on the first update
    wrap = {"rollout_shift": SHIFT_ALL}
    _, o0, r0, _ = _run_v1(monkeypatch, tmp_path, "v1", {MIXED: [0, 1, 0, 1]}, wrap=wrap, fail_on_lost_update=False)
    assert r0[0]["ratio_source"] == "rollout_lp" and r0[0]["tokens_inside"] == 0 and r0[0]["grad_norm"] == 0.0
    assert all(torch.equal(p, p0) for p, p0 in zip(o0.params(), o0.start))
    _, o1, r1, _ = _run_v1(monkeypatch, tmp_path, "dec", {MIXED: [0, 1, 0, 1]}, wrap=wrap, algo=DEC)
    r = r1[0]
    assert r["ratio_source"] == "rollout_lp" and r["tokens_inside"] == r["tokens"] == 12 and r["masked_frac"] == 0.0
    assert r["sampler_outside_frac"] == 1.0 and r["grad_norm"] > 0 and r["stored_update_share"] > 0
    # w = exp(old - rollout) = 1/1.5 on every token, below tis_clip so nothing is truncated
    assert r["tis_mean"] == pytest.approx(1 / 1.5, rel=1e-6) and r["tis_clipped_frac"] == 0.0
    assert any(not torch.equal(p, p0) for p, p0 in zip(o1.params(), o1.start))


def test_decoupled_partial_mismatch_and_symmetric_clip(monkeypatch, tmp_path):
    wrap = {"rollout_shift": SHIFT1}
    _, _, r0, _ = _run_v1(monkeypatch, tmp_path, "v1", {MIXED: [0, 1, 0, 1]}, wrap=wrap)

    def no_tis(*a, **kw):  # decoupled weights tokens itself; grpo's legacy IS weights would be wasted work
        raise AssertionError("grpo.tis_weights called under decoupled_objective_v1")
    monkeypatch.setattr(train.grpo, "tis_weights", no_tis)
    _, _, r1, _ = _run_v1(monkeypatch, tmp_path, "dec", {MIXED: [0, 1, 0, 1]}, wrap=wrap, algo=DEC)
    assert r0[0]["tokens_inside"] == 8 and r1[0]["tokens_inside"] == 12  # the 4 masked tokens keep their gradient
    assert r1[0]["sampler_outside_frac"] == pytest.approx(4 / 12, abs=1e-6)
    assert r1[0]["tis_mean"] == pytest.approx((8 + 4 / 1.5) / 12, rel=1e-6)
    # symmetric clip at 1.2 clamps w = 1/1.5 up to 1/1.2 on the 4 shifted tokens
    _, _, r2, _ = _run_v1(monkeypatch, tmp_path, "sym", {MIXED: [0, 1, 0, 1]}, wrap=wrap, algo=DEC, tis_clip=1.2,
                          tis_mode="symmetric")
    assert r2[0]["tis_clipped_frac"] == pytest.approx(4 / 12, abs=1e-6)
    assert r2[0]["tis_mean"] == pytest.approx((8 + 4 / 1.2) / 12, rel=1e-6)
    # tis_clip null: no weight at all
    _, _, r3, _ = _run_v1(monkeypatch, tmp_path, "nul", {MIXED: [0, 1, 0, 1]}, wrap=wrap, algo=DEC, tis_clip=None)
    assert r3[0]["tis_mean"] == 1.0 and r3[0]["tokens_inside"] == 12


def test_decoupled_kl_is_logged_and_the_reference_is_built(monkeypatch, tmp_path):
    s, _, recs, _ = _run_v1(monkeypatch, tmp_path, "kl", dict(SCRIPTS), algo=DEC, kl_coef=0.1, ppo_epochs=2, lr=0.3,
                            grad_clip=100.0)
    eps = recs[0]["epochs"]
    assert eps[0]["kl"] == 0.0 and eps[1]["kl"] > 0  # policy == reference before the first update
    assert s["objective"]["reference_kl"] == "k3, kl_coef 0.1"


def _dec_backward(model, pol, groups, n_tok, micro, kl=0.0, tis_clip=2.0):
    model.zero_grad(set_to_none=True)
    total, agg = 0.0, {}
    for g in groups:
        lv, st = train.backward_decoupled_v1(pol, g, 0.2, n_tok, micro, tis_clip, "truncate", kl)
        total += float(lv)
        for key, v in st.items():
            agg[key] = float(v) + agg.get(key, 0.0)
    return total, agg, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_decoupled_chunking_and_kl_match_the_unchunked_loss_function():
    model, pol, seq, cmask, _, old, ref, plen = _uneven_group()
    adv = grpo.advantages(torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0]), V1)
    roll = old + 1.0 * torch.randn(old.shape, generator=torch.Generator().manual_seed(5))
    n_tok = int(cmask.sum())
    group = (seq, cmask, adv, old, ref, plen, roll)
    t0, a0, g0 = _dec_backward(model, pol, [group], n_tok, None, kl=0.1)
    # the unchunked loss function of #204 on the same numbers (one group, so its T is the batch T)
    model.zero_grad(set_to_none=True)
    loss, st = quant_objective.decoupled_objective_v1_loss(completion_logprobs(pol, seq, plen), old, roll, adv, cmask,
                                                           kl_coef=0.1, ref_lp=ref, warn_masked_above=None)
    loss.backward()
    want = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert t0 == pytest.approx(float(loss.detach()), rel=1e-6, abs=1e-8)
    assert a0["kl_sum"] / n_tok == pytest.approx(st["kl"], rel=1e-6) and st["kl"] > 0
    assert 0 < a0["inside"] < a0["tokens"] and a0["tis_clipped"] > 0  # masked and clipped tokens are exercised
    for n in want:
        assert torch.allclose(g0[n], want[n], atol=1e-7, rtol=1e-5), n
    for micro in (1, 2, 3):
        t, a, g = _dec_backward(model, pol, [group], n_tok, micro, kl=0.1)
        assert t == pytest.approx(t0, abs=1e-7) and a == pytest.approx(a0, rel=1e-6)
        for n in g0:
            assert torch.allclose(g[n], g0[n], atol=1e-7, rtol=1e-5), (micro, n)


def test_decoupled_config_checks_and_resolved_identity(monkeypatch, tmp_path):
    for extra, match in (({"tis_mode": "symmetric"}, "decoupled_objective_v1"),
                         ({"algo": DEC, "tis_mode": "both"}, "tis_mode"),
                         ({"algo": DEC, "tis_clip": 0.5}, "tis_clip"),
                         ({"algo": DEC, "dt": {"targets": "gate"}}, "train.dt needs algo objective_v1")):
        cfg = {"seed": 1, "device": "cpu", "out_dir": str(tmp_path / "x"), "verbose": False,
               "model": {"kind": "tiny_olmoe", "config": dict(_TINY)},
               "task": {"kind": "toy", "vocab": 16, "prompt_len": 4, "offset": 3, "n_train": 8, "n_heldout": 2},
               "train": {"algo": V1, "steps": 1, "prompts_per_step": 1, "k": 2, "max_new": 2, "temperature": 1.0,
                         "lr": 0.01, **extra}}
        with pytest.raises(ValueError, match=match):
            train.train(cfg)
    _run_v1(monkeypatch, tmp_path, "st", dict(SCRIPTS), algo=DEC, state_dir=str(tmp_path / "state"))
    f = sorted((tmp_path / "state").glob("state.step*.pt"))[-1]
    ident = torch.load(f, weights_only=False)["identity"]["train"]
    assert ident["algo"] == DEC and ident["tis_clip"] == 2.0 and ident["tis_mode"] == "truncate"


# --- #204: per-step mask-starvation audit for stock objective_v1 -------------------------------------------------------
def test_audit_runs_every_step_for_objective_v1_with_rollout_lp(monkeypatch, tmp_path):
    with pytest.warns(quant_objective.QuantMaskStarvationWarning):
        s, _, recs, _ = _run_v1(monkeypatch, tmp_path, "a", dict(SCRIPTS), steps=3, wrap={"rollout_shift": SHIFT1})
    assert len(recs) == 3
    for r in recs:  # step 2 and 3 too, not only the first update
        a = r["quant_mask_audit"]
        assert a["outside_band_frac"] == pytest.approx(1 - r["tokens_inside"] / r["tokens"], abs=1e-6)
        assert a["outside_band_frac"] == pytest.approx(1 / 3, abs=1e-6) and a["warned"] is True
        assert set(a) == {"outside_band_frac", "lt_0.1_outside_frac", "warned"}
    assert s["quant_mask_audit"] == {"steps": 3, "steps_warned": 3, "max_outside_band_frac": pytest.approx(1 / 3)}


def test_audit_is_silent_without_rollout_lp_and_for_other_objectives(monkeypatch, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", quant_objective.QuantMaskStarvationWarning)
        s, _, recs, _ = _run_v1(monkeypatch, tmp_path, "o", dict(SCRIPTS), steps=2)
        assert all("quant_mask_audit" not in r for r in recs) and "quant_mask_audit" not in s
        s, _, recs, _ = _run_v1(monkeypatch, tmp_path, "d", dict(SCRIPTS), steps=2, algo=DEC,
                                wrap={"rollout_shift": SHIFT1})
        assert all("quant_mask_audit" not in r for r in recs)  # decoupled does not mask on the sampler ratio


def test_audit_below_threshold_is_logged_without_a_warning(monkeypatch, tmp_path):
    small = torch.tensor([0.05, 0.0, 0.0])  # ratio exp(-0.05) = 0.951 stays inside [0.8, 1.2]
    with warnings.catch_warnings():
        warnings.simplefilter("error", quant_objective.QuantMaskStarvationWarning)
        _, _, recs, _ = _run_v1(monkeypatch, tmp_path, "b", dict(SCRIPTS), steps=2, wrap={"rollout_shift": small})
    assert [r["quant_mask_audit"]["outside_band_frac"] for r in recs] == [0.0, 0.0]
    assert not any(r["quant_mask_audit"]["warned"] for r in recs)


# --- #201: GSPO clip check, sequence-ratio stats, completion lengths -----------------------------------------------
def _legacy(monkeypatch, tmp_path, name, algo, **extra):
    return _run_v1(monkeypatch, tmp_path, name, dict(SCRIPTS), algo=algo, **extra)


def test_gspo_clip_check_warns_once_at_start_and_is_recorded(monkeypatch, tmp_path):
    seen = []
    orig_sample = train.rollout.PolicySampler.sample

    def spy(self, *a, **kw):
        seen.append(len([w for w in caught if issubclass(w.category, grpo.GSPOClipWarning)]))
        return orig_sample(self, *a, **kw)
    monkeypatch.setattr(train.rollout.PolicySampler, "sample", spy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s, _, recs, _ = _legacy(monkeypatch, tmp_path, "g", "gspo", ppo_epochs=2, lr=0.3)
    assert seen and seen[0] == 1  # the startup warning came before the first rollout
    assert s["gspo_clip_check"] == {"clip_eps": 0.2, "warn_above": grpo.GSPO_CLIP_WARN_ABOVE,
                                    "paper_clip": list(grpo.GSPO_PAPER_CLIP), "warned": True}
    with warnings.catch_warnings():
        warnings.simplefilter("error", grpo.GSPOClipWarning)
        s, _, _, _ = _legacy(monkeypatch, tmp_path, "g2", "gspo", clip_eps=4e-4)
    assert s["gspo_clip_check"]["warned"] is False
    s, _, recs, _ = _legacy(monkeypatch, tmp_path, "g3", "grpo")
    assert "gspo_clip_check" not in s and all("gspo_ratio" not in r for r in recs)


def _patch_lengths(monkeypatch, lengths, eos_last=None):
    """PolicySampler rollouts of k == len(lengths) rows get completion masks of these lengths (padding after them);
    eos_last = (row, token): that row's last completion slot holds the token."""
    orig = rollout.PolicySampler.sample

    def sample(self, prompts, k, max_new, temperature, generator=None):
        rolls = orig(self, prompts, k, max_new, temperature, generator)
        if k == len(lengths):  # training rollouts only; evaluations keep their own masks
            for r in rolls:
                r.cmask = torch.arange(max_new)[None, :] < torch.tensor(lengths)[:, None]
                if eos_last is not None:
                    r.seq[eos_last[0], -1] = eos_last[1]
        return rolls
    monkeypatch.setattr(rollout.PolicySampler, "sample", sample)


def test_gspo_ratio_stats_pool_every_group_and_chunk_of_the_last_epoch(monkeypatch, tmp_path):
    calls = []
    real = grpo.gspo_ratio_stats

    def spy(x):
        calls.append(x.detach().clone())
        return real(x)
    monkeypatch.setattr(grpo, "gspo_ratio_stats", spy)
    _patch_lengths(monkeypatch, [1, 3, 2, 3])  # padded rows: the sequence ratio is a mean over real tokens only
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", grpo.GSPOClipWarning)
        _, _, recs, _ = _legacy(monkeypatch, tmp_path, "p", "gspo", ppo_epochs=2, lr=0.3, micro_rows=3, steps=2)
    # per step: policy_loss's own calls (rows 3 and 1 of each of the 2 groups) for epoch 1 and 2, then the pooled 8
    assert [c.numel() for c in calls] == [3, 1, 3, 1, 3, 1, 3, 1, 8] * 2
    for i, r in enumerate(recs):
        step = calls[9 * i: 9 * i + 9]
        pooled, epoch2 = step[8], torch.cat(step[4:8])
        assert torch.equal(pooled, epoch2)  # every group and chunk of the LAST epoch, policy_loss's own numbers
        assert r["gspo_ratio"] == real(pooled) and r["gspo_ratio"]["seq_ratio_max_dev"] > 0  # the policy moved
    with warnings.catch_warnings():  # one epoch: new_lp == old_lp, every sequence ratio is exactly 1
        warnings.simplefilter("ignore", grpo.GSPOClipWarning)
        _, _, recs, _ = _legacy(monkeypatch, tmp_path, "p1", "gspo", ppo_epochs=1)
    assert recs[0]["gspo_ratio"]["seq_ratio_max_dev"] == 0.0 and recs[0]["gspo_ratio"]["seq_ratio_p50"] == 1.0


def test_completion_length_stats_on_every_row(monkeypatch, tmp_path):
    real_build = train.build_model

    def build(mcfg, device):  # an eos id, so a full row that ends on it is not at the cap
        pol, tok = real_build(mcfg, device)
        pol.eos_id = 7
        return pol, tok
    monkeypatch.setattr(train, "build_model", build)
    _patch_lengths(monkeypatch, [1, 2, 3, 3], eos_last=(2, 7))
    cfg = {"seed": 1234, "device": "cpu", "out_dir": str(tmp_path / "len"), "verbose": False,
           "model": {"kind": "tiny_olmoe", "config": dict(_TINY)},
           "task": {"kind": "toy", "vocab": 16, "prompt_len": 4, "offset": 3, "n_train": 16, "n_heldout": 4},
           "train": {"algo": "grpo", "steps": 2, "prompts_per_step": 2, "k": 4, "max_new": 3, "temperature": 1.0,
                     "lr": 0.01, "eval_every": 100, "eval_k": 2, "sampler": "policy"}}
    train.train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "len" / "metrics.jsonl").read_text().splitlines()]
    for r in recs:
        assert r["completion_length"] == {"mean_tokens": 2.25, "median_tokens": 2.5,
                                          "p95_tokens": pytest.approx(3.0), "at_cap_share": 0.25}
        assert r["sampled_tokens"] == 2 * 9


# --- #207: Team 5 route replay ----------------------------------------------------------------------------------------
def _team5_cfg(tmp_path, name, **train_extra):
    if not (train.TEAM5_HARNESS / "week2" / "model.py").exists():
        pytest.skip("Team 5 harness not in this checkout")
    cfg = yaml.safe_load((HERE / "config" / "smoke_team5_tiny.yaml").read_text())
    cfg.update(out_dir=str(tmp_path / name), verbose=False)
    cfg["task"].update(n_train=64, n_heldout=4)
    # the smoke config's k = 8, max_new = 2 and 8 prompts give mixed groups on most steps of this random model
    cfg["train"].update({"steps": 2, "prompts_per_step": 8, "eval_every": 100, "eval_k": 2, **train_extra})
    return cfg


def _rows(cfg):
    return [json.loads(x) for x in (Path(cfg["out_dir"]) / "metrics.jsonl").read_text().splitlines()]


class _ScopeSpy:
    """Counts entered RouteReplay scopes by mode and records the row count of every chunk of every replay scope."""

    def __init__(self, monkeypatch):
        self.entered, self.replay_rows = {"record": 0, "replay": 0}, []
        real, spy = t5rr.RouteReplay.__enter__, self

        def enter(rr):
            spy.entered[rr.mode] += 1
            if rr.mode == "replay":
                spy.replay_rows.append([c[0].shape[0] for c in rr._chunks])
            return real(rr)
        monkeypatch.setattr(t5rr.RouteReplay, "__enter__", enter)


def _keep_policy(monkeypatch, holder):
    real_build = train.build_model

    def build(mcfg, device):
        pol, tok = real_build(mcfg, device)
        holder["policy"] = pol
        holder["start"] = {n: p.detach().clone() for n, p in pol.model.named_parameters()}
        return pol, tok
    monkeypatch.setattr(train, "build_model", build)


def test_route_replay_with_the_learner_sampler_replays_its_own_routes_chunk_by_chunk(monkeypatch, tmp_path):
    spy = _ScopeSpy(monkeypatch)
    on = _team5_cfg(tmp_path, "on", route_replay=True, micro_rows=3)
    s_on = train.train(on)
    rows = _rows(on)
    used = [r for r in rows if r["groups_used"]]
    assert used, "the toy task gave no mixed group; the case would not exercise the update"
    for r in used:  # the learner's own routes (recorded at the old_lp forward): no flip on epoch 1. On epoch 2 the
        # updated learner would route some tokens elsewhere and replay holds them on the rollout's experts (R3)
        assert r["route_flip_rate"] == 0.0 and len(r["route_flip_rate_epochs"]) == 2
    assert max(r["route_flip_rate_epochs"][1] for r in used) > 0
    # one record scope per kept group (the old_lp forward, no extra forward), one replay scope per PPO epoch per step,
    # each kept group of k = 8 rows split into the backward's micro_rows chunks of 3, 3 and 2 rows
    assert spy.entered["record"] == sum(r["groups_used"] for r in rows)
    assert spy.entered["replay"] == 2 * len(used)
    assert spy.replay_rows == [[3, 3, 2] * r["groups_used"] for r in used for _ in range(2)]
    assert s_on["route_replay"]["steps"] == len(used) and s_on["route_replay"]["mean_route_flip_rate"] == 0.0
    # one epoch, replay on vs off: the same objective, equal up to the gate's rounding (softmax over chosen logits)
    spy.entered = {"record": 0, "replay": 0}
    one = {"steps": 1, "ppo_epochs": 1, "micro_rows": 3}
    off = _team5_cfg(tmp_path, "off1", **one)
    s_off = train.train(off)
    assert spy.entered == {"record": 0, "replay": 0} and "route_replay" not in s_off
    assert all("route_flip_rate" not in r for r in _rows(off))
    on1 = _team5_cfg(tmp_path, "on1", route_replay=True, **one)
    train.train(on1)
    a, b = _rows(off)[0], _rows(on1)[0]
    assert a["groups_used"] == b["groups_used"] > 0 and a["train_reward"] == b["train_reward"]
    assert b["loss"] == pytest.approx(a["loss"], abs=1e-6)  # about 0 at ratio 1 (advantages sum to 0)
    assert b["grad_norm"] == pytest.approx(a["grad_norm"], rel=1e-3)


def test_route_replay_objective_v1_and_decoupled_bind_each_chunk(monkeypatch, tmp_path):
    for algo in (V1, DEC):
        spy = _ScopeSpy(monkeypatch)
        cfg = _team5_cfg(tmp_path, algo, algo=algo, route_replay=True, micro_rows=5, ppo_epochs=1, clip_eps=None)
        s = train.train(cfg)
        used = [r for r in _rows(cfg) if r["optimizer_stepped"]]
        assert used and all(r["route_flip_rate"] == 0.0 and "route_flip_rate_epochs" not in r for r in used)
        assert spy.replay_rows == [[5, 3] * r["groups_used"] for r in used], algo
        assert s["objective"]["name"] == algo


class _FixedRoutes:
    """Stand-in sampler that attaches its own routes to every rollout: experts {0, 1} for every token and layer."""

    def __init__(self, inner, n_layers):
        self.inner, self.n_layers = inner, n_layers

    def sample(self, prompts, k, max_new, temperature, generator=None):
        rolls = self.inner.sample(prompts, k, max_new, temperature, generator)
        for r in rolls:
            r.routes = {i: torch.tensor([0, 1]).expand(r.seq.shape[0], r.seq.shape[1], 2).clone()
                        for i in range(self.n_layers)}
        return rolls


def test_route_replay_uses_routes_attached_by_the_sampler(monkeypatch, tmp_path):
    holder, captured = {}, []
    _keep_policy(monkeypatch, holder)
    real_make = train.rollout.make_sampler
    monkeypatch.setattr(train.rollout, "make_sampler", lambda *a, **kw: _FixedRoutes(real_make(*a, **kw), 2))
    spy = _ScopeSpy(monkeypatch)
    real_enter = t5rr.RouteReplay.__enter__

    def enter(rr):  # capture every MoE input of the first replay scope (epoch 1, pre-update weights)
        out = real_enter(rr)
        if rr.mode == "replay" and not captured:
            for _, mod in rr.mods:
                mod.register_forward_pre_hook(lambda m, a: captured.append((m, a[0].detach().clone()))
                                              if torch.is_grad_enabled() and len(captured) < 10 ** 6 else None)
        return out
    monkeypatch.setattr(t5rr.RouteReplay, "__enter__", enter)
    cfg = _team5_cfg(tmp_path, "fixed", route_replay=True, steps=1, ppo_epochs=1)
    train.train(cfg)
    r = _rows(cfg)[0]
    assert spy.entered["record"] == 0  # attached routes are used as they are: nothing is recorded
    # independent count: the learner's own top-2 from Team 5's rule on the captured inputs, against {0, 1}
    diff = n = 0
    for mod, x in captured:
        flat = x.reshape(-1, x.shape[-1]).float()
        sc = torch.nn.functional.linear(flat, mod.router.weight.float()).softmax(-1)
        if mod.balance_gamma != 0.0:
            sc = sc + mod.router_bias.float()
        nat = sc.topk(mod.topk, dim=-1).indices.sort(-1).values
        diff += int((nat != torch.tensor([0, 1])).any(-1).sum())
        n += nat.shape[0]
    assert n > 0 and r["route_flip_rate"] == round(diff / n, 6) and 0 < r["route_flip_rate"] < 1
    # experts 2 and 3 were never chosen, so they got exactly zero gradient and did not move; 0 and 1 did
    model, start = holder["policy"].model, holder["start"]
    for name, p in model.named_parameters():
        if ".moe.experts." in name:
            moved = not torch.equal(p.detach(), start[name])
            assert moved == (name.split(".moe.experts.")[1][0] in "01"), name


def test_route_replay_with_the_quant_sampler_records_the_copys_routes(monkeypatch, tmp_path):
    real_lp, real_qc = train.completion_logprobs, train.quant_rollout.quantized_copy
    for scheme in ("copy", "w4a16_sim"):
        spy, holder, calls, copies, alive_at_new = _ScopeSpy(monkeypatch), {}, [], [], []
        _keep_policy(monkeypatch, holder)

        def qc(*a, **kw):  # each new copy: how many earlier copies are still alive (none should be)
            gc.collect()
            alive_at_new.append(sum(w() is not None for w in copies))
            out = real_qc(*a, **kw)
            copies.append(weakref.ref(out[0]))
            return out
        monkeypatch.setattr(train.quant_rollout, "quantized_copy", qc)

        def lp(pol, seq, plen):
            if pol.model is not holder["policy"].model:  # a forward of the copy, not of the learner
                calls.append(seq.shape[0])
            return real_lp(pol, seq, plen)
        monkeypatch.setattr(train, "completion_logprobs", lp)
        cfg = _team5_cfg(tmp_path, scheme, route_replay=True, sampler="quant", quant={"scheme": scheme, "guard": True},
                         ppo_epochs=1)
        s = train.train(cfg)
        rows = _rows(cfg)
        # one record scope per prompt inside the copy's own rollout_lp forward: no extra forward of the copy, nothing
        # recorded at the learner's old_lp forward or during the guard's held-out sampling, and no copy kept alive
        assert spy.entered["record"] == 8 * len(rows) and calls == []
        flips = [r["route_flip_rate"] for r in rows if r["groups_used"]]
        assert flips, scheme
        if scheme == "copy":  # an exact copy chooses what the learner chooses
            assert flips == [0.0] * len(flips)
        else:  # simulated 4-bit weights move the hidden states enough to change some top-2 sets
            assert max(flips) > 0
        assert s["quant"]["refreshes"] >= len(rows) and len(copies) >= len(rows) + 2  # + the guard's evaluations
        assert alive_at_new == [0] * len(copies)
        assert s["route_replay"] == {"steps": len(flips), "mean_route_flip_rate": round(sum(flips) / len(flips), 6)}


def test_route_replay_quant_record_fails_loudly_on_contract_drift(monkeypatch, tmp_path):
    import quant_rollout  # noqa: PLC0415
    real_native = quant_rollout.QuantRolloutSampler._sample_native

    def twice(self, q, prompts, k, max_new, generator):  # a sampler that scores each rollout twice
        rolls = real_native(self, q, prompts, k, max_new, generator)
        for p_, r_ in zip(prompts, rolls):
            completion_logprobs(q, r_.seq, len(p_))
        return rolls
    quant = {"sampler": "quant", "quant": {"scheme": "copy", "guard": False}, "route_replay": True, "steps": 1}
    with monkeypatch.context() as m:
        m.setattr(quant_rollout.QuantRolloutSampler, "_sample_native", twice)
        with pytest.raises(RuntimeError, match="recorded copy forwards"):
            train.train(_team5_cfg(tmp_path, "twice", **quant))
    real_build = train.build_model

    def no_split(mcfg, device):  # a Team 5 policy without the hidden/head split: nothing to record the copy with
        pol, tok = real_build(mcfg, device)
        pol._hidden = pol._head = None
        return pol, tok
    monkeypatch.setattr(train, "build_model", no_split)
    with pytest.raises(ValueError, match="split-head"):
        train.train(_team5_cfg(tmp_path, "nosplit", **quant))


def test_route_replay_refusals(monkeypatch, tmp_path):
    base = {"seed": 1, "device": "cpu", "out_dir": str(tmp_path / "x"), "verbose": False,
            "model": {"kind": "tiny_olmoe", "config": dict(_TINY)}, "task": {"kind": "toy"},
            "train": {"algo": "grpo", "steps": 1, "prompts_per_step": 1, "k": 2, "max_new": 2, "temperature": 1.0,
                      "lr": 0.01, "route_replay": True}}
    with pytest.raises(ValueError, match="team5"):
        train.train(base)
    with pytest.raises(ValueError, match="route_replay records routes"):
        train.train(_team5_cfg(tmp_path, "hf", route_replay=True, sampler="hf_batch"))
    cfg = _team5_cfg(tmp_path, "arm", route_replay=True)
    cfg["model"]["overrides"]["moe"]["gate_over_chosen"] = True  # Team 5 #892 A7x: not what replay re-implements

    def no_sampling(*a, **kw):
        raise AssertionError("sampled before the route-replay refusal")
    with monkeypatch.context() as m:
        m.setattr(rollout.PolicySampler, "sample", no_sampling)
        with pytest.raises(t5rr.RouteReplayError, match="gate_over_chosen"):
            train.train(cfg)
    cfg = _team5_cfg(tmp_path, "arm_off", route_replay=False)  # the same arm without replay trains as before
    cfg["model"]["overrides"]["moe"]["gate_over_chosen"] = True
    cfg["train"]["steps"] = 1
    train.train(cfg)


def test_state_identity_unchanged_unless_an_option_is_set():
    cfg = {"seed": 1, "model": {"kind": "tiny_olmoe", "config": dict(_TINY)}, "task": {"kind": "toy"},
           "train": {"algo": "grpo", "steps": 1, "k": 2, "max_new": 2, "temperature": 1.0, "lr": 0.01}}
    base = train.state_identity(cfg, [], protocol=PROTOCOL)
    assert set(base["train"]) == BASE_KEYS
    for extra in ({"route_replay": False}, {"tis_clip": None}):
        assert train.state_identity({**cfg, "train": {**cfg["train"], **extra}}, [], protocol=PROTOCOL) == base
    on = train.state_identity({**cfg, "train": {**cfg["train"], "route_replay": True}}, [], protocol=PROTOCOL)
    assert set(on["train"]) == BASE_KEYS | {"route_replay"} and on["train"]["route_replay"] is True
    dec = train.state_identity({**cfg, "train": {**cfg["train"], "algo": DEC, "tis_clip": 2.0, "tis_mode": "truncate"}},
                               [], protocol=PROTOCOL)
    assert set(dec["train"]) == BASE_KEYS | {"tis_clip", "tis_mode"}


def test_a_team5_arm_switched_on_after_construction_is_refused_at_scope_entry():
    t5 = t5rr.load_team5_model_module()
    moe = t5.MoE({"n_embd": 16, "moe": {"ffn_hidden": 24, "top_k": 2, "num_experts": 4, "num_shared": 1,
                                        "bias": False, "bias_gamma": 0.0}})
    model = torch.nn.ModuleDict({"moe": moe})
    rr = t5rr.RouteReplay(model, "record")
    with rr:  # default arms: accepted
        moe(torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool))
    moe.route_sample = True  # Team 5's trainer switches A4 on between steps
    with pytest.raises(t5rr.RouteReplayError, match="route_sample"):
        rr.__enter__()
    assert "forward" not in moe.__dict__  # refused before patching anything
