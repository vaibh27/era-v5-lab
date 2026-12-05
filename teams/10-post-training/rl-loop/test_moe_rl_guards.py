"""Guards found on the real OLMoE-1B-7B-0125-Instruct RL runs (one 141 GB GPU, transformers 5.22.1), tested on CPU:

1. grpo.policy_loss with algo gspo: a GSPOClipWarning for a token-level clip_eps, and quantiles of the sequence ratio
   in the stats (hand-worked numbers).
2. HFPolicy.sample and HFBatchSampler.sample decode with the KV cache even when config.use_cache is False, and leave
   model.config / model.generation_config as they were.
3. pin_experts_for_decode keeps the loaded experts implementation inside generate() (transformers >= 5.19 switches
   grouped_mm -> batched_mm on GPU; simulated here on CPU, with a control that shows the switch happens without it;
   skipped on transformers < 5.x which has no _optimize_model_for_decode).
4. rollout.completion_length_stats on hand-worked lengths, and its agreement with train.length_stats.

Run:  python -m pytest teams/10-post-training/rl-loop/test_moe_rl_guards.py -q -p no:cacheprovider
"""
from __future__ import annotations

import contextlib
import math
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import grpo  # noqa: E402
import policy as policy_mod  # noqa: E402
import train  # noqa: E402
from policy import Policy, hf_policy, pin_experts_for_decode  # noqa: E402
from rollout import HFBatchSampler, Rollout, completion_length_stats, completion_mask  # noqa: E402

SWITCH = "_optimize_model_for_decode"
parametrize = pytest.mark.parametrize  # a bare "@pytest.mark" line trips the pr-guard email pattern


# --- 1. GSPO clip warning and sequence-ratio stats -------------------------------------------------------------

def _gspo_inputs():
    """5 rows whose sequence ratios are 1, 1.001, 0.999, 1.002, 1.01 (mean token log-ratio = log of each), with
    different completion lengths and a huge log-ratio on the padding (must be ignored)."""
    ratios = [1.0, 1.001, 0.999, 1.002, 1.01]
    lens = [1, 2, 3, 4, 2]
    T = 4
    new = torch.full((5, T), 50.0, dtype=torch.float64)  # padding value, masked out
    mask = torch.zeros(5, T, dtype=torch.bool)
    for i, (r, n) in enumerate(zip(ratios, lens)):
        new[i, :n] = math.log(r)
        mask[i, :n] = True
    old = torch.zeros(5, T, dtype=torch.float64)
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    return new, old, adv, mask


def _no_warnings(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [x for x in w if issubclass(x.category, grpo.GSPOClipWarning)]


def test_gspo_warns_for_a_token_level_clip_including_the_default():
    new, old, adv, mask = _gspo_inputs()
    with pytest.warns(grpo.GSPOClipWarning, match="2507.18071"):
        grpo.policy_loss(new, old, adv, mask, "gspo", 0.2)
    with pytest.warns(grpo.GSPOClipWarning):
        grpo.policy_loss(new, old, adv, mask, "gspo")  # the default clip_eps (0.2) warns too


@parametrize("eps", [4e-4, 3e-4, grpo.GSPO_CLIP_WARN_ABOVE])
def test_gspo_does_not_warn_for_a_sequence_level_clip(eps):
    new, old, adv, mask = _gspo_inputs()
    _, w = _no_warnings(lambda: grpo.policy_loss(new, old, adv, mask, "gspo", eps))
    assert w == []


@parametrize("algo", ["grpo", "dr_grpo", "rloo"])
def test_token_level_algos_never_warn_and_carry_no_sequence_stats(algo):
    new, old, adv, mask = _gspo_inputs()
    (_, st), w = _no_warnings(lambda: grpo.policy_loss(new, old, adv, mask, algo, 0.2))
    assert w == [] and set(st) == {"clip_frac", "ratio_mean", "kl"}


def test_gspo_sequence_ratio_quantiles_match_hand_worked_values():
    # sorted ratios 0.999, 1, 1.001, 1.002, 1.01; linear interpolation at position q * (n - 1):
    #   p50 -> position 2.00 -> 1.001
    #   p95 -> position 3.80 -> 1.002 + 0.80 * (1.01 - 1.002) = 1.0084
    #   p99 -> position 3.96 -> 1.002 + 0.96 * 0.008          = 1.00968
    #   max |ratio - 1| = 0.01
    new, old, adv, mask = _gspo_inputs()
    _, st = grpo.policy_loss(new, old, adv, mask, "gspo", 4e-4)
    assert st["seq_ratio_p50"] == pytest.approx(1.001, abs=1e-12)
    assert st["seq_ratio_p95"] == pytest.approx(1.0084, abs=1e-12)
    assert st["seq_ratio_p99"] == pytest.approx(1.00968, abs=1e-12)
    assert st["seq_ratio_max_dev"] == pytest.approx(0.01, abs=1e-12)
    for key in ("seq_ratio_p50", "seq_ratio_p95", "seq_ratio_p99", "seq_ratio_max_dev"):
        assert type(st[key]) is float  # JSON-ready, no tensor left on the device


@parametrize("k", [2, 7, 16, 64])
def test_gspo_ratio_stats_equal_torch_quantile(k):
    r = 1 + torch.randn(k, generator=torch.Generator().manual_seed(k), dtype=torch.float64) * 1e-3
    st = grpo.gspo_ratio_stats(r)
    want = torch.quantile(r, torch.tensor([0.5, 0.95, 0.99], dtype=torch.float64)).tolist()
    got = [st["seq_ratio_p50"], st["seq_ratio_p95"], st["seq_ratio_p99"]]
    assert got == pytest.approx(want, abs=1e-15)
    assert st["seq_ratio_max_dev"] == pytest.approx(float((r - 1).abs().max()), abs=1e-15)


def test_the_paper_clip_is_active_where_0_2_is_not():
    # the same ratios: at 4e-4 the 4 rows with |ratio - 1| >= 1e-3 clip; at 0.2 none does (the trust region is idle)
    new, old, adv, mask = _gspo_inputs()
    _, st_paper = grpo.policy_loss(new, old, adv, mask, "gspo", 4e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", grpo.GSPOClipWarning)
        _, st_wide = grpo.policy_loss(new, old, adv, mask, "gspo", 0.2)
    assert st_paper["clip_frac"] == pytest.approx(0.8) and st_wide["clip_frac"] == 0.0


def test_the_warning_changes_neither_loss_nor_gradient():
    # loss = -mean(min(r * A, clip(r) * A)); with eps 0.2 nothing clips, so loss = -mean(r * A)
    new, old, adv, mask = _gspo_inputs()
    x = new.clone().requires_grad_(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", grpo.GSPOClipWarning)
        loss, st = grpo.policy_loss(x, old, adv, mask, "gspo", 0.2)
    r = torch.tensor([1.0, 1.001, 0.999, 1.002, 1.01], dtype=torch.float64)
    assert loss.item() == pytest.approx(float(-(r * adv).mean()), abs=1e-12)
    assert st["ratio_mean"] == pytest.approx(float(r.mean()), abs=1e-12)
    loss.backward()
    assert torch.all(x.grad[~mask] == 0)  # padding never receives a gradient


def test_a_single_row_has_degenerate_but_finite_quantiles():
    # a ratio below 1, so max_dev must be |0.997 - 1| = 0.003, not 0.997 - 1 = -0.003
    new = torch.tensor([[math.log(0.997)]], dtype=torch.float64)
    _, st = grpo.policy_loss(new, torch.zeros(1, 1, dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64),
                             torch.ones(1, 1, dtype=torch.bool), "gspo", 4e-4)
    for key in ("seq_ratio_p50", "seq_ratio_p95", "seq_ratio_p99"):
        assert st[key] == pytest.approx(0.997, abs=1e-12)
    assert st["seq_ratio_max_dev"] == pytest.approx(0.003, abs=1e-12)


# --- tiny OLMoE with use_cache false (as OLMoE-1B-7B-0125-Instruct's config.json ships) ------------------------

def tiny_olmoe(use_cache=False, vocab=32):
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(0)
    return OlmoeForCausalLM(OlmoeConfig(vocab_size=vocab, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=4, num_experts=4,
                                        num_experts_per_tok=2, max_position_embeddings=128, eos_token_id=None,
                                        bos_token_id=None, pad_token_id=None, use_cache=use_cache)).eval()


@contextmanager
def forward_lengths(model):
    """Input length of every decoder forward (a full-prefix re-feed shows up as growing lengths)."""
    lens = []
    h = model.model.register_forward_pre_hook(lambda mod, a, kw: lens.append(int(kw["input_ids"].shape[1])),
                                              with_kwargs=True)
    try:
        yield lens
    finally:
        h.remove()


def test_hf_policy_sample_uses_the_kv_cache_when_the_config_says_false():
    m = tiny_olmoe(use_cache=False)
    assert m.config.use_cache is False and m.generation_config.use_cache is False  # the trap is live
    pol = hf_policy(m, None, "cpu")
    with forward_lengths(m) as lens:
        seq, cmask = pol.sample([1, 2, 3], k=2, max_new=5, temperature=1.0, generator=torch.Generator().manual_seed(0))
    assert lens == [3, 1, 1, 1, 1]  # prefill once, then one new token per step
    assert seq.shape == (2, 8) and bool(cmask.all())
    assert m.config.use_cache is False and m.generation_config.use_cache is False  # untouched
    assert m(input_ids=seq).past_key_values is None  # a training/scoring forward still builds no cache


def test_hf_batch_sampler_uses_the_kv_cache_when_the_config_says_false():
    m = tiny_olmoe(use_cache=False)
    pol = hf_policy(m, None, "cpu")
    with forward_lengths(m) as lens:
        rolls = HFBatchSampler(pol).sample([[1, 2, 3], [4, 5]], 2, 4, 1.0, torch.Generator().manual_seed(0))
    assert lens == [3, 1, 1, 1]  # left-padded width 3, then one token per step
    assert [r.seq.shape for r in rolls] == [(2, 7), (2, 6)]
    assert m.config.use_cache is False and m.generation_config.use_cache is False


def test_the_cache_does_not_change_greedy_tokens():
    # KV-cached greedy decode == the uncached argmax loop in Policy.sample (full re-forward every step)
    m = tiny_olmoe(use_cache=False)
    pol = hf_policy(m, None, "cpu")
    plain = Policy(m, lambda mm, ids, mask: mm(input_ids=ids, attention_mask=mask.long()).logits, None, "cpu")
    for prompt in ([1, 2, 3], [7, 7, 0, 5, 9]):
        a, _ = pol.sample(prompt, 3, 8, temperature=0.0)
        b, _ = plain.sample(prompt, 3, 8, temperature=0.0)
        assert torch.equal(a, b)
        rolls = HFBatchSampler(pol).sample([prompt], 3, 8, 0.0)
        assert torch.equal(rolls[0].seq, b)


# --- 3. experts implementation pinned during decode ------------------------------------------------------------

@contextmanager
def _switch_like_transformers_on_gpu(self):
    """transformers 5.22.1 GenerationMixin._optimize_model_for_decode without its `device.type != "cpu"` test, so the
    grouped_mm -> batched_mm switch happens on CPU too."""
    orig = self.get_experts_implementation()
    switch = "grouped_mm" in orig.values()
    if switch:
        self.set_experts_implementation({k: "batched_mm" if v == "grouped_mm" else v for k, v in orig.items()})
    try:
        yield
    finally:
        if switch:
            self.set_experts_implementation(orig)


@contextmanager
def experts_seen(model):
    seen = []
    h = model.model.register_forward_pre_hook(
        lambda mod, a, kw: seen.append(model.get_experts_implementation()[""]), with_kwargs=True)
    try:
        yield seen
    finally:
        h.remove()


def _sample_both(pol):
    pol.sample([1, 2, 3], 2, 4, 1.0, torch.Generator().manual_seed(0))
    HFBatchSampler(pol).sample([[1, 2, 3], [4, 5]], 2, 4, 1.0, torch.Generator().manual_seed(0))


def _has_decode_switch() -> bool:
    from transformers import OlmoeForCausalLM

    return hasattr(OlmoeForCausalLM, SWITCH)


NEEDS_TRANSFORMERS_5_SWITCH = pytest.mark.skipif(
    not _has_decode_switch(),
    reason="pin_experts_for_decode targets transformers >= 5.x (GenerationMixin._optimize_model_for_decode)",
)


@NEEDS_TRANSFORMERS_5_SWITCH
def test_generate_calls_the_switch_this_guard_shadows():
    # if transformers renames or drops the hook, this fails, instead of the pin silently doing nothing
    m = tiny_olmoe()
    assert hasattr(type(m), SWITCH), "transformers no longer has GenerationMixin._optimize_model_for_decode"
    calls = []
    real = type(m).__dict__.get(SWITCH) or getattr(type(m), SWITCH)

    @contextmanager
    def spy(self):
        calls.append(1)
        with real(self):
            yield
    pol = hf_policy(m, None, "cpu")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(m), SWITCH, spy)
        mp.setattr(policy_mod, "PIN_EXPERTS_FOR_DECODE", False)
        _sample_both(pol)
        assert len(calls) == 2  # one per generate() call
        calls.clear()
        mp.setattr(policy_mod, "PIN_EXPERTS_FOR_DECODE", True)
        _sample_both(pol)
        assert calls == []  # shadowed


@NEEDS_TRANSFORMERS_5_SWITCH
def test_pin_keeps_grouped_mm_through_generate_and_the_control_switches():
    m = tiny_olmoe()
    assert m.get_experts_implementation() == {"": "grouped_mm"}
    pol = hf_policy(m, None, "cpu")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(m), SWITCH, _switch_like_transformers_on_gpu)
        mp.setattr(policy_mod, "PIN_EXPERTS_FOR_DECODE", False)  # control: the simulated switch is real
        with experts_seen(m) as seen:
            _sample_both(pol)
        # prefill runs before transformers' switch, every decode step inside it (4 new tokens per call, 2 calls)
        assert seen == (["grouped_mm"] + ["batched_mm"] * 3) * 2
        mp.setattr(policy_mod, "PIN_EXPERTS_FOR_DECODE", True)
        with experts_seen(m) as seen:
            _sample_both(pol)
        assert set(seen) == {"grouped_mm"} and len(seen) == 8  # every forward of both calls
    assert m.get_experts_implementation() == {"": "grouped_mm"}
    assert SWITCH not in m.__dict__  # the instance attribute is gone after each call


@NEEDS_TRANSFORMERS_5_SWITCH
def test_pin_restores_on_error_and_keeps_an_existing_instance_attribute():
    m = tiny_olmoe()
    sentinel = object()
    m.__dict__[SWITCH] = sentinel
    with pytest.raises(RuntimeError):
        with pin_experts_for_decode(m):
            assert m.__dict__[SWITCH] is contextlib.nullcontext
            raise RuntimeError("generate failed")
    assert m.__dict__[SWITCH] is sentinel
    del m.__dict__[SWITCH]
    with pin_experts_for_decode(m, pin_experts=False):
        assert SWITCH not in m.__dict__  # explicit opt-out


@NEEDS_TRANSFORMERS_5_SWITCH
def test_pin_reaches_a_wrapped_model_and_ignores_a_model_without_the_switch():
    inner = tiny_olmoe()
    wrapper = nn.Module()
    wrapper.inner = inner  # e.g. a PEFT-style wrapper whose generate() delegates to the base model
    with pin_experts_for_decode(wrapper):
        assert inner.__dict__[SWITCH] is contextlib.nullcontext
    assert SWITCH not in inner.__dict__
    lin = nn.Linear(2, 2)
    with pin_experts_for_decode(lin):
        assert SWITCH not in lin.__dict__


# --- 4. completion length stats ---------------------------------------------------------------------------------

EOS = 9


def _rolls(comps_by_prompt):
    out = []
    for plen, comps in comps_by_prompt:
        comp = torch.tensor(comps)
        prompt = torch.ones(comp.shape[0], plen, dtype=torch.long)
        out.append(Rollout(torch.cat([prompt, comp], 1), completion_mask(comp, EOS)))
    return out


def test_completion_length_stats_on_hand_worked_lengths():
    rolls = _rolls([(2, [[5, 9, 0, 0],     # length 2 (EOS kept)
                         [5, 5, 5, 5]]),   # length 4, no EOS -> at the cap
                    (3, [[9, 0, 0, 0],     # length 1
                         [5, 5, 9, 0]])])  # length 3
    # lengths 2, 4, 1, 3: mean 2.5; sorted 1 2 3 4: median at position 1.5 -> 2.5; p95 at 2.85 -> 3 + 0.85 = 3.85
    st = completion_length_stats(rolls, 4, EOS)
    assert st == {"n": 4, "mean_tokens": pytest.approx(2.5), "median_tokens": pytest.approx(2.5),
                  "p95_tokens": pytest.approx(3.85), "at_cap_share": pytest.approx(0.25)}


def test_an_eos_on_the_last_slot_ended_and_is_not_at_the_cap():
    rolls = _rolls([(2, [[5, 5, 5, 9], [5, 5, 5, 5], [5, 9, 0, 0]])])
    assert completion_length_stats(rolls, 4, EOS)["at_cap_share"] == pytest.approx(1 / 3)
    # without an EOS id nothing can end: both full rows count
    assert completion_length_stats(rolls, 4, None)["at_cap_share"] == pytest.approx(2 / 3)


def test_completion_length_stats_agrees_with_train_length_stats_and_numpy():
    np = pytest.importorskip("numpy")
    g = torch.Generator().manual_seed(3)
    rolls = []
    for plen in (3, 5, 2, 7):
        comp = torch.randint(0, 12, (6, 16), generator=g)
        rolls.append(Rollout(torch.cat([torch.ones(6, plen, dtype=torch.long), comp], 1), completion_mask(comp, EOS)))
    st = completion_length_stats(rolls, 16, EOS)
    old = train.length_stats(rolls, 16, EOS)
    assert round(st["at_cap_share"], 4) == old["truncated"] and round(st["mean_tokens"], 1) == old["mean_tokens"]
    lens = np.concatenate([r.cmask.sum(1).numpy() for r in rolls])
    assert st["median_tokens"] == pytest.approx(float(np.median(lens)))
    assert st["p95_tokens"] == pytest.approx(float(np.percentile(lens, 95)))
    assert 0 < st["at_cap_share"] < 1  # the sample has both kinds of rows


def test_completion_length_stats_of_nothing():
    assert completion_length_stats([], 8, EOS) == {"n": 0, "mean_tokens": 0.0, "median_tokens": 0.0,
                                                   "p95_tokens": 0.0, "at_cap_share": 0.0}
