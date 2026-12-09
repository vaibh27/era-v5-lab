"""PT-011 / PT-012: the vLLM backend boundary. A fake `vllm` module records what the sampler sends and returns scripted outputs, so the
tests run without the engine. Run: python -m pytest teams/10-post-training/rl-loop/test_vllm_boundary.py -q -p no:cacheprovider"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rollout  # noqa: E402

IM_END, DEFAULT_EOS, PAD = 130816, 130822, 7
PROMPTS = [[1, 2, 3], [4, 5]]


class _Lp:
    def __init__(self, logprob):
        self.logprob = logprob


class _Comp:
    def __init__(self, ids, lps=None, finish="length", stop_reason=None):
        self.token_ids = list(ids)
        self.logprobs = [{t: _Lp(-0.5)} for t in ids] if lps is None else lps
        self.finish_reason, self.stop_reason = finish, stop_reason


class _Out:
    def __init__(self, prompt, comps):
        self.prompt_token_ids, self.outputs = list(prompt), comps


def _sampler(monkeypatch, script):
    """script(prompts, sp_kwargs) -> list of _Out. Returns (sampler, recorded SamplingParams kwargs)."""
    seen = {}

    class SamplingParams:
        def __init__(self, **kw):
            seen.update(kw)
            self.kw = kw

    class LLM:
        def generate(self, requests, sp, use_tqdm=False):
            return script([r["prompt_token_ids"] for r in requests], sp.kw)

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=SamplingParams))
    s = object.__new__(rollout.VLLMSampler)
    s.llm, s.sleep_mode, s.eos_id, s.pad_id, s.device, s.sync_path = LLM(), False, None, 0, "cpu", None
    s.bind(IM_END, PAD, "cpu")
    return s, seen


def _good(prompts, kw, k=2, n=4):
    return [_Out(p, [_Comp([10 + j] * n) for j in range(k)]) for p in prompts]


def test_the_configured_stop_id_reaches_sampling_params(monkeypatch):
    s, seen = _sampler(monkeypatch, lambda p, kw: _good(p, kw))
    s.sample(PROMPTS, 2, 4, 1.0)
    assert seen["stop_token_ids"] == [IM_END] and seen["ignore_eos"] is True  # engine default EOS is off (PT-008)


def test_no_stop_id_means_ignore_eos_and_no_stop_ids(monkeypatch):
    s, seen = _sampler(monkeypatch, lambda p, kw: _good(p, kw))
    s.bind(None, PAD, "cpu")
    s.sample(PROMPTS, 2, 4, 1.0)
    assert seen["ignore_eos"] is True and not seen.get("stop_token_ids")


def test_actions_end_at_the_stop_id_and_cap_is_told_from_termination(monkeypatch):
    def script(prompts, kw):  # a backend that returns material after the stop id (the audit's engine-level case)
        return [_Out(p, [_Comp([10, 11, IM_END, 12, 13], finish="stop", stop_reason=IM_END), _Comp([10, 11, 12, 13, 14], finish="length")])
                for p in prompts]
    s, _ = _sampler(monkeypatch, script)
    rolls = s.sample(PROMPTS, 2, 5, 1.0)
    for p, r in zip(PROMPTS, rolls):
        stopped, capped = r.seq[0, len(p):], r.seq[1, len(p):]
        assert r.cmask[0].tolist() == [True, True, True, False, False]            # the stop id once, nothing after it as an action
        assert int(stopped[r.cmask[0]].tolist().count(IM_END)) == 1 and stopped[r.cmask[0]][-1].item() == IM_END
        assert r.cmask[1].tolist() == [True] * 5                                   # the capped row keeps all its ids
        assert r.reasons == ["stop", "length"]
        assert (r.rollout_lp[0, 3:] == 0).all() and (r.rollout_lp[0, :3] != 0).all()


# --- PT-012: nothing is zero-filled or truncated; each case below is an infrastructure failure for the whole call
def _drop_prompt(p, kw): return _good(p, kw)[:1]
def _reorder(p, kw): return list(reversed(_good(p, kw)))
def _missing_completion(p, kw): return [_Out(q, [_Comp([10] * 4)]) for q in p]
def _extra_completion(p, kw): return [_Out(q, [_Comp([10] * 4) for _ in range(3)]) for q in p]
def _empty_output(p, kw): return [_Out(q, [_Comp([10] * 4), _Comp([])]) for q in p]
def _no_logprobs(p, kw): return [_Out(q, [_Comp([10] * 4, lps=None), _Comp([10] * 4)]) for q in p][:0] + [_Out(q, [_Comp([10] * 4, lps=[]), _Comp([10] * 4)]) for q in p]
def _short_logprobs(p, kw): return [_Out(q, [_Comp([10] * 4, lps=[{10: _Lp(-0.5)}] * 3), _Comp([10] * 4)]) for q in p]
def _nonfinite(p, kw): return [_Out(q, [_Comp([10] * 4, lps=[{10: _Lp(float("nan"))}] * 4), _Comp([10] * 4)]) for q in p]
def _inf(p, kw): return [_Out(q, [_Comp([10] * 4, lps=[{10: _Lp(float("-inf"))}] * 4), _Comp([10] * 4)]) for q in p]
def _missing_token_key(p, kw): return [_Out(q, [_Comp([10] * 4, lps=[{99: _Lp(-0.5)}] * 4), _Comp([10] * 4)]) for q in p]
def _none_logprobs(p, kw):
    out = _good(p, kw)
    out[0].outputs[0].logprobs = None
    return out
def _too_long(p, kw): return [_Out(q, [_Comp([10] * 9), _Comp([10] * 4)]) for q in p]


@pytest.mark.parametrize("script", [_drop_prompt, _reorder, _missing_completion, _extra_completion, _empty_output, _no_logprobs,
                                    _short_logprobs, _nonfinite, _inf, _missing_token_key, _none_logprobs, _too_long])
def test_a_bad_engine_result_is_refused_not_zero_filled(monkeypatch, script):
    s, _ = _sampler(monkeypatch, script)
    with pytest.raises(getattr(rollout, "RolloutIntegrityError", RuntimeError)):  # RuntimeError: the class did not exist before the fix
        s.sample(PROMPTS, 2, 4, 1.0)


def test_a_complete_result_is_accepted_unchanged(monkeypatch):
    s, _ = _sampler(monkeypatch, lambda p, kw: _good(p, kw))
    rolls = s.sample(PROMPTS, 2, 4, 1.0)
    assert len(rolls) == 2 and all(r.seq.shape[0] == 2 and r.cmask.all() for r in rolls)
    assert torch.isfinite(rolls[0].rollout_lp).all() and math.isclose(rolls[0].rollout_lp[0, 0].item(), -0.5)


def test_the_trainer_refuses_a_short_or_regrouped_sampler_result():
    import rl_guards
    ok = rollout.Rollout(torch.zeros(2, 6, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool))
    rl_guards.check_rollouts([ok, ok], PROMPTS, 2)
    with pytest.raises(getattr(rl_guards, "RolloutIntegrityError", RuntimeError)):
        rl_guards.check_rollouts([ok], PROMPTS, 2)                                   # zip() would silently drop the second prompt
    with pytest.raises(rl_guards.RolloutIntegrityError):
        rl_guards.check_rollouts([ok, ok], PROMPTS, 3)                               # groups of 2 where 3 were requested
