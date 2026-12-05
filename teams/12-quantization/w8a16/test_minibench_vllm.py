"""CPU tests of minibench_vllm.py with a fake vLLM (no GPU, no vLLM): python -m pytest teams/12-quantization/w8a16/test_minibench_vllm.py -v
Needs what Team 9's minibench modules import (torch, numpy, lm_eval, pyyaml, tokenizers, pyarrow)."""
import math, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lm_eval")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import minibench_vllm as mv  # noqa: E402
from minibench_gguf import FixedTokensLM  # noqa: E402

V = 30
TABLE = np.random.default_rng(0).standard_normal((V, V)) * 3          # logits of the next token given the previous token only


def logprobs_of(prev):
    row = TABLE[prev]
    return row - np.logaddexp.reduce(row)


class FakeVllm:
    """vLLM's prompt_logprobs and forced one-token generation for a model whose next-token distribution depends on the previous token only."""
    def __init__(self):
        self.calls = []

    def generate(self, prompts, params, use_tqdm=False):
        assert len(params) == len(prompts)
        self.calls.append(len(prompts))
        out = []
        for p, par in zip(prompts, params):
            ids = p["prompt_token_ids"]
            forced = list(par.allowed_token_ids)[0]
            out.append(SimpleNamespace(
                prompt_logprobs=[None] + [{ids[j]: SimpleNamespace(logprob=float(logprobs_of(ids[j - 1])[ids[j]]))} for j in range(1, len(ids))],
                outputs=[SimpleNamespace(token_ids=[forced], logprobs=[{forced: SimpleNamespace(logprob=float(logprobs_of(ids[-1])[forced]))}])]))
        return out


def fake_params(target):
    return SimpleNamespace(allowed_token_ids=[target])


class FakeGguf:
    """The llama-cpp-python side of Team 9's FixedTokensLM: `scores` = the logits of every input position."""
    def __init__(self):
        self.scores = None
        self.llm = SimpleNamespace(n_vocab=lambda: V, token_bos=lambda: 1, scores=None)

    def _eval_reuse_prefix(self, tokens):
        self.llm.scores = TABLE[np.array(tokens)]


ART = SimpleNamespace(lengths=[1] * V, bos_id=1)


def pair(block=64):
    return mv.VllmLM(FakeVllm(), ART, block, fake_params, batch=3, vocab_size=V), FixedTokensLM(FakeGguf(), ART, block)


def cases(rng, n=12, max_len=20):
    out = []
    for _ in range(n):
        L = int(rng.integers(3, max_len)); k = int(rng.integers(1, L))
        full = rng.integers(2, V, L + 1).tolist()
        out.append((full[:-1], full[-k:]))
    return out


def test_vllm_sequence_logp_equals_team_9s_gguf_scoring_on_the_same_distribution():
    v, g = pair()
    for tokens, targets in cases(np.random.default_rng(1)):
        assert v.sequence_logp(tokens, targets) == pytest.approx(g.sequence_logp(tokens, targets), abs=1e-9)


def test_loglikelihood_tokens_matches_team_9s_including_truncation_to_the_context():
    v, g = pair(block=16)
    rng = np.random.default_rng(2)
    pairs = [(rng.integers(2, V, int(rng.integers(1, 30))).tolist(), rng.integers(2, V, int(rng.integers(1, 5))).tolist()) for _ in range(10)]
    a, b = v.loglikelihood_tokens(list(pairs)), g.loglikelihood_tokens(list(pairs))
    assert [x[0] for x in a] == pytest.approx([x[0] for x in b], abs=1e-9) and all(x[1] is False for x in a)
    long_pair = [(list(range(2, 20)), [5, 6])]
    with pytest.raises(ValueError, match="exceed the model context"):
        v.loglikelihood_tokens(long_pair, allow_truncation=False)


def test_sequences_go_to_vllm_in_batches_and_come_back_in_order():
    v, g = pair()
    jobs = cases(np.random.default_rng(3), n=7)
    got = v.sequence_logps(jobs)
    assert v.llm.calls == [3, 3, 1]
    assert got == pytest.approx([g.sequence_logp(t, y) for t, y in jobs], abs=1e-9)


def test_an_input_longer_than_the_context_and_bad_targets_are_refused():
    v, _ = pair(block=8)
    full = list(range(2, 14))
    with pytest.raises(ValueError, match="does not fit"):
        v.sequence_logps([(full[:-1], full[-2:])])
    with pytest.raises(ValueError, match="not the tail"):
        v.sequence_logps([([2, 3, 4, 5], [9, 6])])


def test_vllm_never_gets_a_sequence_longer_than_the_context_even_when_the_text_is():
    v, _ = pair(block=16)
    seen = []
    real = v.llm.generate
    v.llm.generate = lambda prompts, params, use_tqdm=False: (seen.extend(len(p["prompt_token_ids"]) for p in prompts), real(prompts, params, use_tqdm))[1]
    v.loglikelihood_tokens([(list(range(2, 30)), [5, 6, 7])])
    assert seen and max(seen) <= 16


def test_the_forced_last_token_must_be_the_one_vllm_returns():
    v, _ = pair()
    real = v.llm.generate
    def wrong(prompts, params, use_tqdm=False):
        res = real(prompts, params, use_tqdm)
        for r in res:
            r.outputs[0].token_ids = [99]
        return res
    v.llm.generate = wrong
    with pytest.raises(ValueError, match="forced last token"):
        v.sequence_logp([2, 3, 4], [5])


def test_missing_prompt_logprobs_are_an_error_not_a_silent_zero():
    v, _ = pair()
    v.llm.generate = lambda prompts, params, use_tqdm=False: [SimpleNamespace(prompt_logprobs=None, outputs=[]) for _ in prompts]
    with pytest.raises(ValueError, match="no prompt log-probabilities"):
        v.sequence_logp([2, 3, 4], [5])


def test_a_vocabulary_that_differs_from_the_pinned_tokenizer_is_refused():
    with pytest.raises(ValueError, match="tokens"):
        mv.VllmLM(FakeVllm(), ART, 64, fake_params, vocab_size=V + 1)


def test_the_quantized_run_is_stopped_below_compute_capability_8_with_the_reason():
    with pytest.raises(SystemExit, match="compute capability 8.0"):
        mv.check_capability("experts_int8", (7, 5))
    mv.check_capability("experts_int8", (8, 0)); mv.check_capability("experts_int8", (9, 0)); mv.check_capability(None, (7, 5))
