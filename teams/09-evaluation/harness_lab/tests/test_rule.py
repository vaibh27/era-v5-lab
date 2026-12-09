"""--rule production|lab (T09 R2b, Lab 6 item 3): the start token of every scored sequence in the mini-benchmark.

production = EOS 130822 as the start token, held-out documents ending with it as a scored target of 0 bytes (the rule of val_bpb.py, #1379);
lab = the artifacts' BOS, no final EOS (the rule of #1296 and #1413). CPU only; stub model and artifacts, no checkpoint or dataset.

Run from the repo root:  python -m pytest -q teams/09-evaluation/harness_lab/tests/test_rule.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import minibench_lab  # noqa: E402
from lm_eval_lab import PRODUCTION_EOS, RULES, LabLM, StartToken, start_token, week2  # noqa: E402
from minibench_compare import compare  # noqa: E402
from minibench_gguf import FixedTokensLM  # noqa: E402
from test_lm_eval_lab import StubArtifacts, StubModel, manual  # noqa: E402


def tokenizer_with_eos(eos):
    return SimpleNamespace(token_to_id=lambda name: eos if name == "<|endoftext|>" else None)


def test_the_two_rules_are_named_and_production_is_the_default():
    assert RULES == ("production", "lab") and PRODUCTION_EOS == 130822
    args = minibench_lab.scorer_parser().parse_args(
        ["--model-config", "m", "--tokenizer", "t", "--tokenizer-sha256", "s", "--byte-table", "b", "--profile", "quick",
         "--cache", "c"])
    assert args.rule == "production"
    assert minibench_lab.scorer_parser().parse_args(
        ["--model-config", "m", "--tokenizer", "t", "--tokenizer-sha256", "s", "--byte-table", "b", "--profile", "quick",
         "--cache", "c", "--rule", "lab"]).rule == "lab"


def test_the_start_token_is_the_bos_under_lab_and_the_eos_under_production():
    art = SimpleNamespace(bos_id=1, tokenizer=tokenizer_with_eos(PRODUCTION_EOS))
    assert start_token(art, "lab") == 1
    assert start_token(art, "production") == PRODUCTION_EOS
    assert start_token(art, "production", vocab=131072) == PRODUCTION_EOS


def test_production_refuses_a_tokenizer_whose_eos_is_another_id():
    art = SimpleNamespace(bos_id=1, tokenizer=tokenizer_with_eos(5))
    with pytest.raises(ValueError, match="endoftext"):
        start_token(art, "production")
    assert start_token(art, "lab") == 1


def test_production_refuses_a_model_too_small_to_hold_the_eos_and_lab_still_works():
    art = SimpleNamespace(bos_id=1)
    with pytest.raises(ValueError, match="--rule lab"):
        start_token(art, "production", vocab=1536)
    assert start_token(art, "lab", vocab=1536) == 1
    with pytest.raises(ValueError, match="rule must be"):
        start_token(art, "other")


def test_the_start_token_wrapper_changes_only_bos_id():
    art = SimpleNamespace(bos_id=1, pad_id=0, lengths=[1, 2])
    wrapped = StartToken(art, PRODUCTION_EOS)
    assert wrapped.bos_id == PRODUCTION_EOS and wrapped.pad_id == 0 and wrapped.lengths == [1, 2]
    assert art.bos_id == 1
    with pytest.raises(AttributeError):
        wrapped.nothing_here


def test_labLM_scores_each_row_from_the_rules_start_token():
    model, art = StubModel().eval(), StubArtifacts()
    default = LabLM(model, art, block_size=512, device="cpu", bf16=False, max_batch_tokens=16384)
    other = LabLM(model, art, block_size=512, device="cpu", bf16=False, max_batch_tokens=16384, start=7)
    context, continuation = "abc", " def"
    base = manual(model, art, context, continuation, 512)
    assert default.loglikelihood([SimpleNamespace(args=(context, continuation))])[0][0] == pytest.approx(base, abs=1e-4)

    art_seven = SimpleNamespace(**{**vars(art), "bos_id": 7, "tokenizer": art.tokenizer})
    want = manual(model, art_seven, context, continuation, 512)
    got = other.loglikelihood([SimpleNamespace(args=(context, continuation))])[0][0]
    assert got == pytest.approx(want, abs=1e-4)
    assert got != pytest.approx(base, abs=1e-4)   # the start token moves the score: the rule is not a no-op


def test_the_gguf_scorer_starts_each_window_with_the_rules_token():
    logits = np.zeros((4, 8))
    llm = SimpleNamespace(n_vocab=lambda: 2, token_bos=lambda: 0, scores=logits)
    seen = []
    backend = SimpleNamespace(llm=llm, _eval_reuse_prefix=lambda tokens: seen.append(list(tokens)))
    art = SimpleNamespace(lengths=[0, 1], bos_id=0)
    FixedTokensLM(backend, art, 4).loglikelihood_tokens([([2], [3])])
    FixedTokensLM(backend, art, 4, start=6).loglikelihood_tokens([([2], [3])])
    assert [window[0] for window in seen] == [0, 6] and all(window[1:] == [2] for window in seen)


@pytest.mark.parametrize("rule", RULES)
def test_the_held_out_lane_uses_the_start_token_and_the_final_eos_only_under_production(rule, monkeypatch):
    week2()
    import week2.data as team5_data

    seen = {}

    def capture(path, artifacts, seq_len, **kw):
        seen.update(art=artifacts, kw=kw)
        return "dataset"

    monkeypatch.setattr(team5_data, "DocumentWindows", capture)
    art = SimpleNamespace(bos_id=1, pad_id=0)
    bench = object.__new__(minibench_lab.MiniBenchmark)
    bench.a, bench.rule, bench.art, bench.m = SimpleNamespace(profile="full"), rule, art, {"block_size": 8}
    bench.start, bench.source_root = start_token(art, rule), Path("heldout")
    assert bench.heldout_dataset() == "dataset"
    if rule == "lab":
        assert seen["art"] is art and "eos_id" not in seen["kw"]
    else:
        assert seen["art"].bos_id == PRODUCTION_EOS and seen["art"].pad_id == 0 and seen["kw"]["eos_id"] == PRODUCTION_EOS


def sidecar(**extra):
    identity = dict.fromkeys(("suite_sha256", "items_sha256", "heldout_sha256", "heldout_sources_sha256", "tokenizer_sha256"), "sha")
    return {**identity, "schema_version": "minibench_cont_v1", "profile": "quick", "suite": "minibench_v1",
            "items": {"task": [{"id": "1", "correct": True, "gold_nll_nats": 4.0, "utf8_bytes": 5}]}, "heldout": {"val/bpb": 2.5}, **extra}


def test_two_sidecars_compare_only_under_the_same_rule():
    production, lab = sidecar(rule="production"), sidecar(rule="lab")
    assert compare(production, production)["heldout_bpb_delta"] == {"val/bpb": 0.0}
    with pytest.raises(ValueError, match="same rule"):
        compare(production, lab)
    old = sidecar()   # a sidecar from before --rule used the lab rule
    assert compare(old, lab)["heldout_bpb_delta"] == {"val/bpb": 0.0}
    with pytest.raises(ValueError, match="same rule"):
        compare(old, production)
