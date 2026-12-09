"""V3 audit, RL loop: PT-003 (the valid-vocabulary bound is the loaded dictionary's), PT-008 (a second declared stop at the completion cap
is a stop, not a truncation), PT-009 (a Hub model needs an immutable revision that reaches both loaders; a local snapshot is hashed).
CPU, tiny fixtures, no network. Run: python -m pytest teams/10-post-training/rl-loop/test_v3_native_rl.py -q -p no:cacheprovider"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "sft", HERE.parent / "chat-format"):
    sys.path.insert(0, str(p))
import g5_decode  # noqa: E402
import native_protocol as NP  # noqa: E402
import rollout  # noqa: E402
import team5_adapter as ta  # noqa: E402
import train  # noqa: E402
from splice_encode import LIVE_MARKERS  # noqa: E402
import native_codec  # noqa: E402

PINS = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}
MK = {m: 100 + i for i, m in enumerate(LIVE_MARKERS)}


def codec(vocab=5800):
    return native_codec.NativeCodec.from_encoder(lambda t: [np.array([1], dtype=np.uint32) for _ in t], MK, provenance=dict(PINS), vocab_size=vocab)


# ---------------------------------------------------------------- V3-PT-003

@pytest.mark.parametrize("declared", [6000, 5799, 5801, 1, 5800 * 10])
def test_a_valid_vocab_that_is_not_the_loaded_dictionarys_is_refused_even_when_markers_and_head_fit(declared):
    with pytest.raises(NP.NativeProtocolError, match="valid_vocab_size|outside the valid vocabulary"):    # 1: the markers do not fit either
        NP.NativeProtocol(codec(5800), declared, PINS)


@pytest.mark.parametrize("declared", [True, 5800.0, 5800.5, "5800", None])
def test_a_valid_vocab_that_is_not_an_exact_integer_is_refused(declared):
    with pytest.raises(NP.NativeProtocolError, match="valid_vocab_size"):
        NP.NativeProtocol(codec(5800), declared, PINS)


def test_a_correct_declaration_keeps_every_valid_id_and_cuts_the_padded_tail():
    proto = NP.NativeProtocol(codec(5800), 5800, PINS)
    logits = torch.zeros(2, 6000)
    logits[:, 5900] = 99.0                                   # a padded-only column that would win an argmax
    cut = proto.restrict(logits)
    assert cut.shape[-1] == 5800 and int(cut.argmax(-1).max()) < 5800
    assert proto.identity()["valid_vocab_size"] == 5800


def test_the_config_may_omit_the_bound_and_gets_the_dictionarys_or_repeats_it_exactly(monkeypatch, tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "e").write_bytes(b"x")
    monkeypatch.setattr(NP, "_sft_native_codec", lambda: types.SimpleNamespace(NativeCodec=types.SimpleNamespace(from_dirs=lambda *a, **k: codec(5800))))
    base = {"dictionary_dir": "d", "encoder": "e", **PINS}
    assert NP.NativeProtocol.from_config(base, tmp_path).valid_vocab_size == 5800
    assert NP.NativeProtocol.from_config({**base, "valid_vocab_size": 5800}, tmp_path).valid_vocab_size == 5800
    with pytest.raises(NP.NativeProtocolError, match="valid_vocab_size"):
        NP.NativeProtocol.from_config({**base, "valid_vocab_size": 6000}, tmp_path)


def test_attach_native_refuses_a_protocol_whose_bound_is_not_its_codecs_even_if_it_was_built_another_way():
    bundle = object.__new__(ta.Bundle)
    bundle.special = {"tokens": {"end_of_turn": {"id": MK["<|im_end|>"]}, "end_of_sequence": {"id": MK["<|endoftext|>"]}, "im_start": {"id": MK["<|im_start|>"]}},
                      "pad_id": 0, "stop_ids": [MK["<|im_end|>"], MK["<|endoftext|>"]]}
    bundle.spec, bundle.manifest = {"vocab_size": 6000}, {}
    liar = types.SimpleNamespace(markers=dict(MK), valid_vocab_size=6000, codec=codec(5800), identity=lambda: {})
    with pytest.raises(ta.ArtifactError, match="valid vocabulary"):
        bundle.attach_native(liar)
    honest = NP.NativeProtocol(codec(5800), 5800, PINS)
    assert bundle.attach_native(honest).native is honest


def test_padded_only_raw_logits_never_win_in_the_sampler_with_the_right_bound():
    logits = torch.zeros(2, 6000)
    logits[:, 5900] = 50.0
    lm = types.SimpleNamespace(head=lambda h: logits)
    nxt = g5_decode._next_token(lm, torch.zeros(2, 4), 0.0, None, valid_vocab=5800)
    assert bool((nxt < 5800).all())


# ---------------------------------------------------------------- V3-PT-008

def rolls(last_token, max_new=4, stops=(5, 6)):
    seq = torch.tensor([[9, 9, 1, 1, 1, last_token]])           # a 2-token prompt, then max_new = 4 completion tokens
    cmask = torch.ones(1, max_new, dtype=torch.bool)
    return [rollout.Rollout(seq=seq, cmask=cmask)] if "seq" in rollout.Rollout.__dataclass_fields__ else None


@pytest.mark.parametrize("last,truncated", [(5, 0.0), (6, 0.0), (7, 1.0)])
def test_either_declared_stop_at_exactly_max_new_is_a_stop_and_no_stop_is_truncated(last, truncated):
    r = rolls(last)
    stops = (5, 6)
    assert train.length_stats(r, 4, stops)["truncated"] == truncated
    assert rollout.completion_length_stats(r, 4, stops)["at_cap_share"] == truncated
    rollout.tag_reasons(r, [[9, 9]], stops, 4)
    assert (r[0].reasons[0] == "length") == bool(truncated)             # the totals agree with the per-row reason


def test_a_single_id_still_works_for_both_metrics():
    r = rolls(5)
    assert train.length_stats(r, 4, 5)["truncated"] == 0.0 and rollout.completion_length_stats(r, 4, 5)["at_cap_share"] == 0.0
    assert train.length_stats(r, 4, None)["truncated"] == 1.0


def test_no_caller_passes_only_the_first_stop_id_to_a_length_metric():
    tree = ast.parse((HERE / "train.py").read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in ("length_stats", "completion_length_stats"):
            if any(ast.unparse(a) == "policy.eos_id" for a in node.args):
                bad.append(node.lineno)
    assert not bad, f"length metrics called with policy.eos_id alone at lines {bad}"


# ---------------------------------------------------------------- V3-PT-009

class Recorder:
    calls: list

    @classmethod
    def from_pretrained(cls, path, **kw):
        cls.calls.append((path, kw))
        return types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash=kw.get("revision")), gradient_checkpointing_enable=lambda: None)


@pytest.fixture
def fake_hf(monkeypatch):
    import transformers
    model_calls, tok_calls = [], []
    M = type("M", (Recorder,), {"calls": model_calls})
    K = type("K", (Recorder,), {"calls": tok_calls})
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", M)
    monkeypatch.setattr(transformers, "AutoTokenizer", K)
    monkeypatch.setattr(train, "hf_policy", lambda model, stop, device: ("policy", model))
    monkeypatch.setattr(train, "stop_id", lambda tok, mcfg: 0)
    return model_calls, tok_calls


def test_a_hub_model_needs_an_immutable_revision_and_it_reaches_both_loaders(fake_hf):
    model_calls, tok_calls = fake_hf
    rev = "1" * 40
    train.build_model({"kind": "hf", "path": "org/model", "revision": rev}, "cpu")
    assert model_calls[0][1]["revision"] == rev and tok_calls[0][1]["revision"] == rev


@pytest.mark.parametrize("model", [{"path": "org/model"}, {"path": "org/model", "revision": "main"}, {"path": "org/model", "revision": "abc"}])
def test_a_hub_alias_without_an_immutable_revision_fails_before_any_model_is_loaded(fake_hf, model):
    model_calls, tok_calls = fake_hf
    with pytest.raises(ValueError, match="revision"):
        train.build_model({"kind": "hf", **model}, "cpu")
    assert model_calls == [] and tok_calls == []


def test_a_resolved_snapshot_that_is_not_the_declared_revision_is_refused(fake_hf, monkeypatch):
    import transformers
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(lambda cls, path, **kw: types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash="2" * 40))))
    with pytest.raises(ValueError, match="resolved"):
        train.build_model({"kind": "hf", "path": "org/model", "revision": "1" * 40}, "cpu")


def test_a_local_snapshot_directory_loads_without_a_revision_and_is_hashed_into_the_identity(fake_hf, tmp_path):
    model_calls, _ = fake_hf
    d = tmp_path / "snap"
    d.mkdir()
    (d / "config.json").write_text("{}")
    train.build_model({"kind": "hf", "path": str(d)}, "cpu")
    assert model_calls[0][0] == str(d)
    first = train._checkpoint_manifest(str(d))
    (d / "config.json").write_text('{"x": 1}')
    assert train._checkpoint_manifest(str(d)) != first                       # a changed frozen payload changes the identity
    ident = train.protocol_identity({"kind": "hf", "path": "org/model", "revision": "1" * 40}, types.SimpleNamespace(eos_id=1), None, None)
    assert ident["hub_revision"] == "1" * 40
