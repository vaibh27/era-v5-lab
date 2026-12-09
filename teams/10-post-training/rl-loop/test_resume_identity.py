"""PT-013: a saved RL state is continued only by the same protocol: stop id, tokenizer/dictionary/template, adapter configuration and
the estimator settings are part of the resume identity. Run: python -m pytest teams/10-post-training/rl-loop/test_resume_identity.py -q -p no:cacheprovider"""
from __future__ import annotations

import copy
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train  # noqa: E402
import test_resume_state as R  # noqa: E402  (its tiny-run config)

NAMED = [("w", torch.nn.Parameter(torch.zeros(2, 2)))]


class Tok:
    """A stand-in tokenizer: vocabulary, chat template and eos are what the identity must read."""
    def __init__(self, vocab=None, template="T1", eos=2):
        self._v = vocab or {"a": 0, "b": 1, "<|im_end|>": 2}
        self.chat_template, self.eos_token_id, self.special_tokens_map = template, eos, {"eos_token": "<|im_end|>"}

    def get_vocab(self):
        return dict(self._v)


def _identity(tmp_path, *, tok=None, stop=130816, model_extra=None, train_extra=None, adapter_hash=None, adapter_cfg=None):
    cfg = R.base_cfg(tmp_path, 2)
    cfg["model"].update(model_extra or {})
    cfg["train"].update(train_extra or {})
    if adapter_cfg is not None:
        cfg["model"]["adapter_config"] = adapter_cfg
    policy = types.SimpleNamespace(eos_id=stop)
    adapter = None if adapter_hash is None else types.SimpleNamespace(manifest={"tokenizer": {"sha256": adapter_hash}})
    return train.state_identity(cfg, NAMED, protocol=train.protocol_identity(cfg["model"], policy, tok or Tok(), adapter))


def test_the_same_configuration_gives_the_same_identity(tmp_path):
    assert _identity(tmp_path) == _identity(tmp_path)


@pytest.mark.parametrize("what,change", [
    ("stop id", dict(stop=130822)),
    ("stop token setting", dict(model_extra={"stop_token_id": 130816})),
    ("stop_at_eos", dict(model_extra={"stop_at_eos": False})),
    ("tokenizer vocabulary", dict(tok=Tok(vocab={"a": 0, "b": 1, "<|im_end|>": 3}))),
    ("chat template", dict(tok=Tok(template="T2"))),
    ("tokenizer eos", dict(tok=Tok(eos=1))),
    ("adapter tokenizer hash", dict(adapter_hash="b" * 64)),
    ("adapter configuration", dict(adapter_cfg={"position_policy": "absolute"})),
    ("effort (template argument)", dict(model_extra={"effort": "16k"})),
    ("sampling correction", dict(train_extra={"tis_clip": 2.0})),
    ("sampling correction mode", dict(train_extra={"tis_clip": 2.0, "tis_mode": "token"})),
])
def test_a_changed_protocol_changes_the_identity(tmp_path, what, change):
    base = _identity(tmp_path, adapter_hash="a" * 64, adapter_cfg={"position_policy": "relative"})
    kw = dict(adapter_hash="a" * 64, adapter_cfg={"position_policy": "relative"})
    kw.update(change)
    assert _identity(tmp_path, **kw) != base, what


def test_resume_rejects_a_state_saved_under_another_stop_id(tmp_path):
    state = tmp_path / "state"
    a = _identity(tmp_path, stop=130816)
    train.save_state(state, 1, {"identity": a, "step": 1})
    assert train.load_state(state, a)["step"] == 1
    with pytest.raises(RuntimeError, match="different run"):
        train.load_state(state, _identity(tmp_path, stop=130822))


def test_a_real_run_cannot_be_continued_with_another_stop_setting(tmp_path):
    cfg = R.base_cfg(tmp_path / "run", 2)
    train.train(copy.deepcopy(cfg))
    cfg["train"]["steps"] = 4
    cfg["model"]["stop_at_eos"] = False                               # the rollout stop rule changes: another protocol
    with pytest.raises(RuntimeError, match="different run"):
        train.train(cfg)
