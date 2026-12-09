"""model.stop_token (rollouts end on a chat turn end that is not the tokenizer's eos) and screen.max_truncated."""
import json
import os
import sys
from pathlib import Path
from typing import ClassVar

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train  # noqa: E402
from test_objective_v1_trainer import _toy_cfg  # noqa: E402

parametrize = pytest.mark.parametrize
skipif = pytest.mark.skipif


class Tok:
    eos_token_id, unk_token_id = 0, 99
    vocab: ClassVar[dict] = {"<|endoftext|>": [0], "<|im_start|>": [1], "<|im_end|>": [2], "two words": [5, 6],
                             "<|nope|>": [99]}

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return list(self.vocab[text])


@parametrize("mcfg, want", [({}, 0), ({"stop_at_eos": True}, 0), ({"stop_token": "<|im_end|>"}, 2),
                            ({"stop_token": "<|endoftext|>"}, 0), ({"stop_at_eos": False}, None)])
def test_stop_id(mcfg, want):
    assert train.stop_id(Tok(), mcfg) == want


def test_stop_id_without_tokenizer():
    assert train.stop_id(None, {}) is None
    with pytest.raises(ValueError, match="needs a tokenizer"):
        train.stop_id(None, {"stop_token": "<|im_end|>"})
    with pytest.raises(ValueError, match="needs a tokenizer"):
        train.stop_id(Tok(), {"stop_token": "<|im_end|>", "stop_at_eos": False})


@parametrize("bad", ["two words", "<|nope|>"])
def test_stop_token_must_be_one_known_token(bad):
    with pytest.raises(ValueError, match="not a single token"):
        train.stop_id(Tok(), {"stop_token": bad})


@parametrize("bad", [2, ["<|im_end|>"]])
def test_stop_token_must_be_a_string(bad):
    with pytest.raises(TypeError, match="token string"):
        train.stop_id(Tok(), {"stop_token": bad})


@skipif(not os.environ.get("G10_BENCH_TOKENIZER"), reason="needs the SmolLM2 tokenizer.json")
def test_smollm2_im_end_is_not_its_eos():
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    tok = PreTrainedTokenizerFast(tokenizer_file=os.environ["G10_BENCH_TOKENIZER"], eos_token="<|endoftext|>")
    im_end = train.stop_id(tok, {"stop_token": "<|im_end|>"})
    assert im_end != tok.eos_token_id and tok.convert_ids_to_tokens(im_end) == "<|im_end|>"


def test_screen_stops_when_samples_hit_the_cap(tmp_path):
    # the tiny model has no eos: every screen sample runs to max_new (truncated share 1.0)
    s = train.train(_toy_cfg(tmp_path, "cut", screen={"n": 8, "k": 8, "min_mixed": 1, "max_truncated": 0.5}))
    assert s["status"] == "NO_GO_TRUNCATED" and s["screen"]["truncated"] == 1.0
    assert (tmp_path / "cut" / "metrics.jsonl").read_text() == ""


def test_screen_cap_check_off_or_loose_keeps_old_behaviour(tmp_path):
    a = train.train(_toy_cfg(tmp_path, "off", screen={"n": 32, "k": 8, "min_mixed": 1}))
    b = train.train(_toy_cfg(tmp_path, "loose", screen={"n": 32, "k": 8, "min_mixed": 1, "max_truncated": 1.0}))
    assert "status" not in a and "status" not in b
    assert json.loads((tmp_path / "off" / "screen.json").read_text())["mixed"] == \
        json.loads((tmp_path / "loose" / "screen.json").read_text())["mixed"]


def test_stop_token_id_is_taken_as_given():
    assert train.stop_id(Tok(), {"stop_token_id": 130816}) == 130816
    assert train.stop_id(Tok(), {"stop_token_id": 0}) == 0


@parametrize("mcfg", [{"stop_token_id": -1}, {"stop_token_id": "2"}, {"stop_token_id": True},
                      {"stop_token_id": 2, "stop_token": "<|im_end|>"}, {"stop_token_id": 2, "stop_at_eos": False}])
def test_stop_token_id_refuses_bad_values(mcfg):
    with pytest.raises((TypeError, ValueError)):
        train.stop_id(Tok(), mcfg)
