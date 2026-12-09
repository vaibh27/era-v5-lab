"""PT-010: admission after final encoding. Every case below is an explicit, counted outcome; nothing is silently cut or kept."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_convert_adm", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})  # PT-009: every source is pinned explicitly (no default to main)



@pytest.fixture
def tokenizer_path(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token=None))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=400, special_tokens=list(convert.T.values()),
                                             initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["def add(a, b): return a + b", "Write add.", "word word word a short answer q ok"], trainer)
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return str(path)


def rowmsgs(*pairs):
    return [{"role": r, "content": c} for r, c in pairs]


def admit(messages, **kw):
    """finish_row's checks on a transcript: (outcome, detail)."""
    try:
        convert.finish_row(messages, [1] * len(convert.prepare_row(messages)))
        return "ok"
    except convert.Skip as exc:
        return str(exc)


def test_user_only_input_is_refused_by_name():
    assert admit(rowmsgs(("user", "hello?"))) == "no assistant turn"


def test_selected_mask_empty_is_refused_by_name():
    msgs = rowmsgs(("user", "q"), ("assistant", "a"))
    msgs[1]["train"] = False
    assert admit(msgs) == "no eligible target"


def test_closed_reasoning_with_no_final_answer_is_refused():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "think": "long reasoning", "content": ""}]
    assert admit(msgs) == "reasoning without a final answer"
    msgs[1]["content"] = "   "
    assert admit(msgs) == "reasoning without a final answer"


def test_a_tool_call_turn_without_text_is_complete():
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}, "id": None}]}]
    assert admit(msgs) == "ok"


def test_a_complete_reasoning_answer_is_admitted():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "think": "why", "content": "because"}]
    assert admit(msgs) == "ok"


def test_an_excluded_turn_without_an_answer_does_not_block_a_selected_complete_one():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "think": "t", "content": "", "train": False},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "answer", "train": True}]
    assert admit(msgs) == "ok"


# ---- after final encoding: positive target tokens and the profile length (pure function)

@pytest.mark.parametrize("n_tokens,n_target,max_len,want", [
    (100, 10, 100, None),                                  # exact-length boundary is admitted
    (101, 10, 100, "overlength"),                          # one over is refused whole
    (5000, 4990, 4096, "overlength"),                      # huge plain answer
    (4200, 3, 4096, "overlength"),                         # long prompt, short answer
    (50, 0, 100, "no target tokens"),                      # empty after encoding
    (50, 5, None, None),                                   # no profile: no length gate (explicit)
])
def test_admit_encoded_outcomes(n_tokens, n_target, max_len, want):
    if want is None:
        assert convert.admit_encoded(n_tokens, n_target, max_len) is None
    else:
        with pytest.raises(convert.Skip, match=want):
            convert.admit_encoded(n_tokens, n_target, max_len)


def test_convert_counts_every_outcome_with_a_profile(tokenizer_path):
    ok = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a short answer"}]}
    user_only = {"messages": [{"role": "user", "content": "just a question"}]}
    reasoning_only = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "reasoning_content": "thinking"}]}
    huge = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "word " * 3000}]}
    long_prompt = {"messages": [{"role": "user", "content": "word " * 3000}, {"role": "assistant", "content": "ok"}]}
    rows = [ok, user_only, reasoning_only, huge, long_prompt]
    lines, manifest = convert.convert("sft-code-nemotron-cuda", rows, None, tokenizer_path, max_len=2048)
    assert manifest["skipped"] == {"no assistant turn": 1, "reasoning without a final answer": 1,
                                   "overlength: more tokens than the profile": 2}
    assert manifest["rows"] == 1 and len(lines) == 1 and manifest["max_len"] == 2048
    assert manifest["rows_in"] == manifest["rows"] + sum(manifest["skipped"].values()) == 5
    rec = json.loads(lines[0])
    assert sum(rec["loss_mask"]) > 0 and len(rec["input_ids"]) <= 2048
    # exact boundary: the admitted row's own length as the profile is admitted, one less refuses it
    n = len(rec["input_ids"])
    _, m2 = convert.convert("sft-code-nemotron-cuda", [ok], None, tokenizer_path, max_len=n)
    assert m2["rows"] == 1 and m2["skipped"] == {}
    _, m3 = convert.convert("sft-code-nemotron-cuda", [ok], None, tokenizer_path, max_len=n - 1)
    assert m3["rows"] == 0 and m3["skipped"] == {"overlength: more tokens than the profile": 1} and m3["rows_in"] == 1


def test_no_target_tokens_after_encoding_is_counted_through_convert(tmp_path, monkeypatch):
    """A tokenizer whose single token spans the whole text leaves no token fully inside a loss span: zero targets after encoding."""
    tokenizers = pytest.importorskip("tokenizers")
    path = tmp_path / "tok.json"
    path.write_text("{}")

    class Enc:
        def __init__(self, text):
            self.ids, self.offsets = [7], [(0, len(text))]

    class OneToken:
        def encode_batch(self, texts, add_special_tokens=False):
            return [Enc(t) for t in texts]

    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda p: OneToken()))
    ok = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]}
    lines, manifest = convert.convert("sft-code-nemotron-cuda", [ok], None, str(path), max_len=100)
    assert lines == [] and manifest["rows"] == 0 and manifest["rows_in"] == 1
    assert manifest["skipped"] == {"no target tokens after encoding": 1}


def test_max_len_is_required_with_a_tokenizer_and_refused_without_one(tokenizer_path):
    ok = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    with pytest.raises(ValueError, match="max_len is required"):
        convert.convert("sft-code-nemotron-cuda", [ok], None, tokenizer_path)                    # no profile given, no explicit opt-out
    _, m = convert.convert("sft-code-nemotron-cuda", [ok], None, tokenizer_path, no_length_gate=True)
    assert m["rows"] == 1 and m["max_len"] is None
    with pytest.raises(ValueError, match="needs a tokenizer or a codec"):
        convert.convert("sft-code-nemotron-cuda", [ok], None, None, max_len=100)               # nothing to count tokens with
    with pytest.raises(ValueError, match="not both"):
        convert.convert("sft-code-nemotron-cuda", [ok], None, tokenizer_path, max_len=100, no_length_gate=True)
    with pytest.raises(ValueError, match="no_length_gate"):
        convert.convert("sft-code-nemotron-cuda", [ok], None, None, no_length_gate=True)
