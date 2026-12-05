"""T03 R3: chat-template round-trip test (render -> encode -> decode -> parse), with Team 10. CPU only.

Runs again whenever the tokenizer file changes: it reads the tokenizer (V5_TOKENIZER, else release/tokenizer.json),
release/SHA256SUMS, release/tokenizer_config.json and Team 10's render.py / template / spec from disk on every run.
The checks are in harness/chat_roundtrip.py: roundtrip() and cases().

Run:  python -m pytest -q teams/03-tokenizer/release/test_chat_roundtrip.py
      (with the production byte table: PYTHONPATH=<era-v5-review-team-03> python -m pytest -q ...)
Needs: tokenizers, jinja2, pytest.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("g3_chat_roundtrip", HERE.parent / "harness" / "chat_roundtrip.py")
cr = importlib.util.module_from_spec(_spec)
sys.modules["g3_chat_roundtrip"] = cr
_spec.loader.exec_module(cr)


def test_tokenizer_is_the_one_pinned_in_sha256sums():
    _, E = cr._ctx()
    assert hashlib.sha256(cr.tokenizer_path().read_bytes()).hexdigest() == E.frozen_sha


def test_release_template_is_team10s():
    cfc, _ = cr._ctx()
    embedded = json.loads((cr.RELEASE / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"]
    assert embedded == cfc.TEMPLATE.read_text(encoding="utf-8"), \
        "release/tokenizer_config.json chat_template differs from Team 10's chat_template.jinja: re-embed it"


_CASES = cr.cases()


@pytest.mark.parametrize("case", _CASES, ids=[c.name for c in _CASES])
def test_roundtrip(case):
    r = cr.roundtrip(**case.kwargs)
    assert r.ok, "; ".join(r.problems)


def test_edge_cases():
    """Length one, empty content, a tool call with empty arguments: one id per marker, both decodes give the text back,
    and parse -> render gives the same text. (render.parse drops an empty assistant `content` key, so the message
    objects are compared through the text here; render.py refuses an empty tool result by design.)"""
    _, E = cr._ctx()
    for messages in ([{"role": "user", "content": "a"}],
                     [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}],
                     [{"role": "user", "content": "x"},
                      {"role": "assistant", "tool_calls": [{"name": "f", "arguments": {}}]},
                      {"role": "tool", "content": "ok"}]):
        r = cr.roundtrip(messages=messages)
        text_problems = [p for p in r.problems if not p.startswith("parsed messages")]
        assert not text_problems, f"{messages}: {'; '.join(text_problems)}"
        assert E.render.render(r.parsed["messages"], effort=r.parsed["effort"]) == r.decoded


def test_wrong_tokenizer_is_refused(tmp_path):
    p = tmp_path / "tokenizer.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="not the tokenizer pinned"):
        cr.roundtrip(messages=[{"role": "user", "content": "a"}], tokenizer_path_=str(p))
