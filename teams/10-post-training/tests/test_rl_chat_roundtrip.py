"""T10 R3: CPU tests of the RL path of the chat-template round trip (chat-format/rl_roundtrip.py).

    python -m pytest teams/10-post-training/tests/test_rl_chat_roundtrip.py -q -p no:cacheprovider

The round trip runs on the frozen p1536 tokenizer (`teams/03-tokenizer/release/tokenizer.json`, or $V5_TOKENIZER);
without it those tests are skipped. The template-environment tests need no tokenizer.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[1]
CF = TEAM / "chat-format"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up by name
    spec.loader.exec_module(mod)
    return mod


rr = _load("g10_rl_roundtrip_test", CF / "rl_roundtrip.py")
TOK = TEAM.parents[1] / "teams" / "03-tokenizer" / "release" / "tokenizer.json"
HAVE_P1536 = TOK.is_file() and hashlib.sha256(TOK.read_bytes()).hexdigest() == rr.P1536_SHA256
HAVE_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
needs_p1536 = pytest.mark.skipif(not (HAVE_P1536 and HAVE_TOKENIZERS),
                                 reason="needs the frozen p1536 tokenizer in this checkout and the tokenizers package")
TOOL_HISTORY = rr.cases()[3][1]  # user, assistant tool call, tool result


@needs_p1536
@pytest.mark.parametrize("effort", rr.EFFORTS)
@pytest.mark.parametrize("case", rr.cases(), ids=[c[0] for c in rr.cases()])
def test_every_case_passes_every_check(case, effort):
    name, messages, reply = case
    r = rr.rl_roundtrip(messages, reply, effort, TOK, name)
    assert r.ok, {k: v for k, v in r.checks.items() if not v}
    assert len(r.checks) == 8


@needs_p1536
def test_a_template_that_opens_the_reply_differently_is_caught(monkeypatch):
    good = rr._template()

    class Shifted:
        def render(self, **k):
            out = good.render(**k)
            return out + "\n" if k.get("add_generation_prompt") else out

    monkeypatch.setattr(rr, "_TMPL", Shifted())
    r = rr.rl_roundtrip([{"role": "user", "content": "hi"}], {"role": "assistant", "content": "hello"}, "1k", TOK)
    assert not r.ok and not r.checks["prefix_is_closed_without_eot_plus_opener"]


def test_a_tokenizer_that_is_not_p1536_is_refused(tmp_path):
    other = tmp_path / "tokenizer.json"
    other.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen p1536"):
        rr.tokenizer_path(other)


def test_plain_jinja2_cannot_render_tool_call_history_and_the_serving_env_can():
    """Why team5_adapter.encode_generation_prefix now uses template_env: plain jinja2 raised on tool-call history."""
    import jinja2

    source = (CF / "chat_template.jinja").read_text(encoding="utf-8")
    with pytest.raises(TypeError, match="separators"):
        jinja2.Environment(loader=jinja2.BaseLoader()).from_string(source).render(
            messages=TOOL_HISTORY, effort="1k", add_generation_prompt=True)
    served = rr.template_env.compile_template(source).render(messages=TOOL_HISTORY, effort="1k",
                                                             add_generation_prompt=False)
    assert served == rr.render.render(TOOL_HISTORY, effort="1k")


def test_the_adapter_compiles_the_template_in_the_serving_env():
    """team5_adapter.encode_generation_prefix must render tool-call history (plain jinja2 raises on it, see the test above)
    and encode exactly the serving-env prefix. This checks the behaviour, not a source line: #1653 split the line an
    earlier version of this test matched, with the behaviour unchanged."""
    import re
    import types

    sys.path.insert(0, str(TEAM / "rl-loop"))
    ta = _load("g10_team5_adapter_from_roundtrip_test", TEAM / "rl-loop" / "team5_adapter.py")
    ta_env = _load("g10_template_env_from_adapter_test", CF / "template_env.py")
    marker_ids = {"<|im_start|>": 129994, "<|im_end|>": 130816, "<|endoftext|>": 130822}  # frozen p1536 ids
    seen = []

    def encode(text):  # stand-in encoder: the three markers atomic, every other character one id
        seen.append(text)
        out = []
        for piece in re.split(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)", text):
            out += [marker_ids[piece]] if piece in marker_ids else [1000 + ord(c) for c in piece]
        return out

    special = {"tokens": {"im_start": {"token": "<|im_start|>", "id": marker_ids["<|im_start|>"]}},
               "stop_ids": [marker_ids["<|im_end|>"], marker_ids["<|endoftext|>"]], "pad_id": 0}
    bundle = ta.Bundle("fixture", None, {"vocab_size": 131072}, types.SimpleNamespace(encode=encode), special, {}, {},
                       CF / "chat_template.jinja", rr.render)
    ids = bundle.encode_generation_prefix(TOOL_HISTORY, effort="4k")
    source = (CF / "chat_template.jinja").read_text(encoding="utf-8")
    want = ta_env.render_template(ta_env.compile_template(source), TOOL_HISTORY, effort="4k", add_generation_prompt=True)
    assert seen[0] == want and ids == encode(want)
    assert want.endswith(rr.OPENER) and want.startswith(rr.render.render(TOOL_HISTORY, effort="4k")[:-len("<|endoftext|>")])
    adapter_src = (TEAM / "rl-loop" / "team5_adapter.py").read_text(encoding="utf-8")
    assert "jinja2.Environment(loader=jinja2.BaseLoader())" not in adapter_src


def test_rl_job_measures_prompt_lengths_in_the_serving_env():
    """capstone/rl_job_v1.prompt_lengths filters the RL pool by prefix length: it must build the same prefix as the
    sampler (team5_adapter), so both compile the template with template_env."""
    src = (TEAM / "capstone" / "rl_job_v1.py").read_text(encoding="utf-8")
    body = src[src.index("def prompt_lengths"):src.index("def pool_step")]
    assert "template_env.compile_template(" in body and "Environment()" not in body
