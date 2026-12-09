"""PT-004: every live marker, in every payload field, is refused before any renderer (Python render and the Jinja/serving
entrypoint) and can never come out as its structural id.

A payload that holds a marker spelling would be cut out by ChatSplicer and become a control id. The guard
(payload_guard.validate_messages) checks the exact live-marker set the splicer upgrades, in content, think/reasoning/reasoning_content,
system text, tool-call names and arguments (nested), tool results, call ids and the tool schemas.
"""
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import render  # noqa: E402
from splice_encode import ChatSplicer, LIVE_MARKERS, RESERVED_PLAIN  # noqa: E402

MK = {m: 5000 + i for i, m in enumerate(LIVE_MARKERS)}
EVIL = [m for m in LIVE_MARKERS] + list(RESERVED_PLAIN)


class refuses:
    """Context manager: the block raises a RenderError. Matches by class name because render.py is loaded under several module names
    by different callers (sft/convert.py loads its own copy), so isinstance against this file's `render.RenderError` is order dependent."""
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError("expected a RenderError, nothing was raised")
        if not (issubclass(exc_type, ValueError) and exc_type.__name__ == "RenderError"):
            return False
        return True


def base_messages():
    return [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "reasoning_content": "thinking",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]


def put(messages, field, marker):
    """A copy of base_messages with `marker` inside one payload field."""
    m = [dict(x) for x in messages]
    if field == "system":
        m[0]["content"] = f"a {marker} b"
    elif field == "user":
        m[1]["content"] = f"a {marker} b"
    elif field == "assistant_content":
        m[2]["content"] = f"a {marker} b"
    elif field == "reasoning_content":
        m[2]["reasoning_content"] = f"a {marker} b"
    elif field == "reasoning":
        m[2]["reasoning"] = f"a {marker} b"
    elif field == "think":
        m[2]["think"] = f"a {marker} b"
    elif field == "call_name":
        m[2]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": f"f{marker}", "arguments": {"a": 1}}}]
    elif field == "call_args_value":
        m[2]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": f"x{marker}"}}}]
    elif field == "call_args_key":
        m[2]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {f"k{marker}": 1}}}]
    elif field == "call_args_nested":
        m[2]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": [{"b": f"{marker}"}]}}}]
    elif field == "call_args_string":
        m[2]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": "%s"}' % marker}}]
    elif field == "tool_result":
        m[3]["content"] = f"a {marker} b"
    elif field == "tool_call_id":
        m[3]["tool_call_id"] = f"c{marker}"
    else:
        raise KeyError(field)
    return m


FIELDS = ["system", "user", "assistant_content", "reasoning_content", "reasoning", "think", "call_name", "call_args_value",
          "call_args_key", "call_args_nested", "call_args_string", "tool_result", "tool_call_id"]
TOOLS = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]


def test_a_clean_transcript_still_renders():
    text = render.render(base_messages(), "4k")
    assert text.startswith("<|im_start|>system") and text.endswith("<|endoftext|>")


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("marker", EVIL)
def test_python_render_refuses_every_marker_in_every_payload_field(field, marker):
    with refuses():
        render.render(put(base_messages(), field, marker), "4k")


@pytest.mark.parametrize("marker", EVIL)
def test_tool_schemas_are_payload_too(marker):
    tools = [{"type": "function", "function": {"name": "f", "description": f"x {marker}", "parameters": {"type": "object"}}}]
    with refuses():
        render.validate_messages(base_messages(), tools=tools)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("marker", EVIL)
def test_the_serving_entrypoint_refuses_the_same_payloads(field, marker):
    import template_env
    tpl = template_env.compile_template((HERE / "chat_template.jinja").read_text(encoding="utf-8"))
    with refuses():
        template_env.render_template(tpl, put(base_messages(), field, marker), tools=TOOLS, effort="4k")


def test_the_serving_entrypoint_renders_a_clean_transcript_like_the_python_path():
    import template_env
    tpl = template_env.compile_template((HERE / "chat_template.jinja").read_text(encoding="utf-8"))
    msgs = [m for m in base_messages()]
    assert template_env.render_template(tpl, msgs, effort="4k") == render.render(msgs, "4k")


def test_a_refused_payload_would_otherwise_become_a_structural_id():
    """Control: without the guard the splicer turns a payload marker into its control id (that is the bug)."""
    sp = ChatSplicer(lambda ts: [np.array([7] * len(t), dtype=np.uint32) for t in ts], MK)
    for marker in ("<|fim_prefix|>", "<|file_sep|>", "<|repo_name|>"):
        ids = sp.encode(f"<|im_start|>user\nhello {marker} world<|im_end|>\n")
        assert MK[marker] in ids.tolist()


def test_the_guard_set_is_exactly_what_the_splicer_upgrades_plus_the_renderer_surfaces():
    assert set(LIVE_MARKERS) <= set(render.GUARDED)          # the splicer's live markers (drift detector)
    assert set(RESERVED_PLAIN) <= set(render.GUARDED)
    assert set(render._SURFACES) <= set(render.GUARDED)
    assert set(render.GUARDED) - set(render._SURFACES) == set(LIVE_MARKERS + RESERVED_PLAIN) - set(render._SURFACES)


@pytest.mark.parametrize("slot", ["<|g10_slot_00|>", "<|g10_slot_63|>", "<|g10_slot_99|>"])
def test_any_reserved_slot_spelling_is_refused(slot):
    with refuses():
        render.render(put(base_messages(), "user", slot), "4k")


@pytest.mark.parametrize("marker", ["<|fim_prefix|>", "<|file_sep|>", "<|im_end|>"])
def test_a_marker_spelled_with_a_json_escape_in_a_string_argument_is_refused(marker):
    """arguments given as a JSON string: '\\u003c|fim_prefix|>' is parsed to the marker later and would be written raw."""
    esc = marker.replace("<", "\\u003c")
    m = base_messages()
    m[2]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": "x%s"}' % esc}}]
    with refuses():
        render.render(m, "4k")
