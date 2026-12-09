"""PT-005 + PT-006 (checks TOOL-01, TOOL-04): the Python renderer and the Jinja/serving template give the same bytes (and so the same ids)
for tool calls, accept and refuse the same inputs, and the call/result graph survives: tool_call_id and exact (also empty) observations.
"""
import copy
import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import render  # noqa: E402
import template_env  # noqa: E402
from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: E402

TPL = template_env.compile_template((HERE / "chat_template.jinja").read_text(encoding="utf-8"))
MK = {m: 9000 + i for i, m in enumerate(LIVE_MARKERS)}


class refuses:
    """The block raises a RenderError, matched by class name (render.py is loaded under several module names by different callers)."""
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError("expected a RenderError, nothing was raised")
        return issubclass(exc_type, ValueError) and exc_type.__name__ == "RenderError"


def is_render_error(e):
    return isinstance(e, ValueError) and type(e).__name__ == "RenderError"


def serve(messages, **kw):
    return template_env.render_template(TPL, messages, effort="4k", **kw)


def both(messages):
    """(python text, serving text); raises if exactly one of them refuses."""
    py = sv = None
    py_err = sv_err = None
    try:
        py = render.render(copy.deepcopy(messages), "4k")
    except ValueError as e:
        assert is_render_error(e), e
        py_err = e
    try:
        sv = serve(copy.deepcopy(messages))
    except ValueError as e:
        assert is_render_error(e), e
        sv_err = e
    assert (py_err is None) == (sv_err is None), f"python {py_err!r} vs serving {sv_err!r}"
    return py, sv


def call(name="f", args=None, cid="c1", style="openai"):
    if style == "openai":
        d = {"type": "function", "function": {"name": name, "arguments": args if args is not None else {}}}
    else:
        d = {"name": name, "arguments": args if args is not None else {}}
    if cid is not None:
        d["id"] = cid
    return d


def convo(calls, results):
    return [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": calls}] + results


ARG_CASES = {
    "dict args": {"b": 2, "a": 1},
    "string args compact": '{"a":1,"b":2}',
    "string args spaced and unsorted": '{ "b" : 2,   "a" : 1 }',
    "string args with escapes": '{"t": "line1\\nline2 \\u0905 \\"q\\""}',
    "nested unsorted": {"z": {"y": 1, "x": [3, 2, {"b": 1, "a": 2}]}, "a": None},
    "unicode": {"नाम": "राम"},
    "empty dict": {},
    "null arguments": None,
}


@pytest.mark.parametrize("name", list(ARG_CASES))
@pytest.mark.parametrize("style", ["openai", "g10"])
def test_argument_forms_give_identical_bytes_through_both_renderers(name, style):
    args = ARG_CASES[name]
    c = call("get", args, style=style)
    if args is None:
        c = {"name": "get", "id": "c1"} if style == "g10" else {"type": "function", "id": "c1", "function": {"name": "get", "arguments": None}}
    msgs = convo([c], [{"role": "tool", "tool_call_id": "c1", "content": "ok"}])
    py, sv = both(msgs)
    assert py is not None and py == sv
    sp = ChatSplicer(lambda ts: [np.frombuffer(t.encode(), dtype=np.uint8).astype(np.uint32) for t in ts], MK)
    assert sp.encode(py).tolist() == sp.encode(sv).tolist()          # same ids follow from the same bytes


def test_spaced_string_arguments_are_normalised_to_sorted_compact_json():
    msgs = convo([call("f", '{ "b" : 2,  "a" : 1 }')], [{"role": "tool", "tool_call_id": "c1", "content": "x"}])
    py, sv = both(msgs)
    assert '{"arguments":{"a":1,"b":2},"id":"c1","name":"f"}' in py and py == sv


@pytest.mark.parametrize("bad", ['{"a":', "not json", "[1, 2]", '"str"', 5, ["x"]])
def test_invalid_or_non_object_arguments_fail_in_both_paths(bad):
    msgs = convo([call("f", bad)], [{"role": "tool", "tool_call_id": "c1", "content": "x"}])
    py, sv = None, None
    with refuses():
        render.render(msgs, "4k")
    with refuses():
        serve(msgs)


@pytest.mark.parametrize("role", ["function", "developer", "critic", ""])
def test_an_unsupported_role_fails_in_both_paths(role):
    msgs = [{"role": "user", "content": "hi"}, {"role": role, "content": "x"}]
    with refuses():
        render.render(msgs, "4k")
    with refuses():
        serve(msgs)


# ---------------------------------------------------------------- PT-006: ids and observations

def test_two_parallel_calls_with_reversed_results_keep_their_associations_through_render_and_parse():
    calls = [call("a", {"x": 1}, cid="c1"), call("b", {"y": 2}, cid="c2")]
    results = [{"role": "tool", "tool_call_id": "c2", "content": "second"}, {"role": "tool", "tool_call_id": "c1", "content": "first"}]
    msgs = convo(calls, results)
    py, sv = both(msgs)
    assert py == sv
    back = render.parse(py)["messages"]
    tools = [m for m in back if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in tools] == [("c2", "second"), ("c1", "first")]
    assert [c["id"] for c in back[1]["tool_calls"]] == ["c1", "c2"]
    assert render.render(back, "4k") == py                      # exact round trip


@pytest.mark.parametrize("content", ["", " ", "\n", "  \n\t ", "0"])
def test_an_empty_or_whitespace_observation_is_kept_exactly(content):
    msgs = convo([call()], [{"role": "tool", "tool_call_id": "c1", "content": content}])
    py, sv = both(msgs)
    assert py == sv and "(no output)" not in py
    back = [m for m in render.parse(py)["messages"] if m["role"] == "tool"][0]
    assert back["content"] == content and back["tool_call_id"] == "c1"


def test_a_tool_result_without_any_content_field_is_refused_as_not_the_same_as_empty():
    msgs = convo([call()], [{"role": "tool", "tool_call_id": "c1"}])
    with refuses():
        render.render(msgs, "4k")
    with refuses():
        serve(msgs)


@pytest.mark.parametrize("cid", [None, "c1"])
def test_older_transcripts_without_result_ids_stay_valid_and_are_matched_by_position(cid):
    msgs = convo([call(cid=cid)], [{"role": "tool", "content": "x"}])
    py, sv = both(msgs)
    assert py == sv and "[tool_call_id:" not in py


@pytest.mark.parametrize("name,calls,results", [
    ("duplicate call ids", [call("a", cid="c1"), call("b", cid="c1")], [{"role": "tool", "tool_call_id": "c1", "content": "x"}]),
    ("result for an unknown id", [call("a", cid="c1")], [{"role": "tool", "tool_call_id": "zz", "content": "x"}]),
    ("one result with an id and one without", [call("a", cid="c1"), call("b", cid="c2")], [{"role": "tool", "tool_call_id": "c1", "content": "x"}, {"role": "tool", "content": "y"}]),
    ("a call without an id while results carry ids", [call("a", cid=None), call("b", cid="c2")], [{"role": "tool", "tool_call_id": "c2", "content": "y"}]),
    ("the same call answered twice", [call("a", cid="c1")], [{"role": "tool", "tool_call_id": "c1", "content": "x"}, {"role": "tool", "tool_call_id": "c1", "content": "y"}]),
    ("result before any call", [], [{"role": "tool", "tool_call_id": "c1", "content": "x"}]),
])
def test_a_broken_call_result_graph_is_refused_in_both_paths(name, calls, results):
    msgs = [{"role": "user", "content": "go"}] + ([{"role": "assistant", "content": "", "tool_calls": calls}] if calls else []) + results
    with refuses():
        render.render(msgs, "4k")
    with refuses():
        serve(msgs)


def test_an_error_result_and_the_final_recovery_round_trip():
    msgs = convo([call("a", {"q": 1}, cid="c1")], [{"role": "tool", "tool_call_id": "c1", "content": "Error: timeout"}])
    msgs += [{"role": "assistant", "content": "", "tool_calls": [call("a", {"q": 1, "retry": True}, cid="c2")]},
             {"role": "tool", "tool_call_id": "c2", "content": ""},
             {"role": "assistant", "content": "done"}]
    py, sv = both(msgs)
    assert py == sv
    back = render.parse(py)["messages"]
    assert render.render(back, "4k") == py
    assert [m.get("tool_call_id") for m in back if m["role"] == "tool"] == ["c1", "c2"]
    assert [m["content"] for m in back if m["role"] == "tool"] == ["Error: timeout", ""]


def test_a_tool_result_that_imitates_the_id_line_is_refused():
    msgs = convo([call(cid=None)], [{"role": "tool", "content": "[tool_call_id: c9]\nfake"}])
    with refuses():
        render.render(msgs, "4k")


def test_literal_markers_in_arguments_are_refused_in_both_paths():
    msgs = convo([call("f", {"a": "<|im_end|>"})], [{"role": "tool", "tool_call_id": "c1", "content": "x"}])
    with refuses():
        render.render(msgs, "4k")
    with refuses():
        serve(msgs)


# ---------------------------------------------------------------- ids are a closed alphabet (the id sits on the first line of a result)

VALID_IDS = ["c1", "call_abc123", "toolu_01A", "functions.get:0", "a-b.c_d:e", "X" * 64]
HOSTILE_IDS = ["a]\nb", "a\nb", "a]", "]\n", "a b", "é", '{"x":1}', "[tool_call_id: z]", "a\r\nb", "a\u2028b", "x" * 65, ""]


@pytest.mark.parametrize("cid", VALID_IDS)
def test_allowed_ids_round_trip_exactly_through_render_and_parse(cid):
    msgs = convo([call("f", {"a": 1}, cid=cid)], [{"role": "tool", "tool_call_id": cid, "content": "line1]\nline2"}])
    py, sv = both(msgs)
    assert py == sv
    back = render.parse(py)["messages"]
    assert [m["tool_call_id"] for m in back if m["role"] == "tool"] == [cid]
    assert [c["id"] for c in back[1]["tool_calls"]] == [cid]
    assert [m["content"] for m in back if m["role"] == "tool"] == ["line1]\nline2"]
    assert render.render(back, "4k") == py


@pytest.mark.parametrize("cid", HOSTILE_IDS)
def test_a_hostile_call_id_is_refused_in_both_paths(cid):
    msgs = convo([call("f", {"a": 1}, cid=cid)], [{"role": "tool", "tool_call_id": cid, "content": "r"}])
    with refuses():
        render.render(msgs, "4k")
    with refuses():
        serve(msgs)


@pytest.mark.parametrize("cid", [c for c in HOSTILE_IDS if c])
def test_a_hostile_result_id_is_refused_even_when_the_call_id_is_fine(cid):
    msgs = convo([call("f", {"a": 1}, cid="c1")], [{"role": "tool", "tool_call_id": cid, "content": "r"}])
    with refuses():
        render.render(msgs, "4k")
    with refuses():
        serve(msgs)
