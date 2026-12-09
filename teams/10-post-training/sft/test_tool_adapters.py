"""PT-006 at the source adapters: tool_call_id survives nemotron_chat and swe_zero, and an empty tool result stays empty
(no fabricated '(no output)' text inside the model-visible conversation)."""
import importlib.util
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("convert_under_test", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
sys.modules["convert_under_test"] = convert
spec.loader.exec_module(convert)

CALL = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}


def row(tool_content, tool_id="c1"):
    msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "content": tool_content}]
    if tool_id is not None:
        msgs[2]["tool_call_id"] = tool_id
    return msgs


@pytest.mark.parametrize("content", ["", " ", "\n"])
def test_nemotron_chat_keeps_an_empty_observation_exactly(content):
    out = convert.nemotron_chat({"messages": row(content)})
    tool = [m for m in out if m["role"] == "tool"][0]
    assert tool["content"] == content and tool["tool_call_id"] == "c1"


def test_nemotron_chat_carries_the_tool_call_id():
    out = convert.nemotron_chat({"messages": row("ok")})
    assert [m["tool_call_id"] for m in out if m["role"] == "tool"] == ["c1"]


def test_swe_zero_keeps_empty_observations_and_ids():
    r = {"model_patch": "diff", "trajectory": row("", "c1")}
    out = convert.swe_zero(r)
    tool = [m for m in out if m["role"] == "tool"][0]
    assert tool["content"] == "" and tool["tool_call_id"] == "c1"


def test_an_adapted_row_renders_and_parses_back_with_the_same_ids_and_content():
    render = convert.render
    out = convert.nemotron_chat({"messages": row("")})
    text = render.render(out, "4k")
    back = render.parse(text)["messages"]
    tool = [m for m in back if m["role"] == "tool"][0]
    assert tool["content"] == "" and tool["tool_call_id"] == "c1" and "(no output)" not in text
