"""V5-PT-002: the format judge on the canonical assistant shapes.

A tool-call-only assistant turn is a valid assistant message: the parser accepts it and the turn closes. The judge used to call it
empty_visible_reply, so a correct tool response lowered format validity. The judge now reports four separate things for every generation:
message structure, tool-call payload validity, visible-answer presence and (never from the judge) task success.
"""
import json
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for sub in ("", "../chat-format"):
    sys.path.insert(0, str(HERE / sub))
torch = pytest.importorskip("torch")
import sft_g5  # noqa: E402

render = sft_g5.render
SYSTEM = f"{render.T['im_start']}system\n{render.EFFORT_PREFIX}1k\n\n{render.T['im_end']}\n"

IM_END, EOS = 900, 901


def bundle():
    """Byte ids plus two specials; the decoder is the raw byte table, as completion_bytes is for the real bundle."""
    def completion_bytes(ids):
        return b"".join(render.T["im_end"].encode() if i == IM_END else render.T["endoftext"].encode() if i == EOS else bytes([i]) for i in ids)
    tok = types.SimpleNamespace(token_to_id=lambda name: 1000 + sum(map(ord, name)))
    return types.SimpleNamespace(special={"tokens": {"end_of_turn": {"id": IM_END}, "end_of_sequence": {"id": EOS}}},
                                 completion_bytes=completion_bytes, artifacts=types.SimpleNamespace(tokenizer=tok))


def ids(text):
    return list(text.encode())


PROMPT = ids(SYSTEM + f"{render.T['im_start']}user\nweather?{render.T['im_end']}\n{render.T['im_start']}assistant\n")
CALL = '{"name": "lookup", "arguments": {"city": "x"}}'


def call_block(payload=CALL):
    return f"{render.T['tool_call']}\n{payload}\n{render.T['tool_call_end']}\n"


def judge(body_text, closed=True):
    return sft_g5.judge(bundle(), PROMPT, ids(body_text) + ([IM_END] if closed else []))


def test_a_visible_answer_is_valid_and_has_no_tool_call():
    r = judge("sunny")
    assert r["valid"] and r["reason"] == "ok" and r["visible_response"] and r["tool_calls"] == 0 and r["tool_call_valid"] is None


def test_a_tool_call_only_turn_is_a_valid_assistant_message():
    r = judge(call_block())
    assert r["valid"] is True and r["reason"] == "ok_tool_call"
    assert r["visible_response"] is False and r["tool_calls"] == 1 and r["tool_call_valid"] is True


def test_reasoning_followed_by_a_tool_call_is_valid():
    r = judge(f"{render.T['think']}\nneed the city\n{render.T['think_end']}\n" + call_block())
    assert r["valid"] and r["tool_calls"] == 1 and r["tool_call_valid"] and r["has_think"] and not r["visible_response"]


def test_several_valid_tool_calls_are_valid():
    r = judge(call_block() + call_block())
    assert r["valid"] and r["tool_calls"] == 2 and r["tool_call_valid"]


def test_an_empty_assistant_with_neither_text_nor_calls_stays_invalid():
    r = judge("")
    assert r["valid"] is False and r["reason"] == "empty_assistant" and r["tool_calls"] == 0 and not r["visible_response"]


def test_malformed_tool_json_is_invalid_and_counted_as_a_bad_call_not_as_empty():
    r = judge(call_block("{not json"))
    assert r["valid"] is False and r["reason"].startswith("parse_error") and r["tool_call_valid"] is False


def test_a_call_that_parses_as_json_but_has_no_name_is_a_bad_payload():
    r = judge(call_block('{"arguments": {}}'))
    assert r["valid"] is False and r["reason"] == "bad_tool_call" and r["tool_call_valid"] is False and r["tool_calls"] == 1


def test_a_call_with_non_object_arguments_is_a_bad_payload():
    r = judge(call_block('{"name": "lookup", "arguments": [1]}'))
    assert r["valid"] is False and r["reason"] == "bad_tool_call"


def test_an_unclosed_turn_is_still_invalid_whatever_it_holds():
    r = judge(call_block(), closed=False)
    assert r["valid"] is False and r["reason"] == "no_im_end"


def test_a_tool_result_to_final_answer_continuation_is_judged_on_the_last_assistant_turn_only():
    history = (SYSTEM + f"{render.T['im_start']}user\nweather?{render.T['im_end']}\n"
               f"{render.T['im_start']}assistant\n{call_block()}{render.T['im_end']}\n"
               f"{render.T['im_start']}tool\n{render.T['tool_result']}\nsunny\n{render.T['tool_result_end']}{render.T['im_end']}\n"
               f"{render.T['im_start']}assistant\n")
    r = sft_g5.judge(bundle(), ids(history), ids("it is sunny") + [IM_END])
    assert r["valid"] and r["reason"] == "ok" and r["visible_response"]


def test_the_summary_reports_schema_validity_apart_from_format_validity_and_never_claims_task_success(monkeypatch):
    recs = [judge("sunny"), judge(call_block()), judge(""), judge(call_block("{bad"))]
    for i, x in enumerate(recs):
        x["row_id"] = f"r{i}"
    summary = sft_g5.summarize_judgements(recs, max_new=8, secs=1.0, seconds=0.0, stopped=False)
    assert summary["format_validity"] == 0.5
    assert summary["tool_call_rate"] == 0.5 and summary["tool_call_validity"] == 0.5
    assert summary["visible_response_rate"] == 0.25
    assert summary["task_success"] is None
