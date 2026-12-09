"""PT-002: the Chat-v4 adapter keeps the source turn mask. Hand-written rows (no real data); the golden row has an empty system turn,
injected tools, earlier assistant turns that are context only, and one selected assistant turn."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_convert_v4", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})  # PT-009: every source is pinned explicitly (no default to main)
T = convert.T

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]


def golden(mask=(False, False, False, False, True, False), **kw):
    row = {
        "uuid": "g-1",
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": ""},                       # 0: empty, dropped by the adapter
            {"role": "user", "content": "Hi there"},                  # 1
            {"role": "assistant", "content": "EARLIER ANSWER one"},   # 2: context only (mask false)
            {"role": "user", "content": "And the weather?"},          # 3
            {"role": "assistant", "content": "FINAL ANSWER two"},     # 4: the target
            {"role": "user", "content": "Thanks"},                    # 5
        ],
        "metadata": {"train_turns_mask": list(mask)},
    }
    row.update(kw)
    return row


def test_the_adapter_is_registered_as_soon_as_the_licence_row_exists():
    assert convert.CHAT_V4_ENTRY[0] is convert.nemotron_chat_v4
    has_row = f"| {convert.CHAT_V4_SET} |" in convert.LICENCE_TABLE.read_text(encoding="utf-8")
    assert (convert.CHAT_V4_SET in convert.ADAPTERS) == has_row   # never an adapter for a set convert would refuse


def test_original_turn_indices_survive_the_empty_system_drop_and_the_tools_insert():
    msgs = convert.nemotron_chat_v4(golden())
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith("Tools:") and msgs[0]["turn"] is None   # injected, not a source turn
    assert [(m["role"], m["turn"]) for m in msgs[1:]] == [("user", 1), ("assistant", 2), ("user", 3), ("assistant", 4), ("user", 5)]
    assert [m.get("train") for m in msgs if m["role"] == "assistant"] == [False, True]


def test_only_the_selected_assistant_turn_gets_a_loss_span():
    msgs = convert.nemotron_chat_v4(golden())
    effort, text, spans = convert.finish_row(msgs, [10] * len(convert.prepare_row(msgs)))
    assert len(spans) == 1
    body = text[spans[0][0]: spans[0][1]]
    assert body == "FINAL ANSWER two" + T["im_end"]
    assert "EARLIER ANSWER one" in text                           # kept as context
    assert "EARLIER ANSWER one" not in "".join(text[a:b] for a, b in spans)


def test_every_assistant_turn_selected_gives_every_span():
    msgs = convert.nemotron_chat_v4(golden(mask=(False, False, True, False, True, False)))
    _, text, spans = convert.finish_row(msgs, [10] * len(convert.prepare_row(msgs)))
    assert [text[a:b] for a, b in spans] == ["EARLIER ANSWER one" + T["im_end"], "FINAL ANSWER two" + T["im_end"]]


@pytest.mark.parametrize("bad", [
    (False, False, False, False, "false", False),     # a string is not a boolean
    (False, False, False, False, "False", False),
    (False, False, False, False, None, False),
    (False, False, False, False, 2, False),            # not 0/1
    (False, True, False, False, True, False),          # a user turn marked as a target
    (False, False, False, False, True),                # one entry short
    (False, False, False, False, True, False, False),  # one entry long
])
def test_a_malformed_mask_fails_closed(bad):
    with pytest.raises(convert.Skip):
        convert.nemotron_chat_v4(golden(mask=bad))


def test_a_missing_mask_or_metadata_fails_closed():
    row = golden()
    del row["metadata"]["train_turns_mask"]
    with pytest.raises(convert.Skip):
        convert.nemotron_chat_v4(row)
    row = golden()
    del row["metadata"]
    with pytest.raises(convert.Skip):
        convert.nemotron_chat_v4(row)
    row = golden()
    row["metadata"]["train_turns_mask"] = "[0,0,0,0,1,0]"
    with pytest.raises(convert.Skip):
        convert.nemotron_chat_v4(row)


def test_zero_one_integers_are_accepted_as_booleans():
    msgs = convert.nemotron_chat_v4(golden(mask=(0, 0, 0, 0, 1, 0)))
    assert [m.get("train") for m in msgs if m["role"] == "assistant"] == [False, True]


def test_a_turn_count_mismatch_is_a_counted_skip_not_an_assertion(monkeypatch):
    real = convert.nemotron_chat
    monkeypatch.setattr(convert, "nemotron_chat", lambda row: real(row)[:-1])         # the base adapter lost a turn
    with pytest.raises(convert.Skip, match="adapter and source turns disagree"):
        convert.nemotron_chat_v4(golden())


def test_train_spans_with_the_wrong_number_of_assistant_messages_is_a_skip():
    msgs = convert.nemotron_chat_v4(golden())
    text = convert.render.render(msgs, "4k")
    with pytest.raises(convert.Skip, match="assistant spans do not match"):
        convert.train_spans(text, msgs + [{"role": "assistant", "content": "ghost", "train": True}])


def test_convert_counts_the_mismatching_row(monkeypatch):
    real = convert.nemotron_chat
    monkeypatch.setattr(convert, "nemotron_chat", lambda row: real(row)[:-1])
    monkeypatch.setitem(convert.ADAPTERS, "sft-chat-nemotron-if-v2", (convert.nemotron_chat_v4,) + convert.ADAPTERS["sft-chat-nemotron-if-v2"][1:])
    lines, manifest = convert.convert("sft-chat-nemotron-if-v2", [golden()], None, None)
    assert lines == [] and manifest["rows"] == 0 and manifest["rows_in"] == 1
    assert manifest["skipped"] == {"adapter and source turns disagree": 1}
