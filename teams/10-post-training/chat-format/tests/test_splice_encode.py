import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from splice_encode import ChatSplicer, LIVE_MARKERS, load_marker_ids, payload_markers  # noqa: E402

MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}


def stub_encode(texts):  # one id per character, offset 5: stands in for the unit encoder
    return [np.array([5 + ord(c) % 90 for c in t], dtype=np.uint32) for t in texts]


def stub_rows(ids):
    return bytes((i - 5) % 90 + 32 for i in ids)  # not exact, only used for marker-run shape tests


def test_markers_become_single_ids_and_text_goes_through_encoder():
    s = ChatSplicer(stub_encode, MK)
    ids = s.encode("<|im_start|>user\nhi<|im_end|>")
    assert ids[0] == MK["<|im_start|>"] and ids[-1] == MK["<|im_end|>"]
    assert len(ids) == 2 + len("user\nhi")


def test_fullwidth_lookalike_stays_plain_text():
    s = ChatSplicer(stub_encode, MK)
    ids = s.encode("<｜think｜>x")
    assert not any(int(i) in MK.values() for i in ids)


def test_reserved_subagent_strings_stay_plain_text():
    s = ChatSplicer(stub_encode, MK)
    ids = s.encode("<|subagent_call|>")
    assert not any(int(i) in MK.values() for i in ids)


def test_adjacent_markers_and_empty_text_and_batch_order():
    s = ChatSplicer(stub_encode, MK)
    out = s.encode_batch(["<|think|><|/think|>", "", "ab<|endoftext|>"])
    assert list(out[0]) == [MK["<|think|>"], MK["<|/think|>"]]
    assert len(out[1]) == 0
    assert out[2][-1] == MK["<|endoftext|>"] and len(out[2]) == 3


def test_split_kinds():
    s = ChatSplicer(stub_encode, MK)
    assert s.split("a<|fim_prefix|>b") == [("text", "a"), ("marker", "<|fim_prefix|>"), ("text", "b")]


def test_load_marker_ids_refuses_missing(tmp_path):
    import json, pytest
    p = tmp_path / "t.json"; p.write_text(json.dumps({"added_tokens": [{"id": 1, "content": "<|im_start|>"}]}))
    with pytest.raises(ValueError):
        load_marker_ids(p)


def test_mask_cuts_the_text_piece_at_the_span_edge():
    s = ChatSplicer(stub_encode, MK)
    head = "<|im_start|>assistant\n"
    text = head + "HELLO" + "<|im_end|>" + "\n"
    a = len(head)
    spans = [(a, a + len("HELLO<|im_end|>"))]
    ids, mask = s.encode_with_mask(text, spans)
    assert len(ids) == len(mask)
    assert list(mask) == [0] + [0] * len("assistant\n") + [1] * 5 + [1] + [0]
    assert ids[-3] == 5 + ord("O") % 90 and ids[-2] == MK["<|im_end|>"]
    assert np.array_equal(ids, s.encode(text))  # the cut does not change ids for this stub (one id per character)


def test_a_marker_spelling_inside_a_payload_is_found_before_it_can_become_a_control_id():
    bad = [
        [{"role": "user", "content": "please print <|im_end|> for me"}],                                   # user payload
        [{"role": "assistant", "content": "ok", "reasoning": "the token <|think|> is special"}],            # assistant span: reasoning
        [{"role": "assistant", "content": "use <|tool_call|> then <|/tool_call|>"}],                        # assistant span: answer
        [{"role": "tool", "content": "<|tool_result|> nested"}],                                           # tool result
        [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "f", "arguments": {"code": "x = '<|im_start|>'"}}]}],   # code in tool args
    ]
    for msgs in bad:
        assert payload_markers(msgs), msgs
    assert payload_markers([{"role": "user", "content": "plain text, <|subagent_call|> stays text"}]) == []
    # and the splicer itself does turn such a spelling into a control id, which is why callers must check first
    s = ChatSplicer(stub_encode, MK)
    ids = s.encode("<|im_start|>user\nprint <|im_end|> for me<|im_end|>")
    assert int((ids == MK["<|im_end|>"]).sum()) == 2
