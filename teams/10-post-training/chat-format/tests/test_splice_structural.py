"""PT-003: segmentation depends on the structural boundaries of a transcript (marker edges and the end of each turn header), never on which
turns are loss targets. The ids of a text are the same whichever spans are selected, and appending a turn leaves every earlier id alone.

The stub encoder merges the character after a newline into the newline's id, so a text piece 'assistant\\nBODY' tokenizes differently from
'assistant\\n' + 'BODY' (as the real unit encoder can). Tests marked real_encoder run the final dictionary and encoder when
V5_DICT_DIR and V5_ENCODER point at them (skipped with that reason otherwise).
"""
import itertools
import os
import pathlib
import re
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from splice_encode import ChatSplicer, LIVE_MARKERS, load_marker_ids  # noqa: E402
import render  # noqa: E402

MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}


def ctx_encode(texts):
    """one id per character, except that a character right after a newline merges with it: context-sensitive like a real encoder."""
    out = []
    for t in texts:
        ids, i = [], 0
        while i < len(t):
            if t[i] == "\n" and i + 1 < len(t):
                ids.append(5000 + ord(t[i + 1]) % 90)
                i += 2
            else:
                ids.append(5 + ord(t[i]) % 90)
                i += 1
        out.append(np.array(ids, dtype=np.uint32))
    return out


MSGS = [
    {"role": "user", "content": "first question"},
    {"role": "assistant", "content": "first answer"},
    {"role": "user", "content": "second question"},
    {"role": "assistant", "content": "second answer", "reasoning": "think a bit"},
    {"role": "user", "content": "third question"},
    {"role": "assistant", "content": "third answer"},
]


def assistant_spans(text):
    """character spans of each assistant body plus its closing <|im_end|> (what convert.train_spans selects)."""
    head, end, out, pos = "<|im_start|>assistant\n", "<|im_end|>", [], 0
    while (a := text.find(head, pos)) >= 0:
        a += len(head)
        b = text.index(end, a) + len(end)
        out.append((a, b))
        pos = b
    return out


def every_selection(spans):
    for r in range(len(spans) + 1):
        yield from itertools.combinations(spans, r)


@pytest.fixture(params=["stub"])
def splicer(request):
    return ChatSplicer(ctx_encode, MK)


def test_ids_do_not_depend_on_which_turns_are_targets(splicer):
    text = render.render(MSGS, "4k")
    plain = splicer.encode(text)
    for sel in every_selection(assistant_spans(text)):
        ids, mask = splicer.encode_with_mask(text, list(sel))
        assert np.array_equal(ids, plain), f"ids changed for selection {sel}"
        assert int(mask.sum()) == sum(
            len(splicer.encode_with_mask(text, [s])[0][splicer.encode_with_mask(text, [s])[1] == 1]) for s in sel)


def test_a_turn_header_is_its_own_segment_whether_selected_or_not(splicer):
    text = "<|im_start|>assistant\nHELLO<|im_end|>\n"
    parts = [p for _, p in splicer.segments(text)]
    assert parts == ["<|im_start|>", "assistant\n", "HELLO", "<|im_end|>", "\n"]
    assert splicer.segments(text) == splicer.segments(text)


def test_appending_a_turn_leaves_every_earlier_id_alone(splicer):
    for cut in (1, 2, 3, 4, 5):
        before = render.render(MSGS[:cut], "4k")
        after = render.render(MSGS[:cut + 1], "4k")
        a = before[: -len("<|endoftext|>")]            # the transcript up to the last turn's closing newline
        b = after[: -len("<|endoftext|>")]
        assert b.startswith(a)
        ia, ib = splicer.encode(a), splicer.encode(b)
        assert np.array_equal(ib[: len(ia)], ia), f"earlier ids changed when turn {cut} was appended"


def test_tool_observation_appended_keeps_prior_ids(splicer):
    msgs = [{"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]}]
    a = render.render(msgs, "4k")[: -len("<|endoftext|>")]
    b = render.render(msgs + [{"role": "tool", "content": "31 C"}], "4k")[: -len("<|endoftext|>")]
    ia, ib = splicer.encode(a), splicer.encode(b)
    assert np.array_equal(ib[: len(ia)], ia)


def test_a_span_edge_off_a_structural_boundary_is_refused(splicer):
    text = "<|im_start|>assistant\nHELLO<|im_end|>\n"
    a = text.index("HELLO") + 2
    with pytest.raises(ValueError, match="structural"):
        splicer.encode_with_mask(text, [(a, len(text))])


def test_mask_is_one_exactly_on_the_selected_body_and_its_im_end(splicer):
    text = render.render(MSGS, "4k")
    spans = assistant_spans(text)
    ids, mask = splicer.encode_with_mask(text, [spans[1]])
    marked = [i for i, m in zip(ids, mask) if m]
    assert marked[-1] == MK["<|im_end|>"] and marked[0] == MK["<|think|>"]
    assert mask[0] == 0 and mask[-1] == 0


# ---- the real final dictionary and encoder (set V5_DICT_DIR and V5_ENCODER; the repo's tokenize_stage supplies the unit encoder)

def real_splicer():
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc or not os.path.exists(enc) or not os.path.isdir(d):
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    sys.path.insert(0, str(HERE.parents[1] / "01-data-a" / "pipeline"))
    try:
        from tokenize_stage import Dictionary, UnitTokenizer
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenize_stage not importable: {e}")
    dic = Dictionary(d, verify=False)
    tok = UnitTokenizer(dic, threads=2, binary=enc, eos=False, rt_check=False)
    return ChatSplicer(lambda ts: [x.ids for x in tok.encode_batch(list(ts))], load_marker_ids(os.path.join(d, "tokenizer_p1536.json")), decode_rows=tok.decode)


HINDI = [{"role": "user", "content": "नमस्ते, 2+2 क्या है?"}, {"role": "assistant", "content": "उत्तर 4 है।"},
         {"role": "user", "content": "और 3+3?"}, {"role": "assistant", "content": "उत्तर 6 है।", "reasoning": "3+3=6"}]


def test_real_encoder_ids_do_not_depend_on_the_selection_and_prefixes_hold():
    sp = real_splicer()
    for msgs in (MSGS, HINDI):
        text = render.render(msgs, "4k")
        plain = sp.encode(text)
        for sel in every_selection(assistant_spans(text)):
            ids, mask = sp.encode_with_mask(text, list(sel))
            assert np.array_equal(ids, plain)
        for cut in range(1, len(msgs)):
            a = render.render(msgs[:cut], "4k")[: -len("<|endoftext|>")]
            b = render.render(msgs[:cut + 1], "4k")[: -len("<|endoftext|>")]
            ia, ib = sp.encode(a), sp.encode(b)
            assert np.array_equal(ib[: len(ia)], ia)
        assert sp.decode(plain) == text
