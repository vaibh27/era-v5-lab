"""PT-001: one source row -> registered adapter -> final-dictionary codec -> persisted record -> read back -> collator -> tiny model -> one
optimizer step. The stub encoder is context-sensitive (a character after a newline merges into it); the real-encoder test runs when
V5_DICT_DIR and V5_ENCODER are set (skipped with a reason otherwise)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "chat-format"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert = _load("g10_convert_native", HERE / "convert.py")
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})  # PT-009: every source is pinned explicitly (no default to main)
native = _load("g10_native_codec", HERE / "native_codec.py")
from splice_encode import LIVE_MARKERS  # noqa: E402

MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}


def ctx_encode(texts):
    out = []
    for t in texts:
        ids, i = [], 0
        while i < len(t):
            if t[i] == "\n" and i + 1 < len(t):
                ids.append(100 + ord(t[i + 1]) % 90)
                i += 2
            else:
                ids.append(5 + ord(t[i]) % 90)
                i += 1
        out.append(np.array(ids, dtype=np.uint32))
    return out


def stub_codec():
    return native.NativeCodec.from_encoder(ctx_encode, MK, provenance={"dictionary_sha256": "stub", "encoder_sha256": "stub"}, vocab_size=2048)


ROW = {"uuid": "r1", "tools": None,
       "messages": [{"role": "user", "content": "first q"}, {"role": "assistant", "content": "EARLIER"},
                    {"role": "user", "content": "second q"}, {"role": "assistant", "content": "TARGET"}],
       "metadata": {"train_turns_mask": [False, False, False, True]}}


def make_records(codec, rows=(ROW,), **kw):
    adapter = convert.nemotron_chat_v4
    out = []
    for i, row in enumerate(rows):
        msgs = adapter(row)
        effort, text, spans = convert.finish_row(msgs, [codec.count(s) for s in convert.prepare_row(msgs)])
        out.append(native.build_record(f"t/{i}", "t", codec, text, spans, msgs, effort))
    return out


def test_codec_ids_are_the_final_splicer_ids_and_not_the_legacy_tokenizer():
    codec = stub_codec()
    (rec,) = make_records(codec)
    text = convert.render.render(convert.nemotron_chat_v4(ROW), rec["effort"])
    assert rec["input_ids"] == [int(x) for x in codec.splicer.encode(text)]
    assert len(rec["loss_mask"]) == len(rec["input_ids"])


def test_the_mask_equals_a_hand_labelled_reference_with_an_excluded_turn_and_the_real_im_end():
    codec = stub_codec()
    (rec,) = make_records(codec)
    ids, mask = rec["input_ids"], rec["loss_mask"]
    # find the two assistant turns by their header: im_start, 'assistant\n' (2 ids), body..., im_end
    ends = [i for i, t in enumerate(ids) if t == MK["<|im_end|>"]]
    starts = [i for i, t in enumerate(ids) if t == MK["<|im_start|>"]]
    assert len(starts) == len(ends) == 5                         # system(effort), user, assistant, user, assistant
    h = len(codec.splicer.encode('assistant\n'))                 # header ids (the role line is its own segment)
    first_asst, second_asst = (starts[2], ends[2]), (starts[4], ends[4])
    assert sum(mask[first_asst[0]: first_asst[1] + 1]) == 0       # the excluded assistant turn: context only
    body = range(second_asst[0] + 1 + h, second_asst[1] + 1)      # after im_start + header ids, through the real im_end
    assert all(mask[i] == 1 for i in body) and ids[second_asst[1]] == MK["<|im_end|>"]
    assert sum(mask) == len(body) and mask[second_asst[0]] == 0 and mask[second_asst[0] + h] == 0
    assert mask[-1] == 0 and ids[-1] == MK["<|endoftext|>"]
    # turn boundaries are recorded with original source indices
    turns = rec["turns"]
    assert [(t["role"], t["source_turn"], t["train"]) for t in turns] == [
        ("system", None, False), ("user", 0, False), ("assistant", 1, False), ("user", 2, False), ("assistant", 3, True)]
    assert turns[4]["start"] == second_asst[0] and turns[4]["end"] == second_asst[1] + 1


def test_a_record_round_trips_and_a_damaged_one_is_refused(tmp_path):
    codec = stub_codec()
    recs = make_records(codec, rows=[ROW, dict(ROW, uuid="r2")])
    path = tmp_path / "sft.jsonl"
    native.write_records(path, recs)
    back = native.read_records(path)
    assert back == recs
    bad = json.loads(json.dumps(recs[0]))
    bad["loss_mask"] = bad["loss_mask"][:-1]
    with pytest.raises(ValueError, match="length"):
        native.validate_record(bad)
    bad = json.loads(json.dumps(recs[0]))
    bad["loss_mask"][0] = 1                                        # a target inside the system turn
    with pytest.raises(ValueError, match="outside"):
        native.validate_record(bad)
    bad = json.loads(json.dumps(recs[0]))
    del bad["provenance"]
    with pytest.raises(ValueError, match="provenance"):
        native.validate_record(bad)


def test_convert_uses_the_codec_and_never_loads_the_legacy_tokenizer(monkeypatch, tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("legacy tokenizer loaded"))))
    codec = stub_codec()
    rows = [{"commit": "c7", "instruction": "Write add(a, b).", "response": "def add(a, b):\n    return a + b\n"}]
    lines, manifest = convert.convert("sft-code-commitpackft", rows, None, None, codec=codec, max_len=400, no_heldout_registry=True)
    rec = json.loads(lines[0])
    text = rec["text"]
    assert rec["input_ids"] == [int(x) for x in codec.splicer.encode(text)]
    assert sum(rec["loss_mask"]) == manifest["trained_tokens"] > 0
    assert manifest["effort_counter"].startswith("native codec ")
    assert manifest["codec"]["dictionary_sha256"] == "stub"
    assert "turns" in rec


torch = pytest.importorskip("torch")


def test_a_persisted_record_goes_through_the_collator_and_one_optimizer_step(tmp_path):
    transformers = pytest.importorskip("transformers")
    bench = _load("g10_bench_train_native", HERE / "bench" / "train.py")
    codec = stub_codec()
    path = tmp_path / "sft.jsonl"
    native.write_records(path, make_records(codec))
    (rec,) = native.read_records(path)
    batch = bench.collate([rec], 0)
    ids, mask = rec["input_ids"], rec["loss_mask"]
    expect = [ids[t + 1] if mask[t + 1] else bench.IGNORE for t in range(len(ids) - 1)]
    assert batch.labels[0].tolist() == expect                       # every target position, nothing else
    n_targets = sum(mask)
    assert (batch.labels[0] != bench.IGNORE).sum().item() == n_targets
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=2048, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True)
    model = transformers.LlamaForCausalLM(cfg)
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss, count = bench.accumulate(model, [batch], "cpu")
    assert count == n_targets and np.isfinite(loss)
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    loss2, _ = bench.accumulate(model, [batch], "cpu")
    assert loss2 < loss                                             # the step moved the loss on these targets


def real_codec():
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc or not os.path.exists(enc) or not os.path.isdir(d):
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    try:
        return native.NativeCodec.from_dirs(d, enc)
    except ImportError as e:
        pytest.skip(f"tokenize_stage not importable: {e}")


def test_real_final_dictionary_record_matches_the_structure():
    codec = real_codec()
    hindi = dict(ROW, messages=[{"role": "user", "content": "नमस्ते, 2+2 क्या है?"}, {"role": "assistant", "content": "पहला उत्तर"},
                                {"role": "user", "content": "और 3+3?"}, {"role": "assistant", "content": "उत्तर 6 है।"}])
    for row in (ROW, hindi):
        (rec,) = make_records(codec, rows=[row])
        ids, mask = rec["input_ids"], rec["loss_mask"]
        text = convert.render.render(convert.nemotron_chat_v4(row), rec["effort"])
        assert ids == [int(x) for x in codec.splicer.encode(text)]
        assert codec.splicer.decode(ids) == text
        t = rec["turns"]
        assert [x["train"] for x in t] == [False, False, False, False, True]
        last = t[4]
        h = len(codec.splicer.encode("assistant\n"))
        assert all(mask[i] == 0 for i in range(last["start"] + 1 + h)) and all(mask[i] == 1 for i in range(last["start"] + 1 + h, last["end"]))
        assert ids[last["end"] - 1] == codec.markers["<|im_end|>"] and sum(mask) == last["end"] - last["start"] - 1 - h
        assert rec["provenance"]["codec"]["dictionary_sha256"] == "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"


# ---- the turn table must account for every rendered turn: a count check, with a counted reason in convert

def _record_for(row, codec=None):
    codec = codec or stub_codec()
    return make_records(codec, rows=[row])[0]


def test_tools_turn_row_maps_the_injected_system_turn_and_every_source_turn():
    row = dict(ROW, tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}])
    rec = _record_for(row)
    assert [(t["role"], t["source_turn"], t["train"]) for t in rec["turns"]] == [
        ("system", None, False), ("user", 0, False), ("assistant", 1, False), ("user", 2, False), ("assistant", 3, True)]


def test_dropped_empty_system_turn_keeps_original_indices_and_render_adds_the_effort_turn():
    row = {"uuid": "e", "tools": None, "metadata": {"train_turns_mask": [False, False, True]},
           "messages": [{"role": "system", "content": ""}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "A"}]}
    rec = _record_for(row)
    assert [(t["role"], t["source_turn"], t["train"]) for t in rec["turns"]] == [
        ("system", None, False), ("user", 1, False), ("assistant", 2, True)]


def test_reasoning_turn_is_one_trained_turn_with_its_think_markers():
    row = {"uuid": "r", "tools": None, "metadata": {"train_turns_mask": [False, True]},
           "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ANS", "reasoning_content": "why"}]}
    rec = _record_for(row)
    ids, mask = rec["input_ids"], rec["loss_mask"]
    last = rec["turns"][-1]
    assert (last["role"], last["source_turn"], last["train"]) == ("assistant", 1, True)
    body = ids[last["start"]: last["end"]]
    assert MK["<|think|>"] in body and MK["<|/think|>"] in body
    assert all(mask[i] for i in range(last["end"] - len(body) + 1 + len(stub_codec().splicer.encode("assistant\n")), last["end"]))


def test_a_turn_count_that_does_not_match_the_messages_is_an_error():
    codec = stub_codec()
    row = ROW
    msgs = convert.nemotron_chat_v4(row)
    effort, text, spans = convert.finish_row(msgs, [1] * len(convert.prepare_row(msgs)))
    ids, mask, segs = codec.splicer.encode_with_layout(text, spans)
    with pytest.raises(native.TurnMismatch, match="rendered turns"):
        native.turn_table(segs, msgs[:-1])                       # one message fewer than the text has turns
    with pytest.raises(native.TurnMismatch, match="rendered turns"):
        native.turn_table(segs, msgs + [{"role": "user", "content": "extra"}])


def test_convert_counts_a_row_whose_turns_do_not_match(monkeypatch):
    codec = stub_codec()
    real = codec.splicer.encode_layouts

    def drop_a_turn(items):
        out = []
        for ids, mask, segs in real(items):
            cut = [i for i, s in enumerate(segs) if s[0] == "marker" and s[1] == "<|im_end|>"][0]
            out.append((ids, mask, [s for i, s in enumerate(segs) if i != cut]))      # the first turn loses its end marker
        return out
    monkeypatch.setattr(codec.splicer, "encode_layouts", drop_a_turn)
    rows = [{"commit": "c", "instruction": "Write add(a, b).", "response": "def add(a, b):\n    return a + b\n"}]
    lines, manifest = convert.convert("sft-code-commitpackft", rows, None, None, codec=codec, max_len=400, no_heldout_registry=True)
    assert lines == [] and manifest["rows"] == 0 and manifest["rows_in"] == 1
    assert manifest["skipped"] == {"rendered turns do not match the source messages": 1}
