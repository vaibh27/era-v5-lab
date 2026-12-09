"""PT-007: the When2Call SFT adapter keeps full tool schemas (name, description, parameters) and structured tool calls, and the pinned rows
go convert -> persisted record -> read back -> the bench collator -> one optimizer step.

Fixture fixtures/when2call_pinned_rows.jsonl: first line is a header with the dataset revision and the sha256 of the source files and of the
rows below; rows are real (verbatim from that revision) except the one marked synthetic."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chat-format"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert = _load("g10_convert_w2c", HERE / "convert.py")
native = _load("g10_native_codec_w2c", HERE / "native_codec.py")
from splice_encode import LIVE_MARKERS  # noqa: E402

SET = "sft-agentic-when2call"
MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
FIXTURE = HERE / "fixtures" / "when2call_pinned_rows.jsonl"


def fixture():
    lines = FIXTURE.read_text(encoding="utf-8").split("\n")
    header = json.loads(lines[0])["_header"]
    body = "\n".join(lines[1:])
    rows = [json.loads(l) for l in lines[1:] if l]
    return header, body, rows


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


def codec():
    return native.NativeCodec.from_encoder(ctx_encode, MK, provenance={"dictionary_sha256": "stub", "encoder_sha256": "stub"}, vocab_size=2048)


def test_the_fixture_header_pins_the_revision_and_the_rows_sha256():
    header, body, rows = fixture()
    assert header["dataset"] == "nvidia/When2Call" and header["revision"] == "0582f7749df63a96fdc3070932e83e72396ace53"
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == header["rows_sha256"]
    assert header["files"]["train/when2call_train_sft.jsonl"]["sha256"] == "3eb20258557513579995ff55c09fcc33fabf2cd2004dea49dc3a0ba9880e631c"
    assert len(rows) == header["rows"] == 6 and [bool(r.get("synthetic")) for r in rows].count(True) == 1


def test_the_adapter_is_registered_with_a_licence_row_and_a_pinned_revision():
    assert convert.ADAPTERS[SET][0] is convert.when2call_sft
    meta = convert.licence_row(SET)
    assert meta["source"] == "nvidia/When2Call" and meta["decision"].startswith("TSAI reserves")
    assert convert.REVISIONS["nvidia/When2Call"] == "0582f7749df63a96fdc3070932e83e72396ace53"


def test_full_tool_schemas_survive_into_the_rendered_system_turn():
    _, _, rows = fixture()
    row = rows[0]["row"]
    tool = json.loads(row["tools"][0])
    msgs = convert.when2call_sft(row)
    system = msgs[0]["content"]
    assert msgs[0]["role"] == "system"
    assert tool["name"] in system and tool["description"] in system                        # the description is kept
    for pname, p in tool["parameters"]["properties"].items():
        assert pname in system and p["description"] in system                              # every parameter and its description
    assert '"required"' in system


def test_a_toolcall_text_becomes_a_structured_empty_text_call():
    _, _, rows = fixture()
    msgs = convert.when2call_sft(rows[4]["row"])
    last = msgs[-1]
    assert last["role"] == "assistant" and last["content"] == "" and len(last["tool_calls"]) == 1
    call = last["tool_calls"][0]["function"]
    assert call["name"] == "get_ico_calendar" and call["arguments"]["tabname"] == "completed"
    text = convert.render.render(msgs, "4k")
    assert "<|tool_call|>" in text and "<TOOLCALL>" not in text


def test_a_structured_empty_text_call_row_is_accepted():
    _, _, rows = fixture()
    assert rows[5].get("synthetic") is True
    msgs = convert.when2call_sft(rows[5]["row"])
    assert msgs[-1]["content"] == "" and msgs[-1]["tool_calls"][0]["function"]["name"] == "get_stations_within_1_km"


def test_every_fixture_category_converts_and_the_no_tool_row_has_no_tool_turn():
    _, _, rows = fixture()
    for r in rows:
        msgs = convert.when2call_sft(r["row"])
        convert.finish_row(msgs, [1] * len(convert.prepare_row(msgs)))
    assert convert.when2call_sft(rows[2]["row"])[0]["role"] == "user"                      # tools: [] adds no system turn


@pytest.mark.parametrize("mutate,reason", [
    (lambda r: r["tools"].__setitem__(0, "{not json"), "tool schema is not valid JSON"),
    (lambda r: r["messages"][-1].__setitem__("content", "<TOOLCALL>[{bad json}]</TOOLCALL>"), "tool call is not valid JSON"),
    (lambda r: r["messages"][-1].__setitem__("content", '<TOOLCALL>[{"name": "no_such_tool", "arguments": {}}]</TOOLCALL>'),
     "tool call names a tool that is not offered"),
    (lambda r: r["messages"][-1].__setitem__("content", "  "), "assistant turn is empty"),
])
def test_malformed_rows_are_refused_with_a_counted_reason(mutate, reason):
    _, _, rows = fixture()
    row = json.loads(json.dumps(rows[1]["row"]))                                        # one tool offered, plain-text answer
    mutate(row)
    with pytest.raises(convert.Skip, match=reason):
        msgs = convert.when2call_sft(row)
        convert.finish_row(msgs, [1] * len(convert.prepare_row(msgs)))


def test_pinned_rows_through_record_readback_collator_and_one_optimizer_step(tmp_path):
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    bench = _load("g10_bench_train_w2c", HERE / "bench" / "train.py")
    cdc = codec()
    _, _, rows = fixture()
    records = []
    for i, r in enumerate(rows):
        msgs = convert.when2call_sft(r["row"])
        effort, text, spans = convert.finish_row(msgs, [cdc.count(s) for s in convert.prepare_row(msgs)])
        records.append(native.build_record(f"{SET}/{i}", SET, cdc, text, spans, msgs, effort))
    path = tmp_path / "w2c.jsonl"
    native.write_records(path, records)
    back = native.read_records(path)
    assert back == records
    h = len(cdc.splicer.encode("assistant\n"))
    for rec, r in zip(back, rows):
        ids, mask = rec["input_ids"], rec["loss_mask"]
        last = rec["turns"][-1]
        assert last["role"] == "assistant" and last["train"] and ids[last["end"] - 1] == MK["<|im_end|>"]
        # hand-labelled: everything before the final assistant body is context, the body and its real im_end are targets
        assert sum(mask[: last["start"] + 1 + h]) == 0 and all(mask[last["start"] + 1 + h: last["end"]])
        assert sum(mask) == last["end"] - last["start"] - 1 - h
    # the empty-text call: the target span starts with the tool_call marker (no text before it) and closes with its end marker
    call = back[4]
    c_last = call["turns"][-1]
    first_body = call["input_ids"][c_last["start"] + 1 + h]
    assert first_body == MK["<|tool_call|>"] and MK["<|/tool_call|>"] in call["input_ids"][c_last["start"]: c_last["end"]]
    # the description and parameters are context (system turn), never targets
    sysrec = back[0]["turns"][0]
    assert sysrec["role"] == "system" and sum(back[0]["loss_mask"][sysrec["start"]: sysrec["end"]]) == 0
    batch = bench.collate(back[:2], 0)
    for b, rec in enumerate(back[:2]):
        ids, mask = rec["input_ids"], rec["loss_mask"]
        expect = [ids[t + 1] if mask[t + 1] else bench.IGNORE for t in range(len(ids) - 1)]
        assert batch.labels[b, : len(expect)].tolist() == expect
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=2048, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True)
    model = transformers.LlamaForCausalLM(cfg)
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    batch = bench.collate(back, 0)
    loss, count = bench.accumulate(model, [batch], "cpu")
    assert count == sum(sum(r["loss_mask"]) for r in back) and np.isfinite(loss)
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    loss2, _ = bench.accumulate(model, [batch], "cpu")
    assert loss2 < loss
