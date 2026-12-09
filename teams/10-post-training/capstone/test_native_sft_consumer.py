"""AUDIT-V4 native SFT consumer, findings PT-001, PT-002, PT-003.

PT-001: a standard native sft-record-v1 record (chat, selected-turn, Indic, math, tool-call-only) has no prompt_len. The G5 consumer derives it
from the validated turn table and mask before the model is built, refuses a record whose own prompt_len disagrees, and a generic receipt binds
the files and counts per source. Nothing is hand-edited between the converter's output and the actual trainer loop.
PT-002: the mandatory mask diagnostic never builds a [rows, positions, vocabulary] tensor: its logits are bounded by a position cap.
PT-003: the held-out forgetting score windows are encoded by the native encoder, and the cache identity names the codec.

The stand-in fixtures come from test_sft_g5_native.py (tiny Team 5 model, native codec with a byte encoder); here the real mask_checks and
generate_and_judge are used, which those fixtures replace.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
try:
    from test_sft_g5_native import (CONVOS, MK, PINS, VALID, _run, native_standin, records, write, write_receipt)  # noqa: F401  (fixtures)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import convert as g10  # noqa: E402
import native_protocol as npr  # noqa: E402
import sft_g5  # noqa: E402
import sft_slice_v1  # noqa: E402

REAL_MASK_CHECKS, REAL_GENERATE = sft_g5.mask_checks, sft_g5.generate_and_judge   # taken before the stand-in fixture replaces them

INDIC = [{"role": "user", "content": "नमस्ते कैसे हो"}, {"role": "assistant", "content": "मैं ठीक हूँ"}]
MATH = [{"role": "user", "content": "what is 12 * 12"}, {"role": "assistant", "content": "144"}]
ALL_KINDS = [CONVOS[0], CONVOS[1], INDIC, MATH, CONVOS[2]]       # chat, selected-turn, Indic, math, tool-call-only
NAMES = ["chat", "chatv4", "indic", "math", "tool"]


def indic_codec():
    """The test codec of test_sft_g5_native with ids folded into its valid vocabulary, so non-ASCII text is a valid row."""
    def enc(texts):
        return [np.array([ord(c) % 190 for c in t], dtype=np.uint32) for t in texts]
    return g10._native().NativeCodec.from_encoder(enc, MK, provenance=dict(PINS), vocab_size=VALID, decode_rows=lambda ids: bytes(int(i) % 256 for i in ids))


def kinds(codec, split, n=None):
    out = []
    for i, msgs in enumerate(ALL_KINDS * 2 if n is None else (ALL_KINDS * n)[:n]):
        effort, text, spans = g10.finish_row(msgs, [codec.count(s) for s in g10.prepare_row(msgs)])
        rec = g10._native().build_record(f"{split}/{NAMES[i % 5]}-{i}", NAMES[i % 5], codec, text, spans, msgs, effort)
        out.append(rec)
    return out


@pytest.fixture
def generic(native_standin):
    d, _ = native_standin
    codec = indic_codec()
    proto = npr.NativeProtocol(codec, VALID, PINS)
    write(d / "train.jsonl", kinds(codec, "train"))
    write(d / "eval.jsonl", kinds(codec, "eval", 5))
    return d, codec, proto


# ------------------------------------------------------------------------------------------------------ PT-001
def first_trained(rec):
    return rec["loss_mask"].index(1)


def test_a_standard_native_record_has_no_prompt_len_and_the_reader_derives_it_from_the_validated_turns(generic):
    d, codec, proto = generic
    raw = [json.loads(x) for x in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("prompt_len" not in r for r in raw)                                # what convert.py and build_record write
    rows = sft_g5.read_rows(d / "train.jsonl", "train", proto)
    assert [r["prompt_len"] for r in rows] == [first_trained(r) for r in raw]
    assert all(0 < r["prompt_len"] < len(r["input_ids"]) for r in rows)
    tool = next(r for r in rows if r["id"].startswith("train/tool"))
    assert tool["loss_mask"][tool["prompt_len"]] == 1 and tool["loss_mask"][tool["prompt_len"] - 1] == 0   # tool-call-only: the body starts the target


def test_a_record_whose_own_prompt_len_disagrees_with_its_turns_is_refused_not_trusted(generic):
    d, codec, proto = generic
    raw = [json.loads(x) for x in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    raw[2]["prompt_len"] = first_trained(raw[2]) + 1                               # not sealed by the content hash: a hand edit
    write(d / "train.jsonl", raw)
    with pytest.raises(SystemExit, match="prompt_len"):
        sft_g5.read_rows(d / "train.jsonl", "train", proto)
    raw[2]["prompt_len"] = first_trained(raw[2])                                   # the right value is accepted and equals the derivation
    write(d / "train.jsonl", raw)
    assert sft_g5.read_rows(d / "train.jsonl", "train", proto)[2]["prompt_len"] == first_trained(raw[2])


def test_a_row_with_nothing_to_train_is_refused_when_the_rows_are_read(generic):
    d, codec, proto = generic
    raw = [json.loads(x) for x in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    raw[0]["turns"] = [dict(t, train=False) for t in raw[0]["turns"]]
    raw[0]["loss_mask"] = [0] * len(raw[0]["loss_mask"])
    raw[0]["train_turns"] = []
    raw[0]["content_sha256"] = g10._native().content_hash(raw[0])
    write(d / "train.jsonl", raw)
    with pytest.raises(SystemExit, match="train|target|supervis"):
        sft_g5.read_rows(d / "train.jsonl", "train", proto)


def test_the_real_generation_prompt_is_the_derived_prefix_and_reaches_sampling(generic):
    d, codec, proto = generic
    rows = sft_g5.read_rows(d / "eval.jsonl", "eval", proto)
    seen = []

    class Reached(Exception):
        pass

    def sample(prompt, k, max_new, temperature, generator):
        seen.append(list(prompt))
        raise Reached

    bundle = types.SimpleNamespace(kv_cache=False, sample=sample, spec={"block_size": 512})
    with pytest.raises(Reached):
        REAL_GENERATE(bundle, rows, 8, 1, 0.0)
    first = sorted(rows, key=lambda r: r["id"])[0]
    assert seen == [first["input_ids"][: first["prompt_len"]]]


def test_the_actual_trainer_runs_its_real_mask_checks_and_one_finite_update_on_every_kind_of_native_row(generic, monkeypatch):
    d, codec, proto = generic
    monkeypatch.setattr(sft_g5, "mask_checks", REAL_MASK_CHECKS)
    sft_slice_v1.write_native_receipt({"train": d / "train.jsonl", "eval": d / "eval.jsonl"}, dict(PINS), 512, d / "slice.json")
    rep = _run(d, "generic", "full", "--slice-receipt", str(d / "slice.json"), receipt=False, steps=1)
    mc = rep["mask_checks"]
    assert mc["labels_match_mask"] and mc["loss_equals_manual_masked_sum"] and mc["loss_invariant_to_masked_logits"]
    assert mc["assistant_header_supervised"] is False and mc["supervised_targets"] > 0
    assert np.isfinite(rep["log"][0]["loss"]) and rep["optimizer"]["optim_steps"] == 1


def test_the_receipt_counts_kept_rows_and_trained_targets_per_source_and_binds_the_files(generic):
    d, codec, proto = generic
    rec = sft_slice_v1.write_native_receipt({"train": d / "train.jsonl", "eval": d / "eval.jsonl"}, dict(PINS), 512, d / "slice.json")
    assert rec["route"] == "native" and rec["codec"] == dict(PINS) and rec["max_tokens"] == 512
    assert set(rec["sources"]) == set(NAMES)
    assert rec["sources"]["tool"]["train"]["kept"] == 2 and rec["sources"]["tool"]["train"]["targets"] > 0
    assert rec["sources"]["indic"]["eval"]["kept"] == 1 and rec["sources"]["math"]["train"]["rejected"] == 0
    assert rec["files"]["train.jsonl"]["rows"] == 10 and len(rec["files"]["train.jsonl"]["sha256"]) == 64
    assert rec == json.loads((d / "slice.json").read_text())


def test_the_receipt_writer_refuses_a_row_over_the_length_profile_or_with_another_codec(generic):
    d, codec, proto = generic
    with pytest.raises(ValueError, match="max_tokens|rows exceed"):
        sft_slice_v1.write_native_receipt({"train": d / "train.jsonl"}, dict(PINS), 8, d / "slice.json")
    with pytest.raises(ValueError, match="codec|dictionary"):
        sft_slice_v1.write_native_receipt({"train": d / "train.jsonl"}, {"dictionary_sha256": "0" * 64, "encoder_sha256": "1" * 64}, 512, d / "slice.json")


def test_the_rows_are_checked_before_the_model_is_built(generic, monkeypatch):
    d, codec, proto = generic
    built = []
    import team5_adapter as ta  # noqa: PLC0415
    real = ta.build
    monkeypatch.setattr(ta, "build", lambda *a, **kw: built.append(1) or real(*a, **kw))
    raw = [json.loads(x) for x in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    raw[1]["prompt_len"] = 1
    write(d / "train.jsonl", raw)
    with pytest.raises(SystemExit, match="prompt_len"):
        _run(d, "early", "full", "--slice-receipt", str(write_receipt(d)), receipt=False, steps=1)
    assert built == []                                                             # the row failed before ta.build was called


# ------------------------------------------------------------------------------------------------------ PT-002
class SpyHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head, self.max_rows = head, 0

    def forward(self, h):
        out = self.head(h)
        self.max_rows = max(self.max_rows, out.numel() // out.shape[-1])
        return out


def test_the_mask_diagnostic_bounds_the_logits_it_builds_by_a_position_cap_and_keeps_every_check(generic, monkeypatch):
    d, codec, proto = generic
    rows = sft_g5.read_rows(d / "train.jsonl", "train", proto)[:4]
    bundle = types.SimpleNamespace(special={"tokens": {"end_of_turn": {"id": MK["<|im_end|>"]}}})
    import team5_adapter as ta  # noqa: PLC0415
    lm = ta.build(None).require_bundle().model
    spy = SpyHead(lm.head)
    lm.head = spy
    wrapper = sft_g5.G5ForBench(lm, VALID)
    monkeypatch.setattr(sft_g5, "MASK_CHECK_POSITIONS", 16)
    total = sum(len(r["input_ids"]) - 1 for r in rows)
    assert total > 16 * 4
    res = REAL_MASK_CHECKS(wrapper, rows, "cpu", bundle)
    assert spy.max_rows <= 16                                                      # never [rows x positions]
    assert res["labels_match_mask"] and res["loss_equals_manual_masked_sum"] and res["loss_invariant_to_masked_logits"]
    assert res["supervised_perturbation_changes_loss"] is True                      # the positive control: the check can fail
    assert res["logits_positions_per_chunk"] == 16


def test_the_diagnostic_peak_does_not_grow_with_rows_or_length(generic, monkeypatch):
    d, codec, proto = generic
    import team5_adapter as ta  # noqa: PLC0415
    rows = sft_g5.read_rows(d / "train.jsonl", "train", proto)
    bundle = types.SimpleNamespace(special={"tokens": {"end_of_turn": {"id": MK["<|im_end|>"]}}})
    peaks = []
    for n in (1, 4):
        lm = ta.build(None).require_bundle().model
        spy = SpyHead(lm.head)
        lm.head = spy
        monkeypatch.setattr(sft_g5, "MASK_CHECK_POSITIONS", 8)
        REAL_MASK_CHECKS(sft_g5.G5ForBench(lm, VALID), rows[:n], "cpu", bundle)
        peaks.append(spy.max_rows)
    assert peaks == [8, 8]


# ------------------------------------------------------------------------------------------------------ PT-003
class JsonArtifacts:
    """The tokenizer-JSON route: every text is the ids [7] here; the native route says [6]. Byte lengths make both conserve the text."""
    lengths = np.array([0] * 6 + [4, 4], dtype=np.int16)
    pad_id, bos_id, eos_id, normalize_input = 0, 1, 2, False
    bytes = np.zeros((8, 4), dtype=np.uint8)
    tokenizer = types.SimpleNamespace(normalizer=None)

    def encode(self, text):
        return [7]

    def identity(self):
        return {"tokenizer_sha256": "j" * 64}


class NativeStub:
    valid_vocab_size = 100
    pins = {"dictionary_sha256": "a" * 64, "encoder_sha256": "b" * 64}

    def encode(self, text):
        return [6]


def forgetting_inputs(tmp_path, monkeypatch, native):
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"id": "h1", "text": "abcd"}) + "\n", encoding="utf-8")
    seen = {}
    g5 = sys.modules.get("week2.evaluation") or __import__("week2.evaluation").evaluation
    monkeypatch.setattr(g5, "evaluate", lambda model, val, *a, **kw: seen.setdefault("windows", [w[1] for w in val.windows]) and {"val/bpb": 1.0})
    bundle = types.SimpleNamespace(artifacts=JsonArtifacts(), spec={"block_size": 16}, model=types.SimpleNamespace(head=object()), native=native)
    return bundle, held, seen


def test_the_native_route_scores_the_heldout_windows_with_the_native_encoder_ids(tmp_path, monkeypatch):
    bundle, held, seen = forgetting_inputs(tmp_path, monkeypatch, NativeStub())
    sft_g5.forgetting_bpb(bundle, held, None, "cpu", 64)
    assert seen["windows"] == [[6]]


def test_the_legacy_route_keeps_the_tokenizer_json_ids(tmp_path, monkeypatch):
    bundle, held, seen = forgetting_inputs(tmp_path, monkeypatch, None)
    sft_g5.forgetting_bpb(bundle, held, None, "cpu", 64)
    assert seen["windows"] == [[7]]


def test_a_different_dictionary_or_encoder_changes_the_heldout_window_cache_identity(tmp_path):
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"id": "h1", "text": "abcd"}) + "\n", encoding="utf-8")
    data = sys.modules.get("week2.data") or __import__("week2.data").data
    ids = []
    for pins in (NativeStub.pins, {**NativeStub.pins, "encoder_sha256": "c" * 64}, {**NativeStub.pins, "dictionary_sha256": "d" * 64}):
        stub = NativeStub()
        stub.pins = pins
        view = sft_g5.native_artifacts(JsonArtifacts(), stub)
        ids.append(json.dumps(data._cache_identity(held, view, 16, False, None), sort_keys=True, default=str))
    assert len(set(ids)) == 3
