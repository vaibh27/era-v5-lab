"""V3-PT-001: the G5 SFT consumer on native sft-record-v1 records: the rows are validated against the bundle's codec pins before training,
legacy and native never mix, the SFT loss cuts the padded head columns, the slice receipt binds codec, length profile and file bytes,
and one finite update plus crash/resume run on the real trainer loop with the tiny Team 5 stand-in model of test_sft_g5_resume.py
(needs Team 5's harness: skipped without it)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for p in (HERE, TEAM10 / "rl-loop", TEAM10 / "sft", TEAM10 / "chat-format"):
    sys.path.insert(0, str(p))
try:
    import test_sft_g5_resume as base
    from test_sft_g5_resume import _argv, _die_in_update, _losses, deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import convert as g10  # noqa: E402
import native_protocol as npr  # noqa: E402
import sft_g5  # noqa: E402
import team5_adapter as ta  # noqa: E402
from splice_encode import LIVE_MARKERS  # noqa: E402

g10.REVISIONS.update({g10.licence_row(s)["source"]: "1" * 40 for s in g10.ADAPTERS})
VOCAB = base.VOCAB
MK = {m: 200 + i for i, m in enumerate(LIVE_MARKERS)}
VALID = 220
PINS = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}


def codec_with(pins=PINS):
    def enc(texts):
        return [np.array([ord(c) for c in t], dtype=np.uint32) for t in texts]
    return g10._native().NativeCodec.from_encoder(enc, MK, provenance=dict(pins), vocab_size=VALID, decode_rows=lambda ids: bytes(int(i) for i in ids))


CONVOS = [
    [{"role": "user", "content": "add 1 and 2"}, {"role": "assistant", "content": "3"}],
    [{"role": "user", "content": "first"}, {"role": "assistant", "content": "one", "train": False},
     {"role": "user", "content": "second"}, {"role": "assistant", "content": "two"}],
    [{"role": "user", "content": "weather?"},
     {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "w", "arguments": {"c": "x"}}}]}],
]


def records(codec, n, split):
    out = []
    for i in range(n):
        msgs = CONVOS[i % len(CONVOS)]
        effort, text, spans = g10.finish_row(msgs, [codec.count(s) for s in g10.prepare_row(msgs)])
        rec = g10._native().build_record(f"{split}/{i}", "t", codec, text, spans, msgs, effort)
        rec["split"] = split
        out.append(rec)
    return out


def write(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_receipt(d, **kw):
    files = {n: {"sha256": hashlib.sha256((d / n).read_bytes()).hexdigest(), "split": n.split(".")[0]} for n in ("train.jsonl", "eval.jsonl")}
    rec = {"route": "native", "codec": dict(PINS), "max_tokens": 512, "files": files, "firewall_record_sha256": "f" * 64, **kw}
    (d / "slice.json").write_text(json.dumps(rec))
    return d / "slice.json"


def _run(d, out, method, *extra, receipt=True, **kwargs):
    """The trainer's own run; a native run needs its slice receipt (the job gives every arm one), made here from the files as they are now."""
    if receipt and "--slice-receipt" not in extra:
        extra = (*extra, "--slice-receipt", str(write_receipt(d)))
    return sft_g5.run(sft_g5.parse_args(_argv(d, out, method, *extra, **kwargs)))


@pytest.fixture
def native_standin(standin, monkeypatch):
    spec = base._spec

    def big():
        s = spec()
        s["block_size"] = 512
        return s
    monkeypatch.setattr(base, "_spec", big)
    codec = codec_with()
    proto = npr.NativeProtocol(codec, VALID, PINS)
    real = ta.build

    def with_native(config, device="cpu"):
        res = real(config, device)
        res.require_bundle().native = proto
        return res
    monkeypatch.setattr(ta, "build", with_native)
    write(standin / "train.jsonl", records(codec, 8, "train"))
    write(standin / "eval.jsonl", records(codec, 3, "eval"))
    return standin, codec


def test_native_records_train_one_finite_update_and_resume_equals_uninterrupted(native_standin, monkeypatch):
    d, _ = native_standin
    whole = _run(d, "whole", "full", "--save-every", "2", steps=5)
    assert whole["route"] == "native" and whole["native"]["valid_vocab_size"] == VALID
    assert all(np.isfinite(r["loss"]) for r in whole["log"]) and whole["optimizer"]["optim_steps"] == 5
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run(d, "crashed", "full", "--save-every", "2", steps=5)
    restore()
    done = _run(d, "crashed", "full", "--save-every", "2", steps=5)
    assert done["resumed_from_step"] == 2 and _losses(done) == _losses(whole)


def test_native_records_need_no_split_field_the_file_is_the_membership_and_a_wrong_one_is_refused(native_standin):
    d, codec = native_standin
    for name, split in (("train", "train"), ("eval", "eval")):
        rows = records(codec, 4, split)
        for r in rows:
            r.pop("split")
        write(d / f"{name}.jsonl", rows)
    assert _run(d, "nosplit", "full", steps=2)["route"] == "native"
    rows = records(codec, 4, "eval")                      # an eval-labelled row in the train file
    write(d / "train.jsonl", rows)
    with pytest.raises(SystemExit, match="not split='train'"):
        _run(d, "wrongsplit", "full", steps=2)


def test_a_state_saved_for_another_dictionary_is_refused_on_resume(native_standin, monkeypatch):
    d, _ = native_standin
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run(d, "crashed", "full", "--save-every", "2", steps=5)
    restore()
    other = dict(PINS, dictionary_sha256="a" * 64)
    other_proto = npr.NativeProtocol(codec_with(other), VALID, other)
    real = ta.build

    def swapped(config, device="cpu"):
        res = real(config, device)
        res.require_bundle().native = other_proto
        return res
    monkeypatch.setattr(ta, "build", swapped)
    codec = codec_with(other)
    write(d / "train.jsonl", records(codec, 8, "train"))
    write(d / "eval.jsonl", records(codec, 3, "eval"))
    with pytest.raises(SystemExit, match="belongs to a different run"):
        _run(d, "crashed", "full", "--save-every", "2", "--slice-receipt", str(write_receipt(d, codec=other)), steps=5)


def test_rows_of_another_dictionary_or_a_wrong_valid_vocabulary_are_refused_before_any_training(native_standin):
    d, _ = native_standin
    other = codec_with(dict(PINS, dictionary_sha256="b" * 64))
    write(d / "train.jsonl", records(other, 8, "train"))
    with pytest.raises(SystemExit, match="dictionary_sha256"):
        _run(d, "x", "full", steps=2)
    assert not (d / "x" / "model.safetensors").exists()
    (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records(codec_with(), 8, "train")))
    tampered = records(codec_with(), 3, "eval")
    tampered[0]["input_ids"][10] = 17 if tampered[0]["input_ids"][10] != 17 else 18
    write(d / "eval.jsonl", tampered)
    with pytest.raises(SystemExit, match="content_sha256"):
        _run(d, "y", "full", steps=2)


def test_legacy_rows_never_reach_a_native_bundle_and_native_rows_never_reach_a_legacy_one(native_standin, monkeypatch):
    d, codec = native_standin
    legacy = [{"id": f"train/{i}", "split": "train", "input_ids": [1, 2, 3, 4, 5, 6], "loss_mask": [0, 0, 0, 1, 1, 1]} for i in range(8)]
    write(d / "train.jsonl", legacy)
    with pytest.raises(SystemExit, match="not sft-record-v1"):
        _run(d, "a", "full", steps=2)
    write(d / "train.jsonl", records(codec, 8, "train"))
    real = ta.build

    def no_native(config, device="cpu"):
        res = real(config, device)
        res.require_bundle().native = None
        return res
    monkeypatch.setattr(ta, "build", no_native)
    with pytest.raises(SystemExit, match="no `native` block"):
        _run(d, "b", "full", steps=2)


def test_the_slice_receipt_binds_codec_length_profile_and_file_bytes(native_standin):
    d, _ = native_standin
    proto = npr.NativeProtocol(codec_with(), VALID, PINS)

    def receipt(**kw):
        files = {n: {"sha256": hashlib.sha256((d / n).read_bytes()).hexdigest(), "split": n.split(".")[0]} for n in ("train.jsonl", "eval.jsonl")}
        rec = {"route": "native", "codec": dict(PINS), "max_tokens": 512, "files": files, "firewall_record_sha256": "f" * 64, **kw}
        (d / "slice.json").write_text(json.dumps(rec))
        return d / "slice.json"
    got = sft_g5.check_receipt(receipt(), proto, 512, {"train": d / "train.jsonl", "eval": d / "eval.jsonl"})
    assert got["firewall_record_sha256"] == "f" * 64 and got["files"]["train"]["file"] == "train.jsonl"
    with pytest.raises(SystemExit, match="codec dictionary_sha256"):
        sft_g5.check_receipt(receipt(codec=dict(PINS, dictionary_sha256="c" * 64)), proto, 512, {})
    with pytest.raises(SystemExit, match="length profile"):
        sft_g5.check_receipt(receipt(max_tokens=2048), proto, 512, {})
    with pytest.raises(SystemExit, match="sha256"):
        sft_g5.check_receipt(receipt(files={"train.jsonl": {"sha256": "0" * 64}, "eval.jsonl": {"sha256": "0" * 64}}), proto, 512,
                             {"train": d / "train.jsonl"})
    with pytest.raises(SystemExit, match="route"):
        sft_g5.check_receipt(receipt(route="legacy-tokenizer"), proto, 512, {})
    rep = _run(d, "withreceipt", "full", "--slice-receipt", str(receipt()), steps=2)
    assert rep["consumer_receipt"]["max_tokens"] == 512 and rep["consumer_receipt"]["files"]["train"]["sha256"] == hashlib.sha256((d / "train.jsonl").read_bytes()).hexdigest()


def test_the_sft_loss_never_sees_the_padded_head_columns():
    from torch import nn

    class Lm(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(4, 12)
            self.head.bias.data[10:] = 50.0          # padded-only columns dominate the raw logits

        def hidden(self, ids, valid):
            return torch.ones(ids.shape[0], ids.shape[1], 4)

        def forward(self, ids, valid):
            return self.head(self.hidden(ids, valid))
    lm = Lm()
    ids = torch.tensor([[1, 2, 3]])
    raw = sft_g5.G5ForBench(lm)(ids).logits
    cut = sft_g5.G5ForBench(lm, valid_vocab=10)
    assert raw.shape[-1] == 12 and cut(ids).logits.shape[-1] == 10 and cut.lm_head(torch.ones(2, 4)).shape[-1] == 10
    assert cut.lm_head.weight is lm.head.weight                 # every other attribute is the head's own
    assert cut(ids).logits.argmax(-1).max() < 10 and raw.argmax(-1).min() >= 10


def test_a_tool_call_only_assistant_response_survives_collation_with_exact_targets(native_standin):
    d, codec = native_standin
    sys.path.insert(0, str(TEAM10 / "sft"))
    bench = sft_g5.bench
    rec = records(codec, 3, "train")[2]                       # the tool-call-only response
    turn = [t for t in rec["turns"] if t["train"]][-1]
    batch = bench.collate([{**rec, "id": rec["id"]}], 0)
    ids, mask = rec["input_ids"], rec["loss_mask"]
    assert batch.labels[0].tolist() == [ids[t + 1] if mask[t + 1] else bench.IGNORE for t in range(len(ids) - 1)]
    assert int((batch.labels != bench.IGNORE).sum()) == sum(mask[1:]) == turn["end"] - turn["body"]
    assert ids[turn["end"] - 1] == MK["<|im_end|>"] and all(mask[i] == 0 for i in range(turn["body"]))        # no header, no context


def test_native_rows_run_by_hand_need_the_slice_receipt(native_standin):
    d, _ = native_standin
    with pytest.raises(SystemExit, match="--slice-receipt"):
        _run(d, "noreceipt", "full", steps=2, receipt=False)
    assert not (d / "noreceipt" / "model.safetensors").exists()


def test_the_heldout_bpb_never_sees_the_padded_head_columns(native_standin, monkeypatch):
    d, _ = native_standin
    import types
    import week2.data as w2data
    import week2.evaluation as w2eval
    bundle = ta.build(None).require_bundle()
    assert bundle.native is not None and bundle.model.head(torch.ones(1, 1, bundle.spec["n_embd"])).shape[-1] == VOCAB > VALID
    rows = [([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [1, 1, 1, 1, 1]), ([7, 8, 9], [8, 9, 10], [1, 1, 1])]

    class Windows:
        pad_id = 0
        window_slices = [None, None]
        raw_bytes = 8
        windows = rows

        def __init__(self, *a, **kw):
            pass
    monkeypatch.setattr(w2data, "DocumentWindows", Windows)
    widths = []
    real = w2eval.token_nll
    monkeypatch.setattr(w2eval, "token_nll", lambda logits, targets: (widths.append(logits.shape[-1]), real(logits, targets))[1])
    cut = sft_g5.forgetting_bpb(bundle, d / "h.jsonl", None, "cpu", 64)
    assert widths and set(widths) == {VALID}
    widths.clear()
    legacy = types.SimpleNamespace(model=bundle.model, spec=bundle.spec, artifacts=bundle.artifacts)      # no native block: the head as it is
    sft_g5.forgetting_bpb(legacy, d / "h.jsonl", None, "cpu", 64)
    assert set(widths) == {VOCAB} and cut["val/bpb"] > 0
