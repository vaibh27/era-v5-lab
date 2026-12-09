"""V6-PT-001: a generic native SFT receipt binds each file to the role it was prepared for, and the consumer enforces it before the model is built.

Swapping the --train and --eval arguments under an unchanged receipt used to be admitted: the evaluation population trained the model and the
training population was the evaluation. The writer records role, file name and content hash together; the consumer refuses a swapped assignment,
one artifact (same path, or the same bytes under two names) in both roles, ambiguous basenames and a row whose own split contradicts the role,
and the validated role bindings are part of the resume identity."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
try:
    from test_native_sft_consumer import generic  # noqa: F401  (fixture)
    from test_sft_g5_native import PINS, native_standin, write, write_receipt  # noqa: F401  (fixtures)
    from test_sft_g5_resume import _argv, deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import sft_g5  # noqa: E402
import sft_slice_v1  # noqa: E402


def receipt_for(d, **files):
    files = files or {"train": d / "train.jsonl", "eval": d / "eval.jsonl"}
    return sft_slice_v1.write_native_receipt(files, dict(PINS), 512, d / "slice.json") and d / "slice.json"


def run(d, receipt, swap=False, out="o"):
    argv = _argv(d, out, "full", "--slice-receipt", str(receipt), steps=1)
    if swap:
        argv[argv.index("--train") + 1], argv[argv.index("--eval") + 1] = str(d / "eval.jsonl"), str(d / "train.jsonl")
    return sft_g5.run(sft_g5.parse_args(argv))


def no_model(monkeypatch):
    import team5_adapter as ta  # noqa: PLC0415
    built = []
    real = ta.build
    monkeypatch.setattr(ta, "build", lambda *a, **kw: built.append(1) or real(*a, **kw))
    return built


def test_the_writer_records_each_files_role_and_the_role_to_file_map(generic):
    d, codec, proto = generic
    rec = json.loads(receipt_for(d).read_text())
    assert rec["files"]["train.jsonl"]["split"] == "train" and rec["files"]["eval.jsonl"]["split"] == "eval"
    assert rec["roles"] == {"train": "train.jsonl", "eval": "eval.jsonl"}


def test_the_correct_assignment_trains(generic):
    d, codec, proto = generic
    assert run(d, receipt_for(d))


def test_a_swapped_assignment_under_an_unchanged_receipt_is_refused_before_the_model_is_built(generic, monkeypatch):
    d, codec, proto = generic
    r = receipt_for(d)
    built = no_model(monkeypatch)
    with pytest.raises(SystemExit, match="role|eval.*train|bound"):
        run(d, r, swap=True)
    assert built == []
    with pytest.raises(SystemExit, match="role"):
        sft_g5.check_receipt(r, proto, 512, {"train": d / "eval.jsonl", "eval": d / "train.jsonl"})


def test_the_same_file_in_both_roles_is_refused(generic, monkeypatch):
    d, codec, proto = generic
    r = receipt_for(d)
    built = no_model(monkeypatch)
    argv = _argv(d, "o", "full", "--slice-receipt", str(r), steps=1)
    argv[argv.index("--eval") + 1] = str(d / "train.jsonl")
    with pytest.raises(SystemExit, match="both roles|same file"):
        sft_g5.run(sft_g5.parse_args(argv))
    assert built == []


def test_the_same_bytes_under_two_names_in_both_roles_is_refused(generic):
    d, codec, proto = generic
    shutil.copy(d / "train.jsonl", d / "copy.jsonl")
    with pytest.raises(ValueError, match="same content|both roles"):
        sft_slice_v1.write_native_receipt({"train": d / "train.jsonl", "eval": d / "copy.jsonl"}, dict(PINS), 512, d / "slice.json")
    r = receipt_for(d)
    rec = json.loads(r.read_text())
    rec["files"]["copy.jsonl"] = {**rec["files"]["train.jsonl"], "split": "eval"}          # a hand-edited receipt that names the copy as the eval role
    rec["roles"]["eval"] = "copy.jsonl"
    r.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="same content|both roles"):
        sft_g5.check_receipt(r, proto, 512, {"train": d / "train.jsonl", "eval": d / "copy.jsonl"})


def test_ambiguous_basenames_are_refused_by_the_writer_and_the_consumer(generic):
    d, codec, proto = generic
    (d / "other").mkdir()
    shutil.copy(d / "eval.jsonl", d / "other" / "train.jsonl")
    with pytest.raises(ValueError, match="basename"):
        sft_slice_v1.write_native_receipt({"train": d / "train.jsonl", "eval": d / "other" / "train.jsonl"}, dict(PINS), 512, d / "slice.json")
    r = receipt_for(d)
    with pytest.raises(SystemExit, match="basename"):
        sft_g5.check_receipt(r, proto, 512, {"train": d / "train.jsonl", "eval": d / "other" / "train.jsonl"})


def test_a_native_files_receipt_without_role_bindings_is_refused(generic, monkeypatch):
    d, codec, proto = generic
    r = receipt_for(d)
    rec = json.loads(r.read_text())
    for e in rec["files"].values():
        del e["split"]
    del rec["roles"]
    r.write_text(json.dumps(rec))
    built = no_model(monkeypatch)
    with pytest.raises(SystemExit, match="role"):
        run(d, r)
    assert built == []


def test_a_receipt_that_binds_a_role_the_consumer_does_not_know_is_refused(generic):
    d, codec, proto = generic
    r = receipt_for(d)
    rec = json.loads(r.read_text())
    rec["files"]["train.jsonl"]["split"] = "dev"
    r.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="role"):
        sft_g5.check_receipt(r, proto, 512, {"train": d / "train.jsonl", "eval": d / "eval.jsonl"})


def test_a_row_whose_own_split_contradicts_its_role_is_refused_before_the_model_is_built(generic, monkeypatch):
    d, codec, proto = generic
    raw = [json.loads(x) for x in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    for x in raw:
        x["split"] = "eval"
    write(d / "train.jsonl", raw)
    r = receipt_for(d)
    built = no_model(monkeypatch)
    with pytest.raises(SystemExit, match="split"):
        run(d, r)
    assert built == []


def test_a_legacy_receipt_without_a_file_role_is_usable_only_when_every_row_names_its_split(generic, monkeypatch):
    d, codec, proto = generic
    def unbound():                                                                            # route, codec, length profile and hashes; no role bindings
        r = write_receipt(d)
        rec = json.loads(r.read_text())
        for e in rec["files"].values():
            del e["split"]
        r.write_text(json.dumps(rec))
        return r
    r = unbound()
    built = no_model(monkeypatch)
    with pytest.raises(SystemExit, match="split|role"):                                           # the rows carry no split of their own
        run(d, r)
    assert built == []
    for name, role in (("train.jsonl", "train"), ("eval.jsonl", "eval")):
        raw = [json.loads(x) for x in (d / name).read_text(encoding="utf-8").splitlines()]
        for x in raw:
            x["split"] = role
        write(d / name, raw)
    assert run(d, unbound())


def test_the_ocr2_writer_records_the_role_of_each_file(tmp_path, monkeypatch):
    from test_sft_job_native import pack_rows, stub_codec, write_pack  # noqa: PLC0415
    import sft_rows  # noqa: PLC0415
    codec = stub_codec()
    write_pack(tmp_path / "pack.jsonl", pack_rows(40, codec, monkeypatch))
    s = sft_slice_v1.build([tmp_path / "pack.jsonl"], None, None, 2048, tmp_path / "out", 8, check_hashes=False, retok=sft_rows.NativeRetok(codec))
    assert {n: e["split"] for n, e in s["files"].items()} == {"a2_train.jsonl": "train", "a4_train.jsonl": "train", "dev.jsonl": "eval"}


def test_the_resume_identity_records_the_validated_role_bindings(generic):
    d, codec, proto = generic
    r = receipt_for(d)
    got = sft_g5.check_receipt(r, proto, 512, {"train": d / "train.jsonl", "eval": d / "eval.jsonl"})
    assert got["roles"] == {"train": "train.jsonl", "eval": "eval.jsonl"}
    assert got["files"]["train"]["role"] == "train" and got["files"]["eval"]["role"] == "eval"
    import team5_adapter as ta  # noqa: PLC0415
    lm = ta.build(None).require_bundle().model
    args = argparse.Namespace(train=d / "train.jsonl", eval=d / "eval.jsonl", heldout=None, heldout_sources=None, seed=1)
    key = json.loads(sft_g5.resume_key(args, {"n": 1}, lm, proto, got))
    assert key["receipt"]["roles"] == {"train": "train.jsonl", "eval": "eval.jsonl"}
    other = {**got, "roles": {"train": "eval.jsonl", "eval": "train.jsonl"}}
    assert sft_g5.resume_key(args, {"n": 1}, lm, proto, other) != sft_g5.resume_key(args, {"n": 1}, lm, proto, got)
