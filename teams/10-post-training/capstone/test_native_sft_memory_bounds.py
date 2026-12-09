"""V5-PT-004: native SFT preparation and consumption are bounded by bytes and tokens as well as rows, and no corpus file is read through
Path.read_text or Path.read_bytes. The receipt writer, the receipt check and the resume key hash by streaming; their outputs are the same
digests as before. A source over the pilot envelope is refused before the model is built, naming the shard route it needs.

The caps come from a CPU canary: 2,000 records of 4,096 tokens retained about 52 bytes per token in the consumer's row list and took about 11
bytes per token on disk, so 40 million retained tokens is about 2 GiB and a 512 MiB file is about 47 million tokens."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
try:
    from test_native_sft_consumer import generic  # noqa: F401  (fixture)
    from test_sft_g5_native import PINS, _run, native_standin, write, write_receipt  # noqa: F401  (fixtures)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import sft_g5  # noqa: E402
import sft_slice_v1  # noqa: E402


@pytest.fixture
def no_whole_file_reads(monkeypatch):
    """Any Path.read_text or Path.read_bytes on a corpus (.jsonl) file fails the test; receipts and other small files are exempt."""
    real_text, real_bytes = Path.read_text, Path.read_bytes
    hits = []

    def text(self, *a, **kw):
        if self.suffix == ".jsonl":
            hits.append(("read_text", self.name))
            raise AssertionError(f"whole-file read_text of {self.name}")
        return real_text(self, *a, **kw)

    def raw(self, *a, **kw):
        if self.suffix == ".jsonl":
            hits.append(("read_bytes", self.name))
            raise AssertionError(f"whole-file read_bytes of {self.name}")
        return real_bytes(self, *a, **kw)
    monkeypatch.setattr(Path, "read_text", text)
    monkeypatch.setattr(Path, "read_bytes", raw)
    return hits


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_the_receipt_writer_streams_and_keeps_the_same_digests(generic, no_whole_file_reads):
    d, codec, proto = generic
    rec = sft_slice_v1.write_native_receipt({"train": d / "train.jsonl", "eval": d / "eval.jsonl"}, dict(PINS), 512, d / "slice.json")
    for name in ("train.jsonl", "eval.jsonl"):
        e = rec["files"][name]
        assert e["sha256"] == sha(d / name) and e["bytes"] == (d / name).stat().st_size
        assert e["rows"] == sum(1 for line in open(d / name) if line.strip())
    assert no_whole_file_reads == []


def test_the_receipt_check_and_the_consumer_hash_by_streaming(generic, no_whole_file_reads):
    d, codec, proto = generic
    sft_slice_v1.write_native_receipt({"train": d / "train.jsonl", "eval": d / "eval.jsonl"}, dict(PINS), 512, d / "slice.json")
    got = sft_g5.check_receipt(d / "slice.json", proto, 512, {"train": d / "train.jsonl", "eval": d / "eval.jsonl"})
    assert got["files"]["train"]["sha256"] == sha(d / "train.jsonl") and got["files"]["eval"]["sha256"] == sha(d / "eval.jsonl")
    assert no_whole_file_reads == []


def test_the_resume_key_hashes_every_corpus_file_by_streaming_and_is_unchanged(generic, no_whole_file_reads):
    d, codec, proto = generic
    (d / "heldout.txt").write_text("held out text")
    args = argparse.Namespace(train=d / "train.jsonl", eval=d / "eval.jsonl", heldout=d / "heldout.txt", heldout_sources=None, seed=1)
    import team5_adapter as ta  # noqa: PLC0415
    lm = ta.build(None).require_bundle().model
    key = json.loads(sft_g5.resume_key(args, {"n": 1}, lm, proto, {"r": 1}))
    assert key["train_sha256"] == sha(d / "train.jsonl") and key["eval_sha256"] == sha(d / "eval.jsonl")
    assert key["heldout_sha256"] == sha(d / "heldout.txt") and key["heldout_sources_sha256"] is None
    assert no_whole_file_reads == []


def test_the_consumer_reads_rows_without_a_whole_file_read(generic, no_whole_file_reads):
    d, codec, proto = generic
    assert len(sft_g5.read_rows(d / "train.jsonl", "train", proto)) == 10
    assert sft_g5.preflight_rows(d / "train.jsonl", "train")
    assert no_whole_file_reads == []


# ---------------------------------------------------------------------------------------------------- limits before the model
def refuses_before_the_model(d, monkeypatch, match):
    import team5_adapter as ta  # noqa: PLC0415
    built = []
    real = ta.build
    monkeypatch.setattr(ta, "build", lambda *a, **kw: built.append(1) or real(*a, **kw))
    with pytest.raises(SystemExit, match=match):
        _run(d, "limit", "full", "--slice-receipt", str(write_receipt(d)), receipt=False, steps=1)
    assert built == []


def test_a_file_over_the_byte_limit_is_refused_before_the_model_is_built(generic, monkeypatch):
    d, codec, proto = generic
    monkeypatch.setattr(sft_g5, "MAX_FILE_BYTES", (d / "train.jsonl").stat().st_size - 1)
    refuses_before_the_model(d, monkeypatch, "bytes")


def test_a_record_over_the_record_byte_limit_is_refused_before_the_model_is_built(generic, monkeypatch):
    d, codec, proto = generic
    longest = max(len(line) for line in open(d / "train.jsonl", "rb"))
    monkeypatch.setattr(sft_g5, "MAX_RECORD_BYTES", longest - 1)
    refuses_before_the_model(d, monkeypatch, "record")


def test_more_retained_tokens_than_the_limit_are_refused_before_the_model_is_built_across_both_files(generic, monkeypatch):
    d, codec, proto = generic
    total = sum(len(json.loads(x)["input_ids"]) for f in ("train.jsonl", "eval.jsonl") for x in open(d / f))
    monkeypatch.setattr(sft_g5, "MAX_RETAINED_TOKENS", total - 1)
    refuses_before_the_model(d, monkeypatch, "tokens")


def test_the_refusal_names_the_shard_route_a_larger_source_needs(generic, monkeypatch):
    d, codec, proto = generic
    monkeypatch.setattr(sft_g5, "MAX_FILE_BYTES", 10)
    with pytest.raises(SystemExit, match="shard"):
        sft_g5.preflight_rows(d / "train.jsonl", "train")


def test_the_receipt_writer_refuses_the_same_limits(generic, monkeypatch):
    d, codec, proto = generic
    files = {"train": d / "train.jsonl"}
    monkeypatch.setattr(sft_slice_v1, "MAX_FILE_BYTES", 10)
    with pytest.raises(ValueError, match="bytes"):
        sft_slice_v1.write_native_receipt(files, dict(PINS), 512, d / "slice.json")
    monkeypatch.setattr(sft_slice_v1, "MAX_FILE_BYTES", 1 << 30)
    monkeypatch.setattr(sft_slice_v1, "MAX_RECORD_BYTES", 10)
    with pytest.raises(ValueError, match="record"):
        sft_slice_v1.write_native_receipt(files, dict(PINS), 512, d / "slice.json")
    monkeypatch.setattr(sft_slice_v1, "MAX_RECORD_BYTES", 1 << 22)
    monkeypatch.setattr(sft_slice_v1, "MAX_RETAINED_TOKENS", 5)
    with pytest.raises(ValueError, match="tokens"):
        sft_slice_v1.write_native_receipt(files, dict(PINS), 512, d / "slice.json")


def test_the_limits_are_the_measured_pilot_envelope():
    assert sft_g5.MAX_RETAINED_TOKENS == sft_slice_v1.MAX_RETAINED_TOKENS == 40_000_000
    assert sft_g5.MAX_FILE_BYTES == sft_slice_v1.MAX_FILE_BYTES == 512 * 2**20
    assert sft_g5.MAX_RECORD_BYTES == sft_slice_v1.MAX_RECORD_BYTES == 4 * 2**20


# ---------------------------------------------------------------------------------------------------- the OCR2 slice route
def test_the_ocr2_slice_refuses_more_retained_tokens_or_a_larger_pack_than_its_limits(tmp_path, monkeypatch):
    from test_sft_job_native import pack_rows, stub_codec, write_pack  # noqa: PLC0415
    import sft_rows  # noqa: PLC0415
    codec = stub_codec()
    write_pack(tmp_path / "pack.jsonl", pack_rows(40, codec, monkeypatch))

    def build():
        return sft_slice_v1.build([tmp_path / "pack.jsonl"], None, None, 2048, tmp_path / "out", 8, check_hashes=False, retok=sft_rows.NativeRetok(codec))
    monkeypatch.setattr(sft_slice_v1, "MAX_RETAINED_TOKENS", 50)
    with pytest.raises(ValueError, match="retained tokens.*shard"):
        build()
    monkeypatch.setattr(sft_slice_v1, "MAX_RETAINED_TOKENS", 40_000_000)
    monkeypatch.setattr(sft_slice_v1, "MAX_FILE_BYTES", 10)
    with pytest.raises(ValueError, match="bytes.*shard"):
        build()
