"""AUDIT-V4 PT-009: the native SFT slice encodes accepted rows in batches (one encoder call per batch and form, not one per row), writes its files
as a stream, and both the slice and the G5 consumer declare a pilot size gate instead of silently taking a whole corpus into memory. A batched
slice is byte-identical to a row-by-row one."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
try:
    from test_sft_job_native import pack_rows, stub_codec, write_pack
except ImportError as exc:
    pytest.skip(f"fixtures not available: {exc}", allow_module_level=True)
import sft_g5  # noqa: E402
import sft_rows  # noqa: E402
import sft_slice_v1 as sl  # noqa: E402


def counted(codec):
    calls = []
    real = codec.splicer.encode_layouts

    def spy(items):
        calls.append(len(items))
        return real(items)
    codec.splicer.encode_layouts = spy
    return calls


def build(tmp_path, monkeypatch, n=96, batch=None, name="out"):
    codec = stub_codec()
    rows = pack_rows(n, codec, monkeypatch)
    write_pack(tmp_path / "pack.jsonl", rows)
    if batch is not None:
        monkeypatch.setattr(sl, "SLICE_BATCH_ROWS", batch)
    calls = counted(codec)
    summary = sl.build([tmp_path / "pack.jsonl"], None, None, 2048, tmp_path / name, 8, check_hashes=False, retok=sft_rows.NativeRetok(codec))
    return summary, calls


def test_a_96_row_two_arm_slice_makes_a_few_batched_encoder_calls_not_192(tmp_path, monkeypatch):
    summary, calls = build(tmp_path, monkeypatch)
    accepted = summary["train_rows"] + summary["dev_rows"] + summary["dev_rows_not_used"]
    assert accepted == 96
    assert sum(calls) >= 2 * accepted and len(calls) <= 2 * (-(-96 // sl.SLICE_BATCH_ROWS)) + 2     # a2 and a4 forms, batched
    assert max(calls) > 1


def test_a_batched_slice_is_byte_identical_to_a_row_by_row_one(tmp_path, monkeypatch):
    one, calls_one = build(tmp_path, monkeypatch, batch=1, name="one")
    many, calls_many = build(tmp_path, monkeypatch, batch=64, name="many")
    assert len(calls_one) > 3 * len(calls_many)
    assert one["files"] == many["files"] and one["stats"] == many["stats"] and one["train_buckets"] == many["train_buckets"]
    for name in ("a2_train.jsonl", "a4_train.jsonl", "dev.jsonl"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "many" / name).read_bytes()


def test_the_slice_refuses_more_accepted_rows_than_its_declared_pilot_size(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "MAX_SLICE_ROWS", 10)
    with pytest.raises(ValueError, match="pilot"):
        build(tmp_path, monkeypatch, n=40)


def test_the_consumer_reads_rows_as_a_stream_and_refuses_a_file_over_its_pilot_size(tmp_path, monkeypatch):
    codec = stub_codec()
    rows = pack_rows(12, codec, monkeypatch)
    out = []
    rt = sft_rows.NativeRetok(codec)
    for r in rows:
        row, _ = rt.row(r)
        out.append({k: v for k, v in row.items() if k not in ("prompt_len", "n_tokens", "n_trained")})
    path = tmp_path / "rows.jsonl"
    write_pack(path, out)
    import native_protocol as npr  # noqa: PLC0415
    proto = npr.NativeProtocol(codec, 2048, {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64})
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("whole-file read")) if self == path else real(self, *a, **k))
    assert len(sft_g5.read_rows(path, "train", proto)) == 12
    monkeypatch.setattr(sft_g5, "MAX_ROWS_PER_FILE", 5)
    with pytest.raises(SystemExit, match="pilot"):
        sft_g5.read_rows(path, "train", proto)
