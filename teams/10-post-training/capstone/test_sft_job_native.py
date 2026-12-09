"""The G5 SFT job on the native route (AUDIT-V2 residual of PT-001): sft_rows.NativeRetok, sft_slice_v1 with a codec, and the job's
arguments, pins and adapter config. The stub codec stands in for the encoder; test_real_encoder_slice (V5_DICT_DIR, V5_ENCODER) runs the
slice with the real final dictionary and encoder."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for p in (HERE, TEAM10 / "rl-loop", TEAM10 / "sft", TEAM10 / "chat-format"):
    sys.path.insert(0, str(p))
import convert as g10  # noqa: E402
g10.REVISIONS.update({g10.licence_row(s)["source"]: "1" * 40 for s in g10.ADAPTERS})
import native_route as nr  # noqa: E402
import sft_job_v1 as job  # noqa: E402
import sft_rows  # noqa: E402
import sft_slice_v1 as sl  # noqa: E402
from ocr2_fixtures import tiny_native_block  # noqa: E402
from splice_encode import LIVE_MARKERS  # noqa: E402

MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
SET = "sft-code-commitpackft"
ANSWER = "def add(a, b):\n    return a + b\n"
MSGS = [{"role": "user", "content": "Write add(a, b)."},
        {"role": "assistant", "content": "Here it is:\n```python\n" + ANSWER + "```", "reasoning_content": "Add the two numbers."}]


def stub_codec():
    def enc(texts):
        return [np.array([ord(c) for c in t], dtype=np.uint32) for t in texts]
    return g10._native().NativeCodec.from_encoder(enc, MK, provenance={"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64},
                                                  vocab_size=2048, decode_rows=lambda ids: bytes(int(i) for i in ids))


def pack_rows(n, codec, monkeypatch):
    adapter, *tail = g10.ADAPTERS[SET]
    monkeypatch.setitem(g10.ADAPTERS, SET, (lambda row: [dict(m) for m in MSGS], *tail))
    rows = [{"commit": f"c{i}", "instruction": f"Write add{i}.", "response": ANSWER} for i in range(n)]
    lines, _ = g10.convert(SET, rows, None, None, codec=codec, max_len=400, no_heldout_registry=True)
    return [json.loads(x) for x in lines]


def test_native_retok_makes_a_valid_record_with_the_g5_fields(monkeypatch):
    codec = stub_codec()
    (r,) = pack_rows(1, codec, monkeypatch)
    row, why = sft_rows.NativeRetok(codec).row(r)
    assert why == "ok" and row["input_ids"] == r["input_ids"] and row["loss_mask"] == r["loss_mask"]
    assert row["n_tokens"] == len(r["input_ids"]) and row["n_trained"] == sum(r["loss_mask"]) and row["prompt_len"] == r["loss_mask"].index(1)
    g10._native().validate_record(row, expect_codec=codec.expectation())
    assert row["schema"] == "sft-record-v1" and row["provenance"]["codec"] == codec.provenance


def test_native_retok_names_each_refusal(monkeypatch):
    codec = stub_codec()
    (r,) = pack_rows(1, codec, monkeypatch)
    rt = sft_rows.NativeRetok(codec)
    assert rt.row({**r, "train_spans": []})[1] == "empty_mask"
    assert rt.row({**r, "train_spans": [[1, 2]]})[1] in ("span_not_on_boundary", "invalid_record")
    bad = stub_codec()
    bad.splicer.decode_rows = lambda ids: b"x"
    assert sft_rows.NativeRetok(bad).row(r)[1] == "no_exact_roundtrip"


def write_pack(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_slice_on_the_native_route_gives_valid_a2_a4_records_and_names_the_route(tmp_path, monkeypatch):
    codec = stub_codec()
    rows = pack_rows(40, codec, monkeypatch)
    write_pack(tmp_path / "pack.jsonl", rows)
    summary = sl.build([tmp_path / "pack.jsonl"], None, None, 2048, tmp_path / "out", 8, check_hashes=False, retok=sft_rows.NativeRetok(codec))
    assert summary["route"] == "native" and summary["codec"] == {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}
    assert summary["train_rows"] + summary["dev_rows"] + summary["dev_rows_not_used"] == 40 - summary["stats"].get("retok_mismatch", 0)
    nc = g10._native()
    a2 = [json.loads(x) for x in (tmp_path / "out" / "a2_train.jsonl").read_text().splitlines()]
    a4 = [json.loads(x) for x in (tmp_path / "out" / "a4_train.jsonl").read_text().splitlines()]
    assert a2 and len(a2) == len(a4)
    for r in a2 + a4:
        nc.validate_record(r, expect_codec=codec.expectation())
        assert r["split"] == "train"
    assert all(len(x["input_ids"]) < len(y["input_ids"]) for x, y in zip(a4, a2))        # the reasoning block is gone from A4


def test_a_legacy_slice_says_so(tmp_path):
    assert sl.route_fields(None) == {"route": "legacy-tokenizer"}


# ---- the job

def job_args(tmp_path, *extra, origin="g10_rehearsal"):
    return job.parse_args(["--g5-root", str(tmp_path), "--run-folder", str(tmp_path), "--tokenizer", str(tmp_path / "t.json"),
                           "--byte-table", str(tmp_path / "b.npz"), "--heldout", str(tmp_path / "h.jsonl"), "--packs", str(tmp_path / "p.jsonl"),
                           "--eval-batch-tokens", "256", "--origin", origin, "--out", str(tmp_path / "out"), *extra])


def native_flags(b):
    return ["--native-dictionary-dir", b["dictionary_dir"], "--native-encoder", b["encoder"], "--native-dictionary-sha", b["dictionary_sha256"],
            "--native-encoder-sha", b["encoder_sha256"]]


def test_the_job_takes_all_four_native_flags_or_none(tmp_path):
    b = tiny_native_block(tmp_path)
    assert job.native_block(job_args(tmp_path)) is None
    a = job_args(tmp_path, *native_flags(b))
    assert job.native_block(a)["dictionary_sha256"] == b["dictionary_sha256"]
    with pytest.raises(SystemExit):
        job_args(tmp_path, "--native-encoder", b["encoder"])


def test_a_g5_delivery_on_the_legacy_route_is_warned_and_native_is_accepted(tmp_path, capsys):
    b = tiny_native_block(tmp_path)
    probe = tmp_path / "probe.json"
    probe.write_text("{}")
    job_args(tmp_path, "--probe-file", str(probe), origin="g5_delivery")
    assert "legacy tokenizer route" in capsys.readouterr().err
    job_args(tmp_path, "--probe-file", str(probe), *native_flags(b), origin="g5_delivery")
    assert "legacy tokenizer route" not in capsys.readouterr().err


def test_native_pins_refuse_a_missing_encoder_and_a_head_too_narrow_for_the_dictionary(tmp_path):
    b = tiny_native_block(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"config": {"model": {"block_size": 2048, "vocab_size": 131072}}}))
    a = job_args(tmp_path, *native_flags(b))
    a.run_folder = run
    with pytest.raises(ValueError, match="head"):
        job.check_native_pins(a)                                    # 131072 columns cannot hold ids up to 1,287,966
    (run / "manifest.json").write_text(json.dumps({"config": {"model": {"block_size": 2048, "vocab_size": 1288064}}}))
    pins = job.check_native_pins(a)
    assert pins["valid_vocab_size"] == 1287967 and pins["head_width"] == 1288064
    Path(b["encoder"]).unlink()
    with pytest.raises(ValueError, match="encoder .* not found"):
        job.check_native_pins(a)


def test_the_adapter_config_carries_the_native_block(tmp_path):
    b = tiny_native_block(tmp_path)
    a = job_args(tmp_path, *native_flags(b))
    block = job.adapter_native_block(a)
    assert block == {"dictionary_dir": b["dictionary_dir"], "encoder": b["encoder"], "dictionary_sha256": b["dictionary_sha256"],
                     "encoder_sha256": b["encoder_sha256"], "valid_vocab_size": 1287967}
    assert job.adapter_native_block(job_args(tmp_path)) is None


@pytest.mark.parametrize("matching_pin", [True, False])
def test_native_job_verifies_and_writes_the_plain_table_config(tmp_path, monkeypatch, matching_pin):
    import yaml
    from tokenizers import Tokenizer, models
    from team5_adapter import RUN_FOLDER_SOURCE_FILES

    block = tiny_native_block(tmp_path)
    from tokenize_stage import manifest_digest

    manifest_path = Path(block["dictionary_dir"]) / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(vocab_size=4, eos_token_id=2)
    block["dictionary_sha256"] = manifest["dictionary_sha256"] = manifest_digest(manifest)
    manifest_path.write_text(json.dumps(manifest))

    labels = ["<|begin_of_text|>", "<|pad|>", "<|endoftext|>"]
    tokenizer = Tokenizer(models.BPE({text: n for n, text in enumerate(labels)}, []))
    tokenizer.add_special_tokens(labels)
    tok = tmp_path / "t.json"
    tokenizer.save(str(tok))
    table = tmp_path / "plain"
    table.mkdir()
    raw = [text.encode() for text in labels] + [labels[0].encode()]
    lengths = np.array([len(row) for row in raw], dtype=np.uint8)
    offsets = np.array([0, *np.cumsum(lengths)], dtype="<u4")
    for name, data in {
        "byte_table_lengths.u8": lengths.tobytes(),
        "byte_table_bytes.bin": b"".join(raw),
        "byte_table_offsets.u32": offsets.tobytes(),
    }.items():
        (table / name).write_bytes(data)
    duplicates = table / "duplicate_rows.tsv"
    duplicates.write_text("id\tfirst_id_with_same_bytes\n3\t0\n")
    padded = np.zeros((len(raw), 32), dtype=np.uint8)
    for i, row in enumerate(raw):
        padded[i, :len(row)] = np.frombuffer(row, dtype=np.uint8)
    expected = hashlib.sha256(b"ke2-table-v2|raw|32|" + padded.tobytes() + lengths.astype(np.int16).tobytes()).hexdigest()

    repo = HERE.parents[2]
    sources = {name: job.probe.sha256_file(repo / "teams/05-architecture" / rel) for name, rel in RUN_FOLDER_SOURCE_FILES.items()}
    (tmp_path / "manifest.json").write_text(json.dumps({
        "config": {"model": {"block_size": 2048, "vocab_size": 8}},
        "artifacts": {"tokenizer_sha256": job.probe.sha256_file(tok),
                      "table_content_sha256": expected if matching_pin else "0" * 64},
        "sources": sources,
    }))
    (tmp_path / "checkpoint.pt").write_bytes(b"test checkpoint")
    (tmp_path / "p.jsonl").touch()
    out = tmp_path / "out"
    out.mkdir()

    def stop_after_pins(_block):
        raise RuntimeError("fixture stops before encoding and training")

    monkeypatch.setattr(nr, "open_codec", stop_after_pins)
    a = job_args(tmp_path, *native_flags(block), "--g5-root", str(repo), "--byte-table", str(table),
                 "--duplicate-rows", str(duplicates), "--pos-dim", "32", "--no-git")
    assert job.run(a, out) == 1
    report = json.loads((out / "pins.json").read_text())
    adapter = out / "adapter.yaml"
    if matching_pin:
        assert report["ok"] and report["checks"]["table_content_sha256"]["match"] is True
        cfg = yaml.safe_load(adapter.read_text())
        assert cfg["ke2"]["table"] == str(table)
        assert cfg["ke2"]["duplicate_rows"] == str(duplicates)
        assert cfg["ke2"]["pos_dim"] == 32
        assert cfg["ke2"]["table_content_sha256"] == expected
        assert cfg["native"]["valid_vocab_size"] == cfg["ke2"]["vocab_size"] == len(raw)
        assert json.loads((out / "summary.json").read_text())["failed_steps"] == ["inputs"]
    else:
        assert not report["ok"] and "table_content_sha256" in report["error"]
        assert not adapter.exists()


def test_real_encoder_slice(tmp_path):
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc or not os.path.exists(enc):
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    manifest = json.loads((Path(d) / "MANIFEST.json").read_text())
    block = {"dictionary_dir": d, "encoder": enc, "dictionary_sha256": manifest["dictionary_sha256"],
             "encoder_sha256": hashlib.sha256(Path(enc).read_bytes()).hexdigest()}
    codec = nr.open_codec(block)
    adapter, *tail = g10.ADAPTERS[SET]
    g10.ADAPTERS[SET] = (lambda row: [{"role": "user", "content": row["instruction"]},
                                      {"role": "assistant", "content": "यह रहा:\n```python\n" + ANSWER + "```", "reasoning_content": "जोड़ो।"}], *tail)
    try:
        rows = [{"commit": f"c{i}", "instruction": f"add{i} लिखो।", "response": ANSWER} for i in range(60)]
        lines, _ = g10.convert(SET, rows, None, None, codec=codec, max_len=400, no_heldout_registry=True)
    finally:
        g10.ADAPTERS[SET] = (adapter, *tail)
    write_pack(tmp_path / "pack.jsonl", [json.loads(x) for x in lines])
    summary = sl.build([tmp_path / "pack.jsonl"], None, None, 2048, tmp_path / "out", 8, check_hashes=False, retok=sft_rows.NativeRetok(codec))
    assert summary["route"] == "native" and summary["train_rows"] > 0 and not summary["stats"].get("retok_mismatch")
    nc = g10._native()
    for name in ("a2_train.jsonl", "a4_train.jsonl", "dev.jsonl"):
        for line in (tmp_path / "out" / name).read_text().splitlines():
            nc.validate_record(json.loads(line), expect_codec={"dictionary_sha256": block["dictionary_sha256"], "encoder_sha256": block["encoder_sha256"]})
