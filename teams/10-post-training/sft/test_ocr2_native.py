"""The OCR2 run on the native route (AUDIT-V2 residual of PT-001): config, refusals, the convert command, the admission row check.
No encoder starts here (the manifest's encoder is a file of bytes); the real-encoder run is test_real_encoder_run (V5_DICT_DIR, V5_ENCODER)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as g10  # noqa: E402
g10.REVISIONS.update({g10.licence_row(s)["source"]: "1" * 40 for s in g10.ADAPTERS})
import native_route as nr  # noqa: E402
import pack_admission as pack  # noqa: E402
import run_ocr2  # noqa: E402
from ocr2_fixtures import World, ocr_row, toy_fingerprints, toy_tokenizer, tiny_native_block, SET_ID  # noqa: E402

SHARD = [ocr_row(3, "taco", "train", "3"), ocr_row(5, "taco", "train", "4")]


def world(tmp_path, native=True, tokenizer=False, shards=None):
    kit = {"toy": toy_fingerprints(tmp_path / "fp")}
    if native:
        kit["native"] = tiny_native_block(tmp_path)
    if tokenizer:
        kit["tokenizer"] = (tmp_path / "tokenizer.json", toy_tokenizer(tmp_path / "tokenizer.json"))
    return World(tmp_path / "w", shards or {0: SHARD}, n_shards=1, **kit)


def cfg_of(w, out, mode="diagnostic"):
    return run_ocr2.load_config(w.manifest_path, w.policy_path, out, mode)


def test_a_native_manifest_gives_a_native_config_named_and_pinned(tmp_path):
    w = world(tmp_path)
    cfg = cfg_of(w, tmp_path / "run")
    assert cfg["route"] == "native" and cfg["tuple"]["route"] == "native"
    assert cfg["tuple"]["dictionary_sha256"] == w.native["dictionary_sha256"] and cfg["tuple"]["encoder_sha256"] == w.native["encoder_sha256"]
    assert cfg["run_id"] == f"diagnostic-nat{w.native['dictionary_sha256'][:8]}-{cfg['config_sha256'][:12]}"
    assert "tokenizer_sha256" not in cfg["tuple"]


def test_the_legacy_route_stays_separate_and_marked(tmp_path):
    w = world(tmp_path, native=False, tokenizer=True)
    cfg = cfg_of(w, tmp_path / "run")
    assert cfg["route"] == "legacy-tokenizer" and cfg["run_id"].startswith("diagnostic-tok")


def test_both_routes_or_neither_are_refused(tmp_path):
    w = world(tmp_path, native=True, tokenizer=True)
    with pytest.raises(run_ocr2.RunError, match="both"):
        cfg_of(w, tmp_path / "run")
    w = world(tmp_path / "n", native=False)
    with pytest.raises(run_ocr2.RunError, match="conversion.native"):
        cfg_of(w, tmp_path / "run")


def test_the_native_route_refuses_without_the_encoder_and_never_falls_back(tmp_path):
    w = world(tmp_path, native=True, tokenizer=True)
    manifest = w.manifest()
    manifest["conversion"].pop("tokenizer")
    Path(w.native["encoder"]).unlink()
    w.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(run_ocr2.RunError, match="encoder .* not found"):
        cfg_of(w, tmp_path / "run")


def test_a_changed_encoder_or_dictionary_table_is_refused(tmp_path):
    w = world(tmp_path)
    Path(w.native["encoder"]).write_bytes(b"another encoder")
    with pytest.raises(run_ocr2.RunError, match="not the pinned encoder"):
        cfg_of(w, tmp_path / "run")
    w = world(tmp_path / "b")
    (Path(w.native["dictionary_dir"]) / "tables" / "inv.u32").write_bytes(b"\x02\x00\x00\x00" * 16)
    with pytest.raises(run_ocr2.RunError, match="not the pinned dictionary"):
        cfg_of(w, tmp_path / "run")


def test_a_real_admission_run_refuses_a_native_pair_the_policy_does_not_approve(tmp_path):
    w = world(tmp_path)
    manifest = w.manifest()
    manifest.pop("test_fixture")
    manifest["screening"].pop("fingerprints_test_only")
    w.manifest_path.write_text(json.dumps(manifest))
    w.policy["pack"]["approved_fingerprint_set_sha256"] = [w.toy_sha]
    w.policy["pack"]["approved_native_codec"] = [{"dictionary_sha256": "e" * 64, "encoder_sha256": "f" * 64}]
    w.policy_path.write_text(json.dumps(w.policy))
    with pytest.raises(run_ocr2.RunError, match="not a native codec the policy approves"):
        cfg_of(w, tmp_path / "run", "admission")


def test_the_convert_command_is_native_or_legacy_never_mixed(tmp_path):
    w = world(tmp_path)
    cmd = [str(x) for x in run_ocr2.convert_command(cfg_of(w, tmp_path / "r"), "joined.jsonl", 0, "pins.json", "out.jsonl")]
    assert "--dictionary-dir" in cmd and "--encoder" in cmd and "--expect-dictionary-sha" in cmd and "--tokenizer" not in cmd
    assert "--no-heldout-registry" in cmd and "--no-length-gate" in cmd
    w2 = world(tmp_path / "l", native=False, tokenizer=True)
    cmd = [str(x) for x in run_ocr2.convert_command(cfg_of(w2, tmp_path / "r2"), "joined.jsonl", 0, "pins.json", "out.jsonl")]
    assert "--tokenizer" in cmd and "--dictionary-dir" not in cmd and "--encoder" not in cmd


# ---- the admission row check recomputes a persisted record with the codec

def stub_rows():
    import numpy as np

    def enc(texts):
        return [np.array([5 + ord(c) % 90 for c in t], dtype=np.uint32) for t in texts]
    sys.path.insert(0, str(HERE.parent / "chat-format"))
    from splice_encode import LIVE_MARKERS
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
    codec = g10._native().NativeCodec.from_encoder(enc, mk, provenance={"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}, vocab_size=2048)
    rows = [{"id": "x", "instruction": "Write add(a, b).", "response": "def add(a, b):\n    return a + b\n", "commit": "c"}]
    lines, _ = g10.convert("sft-code-commitpackft", rows, None, None, codec=codec, max_len=400, no_heldout_registry=True)
    return codec, json.loads(lines[0])


def test_recheck_row_accepts_the_codec_record_and_names_each_tamper():
    codec, row = stub_rows()
    assert nr.recheck_row(row, codec) is None
    assert nr.recheck_row({k: v for k, v in row.items() if k != "schema"}, codec) == "not_a_record"
    assert nr.recheck_row({**row, "input_ids": row["input_ids"][:-1], "loss_mask": row["loss_mask"][:-1]}, codec) == "invalid_record"
    swapped = list(row["input_ids"])
    swapped[12] = 17 if swapped[12] != 17 else 18
    assert nr.recheck_row({**row, "input_ids": swapped}, codec) == "invalid_record"      # the content hash catches a swapped id
    sealed = codec.seal({**row, "input_ids": swapped})                                    # re-sealed: only a re-encode can catch it
    assert nr.recheck_row(sealed, codec) == "mask_mismatch"


def test_pack_row_outcome_on_the_native_route(tmp_path):
    codec, row = stub_rows()
    ent = {"ocr_id": row["source_id"], "source_row_key": ["x", "y", "taco", "0"], "split_membership": "train"}
    policy = {"sources": {"taco": {"train_splits": ["train"]}}}
    row = {**row, "set": run_ocr2.join.SET_ID}
    got = pack.row_outcome(row, ent, policy, None, None, None, codec=codec)
    assert got[0] == "passed_row_checks" and got[1] == len(row["input_ids"])
    bad = {**row, "loss_mask": row["loss_mask"][:-1]}
    assert pack.row_outcome(bad, ent, policy, None, None, None, codec=codec)[0] == "rejected_mask_mismatch"
    assert pack.row_outcome({k: v for k, v in row.items() if k != "schema"}, ent, policy, None, None, None, codec=codec)[0] == "rejected_not_tokenized"


def test_real_encoder_run(tmp_path):
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc or not os.path.exists(enc):
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    import hashlib
    block = {"dictionary_dir": d, "encoder": enc, "encoder_sha256": hashlib.sha256(Path(enc).read_bytes()).hexdigest(),
             "dictionary_sha256": json.loads((Path(d) / "MANIFEST.json").read_text())["dictionary_sha256"]}
    toy = toy_fingerprints(tmp_path / "fp")
    w = World(tmp_path / "w", {0: SHARD}, n_shards=1, native=block, toy=toy)
    coverage = run_ocr2.run(w.manifest_path, w.policy_path, "0:1", 1, tmp_path / "run")
    assert coverage["route"] == "native"
    (rendered_path,) = (tmp_path / "run").rglob("rendered/rendered.jsonl")
    rendered = [json.loads(x) for x in rendered_path.read_text().splitlines() if x]
    assert rendered
    expect = {"dictionary_sha256": block["dictionary_sha256"], "encoder_sha256": block["encoder_sha256"]}
    for r in rendered:
        nr.native_codec_module().validate_record(r, expect_codec=expect)
    manifest = json.loads(Path(f"{rendered_path}.manifest.json").read_text())
    assert manifest["route"] == "native" and manifest["codec"]["dictionary_sha256"] == block["dictionary_sha256"]
    (pack_report,) = (tmp_path / "run").rglob("pack/pack_report.json")
    report = json.loads(pack_report.read_text())
    assert report["route"] == "native" and report["row_outcomes"].get("rejected_mask_mismatch", 0) == 0
    assert report["attempted"] > 0 and report["row_checks_passed"] == report["attempted"]      # every kept row recomputes exactly
