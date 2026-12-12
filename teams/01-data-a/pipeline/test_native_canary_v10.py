"""V10-PA-001: the native canary enforces ONE effective source cap, a complete source claim, real output files behind every manifest and summary, and the pinned encoder.
Each case below was accepted by the V9 canary (audit probes existing_larger_extraction_cap, empty_claim_accepted, missing_clean_and_shard_payloads_accepted)."""
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
import native_canary as nc  # noqa: E402
from test_native_canary_v9 import observed, run  # noqa: E402,F401  (the shared sampler stand-in and the runner)

TOOL2 = '''
import hashlib, json, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
mode, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rows = json.loads(Path(__file__).with_name("rows.json").read_text())
good = {"piece_sha256": "ab" * 32, "piece": {"file_sha256": "cd" * 32, "start": 0, "end": 1000, "revision": "r1", "hub_id": "org/data", "file": "a.txt"}}
if mode == "extract":
    c = json.loads(json.dumps(good)); kind = rows.get("claim", "good")
    if kind == "empty": c = {}
    elif kind == "nulls": c = {"piece_sha256": None, "piece": {k: None for k in good["piece"]}}
    elif kind == "oversize": c["piece"]["end"] = 100000
    elif kind == "empty_range": c["piece"]["end"] = 0
    elif kind == "no_hub": del c["piece"]["hub_id"]
    (out / "claim.json").write_text(json.dumps(c))
    pq.write_table(pa.table({"text": ["doc"] * rows["extract"]}), out / "part.parquet")
elif mode == "clean":
    if rows.get("summary_only"):
        (out / "job_summary.json").write_text(json.dumps({"parts": [{"output_rows": rows["clean"], "actions": {"drop": 0}}]}))
    else:
        pq.write_table(pa.table({"text": ["doc"] * rows["clean"]}), out / "clean.parquet")
else:
    kind = rows.get("shard", "good"); body = b"x" * 64
    m = {"doc_count": rows["shards"], "payload_uri": "s.bin", "payload_sha256": hashlib.sha256(body).hexdigest(), "index_uri": "s.idx", "index_sha256": hashlib.sha256(b"i" * 8).hexdigest()}
    if kind != "no_index_file": (out / "s.idx").write_bytes(b"i" * 8)
    if kind not in ("no_payload_file",): (out / "s.bin").write_bytes(b"" if kind == "empty_payload" else (b"y" * 64 if kind == "bad_hash" else body))
    if kind == "no_uri": del m["payload_uri"]
    (out / "s.json").write_text(json.dumps(m))
'''


@pytest.fixture
def e2(tmp_path):
    (tmp_path / "tool.py").write_text(TOOL2)
    (tmp_path / "rows.json").write_text(json.dumps({"extract": 50, "clean": 50, "shards": 50}))
    st = [{"name": n, "cmd": ["{python}", "-I", str(tmp_path / "tool.py"), m, "{out}"] + ([] if m == "extract" else ["{in}"])} for n, m in (("part", "extract"), ("clean", "clean"), ("shards", "shards"))]
    sf = tmp_path / "stages.json"
    sf.write_text(json.dumps({"stages": st}))
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "enc").write_bytes(b"encoder")
    (assets / "MANIFEST.json").write_text("{}")
    (assets / "byte_table.sha256").write_text("rows 1\n")
    return tmp_path, sf, assets, {"extract": 50, "clean": 50, "shards": 50}


def test_the_control_with_a_complete_claim_and_real_payloads_passes(e2):
    code, r = run(e2)
    assert code == 0 and r["ok"], r["problems"]


# ---- the cap ----
def stage(*cmd):
    return {"name": "x", "cmd": ["{python}", "txt_to_part.py", *cmd]}


@pytest.mark.parametrize("have,want", [(["--piece-bytes", "100000"], "1000"), (["--piece-bytes=100000"], "--piece-bytes=1000"), (["--piece-bytes", "500"], "500")])
def test_an_existing_piece_bytes_is_lowered_to_the_requested_cap_never_raised(have, want):
    (out,) = nc.cap_stages([stage(*have)], 1000)
    assert want in out["cmd"], out["cmd"]
    assert nc.effective_caps([out]) == [int(want.split("=")[-1])]


def test_a_piece_bytes_that_is_not_a_positive_integer_is_refused():
    for bad in (["--piece-bytes", "ten"], ["--piece-bytes", "0"], ["--piece-bytes="]):
        with pytest.raises(ValueError):
            nc.cap_stages([stage(*bad)], 1000)


def test_the_receipt_states_the_effective_cap_the_extraction_ran_with(e2):
    tmp, sf, assets, _ = e2
    doc = json.loads(sf.read_text())
    doc["stages"][0]["cmd"] = ["{python}", "-I", str(tmp / "txt_to_part.py"), "extract", "{out}", "--piece-bytes", "100000"]
    (tmp / "txt_to_part.py").write_text(TOOL2)
    sf.write_text(json.dumps(doc))
    code, r = run(e2, "--no-opt-out")
    assert code in (0, 1) and r["effective_piece_bytes"] == [1000], r and r.get("effective_piece_bytes")


# ---- the source claim ----
@pytest.mark.parametrize("kind", ["empty", "nulls", "oversize", "empty_range", "no_hub"])
def test_an_incomplete_or_oversized_source_claim_fails_the_canary(e2, kind):
    code, r = run(e2, rows={"claim": kind})
    assert code == 1 and not r["ok"] and any("claim" in p for p in r["problems"]), r["problems"]


# ---- the output behind a manifest or a summary ----
@pytest.mark.parametrize("kind", ["no_payload_file", "empty_payload", "bad_hash", "no_uri", "no_index_file"])
def test_a_shard_manifest_without_its_real_payload_or_index_fails(e2, kind):
    code, r = run(e2, rows={"shard": kind})
    assert code == 1 and not r["ok"] and any("shards" in p for p in r["problems"]), r["problems"]


def test_a_job_summary_that_declares_rows_with_no_data_behind_it_fails(e2):
    code, r = run(e2, rows={"summary_only": True})
    assert code == 1 and any("job summary declares" in p for p in r["problems"]), r["problems"]


# ---- the pinned encoder ----
def test_a_stand_in_encoder_is_refused_unless_the_opt_out_is_given(e2):
    tmp, sf, assets, _ = e2
    base = ["--stages", str(sf), "--part", "pack--file.txt--p00000", "--piece-bytes", "1000", "--limit-mb", "4000", "--first-shard", "0", "--dict-dir", str(assets),
            "--encoder", str(assets / "enc"), "--byte-table-dir", str(assets), "--min-samples", "1", "--allow-no-extraction", "--out", str(tmp / "r.json")]
    assert nc.main(base) == 2 and not (tmp / "r.json").exists()                       # the pin check refuses before anything runs
    pins = tmp / "pins.json"
    pins.write_text(json.dumps({"pins": {"encoder_sha256": hashlib.sha256(b"encoder").hexdigest()}}))
    assert nc.main(base + ["--pins", str(pins)]) == 0                                 # the same encoder, pinned: accepted
    pins.write_text(json.dumps({"pins": {"encoder_sha256": "0" * 64}}))
    assert nc.main(base + ["--pins", str(pins)]) == 2
    assert nc.main(base + ["--pins", str(tmp / "missing.json")]) == 2                 # a missing pin file is not a pass
