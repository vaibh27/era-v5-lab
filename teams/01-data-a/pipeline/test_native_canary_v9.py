"""V9-PA-001: the capped selected-source canary (native_canary.py): the selected stage list runs on one capped piece of the selected source, and the raw
receipt is bound to the source piece, the stage list, the code and the native assets, with the rows of every stage and the output tree digest.
The stages here are small stand-ins in the same file formats (a part, a cleaned part, shard manifests); the deployed run uses the selected stages."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "02-data-b" / "pipeline"))
import native_canary as nc  # noqa: E402

TOOL = '''
import json, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
mode, out = sys.argv[1], Path(sys.argv[2]); src = Path(sys.argv[3]) if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=True)
rows = json.loads(Path(__file__).with_name("rows.json").read_text())
if mode == "extract":
    (out / "claim.json").write_text(json.dumps({"piece_sha256": "ab" * 32, "piece": {"file_sha256": "cd" * 32, "start": 0, "end": 1000, "revision": "r1", "hub_id": "org/data", "file": "a.txt"}}))
    pq.write_table(pa.table({"text": ["doc"] * rows["extract"]}), out / "part.parquet")
elif mode == "clean":
    pq.write_table(pa.table({"text": ["doc"] * rows["clean"]}), out / "clean.parquet")
    if rows.get("summary"):
        (out / "job_summary.json").write_text(json.dumps({"parts": [{"output_rows": rows["clean"], "actions": {"drop": rows["summary"]}}]}))
else:
    import hashlib
    (out / "shard-000.bin").write_bytes(b"x" * 64)
    (out / "shard-000.json").write_text(json.dumps({"doc_count": rows["shards"], "payload_uri": "shard-000.bin", "payload_sha256": hashlib.sha256(b"x" * 64).hexdigest()}))
'''


@pytest.fixture(autouse=True)
def observed(monkeypatch, request):
    """The tree's resident bytes come from /proc, which a Mac lacks: unless a test asks for the real reading, the sampler is given a fixed one (the sampler itself
    is memory_canary's, tested there)."""
    if "real_reading" not in request.keywords:
        monkeypatch.setattr(nc.mc, "_tree_rss_bytes", lambda pid: 50 << 20)


@pytest.fixture
def env(tmp_path):
    (tmp_path / "tool.py").write_text(TOOL)
    rows = {"extract": 50, "clean": 50, "shards": 50}
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    stages = [{"name": "part", "cmd": ["{python}", "-I", str(tmp_path / "tool.py"), "extract", "{out}"]},
              {"name": "clean", "cmd": ["{python}", "-I", str(tmp_path / "tool.py"), "clean", "{out}", "{in}"]},
              {"name": "shards", "cmd": ["{python}", "-I", str(tmp_path / "tool.py"), "shards", "{out}", "{in}"]}]
    sf = tmp_path / "stages.json"
    sf.write_text(json.dumps({"stages": stages}))
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "enc").write_bytes(b"encoder")
    (assets / "MANIFEST.json").write_text("{}")
    (assets / "byte_table.sha256").write_text("rows 1\n")
    return tmp_path, sf, assets, rows


def run(env, *extra, rows=None, limit="4000"):
    tmp, sf, assets, current = env
    if rows:
        (tmp / "rows.json").write_text(json.dumps({**current, **rows}))
    out = tmp / "receipt.json"
    code = nc.main(["--stages", str(sf), "--part", "pack--file.txt--p00000", "--piece-bytes", "1000", "--limit-mb", limit, "--first-shard", "0",
                    "--pipeline-dir", str(HERE.parents[1] / "02-data-b" / "pipeline"), "--dict-dir", str(assets), "--encoder", str(assets / "enc"),
                    "--byte-table-dir", str(assets), "--min-samples", "1", "--allow-unpinned-assets", "--out", str(out), *(() if "--no-opt-out" in extra else ("--allow-no-extraction",)), *[x for x in extra if x != "--no-opt-out"]])
    return code, (json.loads(out.read_text()) if out.exists() else None)


def test_the_receipt_records_every_stage_and_the_source_piece(env):
    code, r = run(env)
    assert code == 0 and r["ok"], r
    assert [s["stage"] for s in r["stages"]] == ["part", "clean", "shards"]
    assert [s["rows"] for s in r["stages"]] == [50, 50, 50]
    assert r["source"]["piece_sha256"] == "ab" * 32 and r["source"]["file_sha256"] == "cd" * 32 and r["cap"]["piece_bytes"] == 1000


def test_the_receipt_is_bound_to_the_stage_list_the_code_and_the_assets(env):
    tmp, sf, assets, _ = env
    code, r = run(env)
    assert r["stages_file_sha256"] == hashlib.sha256(sf.read_bytes()).hexdigest()
    assert r["assets"]["encoder_sha256"] == hashlib.sha256(b"encoder").hexdigest()
    assert r["assets"]["dictionary_manifest_sha256"] and r["assets"]["byte_table_listing_sha256"]
    assert set(r["code_sha256"]) >= {"native_canary.py", "memory_canary.py", "stream_v1.py"}
    body = {k: v for k, v in r.items() if k != "receipt_sha256"}
    assert r["receipt_sha256"] == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    assert r["output_tree_sha256"] and r["peak_tree_rss_mb"] > 0


def test_a_stage_that_writes_nothing_fails_the_canary(env):
    code, r = run(env, rows={"clean": 0})
    assert code == 1 and not r["ok"] and any("clean" in p for p in r["problems"])


def test_a_stage_that_loses_rows_without_a_declaration_fails_and_a_declared_drop_passes(env):
    tmp = env[0]
    code, r = run(env, rows={"shards": 40})
    assert code == 1 and any("shards" in p for p in r["problems"])
    drops = tmp / "drops.json"
    drops.write_text(json.dumps({"shards": 10}))
    code, r = run(env, "--declared-drops", str(drops), rows={"shards": 40})
    assert code == 0, r["problems"]


def test_a_stage_that_creates_rows_from_nothing_fails(env):
    code, r = run(env, rows={"clean": 80})
    assert code == 1 and any("clean" in p for p in r["problems"])


def test_a_missing_asset_is_refused_before_anything_runs(env):
    tmp, sf, assets, _ = env
    code = nc.main(["--stages", str(sf), "--part", "p--f.txt--p00000", "--piece-bytes", "1000", "--limit-mb", "100", "--first-shard", "0",
                    "--dict-dir", str(assets), "--encoder", str(assets / "missing"), "--byte-table-dir", str(assets), "--out", str(tmp / "r.json")])
    assert code == 2 and not (tmp / "r.json").exists()


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf"])
def test_a_limit_that_is_not_a_positive_finite_number_is_refused(env, bad):
    code, r = run(env, limit=bad)
    assert code == 2 and r is None


def test_the_peak_over_the_limit_fails(env):
    code, r = run(env, limit="0.001")
    assert code == 1 and any("peak" in p for p in r["problems"])


def test_the_cap_is_given_to_the_extraction_stage_only(env):
    tmp, sf, assets, _ = env
    doc = json.loads(sf.read_text())
    doc["stages"][0]["cmd"] = ["{python}", "-I", str(tmp / "tool.py"), "extract", "{out}", "{in}"]
    stub = tmp / "txt_to_part.py"
    stub.write_text("import sys; print(sys.argv[1:])")
    capped = nc.cap_stages(doc["stages"] + [{"name": "x", "cmd": ["{python}", str(stub), "--part", "{part}", "--out", "{out}"]}], 1000)
    assert capped[-1]["cmd"][-2:] == ["--piece-bytes", "1000"]
    assert capped[0]["cmd"] == doc["stages"][0]["cmd"]


def test_a_stage_list_with_no_extraction_stage_is_refused(env):
    tmp, sf, assets, _ = env
    code = nc.main(["--stages", str(sf), "--part", "p--f.txt--p00000", "--piece-bytes", "1000", "--limit-mb", "100", "--first-shard", "0",
                    "--dict-dir", str(assets), "--encoder", str(assets / "enc"), "--byte-table-dir", str(assets), "--out", str(tmp / "r.json")])
    assert code == 2


@pytest.mark.real_reading
@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="the resident size of the process tree is read from /proc")
def test_with_the_real_reading_the_peak_is_observed_and_non_zero(env):
    code, r = run(env)
    assert code == 0 and r["measurement_valid"] and r["peak_tree_rss_mb"] > 0


@pytest.mark.real_reading
@pytest.mark.skipif(Path("/proc/self/status").exists(), reason="off Linux only")
def test_without_a_reading_the_canary_refuses_to_judge(env):
    code, r = run(env)
    assert code == 2 and not r["measurement_valid"]


def test_the_drops_a_stage_accounts_for_in_its_own_job_summary_are_allowed_and_no_more(env):
    code, r = run(env, rows={"clean": 40, "shards": 40, "summary": 10})
    assert code == 0 and r["stages"][1]["accounted_drops"] == 10, r["problems"]
    code, r = run(env, rows={"clean": 30, "shards": 30, "summary": 10})
    assert code == 1 and any("clean" in p for p in r["problems"])


def test_a_stage_list_with_no_extraction_stage_is_refused_by_default(env):
    code, r = run(env, "--no-opt-out")
    assert code == 2 and r is None


def test_the_opt_out_is_explicit_and_is_recorded_in_the_receipt(env):
    code, r = run(env)
    assert code == 0 and r["extraction_required"] is False
