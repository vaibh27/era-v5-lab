"""V7-PT-004: a raw acceptance run carries its provenance and a table is built from raw runs only when each input CSV is bound to its receipt.

A receipt names the source commit and tree, the runner and helper hashes, the interpreter and flags, the exact output CSV (by sha256) and each row's
declared evidence level. `build_table.py --receipts` refuses an input CSV with no receipt, a CSV that is not the one the receipt hashed, a receipt
with no runner hash or no exact source identity, and a receipt whose levels differ from the CSV's."""
import csv, hashlib, json, pathlib, sys
import pytest

A = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(A))
import build_table as bt  # noqa: E402
import run_checks as rc  # noqa: E402

COMMIT, TREE = "a" * 40, "b" * 40


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


ROWS = [{"check_id": "SFT-01", "status": "PASS", "evidence": "e", "evidence_level": "helper", "linked_proof": ""},
        {"check_id": "TOK-02", "status": "PASS", "evidence": "8 shards", "evidence_level": "persisted-shards", "linked_proof": ""}]


def raw_run(tmp_path, name="run", rows=ROWS, **kw):
    out = tmp_path / f"{name}.csv"
    receipt = tmp_path / f"{name}.csv.receipt.json"
    rc.write_outputs(rows, out, receipt, {"shards": None}, commit=COMMIT, tree=TREE, dirty=False, **kw)
    return out, receipt


def checklist(tmp_path):
    p = tmp_path / "cl.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["check_id", "requirement"]); [w.writerow([r["check_id"], "req"]) for r in ROWS]
    return p


def test_the_receipt_names_the_exact_output_the_runner_the_source_and_the_levels(tmp_path):
    out, receipt = raw_run(tmp_path, archive_sha256="c" * 64)
    r = json.loads(receipt.read_text())
    assert r["schema"] == "g10-run-checks-receipt/1"
    assert r["output_csv_sha256"] == sha(out) and r["output_csv_name"] == out.name
    assert r["runner_sha256"] == sha(A / "run_checks.py") and set(r["helpers_sha256"]) == {"post_adapters.py", "build_table.py"}
    assert (r["source_commit"], r["source_tree"], r["source_dirty"], r["archive_sha256"]) == (COMMIT, TREE, False, "c" * 64)
    assert {x["check_id"]: x["evidence_level"] for x in r["rows"]} == {"SFT-01": "helper", "TOK-02": "persisted-shards"}
    assert r["python"] and "flags" in r


def test_the_csv_the_runner_writes_is_the_same_rows_as_before(tmp_path):
    out, _ = raw_run(tmp_path)
    assert [dict(r) for r in csv.DictReader(open(out))] == [{k: v for k, v in r.items()} for r in ROWS]


def test_a_table_built_with_receipts_records_each_receipt_in_the_sidecar(tmp_path):
    out, receipt = raw_run(tmp_path)
    cl, table, side = checklist(tmp_path), tmp_path / "t.csv", tmp_path / "t.sidecar.json"
    bt.main([str(cl), str(table), str(out), "--receipts", "--sidecar", str(side)])
    doc = json.loads(side.read_text())
    assert doc["receipts"] == [{"file": out.name, "receipt_sha256": sha(receipt), "runner_sha256": sha(A / "run_checks.py"), "source_commit": COMMIT,
                                "source_tree": TREE, "output_csv_sha256": sha(out)}]
    assert table.read_bytes() == table.read_bytes() and doc["inputs"][0]["sha256"] == sha(out)


def test_an_input_without_a_receipt_is_refused(tmp_path):
    out, receipt = raw_run(tmp_path)
    receipt.unlink()
    with pytest.raises(ValueError, match="receipt"):
        bt.build(checklist(tmp_path), [out], receipts=True)


def test_a_csv_that_is_not_the_one_the_receipt_hashed_is_refused(tmp_path):
    out, _ = raw_run(tmp_path)
    out.write_text(out.read_text().replace("8 shards", "9 shards"))
    with pytest.raises(ValueError, match="output_csv_sha256"):
        bt.build(checklist(tmp_path), [out], receipts=True)


@pytest.mark.parametrize("key,bad,match", [("runner_sha256", "", "runner_sha256"), ("runner_sha256", "zz", "runner_sha256"),
                                           ("source_commit", "unknown", "source_commit"), ("source_commit", "abc", "source_commit"),
                                           ("source_tree", None, "source_tree"), ("schema", "other/1", "schema")])
def test_a_receipt_without_the_runner_hash_or_the_exact_source_identity_is_refused(tmp_path, key, bad, match):
    out, receipt = raw_run(tmp_path)
    r = json.loads(receipt.read_text())
    r[key] = bad
    receipt.write_text(json.dumps(r))
    with pytest.raises(ValueError, match=match):
        bt.build(checklist(tmp_path), [out], receipts=True)


def test_a_dirty_source_is_refused_for_a_table(tmp_path):
    out, receipt = raw_run(tmp_path)
    r = json.loads(receipt.read_text())
    r["source_dirty"] = True
    receipt.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="dirty"):
        bt.build(checklist(tmp_path), [out], receipts=True)


def test_receipt_levels_must_match_the_csv_rows(tmp_path):
    out, receipt = raw_run(tmp_path)
    r = json.loads(receipt.read_text())
    r["rows"][0]["evidence_level"] = "real-checkpoint"
    receipt.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="evidence_level"):
        bt.build(checklist(tmp_path), [out], receipts=True)


def test_without_receipts_the_historical_build_is_unchanged(tmp_path):
    out, receipt = raw_run(tmp_path)
    receipt.unlink()
    assert {r["check_id"]: r["status"] for r in bt.build(checklist(tmp_path), [out])} == {"SFT-01": "PASS", "TOK-02": "PASS"}


def test_v7_an_archive_run_names_its_commit_and_tree_and_refuses_half_an_identity(tmp_path):
    import subprocess
    import sys
    base = [sys.executable, str(pathlib.Path(__file__).resolve().parents[1] / "run_checks.py")]
    half = subprocess.run([*base, "--source-commit", "a" * 40], capture_output=True, text=True)
    assert half.returncode == 2 and "go together" in half.stderr
    alone = subprocess.run([*base, "--source-commit", "a" * 40, "--source-tree", "b" * 40], capture_output=True, text=True)
    assert alone.returncode == 2 and "--archive-sha256" in alone.stderr
