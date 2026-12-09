"""transfer_tools.py: catalog, receipt and metrics (V2-PK-003, PK-009)."""
import json
import pathlib
import subprocess
import sys

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "transfer_tools.py"


def run(*a):
    return subprocess.run([sys.executable, "-I", str(TOOL), *a], capture_output=True, text=True)


def store(tmp_path):
    r = tmp_path / "s"
    (r / "a b" / "c d").mkdir(parents=True)
    (r / "a b" / "c d" / "e f.bin").write_bytes(b"x" * 7)
    (r / "RESULT.json").write_text(json.dumps({"files": [{"path": "a b/c d/e f.bin"}]}))   # V6-LD-003: the committed list
    (r / ".writable").write_text("")
    return r


def test_catalog_and_receipt_sum_nested_names_with_spaces(tmp_path):
    r = store(tmp_path)
    assert run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv")).returncode == 0
    assert run("receipt", "--root", str(r), "--catalog", str(tmp_path / "c.tsv"), "--run", "run1", "--dictionary-sha256", "d" * 64, "--out", str(tmp_path / "u.json")).returncode == 0
    rec = json.loads((tmp_path / "u.json").read_text())
    assert rec["files"] == 2 and rec["bytes"] == len("{}") + 7 + len(json.dumps({"files": [{"path": "a b/c d/e f.bin"}]})) - len("{}") and ".writable" not in (tmp_path / "c.tsv").read_text()


def test_the_receipt_is_byte_identical_on_a_second_run(tmp_path):
    r = store(tmp_path)
    for n in ("1", "2"):
        run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv"))
        run("receipt", "--root", str(r), "--catalog", str(tmp_path / "c.tsv"), "--run", "r", "--dictionary-sha256", "d" * 64, "--out", str(tmp_path / f"u{n}.json"))
    assert (tmp_path / "u1.json").read_bytes() == (tmp_path / "u2.json").read_bytes()


def test_an_empty_store_and_a_store_without_result_json_are_refused(tmp_path):
    (tmp_path / "e").mkdir()
    assert run("catalog", "--root", str(tmp_path / "e"), "--out", str(tmp_path / "c.tsv")).returncode == 1
    (tmp_path / "e" / "RESULT.json").write_text("{}")
    assert run("catalog", "--root", str(tmp_path / "e"), "--out", str(tmp_path / "c.tsv")).returncode == 1   # only RESULT.json: no data file


def test_a_file_that_changed_after_the_catalog_refuses_the_receipt(tmp_path):
    r = store(tmp_path)
    run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv"))
    (r / "a b" / "c d" / "e f.bin").write_bytes(b"y")
    p = run("receipt", "--root", str(r), "--catalog", str(tmp_path / "c.tsv"), "--run", "r", "--dictionary-sha256", "d" * 64, "--out", str(tmp_path / "u.json"))
    assert p.returncode == 1 and not (tmp_path / "u.json").exists()


def test_an_empty_catalog_refuses_the_receipt(tmp_path):
    (tmp_path / "c.tsv").write_text("")
    assert run("receipt", "--root", str(tmp_path), "--catalog", str(tmp_path / "c.tsv"), "--run", "r", "--dictionary-sha256", "d" * 64, "--out", str(tmp_path / "u.json")).returncode == 1


def test_metrics_percentiles(tmp_path):
    (tmp_path / "m.tsv").write_text("".join(f"put\t{10}\t{s}\n" for s in (1, 2, 3, 4, 100)) + "skip\t0\t0.5\n")
    assert run("metrics", "--log", str(tmp_path / "m.tsv"), "--out", str(tmp_path / "o.json")).returncode == 0
    m = json.loads((tmp_path / "o.json").read_text())
    assert m["put_requests"] == 5 and m["objects"] == 6 and m["uploaded_bytes"] == 50 and m["p95_s"] == 100.0


def test_v6_ld003_an_unlisted_orphan_attempt_is_never_catalogued_or_transferred(tmp_path):
    r = store(tmp_path)
    (r / "corpus" / "shared" / "out" / "p0" / "b-orphan").mkdir(parents=True)
    (r / "corpus" / "shared" / "out" / "p0" / "b-orphan" / "s9.bin").write_bytes(b"orphan payload")
    (r / "corpus" / "shared" / "done").mkdir(parents=True)
    (r / "corpus" / "shared" / "done" / "p0.json").write_text("{}")
    assert run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv")).returncode == 0
    cat = (tmp_path / "c.tsv").read_text()
    assert "b-orphan" not in cat and "s9.bin" not in cat                  # the orphan is not transferred
    assert "e f.bin" in cat and "done/p0.json" in cat                      # the committed file and the done marker are
