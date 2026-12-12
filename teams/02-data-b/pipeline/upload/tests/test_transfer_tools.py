"""transfer_tools.py: catalog, receipt and metrics (V2-PK-003, PK-009)."""
import json
import pathlib
import subprocess
import sys

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "transfer_tools.py"


VALID_REQUEST = '{"pack":"p0","source_list":null,"registry":null,"lanes":null,"max_parts":"","min_bytes":"","pick_smallest":"","piece_bytes":"","split_bytes":"","sources":null,"allocation_catalog":""}'   # V10-LD-002


def run(*a):
    return subprocess.run([sys.executable, "-I", str(TOOL), *a], capture_output=True, text=True)


def store(tmp_path):
    r = tmp_path / "s"
    (r / "a b" / "c d").mkdir(parents=True)
    (r / "a b" / "c d" / "e f.bin").write_bytes(b"x" * 7)
    (r / "RESULT.json").write_text(json.dumps({"files": [{"path": "a b/c d/e f.bin"}]}))   # V6-LD-003: the committed list
    for name in ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json", "STATE"):   # V8-LD-003: required exact records
        (r / name).write_text(VALID_REQUEST if name.endswith("request.json") else f"{name} bytes")
    (r / ".writable").write_text("")
    return r


def test_catalog_and_receipt_sum_nested_names_with_spaces(tmp_path):
    r = store(tmp_path)
    assert run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv")).returncode == 0
    assert run("receipt", "--root", str(r), "--catalog", str(tmp_path / "c.tsv"), "--run", "run1", "--dictionary-sha256", "d" * 64, "--out", str(tmp_path / "u.json")).returncode == 0
    rec = json.loads((tmp_path / "u.json").read_text())
    rows = [l.split("\t") for l in (tmp_path / "c.tsv").read_text().splitlines()]
    assert rec["files"] == len(rows) == 7 and rec["bytes"] == sum(int(x[1]) for x in rows) and ".writable" not in (tmp_path / "c.tsv").read_text()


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


def _full_run_tree(tmp_path):
    """A run folder as run_second_pack.sh leaves it: committed objects, the standard operational files, and an orphan attempt."""
    r = store(tmp_path)
    for name in ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json", "STATE", "queue_build.log"):
        (r / name).write_text(f"{name} bytes")
    (r / "corpus" / "shared" / "done").mkdir(parents=True)
    (r / "corpus" / "shared" / "done" / "p0.json").write_text("{}")
    (r / "logs_keep").mkdir()
    (r / "logs_keep" / "a.log").write_text("log")
    orphan = r / "corpus" / "shared" / "out" / "p0" / "b-orphan"
    orphan.mkdir(parents=True)
    (orphan / "s9.bin").write_bytes(b"orphan payload")
    (r / "work").mkdir()
    (r / "work" / "scratch").write_text("scratch")
    return r


def test_v7_ld003_the_catalog_carries_every_standard_operational_file(tmp_path):
    r = _full_run_tree(tmp_path)
    assert run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv")).returncode == 0
    names = {line.split("\t")[0] for line in (tmp_path / "c.tsv").read_text().splitlines()}
    for want in ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json", "STATE", "RESULT.json",
                 "corpus/shared/done/p0.json", "logs_keep/a.log", "a b/c d/e f.bin"):
        assert want in names, want
    assert not any("orphan" in n or n.startswith("work/") for n in names)


@pytest.mark.skipif(__import__("shutil").which("rsync") is None, reason="needs rsync")
def test_v7_ld003_the_first_hop_pulls_only_the_committed_and_metadata_files_and_restores_from_empty(tmp_path):
    r = _full_run_tree(tmp_path)
    rules = tmp_path / "rules.txt"
    assert run("rules", "--result", str(r / "RESULT.json"), "--out", str(rules)).returncode == 0
    pulled = tmp_path / "pulled"
    pulled.mkdir()                                                       # an empty recovery directory
    subprocess.run(["rsync", "-a", "-f", f"merge {rules}", f"{r}/", f"{pulled}/"], check=True)
    got = {str(p.relative_to(pulled)) for p in pulled.rglob("*") if p.is_file()}
    assert "queue.jsonl.admission.json" in got and "a b/c d/e f.bin" in got and "corpus/shared/done/p0.json" in got
    assert not any("orphan" in g or g.startswith("work/") or g.endswith("s9.bin") for g in got), got      # no orphan payload is selected
    assert run("catalog", "--root", str(pulled), "--out", str(tmp_path / "c2.tsv")).returncode == 0     # the restore validates on its own
    for name in ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json"):
        assert (pulled / name).read_bytes() == (r / name).read_bytes()                              # the frozen identity is intact


def test_v8_ld003_each_required_record_is_needed_and_nothing_is_catalogued_without_it(tmp_path):
    for name in ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json", "STATE"):
        r = _full_run_tree(tmp_path / name)
        (r / name).unlink()
        res = run("catalog", "--root", str(r), "--out", str(tmp_path / f"{name}.tsv"))
        assert res.returncode != 0 and name in res.stderr + res.stdout
        assert not (tmp_path / f"{name}.tsv").exists()                         # no catalog, so no upload starts


def test_v8_ld003_stale_recovery_files_with_a_required_name_as_prefix_are_not_taken(tmp_path):
    r = _full_run_tree(tmp_path)
    for stale in ("STATE.old", "queue.jsonl.orphan.bin", "RESULT.json.old", "verify_sample.json.bak", "queue.jsonl.admission.json.1"):
        (r / stale).write_text("stale")
    assert run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv")).returncode == 0
    names = {line.split("\t")[0] for line in (tmp_path / "c.tsv").read_text().splitlines()}
    assert {"STATE", "queue.jsonl", "RESULT.json"} <= names
    assert not any(n.endswith((".old", ".orphan.bin", ".bak", ".1")) for n in names), names


def test_v8_ld003_the_private_store_folders_travel_when_the_result_records_that_store(tmp_path):
    r = _full_run_tree(tmp_path)
    res = json.loads((r / "RESULT.json").read_text())
    res["store"] = "corpus/private"
    (r / "RESULT.json").write_text(json.dumps(res))
    (r / "corpus" / "private" / "done").mkdir(parents=True)
    (r / "corpus" / "private" / "done" / "q0.json").write_text("{}")
    (r / "corpus" / "private" / "allocation").mkdir()
    (r / "corpus" / "private" / "allocation" / "a.json").write_text("{}")
    assert run("catalog", "--root", str(r), "--out", str(tmp_path / "c.tsv")).returncode == 0
    names = {line.split("\t")[0] for line in (tmp_path / "c.tsv").read_text().splitlines()}
    assert "corpus/private/done/q0.json" in names and "corpus/private/allocation/a.json" in names
    assert "corpus/shared/done/p0.json" not in names                            # the shared store is not this run's store


@pytest.mark.skipif(__import__("shutil").which("rsync") is None, reason="needs rsync")
def test_v8_ld003_names_with_pattern_characters_are_matched_literally_by_the_deployed_rsync(tmp_path):
    r = _full_run_tree(tmp_path)
    (r / "a b" / "c d" / "x[1]*?.bin").write_bytes(b"pat")
    (r / "a b" / "c d" / "x1abc.bin").write_bytes(b"decoy")                        # a name the pattern x[1]*?.bin WOULD match if it were a glob
    res = json.loads((r / "RESULT.json").read_text())
    res["files"].append({"path": "a b/c d/x[1]*?.bin"})
    (r / "RESULT.json").write_text(json.dumps(res))
    rules = tmp_path / "rules.txt"
    assert run("rules", "--result", str(r / "RESULT.json"), "--out", str(rules)).returncode == 0
    pulled = tmp_path / "pulled"
    pulled.mkdir()
    subprocess.run(["rsync", "-a", "-f", f"merge {rules}", f"{r}/", f"{pulled}/"], check=True)
    got = {str(p.relative_to(pulled)) for p in pulled.rglob("*") if p.is_file()}
    assert "a b/c d/x[1]*?.bin" in got and "a b/c d/x1abc.bin" not in got, got


def test_v8_ld003_a_control_character_in_a_name_is_refused(tmp_path):
    r = _full_run_tree(tmp_path)
    res = json.loads((r / "RESULT.json").read_text())
    res["files"].append({"path": "bad\x07name.bin"})
    (r / "RESULT.json").write_text(json.dumps(res))
    assert run("rules", "--result", str(r / "RESULT.json"), "--out", str(tmp_path / "rules.txt")).returncode != 0
