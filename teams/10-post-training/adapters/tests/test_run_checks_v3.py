"""V3-PT-007: acceptance evidence keeps the level of what each check really ran, DATA-06 checks every manifest, and a run receipt carries the table."""
import json
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import run_checks as rc  # noqa: E402

FIELDS = {"language", "script", "domain", "translation_provenance", "programming_language"}


def _run(cid, **kw):
    saved = dict(vars(rc.ARGS))
    try:
        for k, v in kw.items():
            setattr(rc.ARGS, k, v)
        return rc.CHECKS[cid]()
    finally:
        rc.ARGS.__dict__.clear(); rc.ARGS.__dict__.update(saved)


def _manifest(path, fields):
    path.write_text(json.dumps({"schema_version": "shard-v1", **{k: "x" for k in fields}}))


def test_data_06_fails_when_two_incomplete_manifests_together_would_pass(tmp_path):
    _manifest(tmp_path / "a.json", {"language", "script", "domain"})
    _manifest(tmp_path / "b.json", {"translation_provenance", "programming_language"})
    st, ev = _run("DATA-06", shards=str(tmp_path))
    assert st == "FAIL" and "a.json" in ev and "b.json" in ev, ev


def test_data_06_passes_only_when_every_manifest_is_complete(tmp_path):
    _manifest(tmp_path / "a.json", FIELDS)
    _manifest(tmp_path / "b.json", FIELDS)
    assert _run("DATA-06", shards=str(tmp_path))[0] == "PASS"
    _manifest(tmp_path / "c.json", FIELDS - {"script"})
    st, ev = _run("DATA-06", shards=str(tmp_path))
    assert st == "FAIL" and "c.json" in ev and "script" in ev and "a.json" not in ev


def test_data_06_with_no_manifest_is_not_a_pass(tmp_path):
    assert _run("DATA-06", shards=str(tmp_path))[0] != "PASS"


PERSISTED = ["TOK-02", "TOK-03", "SHARD-01", "SHARD-03", "DATA-06", "SFT-03", "LOAD-01", "LOAD-02", "LOAD-03", "LOAD-04", "LOAD-05", "LOAD-06"]
SMALL = ["PACK-01", "PACK-02", "PACK-04", "RL-05", "RL-08", "RL-09", "RL-10", "RL-17"]
HELPER = ["SFT-01", "DATA-01", "DATA-02", "DATA-03", "DATA-04", "DATA-05", "SHARD-02"]


def test_own_levels_name_what_each_check_really_runs():
    for cid in PERSISTED:
        assert rc.evidence_columns(cid)["evidence_level"] == "persisted-shards", cid
    for cid in SMALL:
        assert rc.evidence_columns(cid)["evidence_level"] == "small-model-cpu", cid
    for cid in HELPER:                                   # synthetic functions only: never a model or lab-shard label
        assert rc.evidence_columns(cid)["evidence_level"] == "helper", cid
    assert rc.evidence_columns("SFT-01")["linked_proof"].startswith("small-model-cpu: ")
    assert rc.evidence_columns("DATA-01")["linked_proof"].startswith("small-model-cpu: ")


@pytest.mark.parametrize("cid", PERSISTED)
def test_a_persisted_shards_row_cannot_pass_without_the_shards(cid):
    st, ev = _run(cid, shards=None, loader_config=None)
    assert st == "NOT_RUN", (cid, st, ev)


def test_a_receipt_carries_status_scope_and_reproducible_counts(tmp_path):
    rows = [{"check_id": "A-1", "status": "PASS", "evidence": "e", "evidence_level": "helper", "linked_proof": ""},
            {"check_id": "A-2", "status": "NOT_RUN", "evidence": "missing: x", "evidence_level": "persisted-shards", "linked_proof": ""},
            {"check_id": "A-3", "status": "N/A", "evidence": "e", "evidence_level": "helper", "linked_proof": "small-model-cpu: p::t"}]
    rec = rc.receipt(rows, flags={"shards": "DIR", "loader_config": None}, commit="a" * 40)
    assert rec["schema"] == "g10-run-checks-receipt/1" and rec["source_commit"] == "a" * 40
    assert rec["counts"] == {"PASS": 1, "FAIL": 0, "NOT_RUN": 1, "N/A": 1, "total": 3}
    assert rec["rows"][1]["evidence_level"] == "persisted-shards" and rec["rows"][2]["linked_proof"] == "small-model-cpu: p::t"
    assert rec["flags"] == {"shards": "DIR", "loader_config": None} and rec["python"] and rec["platform"]
    assert rc.counts_of(rec["rows"]) == rec["counts"]                      # the headline reproduces from the rows
    for key in ("/Users/", "/home/"):
        assert key not in json.dumps(rec)


def test_the_cli_writes_a_receipt_next_to_the_table(tmp_path):
    out, rcpt = tmp_path / "t.csv", tmp_path / "r.json"
    p = subprocess.run([sys.executable, str(pathlib.Path(rc.__file__)), "--out", str(out), "--receipt", str(rcpt)], capture_output=True, text=True)
    assert p.returncode in (0, 1), p.stderr[-300:]
    rec = json.loads(rcpt.read_text())
    assert rec["counts"]["total"] == len(rc.ALL_IDS) and out.read_text().splitlines()[0] == "check_id,status,evidence,evidence_level,linked_proof"
