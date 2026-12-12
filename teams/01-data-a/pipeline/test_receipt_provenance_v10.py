"""V10-PA-002: a canary receipt qualifies a source snapshot only if every code hash in it resolves to a file of that snapshot, its own digest is valid and the stage list it
ran is retained. The audit's receipt named three files that match nothing in the pinned source; this tool reports that, and calls such a receipt historical."""
import hashlib
import json
from pathlib import Path

import pytest

import receipt_provenance as rp


def make(tmp_path, *, code=None, stages=True, tamper=False):
    src = tmp_path / "src" / "pipe"
    src.mkdir(parents=True)
    (src / "a.py").write_text("print('a')\n")
    (src / "b.py").write_text("print('b')\n")
    st = tmp_path / "stages.json"
    st.write_text('{"stages": []}')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    rec = {"schema": "native-canary-raw/1", "code_sha256": code if code is not None else {"a.py": sha(src / "a.py"), "b.py": sha(src / "b.py")},
           "stages_file_sha256": sha(st), "effective_stages_sha256": "0" * 64}
    rec["receipt_sha256"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
    if tamper:
        rec["code_sha256"] = dict(rec["code_sha256"])
    f = tmp_path / "receipt.json"
    f.write_text(json.dumps(rec))
    return src.parent, f, (st if stages else None)


def test_a_receipt_whose_hashes_all_resolve_with_its_stage_list_is_current(tmp_path):
    src, f, st = make(tmp_path)
    rep = rp.check(src, f, st)
    assert rep["verdict"] == "current" and not rep["problems"]
    assert rp.main(["--source", str(src), "--receipt", str(f), "--stages", str(st)]) == 0


def test_a_hash_of_a_file_that_changed_is_stale_and_the_receipt_is_historical(tmp_path):
    src, f, st = make(tmp_path)
    (src / "pipe" / "b.py").write_text("print('changed')\n")
    rep = rp.check(src, f, st)
    assert rep["verdict"] == "historical" and rep["code"]["b.py"]["state"] == "stale" and rep["code"]["a.py"]["state"] == "current"
    assert rp.main(["--source", str(src), "--receipt", str(f), "--stages", str(st)]) == 2


def test_a_hash_of_a_file_the_source_does_not_have_is_unresolved(tmp_path):
    src, f, st = make(tmp_path, code={"gone.py": "1" * 64})
    assert rp.check(src, f, st)["code"]["gone.py"]["state"] == "unresolved"


def test_a_receipt_with_no_code_hashes_is_never_current(tmp_path):
    src, f, st = make(tmp_path, code={})
    assert rp.check(src, f, st)["verdict"] == "historical"


def test_the_stage_list_must_be_retained_and_must_match(tmp_path):
    src, f, st = make(tmp_path, stages=False)
    assert rp.check(src, f, None)["verdict"] == "historical"
    st2 = tmp_path / "other.json"
    st2.write_text('{"stages": [1]}')
    assert "matches neither" in rp.check(src, f, st2)["stages"]


def test_a_receipt_edited_after_it_was_digested_is_refused(tmp_path):
    src, f, st = make(tmp_path)
    rec = json.loads(f.read_text())
    rec["extra"] = "edited"
    f.write_text(json.dumps(rec))
    rep = rp.check(src, f, st)
    assert rep["verdict"] == "historical" and not rep["self_digest_valid"]
