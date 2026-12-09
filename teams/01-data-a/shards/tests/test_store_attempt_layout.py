"""part_invariants.py --store and s3_readback.py --store read a store whose parts were published by stream_v1.py with
attempt keys (out/<part id>/<attempt>/<file>, #1604): the object keys come from the done marker's `outputs`, not from a
hardcoded out/<part id>/. A stale attempt's objects (orphans: written by a worker that lost its claim, referenced by no marker)
are neither read, hashed, counted nor flagged. A marker in the legacy layout (keys directly under out/<part id>/, stores written
before #1604) is read as before and reported with layout "legacy". Made-up documents only.

  python -m pytest teams/01-data-a/shards/tests/test_store_attempt_layout.py
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_store_invariants import (PARTS, FakeS3, PREFIX, add_part, check, part_id, s3r, sha, store as legacy_store)  # noqa: E402,F401
from test_streaming_provenance import cfg, dictionary, run, table  # noqa: E402,F401

from attempt_layout import ATTEMPT, STALE, to_attempt_layout  # noqa: E402


@pytest.fixture
def layers(legacy_store):
    """(legacy report, legacy plan), taken before the store is moved to the attempt layout."""
    q = legacy_store / "queue.jsonl"
    return check(legacy_store), s3r.store_plan(legacy_store, q, PREFIX)


def test_the_attempt_layout_reads_like_the_legacy_one_and_ignores_the_orphans(legacy_store, layers):
    legacy_report, (legacy_objects, legacy_problems, _) = layers
    to_attempt_layout(legacy_store)
    report = check(legacy_store)
    assert report["problems"] == legacy_report["problems"] == []                     # the orphans are not flagged
    assert {k: v for k, v in report["totals"].items()} == {k: v for k, v in legacy_report["totals"].items()}
    objects, problems, _ = s3r.store_plan(legacy_store, legacy_store / "queue.jsonl", PREFIX)
    assert problems == [] and len(objects) == len(legacy_objects)                    # orphans not counted
    keys = {o["file"] for o in objects}
    assert not any(STALE in k for k in keys) and any(f"/{ATTEMPT}/" in k for k in keys)
    assert {k.replace(f"/{ATTEMPT}", "") for k in keys} == {o["file"] for o in legacy_objects}


def test_the_read_back_reads_only_the_committed_attempts_objects(legacy_store):
    to_attempt_layout(legacy_store)
    s3 = FakeS3(legacy_store)
    asked = []
    get = s3.get_object
    s3.get_object = lambda Bucket, Key: asked.append(Key) or get(Bucket, Key)
    r = s3r.verify_store(legacy_store, legacy_store / "queue.jsonl", PREFIX, client=s3)
    assert r["verified"] and r["problems"] == [] and r["counts"]["failed"] == 0
    assert asked and not any(STALE in k for k in asked)                              # an orphan is never read
    assert all(o["layout"] == "attempt" for o in r["objects"] if o["file"].startswith("out/"))


def test_an_orphans_corrupt_bytes_cannot_fail_a_committed_part(legacy_store):
    to_attempt_layout(legacy_store)
    for b in legacy_store.glob(f"out/*/{STALE}/*.bin"):
        b.write_bytes(b"garbage")
    assert check(legacy_store, hash_files=True)["problems"] == []


def test_a_corrupt_committed_object_still_fails(legacy_store):
    to_attempt_layout(legacy_store)
    b = next(legacy_store.glob(f"out/*/{ATTEMPT}/*.bin"))
    b.write_bytes(b.read_bytes()[:-1] + bytes([b.read_bytes()[-1] ^ 1]))
    assert check(legacy_store, hash_files=True)["problems"] or not s3r.verify_store(
        legacy_store, legacy_store / "queue.jsonl", PREFIX, client=FakeS3(legacy_store))["verified"]


def test_a_legacy_marker_is_read_as_before_and_says_so(legacy_store):
    objects, problems, _ = s3r.store_plan(legacy_store, legacy_store / "queue.jsonl", PREFIX)
    assert problems == []
    assert {o["layout"] for o in objects if o["file"].startswith("out/")} == {"legacy"}
    assert check(legacy_store)["problems"] == []


def test_a_marker_that_lists_two_prefixes_is_a_problem(legacy_store):
    to_attempt_layout(legacy_store, with_orphans=False)
    pid = part_id(PARTS[0][0])
    marker = legacy_store / "done" / f"{pid}.json"
    m = json.loads(marker.read_text(encoding="utf-8"))
    m["outputs"][0]["key"] = m["outputs"][0]["key"].replace(ATTEMPT, STALE)           # one output from another attempt
    marker.write_text(json.dumps(m), encoding="utf-8")
    _, problems, _ = s3r.store_plan(legacy_store, legacy_store / "queue.jsonl", PREFIX)
    assert any("more than one prefix" in p for p in problems)
    assert any("more than one prefix" in p for p in check(legacy_store)["problems"])


def test_reconcile_refuses_a_store_given_as_parts(legacy_store, tmp_path, capsys):
    """--parts walks every .json under the folder, stale attempts included; a folder that looks like a store (has done/) must go
    through --store."""
    import reconcile_drop_list as rd
    to_attempt_layout(legacy_store)
    argv = ["--parts", str(legacy_store), "--drop-list", str(tmp_path / "d.csv"), "--global-summary", str(tmp_path / "s.json"),
            "--out", str(tmp_path / "r.json")]
    with pytest.raises(SystemExit) as e:
        rd.main(argv)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "done/" in err and "--store" in err
    assert not (tmp_path / "r.json").exists()
