"""The real mac_upload_and_readback.sh `readback` run end to end against offline stubs for aws and rsync (V2-PK-002, PK-003, PK-009).
No cloud call is made. A fake lab loader replaces dataio.mixture.shards (the real one needs numpy and torch; it is not what is tested here)."""
import hashlib
import json
import os
import pathlib
import stat

import pytest

from aws_stub import STUB
from real_records import RECORDS, make_records

HERE = pathlib.Path(__file__).resolve().parents[1]
VALID_REQUEST = '{"pack":"p0","source_list":null,"registry":null,"lanes":null,"max_parts":"","min_bytes":"","pick_smallest":"","piece_bytes":"","split_bytes":"","sources":null,"allocation_catalog":""}'   # V10-LD-002
FILES = {"RESULT.json": None, "corpus/shared/out/p0/a-000/shard a.bin": b"alpha" * 100, "corpus/shared/out/p0/a-000/b.bin": b"beta" * 50, "META/x y.json": b"{}"}


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def box(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    _exe(bin_ / "aws", STUB)
    # rsync stub: copy $STUB_REMOTE/ to the destination (last two non-option args are SRC DEST)
    _exe(bin_ / "rsync", "#!/bin/bash\nargs=(); skip=0\nfor a in \"$@\"; do if [ $skip = 1 ]; then skip=0; continue; fi\n"
                         "case \"$a\" in -e|--exclude|-f) skip=1;; -*) ;; *) args+=(\"$a\");; esac; done\n"
                         "src=${args[0]#*:}; if [ -f \"$src\" ]; then cp \"$src\" \"${args[1]}\"/; else cp -R \"$src\"/. \"${args[1]}\"/; fi\n")
    remote = tmp_path / "remote"
    files = []
    for rel, data in FILES.items():
        if data is None:
            continue
        p = remote / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        files.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest()})
    # V8-LD-002: a verified RESULT.json as verify_second_pack.py writes it: state, store, the done-marker digest and the authority digest, with a done marker
    outs = [{"key": f["path"][len("corpus/shared/"):], "bytes": (remote / f["path"]).stat().st_size, "sha256": f["sha256"]} for f in files if f["path"].startswith("corpus/shared/out/")]
    make_records(remote)   # V9-LD-002: the required recovery records are the REAL queue wrapper's, with a successful STATE, so the restored-record validators run on genuine files
    records = {n: hashlib.sha256((remote / n).read_bytes()).hexdigest() for n in RECORDS}
    (remote / "corpus/shared/done").mkdir(parents=True, exist_ok=True)
    (remote / "corpus/shared/done/p0.json").write_text(json.dumps({"part": "p0", "outputs": outs}))
    marker_digest = hashlib.sha256(f"p0.json {hashlib.sha256((remote / 'corpus/shared/done/p0.json').read_bytes()).hexdigest()}".encode()).hexdigest()
    objects = sorted([o["key"], o["bytes"], o["sha256"]] for o in outs)
    authority = hashlib.sha256(json.dumps({"run_id": "run1", "store": "corpus/shared", "marker_digest": marker_digest, "objects": objects}, sort_keys=True).encode()).hexdigest()
    files.append({"path": "corpus/shared/done/p0.json", "sha256": hashlib.sha256((remote / "corpus/shared/done/p0.json").read_bytes()).hexdigest()})
    (remote / "RESULT.json").write_text(json.dumps({"run_id": "run1", "state": "verified", "store": "corpus/shared", "marker_digest": marker_digest,
                                                    "authority_digest": authority, "problems": [], "files": files, "records": records}))
    lab = tmp_path / "lab" / "teams" / "06-performance" / "dataio" / "mixture"
    lab.mkdir(parents=True)
    (lab.parent / "__init__.py").write_text("")
    (lab / "__init__.py").write_text("")
    sl = tmp_path / "lab" / "teams" / "01-data-a" / "pipeline"
    sl.mkdir(parents=True)
    (sl / "store_layout.py").write_text((HERE.parents[2] / "01-data-a" / "pipeline" / "store_layout.py").read_text())
    (lab / "shards.py").write_text("import types\ndef read_shards(*a, **k):\n    return [types.SimpleNamespace(doc_count=1, token_count=2, encoder_sha256='e'*64)]\n")
    env_file = tmp_path / "runfirst.env"
    env_file.write_text(f"BOX_HOST=box\nBOX_REPO=/r\nS3_BUCKET=b\nS3_PREFIX=pre\nAWS_PROFILE_NAME=p\nREMOTE_REPO={tmp_path}\nRECOVERY_DIR={tmp_path}/rec\n"
                        f"LOG_DIR={tmp_path}/logs\nLAB_REPO={tmp_path}/lab\n")
    (tmp_path / "out" / "first_pack").mkdir(parents=True)
    (tmp_path / "out" / "first_pack" / "run1").symlink_to(remote)
    e = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", RUNFIRST_ENV=str(env_file), STUB_BUCKET=str(tmp_path / "bucket"),
             STUB_LOG=str(tmp_path / "calls.log"), TMPDIR=str(tmp_path / "tmp"), UPLOAD_JOBS="3")
    (tmp_path / "tmp").mkdir()
    return tmp_path, e


def run_wrapper(box, mode="", extra=None):
    import subprocess
    tmp, e = box
    e = dict(e, STUB_MODE=mode, **(extra or {}))
    return subprocess.run(["bash", str(HERE / "mac_upload_and_readback.sh"), "readback", "run1"], env=e, capture_output=True, text=True)


def keys(tmp):
    return sorted(p.name for p in (tmp / "bucket").iterdir()) if (tmp / "bucket").exists() else []


def calls(tmp, op):
    f = tmp / "calls.log"
    return [l.split("\t")[1] for l in f.read_text().splitlines() if l.startswith(op + "\t")] if f.exists() else []


def test_a_new_run_uploads_reads_back_and_writes_the_receipt(box):
    tmp = box[0]
    r = run_wrapper(box)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pre__first_pack__run1__corpus__shared__out__p0__a-000__shard a.bin" in keys(tmp)
    rec = json.loads((tmp / "bucket" / "pre__first_pack__run1__UPLOAD_COMPLETE.json").read_text())
    total = sum(len(d) for d in FILES.values() if d) + (tmp / "remote" / "RESULT.json").stat().st_size + (tmp / "remote" / "corpus/shared/done/p0.json").stat().st_size + sum((tmp / "remote" / n).stat().st_size for n in ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json", "STATE", "queue_build.log"))
    assert rec["files"] == 11 and rec["bytes"] == total
    assert len(rec["catalog_sha256"]) == 64


def test_a_second_run_is_idempotent_and_skips_the_downloads(box):
    tmp = box[0]
    assert run_wrapper(box).returncode == 0
    before = (tmp / "bucket" / "pre__first_pack__run1__UPLOAD_COMPLETE.json").read_bytes()
    (tmp / "calls.log").unlink()
    r = run_wrapper(box)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp / "bucket" / "pre__first_pack__run1__UPLOAD_COMPLETE.json").read_bytes() == before
    assert calls(tmp, "put") == [] and calls(tmp, "get") == []
    assert "already complete" in r.stdout


def test_a_retry_after_a_failed_readback_downloads_only_what_is_not_verified(box):
    tmp = box[0]
    assert run_wrapper(box, "get_fail").returncode != 0
    (tmp / "calls.log").unlink()
    r = run_wrapper(box)
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(tmp, "put") == ["pre/first_pack/run1/UPLOAD_COMPLETE.json"]   # only the receipt: every object is already stored
    assert (tmp / "bucket" / "pre__first_pack__run1__UPLOAD_COMPLETE.json").exists()


def test_a_result_json_that_lists_a_missing_file_is_refused(box):
    tmp = box[0]
    res = json.loads((tmp / "remote" / "RESULT.json").read_text())
    res["files"].append({"path": "gone.bin", "sha256": "0" * 64})
    (tmp / "remote" / "RESULT.json").write_text(json.dumps(res))
    r = run_wrapper(box)
    assert r.returncode == 1 and keys(tmp) == []


def test_head_403_stops_before_any_put_and_writes_no_receipt(box):
    tmp = box[0]
    r = run_wrapper(box, "head403")
    assert r.returncode == 1 and keys(tmp) == [] and calls(tmp, "put") == []


def test_network_failure_stops_with_no_receipt(box):
    r = run_wrapper(box, "neterr")
    assert r.returncode == 1 and keys(box[0]) == []


def test_a_denied_put_exits_3_keeps_the_recovery_copy_and_writes_no_receipt(box):
    tmp = box[0]
    r = run_wrapper(box, "deny")
    assert r.returncode == 3, r.stdout + r.stderr
    assert not any("UPLOAD_COMPLETE" in k for k in keys(tmp))
    assert (tmp / "rec" / "run1" / "RESULT.json").exists()


def test_a_failed_readback_download_writes_no_receipt(box):
    tmp = box[0]
    r = run_wrapper(box, "get_fail")
    assert r.returncode != 0 and not any("UPLOAD_COMPLETE" in k for k in keys(tmp))


def test_an_object_over_the_declared_size_is_refused_not_sent(box):
    tmp = box[0]
    r = run_wrapper(box, extra={"MAX_PUT_BYTES": "300"})
    assert r.returncode == 1 and "MAX_PUT_BYTES" in r.stdout
    assert "pre/first_pack/run1/corpus/shared/part 1/shard a.bin" not in calls(tmp, "put")
    assert not any("UPLOAD_COMPLETE" in k for k in keys(tmp))


def test_an_empty_store_is_refused(box):
    tmp = box[0]
    (tmp / "remote" / "RESULT.json").write_text(json.dumps({"problems": [], "files": []}))
    for p in (tmp / "remote").rglob("*.bin"):
        p.unlink()
    for p in (tmp / "remote" / "META").glob("*"):
        p.unlink()
    r = run_wrapper(box)
    assert r.returncode == 1 and not any("UPLOAD_COMPLETE" in k for k in keys(tmp))


def test_the_transfer_metrics_are_written(box):
    tmp = box[0]
    assert run_wrapper(box).returncode == 0
    m = json.loads((tmp / "logs" / "transfer_metrics.json").read_text())
    assert m["objects"] == 11 and m["put_requests"] == 11 and m["uploaded_bytes"] > 0 and m["downloaded_bytes"] == m["uploaded_bytes"]
    assert "p50_s" in m and "p95_s" in m


# V9-LD-002: the completion of a handoff refuses a run that is not a successful terminal state and records that do not validate or are not the sealed ones.
def _refused(box, what):
    r = run_wrapper(box)
    tmp = box[0]
    assert r.returncode != 0, f"{what}: the wrapper accepted it\n" + r.stdout + r.stderr
    assert keys(tmp) == [] and not (tmp / "bucket").exists() or "UPLOAD_COMPLETE" not in " ".join(keys(tmp)), what
    assert keys(tmp) == [], f"{what}: something was uploaded before the refusal"
    return r.stdout + r.stderr


@pytest.mark.parametrize("state", ["failed 200 4\n", "running 200\n", "done 200 3\n", "", "done soon 0\n"])
def test_v9_ld002_a_failed_active_or_malformed_state_is_refused_before_any_upload(box, state):
    (box[0] / "remote" / "STATE").write_text(state)
    assert "STATE" in _refused(box, f"state {state!r}")


def test_v9_ld002_a_missing_state_is_refused(box):
    (box[0] / "remote" / "STATE").unlink()
    _refused(box, "no STATE")


def test_v9_ld002_a_malformed_admission_record_is_refused(box):
    (box[0] / "remote" / "queue.jsonl.admission.json").write_text("{broken admission")
    _refused(box, "malformed admission")


def test_v9_ld002_a_malformed_verify_sample_is_refused(box):
    (box[0] / "remote" / "verify_sample.json").write_text("{broken sample")
    _refused(box, "malformed sample")


@pytest.mark.parametrize("name", list(RECORDS))
def test_v9_ld002_a_record_that_differs_from_the_sealed_one_is_refused_while_result_and_shards_stay(box, name):
    p = box[0] / "remote" / name
    p.write_text(p.read_text() + "\n")   # RESULT.json and every committed object are unchanged
    assert name in _refused(box, f"changed {name}")


def test_v9_ld002_a_missing_source_record_is_not_satisfied_by_a_stale_recovery_file(box):
    tmp = box[0]
    (tmp / "remote" / "queue.jsonl.admission.json").unlink()
    stale = tmp / "rec" / "run1"
    stale.mkdir(parents=True)
    (stale / "queue.jsonl.admission.json").write_text("{stale broken admission")
    _refused(box, "stale admission stands in for a missing source record")
    assert not (stale / "queue.jsonl.admission.json").exists()   # the stale same-name file was not kept


def test_v9_ld002_a_stale_state_in_the_recovery_folder_does_not_replace_a_failed_source_state(box):
    tmp = box[0]
    stale = tmp / "rec" / "run1"
    stale.mkdir(parents=True)
    (stale / "STATE").write_text("done 1 0\n")
    (tmp / "remote" / "STATE").unlink()
    _refused(box, "stale STATE stands in for a missing source STATE")


def test_v9_ld002_a_valid_handoff_still_completes_and_a_retry_moves_no_payload(box):
    tmp = box[0]
    stale = tmp / "rec" / "run1"
    stale.mkdir(parents=True)
    (stale / "queue.jsonl.orphan.bin").write_bytes(b"x")   # an ordinary orphan of an earlier copy is not a record and is not uploaded
    assert run_wrapper(box).returncode == 0
    assert not any(k.endswith("queue.jsonl.orphan.bin") for k in keys(tmp))
    (tmp / "calls.log").unlink()
    r = run_wrapper(box)
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(tmp, "put") == [] and calls(tmp, "get") == []


def _delivered_layout(tmp, with_pipeline):
    """V10-LD-001: the wrapper as the package ships it: 08_run_scripts holds only the operational copies, with no stream_v1.py or verify_sample.py beside or above it.
    The pinned checkout (LAB_REPO) is a separate folder."""
    import shutil
    d = tmp / "pkg" / "08_run_scripts"
    d.mkdir(parents=True)
    for n in ("mac_upload_and_readback.sh", "s3_put.sh", "transfer_tools.py", "readback_check.py", "verify_second_pack.py"):
        shutil.copy(HERE / n, d / n)
    pipe = HERE.parent                                              # teams/02-data-b/pipeline of the source tree
    lab = tmp / "lab" / "teams"
    if with_pipeline:
        (lab / "02-data-b").symlink_to(pipe.parent)
        shutil.copy(pipe.parent.parent / "01-data-a" / "pipeline" / "verify_sample.py", lab / "01-data-a" / "pipeline" / "verify_sample.py")
    return d


def test_the_delivered_package_layout_runs_with_validators_from_the_pinned_checkout(box):
    tmp, e = box
    d = _delivered_layout(tmp, True)
    import subprocess
    r = subprocess.run(["bash", str(d / "mac_upload_and_readback.sh"), "readback", "run1"], env=dict(e, STUB_MODE=""), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp / "bucket" / "pre__first_pack__run1__UPLOAD_COMPLETE.json").exists()
    again = subprocess.run(["bash", str(d / "mac_upload_and_readback.sh"), "readback", "run1"], env=dict(e, STUB_MODE=""), capture_output=True, text=True)
    assert again.returncode == 0 and "already complete" in again.stdout


def test_a_checkout_without_the_validators_stops_before_any_payload_is_pulled_or_sent(box):
    tmp, e = box
    d = _delivered_layout(tmp, False)
    import subprocess
    r = subprocess.run(["bash", str(d / "mac_upload_and_readback.sh"), "readback", "run1"], env=dict(e, STUB_MODE=""), capture_output=True, text=True)
    assert r.returncode == 1 and "stream_v1.py is not at" in r.stdout + r.stderr
    assert calls(tmp, "put") == [] and calls(tmp, "get") == [] and keys(tmp) == []


def test_a_malformed_request_in_the_pulled_records_is_refused_before_upload_in_the_delivered_layout(box):
    tmp, e = box
    d = _delivered_layout(tmp, True)
    import subprocess
    (tmp / "remote" / "queue.jsonl.request.json").write_text("[]")
    res = json.loads((tmp / "remote" / "RESULT.json").read_text())
    res["records"]["queue.jsonl.request.json"] = hashlib.sha256(b"[]").hexdigest()
    (tmp / "remote" / "RESULT.json").write_text(json.dumps(res))
    r = subprocess.run(["bash", str(d / "mac_upload_and_readback.sh"), "readback", "run1"], env=dict(e, STUB_MODE=""), capture_output=True, text=True)
    assert r.returncode == 1 and "request" in r.stdout + r.stderr
    assert calls(tmp, "put") == [] and keys(tmp) == []
