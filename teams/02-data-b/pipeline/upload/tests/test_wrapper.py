"""The real mac_upload_and_readback.sh `readback` run end to end against offline stubs for aws and rsync (V2-PK-002, PK-003, PK-009).
No cloud call is made. A fake lab loader replaces dataio.mixture.shards (the real one needs numpy and torch; it is not what is tested here)."""
import hashlib
import json
import os
import pathlib
import stat

import pytest

from aws_stub import STUB

HERE = pathlib.Path(__file__).resolve().parents[1]
FILES = {"RESULT.json": None, "corpus/shared/part 1/shard a.bin": b"alpha" * 100, "corpus/shared/part2/b.bin": b"beta" * 50, "META/x y.json": b"{}"}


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
                         "case \"$a\" in -e|--exclude) skip=1;; -*) ;; *) args+=(\"$a\");; esac; done\n"
                         "src=${args[0]#*:}; cp -R \"$src\"/. \"${args[1]}\"/\n")
    remote = tmp_path / "remote"
    files = []
    for rel, data in FILES.items():
        if data is None:
            continue
        p = remote / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        files.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest()})
    (remote / "RESULT.json").write_text(json.dumps({"problems": [], "files": files}))
    lab = tmp_path / "lab" / "teams" / "06-performance" / "dataio" / "mixture"
    lab.mkdir(parents=True)
    (lab.parent / "__init__.py").write_text("")
    (lab / "__init__.py").write_text("")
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
    assert "pre__first_pack__run1__corpus__shared__part 1__shard a.bin" in keys(tmp)
    rec = json.loads((tmp / "bucket" / "pre__first_pack__run1__UPLOAD_COMPLETE.json").read_text())
    total = sum(len(d) for d in FILES.values() if d) + (tmp / "remote" / "RESULT.json").stat().st_size
    assert rec["files"] == 4 and rec["bytes"] == total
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
    assert m["objects"] == 4 and m["put_requests"] == 4 and m["uploaded_bytes"] > 0 and m["downloaded_bytes"] == m["uploaded_bytes"]
    assert "p50_s" in m and "p95_s" in m
