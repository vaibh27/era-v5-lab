"""s3_put.sh against a stub `aws` (a folder is the bucket), run under the caller's own `set -euo pipefail` (V2-PK-002): negative controls of the audit."""
import base64
import hashlib
import json
import os
import pathlib
import subprocess

import pytest

from aws_stub import STUB

HERE = pathlib.Path(__file__).resolve().parents[1]

@pytest.fixture
def env(tmp_path):
    stub = tmp_path / "aws"
    stub.write_text(STUB)
    stub.chmod(0o755)
    f = tmp_path / "f.bin"
    f.write_bytes(b"hello shard")
    e = dict(os.environ, STUB_BUCKET=str(tmp_path / "bucket"))
    return tmp_path, stub, f, e


def run_put(env, key="k/x.bin", mode="", file=None):
    tmp, stub, f, e = env
    e = dict(e, STUB_MODE=mode)
    script = f'set -euo pipefail; AWS=({stub} --profile p); S3_BUCKET=b; log() {{ echo "$*"; }}; die() {{ echo "DIE $*"; exit 1; }}; die_denied() {{ echo "DENIED $*"; exit 3; }}; source {HERE}/s3_put.sh; put {file or f} {key}'
    return subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True)


def test_a_new_key_is_uploaded(env):
    r = run_put(env)
    assert r.returncode == 0 and "uploaded" in r.stdout
    assert (env[0] / "bucket" / "k__x.bin").read_bytes() == b"hello shard"


def test_same_content_is_skipped_by_checksum(env):
    run_put(env)
    r = run_put(env)
    assert r.returncode == 0 and "same content" in r.stdout


def test_same_size_but_different_content_is_refused_not_skipped(env):
    run_put(env)
    other = env[0] / "g.bin"
    other.write_bytes(b"hello SHARD")                       # same size, other bytes
    r = run_put(env, file=other)
    assert r.returncode == 1 and "other content" in r.stdout
    assert (env[0] / "bucket" / "k__x.bin").read_bytes() == b"hello shard"   # untouched


def test_same_size_object_stored_without_a_checksum_is_compared_by_download(env):
    run_put(env)
    other = env[0] / "g.bin"
    other.write_bytes(b"hello SHARD")
    r = run_put(env, mode="nochecksum", file=other)
    assert r.returncode == 1
    assert run_put(env, mode="nochecksum").returncode == 0           # the real same bytes still pass


def test_access_denied_is_a_failure_with_its_own_exit_code(env):
    r = run_put(env, mode="deny")
    assert r.returncode == 3 and "denied" in r.stdout.lower()
    assert not (env[0] / "bucket" / "k__x.bin").exists()


@pytest.mark.parametrize("mode", ["head403", "neterr"])
def test_a_head_error_that_is_not_absence_stops_instead_of_uploading(env, mode):
    r = run_put(env, mode=mode)
    assert r.returncode == 1 and "not an absent key" in r.stdout
    assert not (env[0] / "bucket" / "k__x.bin").exists()


def test_the_harness_runs_under_errexit_like_the_real_caller(env):
    # V2-PK-002: the first test below failed before the fix because a normal 404 killed the script before the absent-key branch
    r = run_put(env)
    assert r.returncode == 0, r.stdout + r.stderr


def test_denied_put_keeps_the_object_absent_and_the_message(env):
    r = run_put(env, mode="deny")
    assert r.returncode == 3 and "Nothing is marked done" in r.stdout


def test_a_lost_race_with_the_same_content_succeeds(env):
    tmp, stub, f, e = env
    e["STUB_RACE_FILE"] = str(f)
    r = run_put(env, mode="race_same")
    assert r.returncode == 0 and "another writer with the same content" in r.stdout


def test_a_lost_race_with_other_content_fails_and_never_overwrites(env):
    tmp, stub, f, e = env
    other = tmp / "other.bin"
    other.write_bytes(b"someone else!")
    e["STUB_RACE_FILE"] = str(other)
    r = run_put(env, mode="race_diff")
    assert r.returncode == 1 and "other content" in r.stdout
    assert (tmp / "bucket" / "k__x.bin").read_bytes() == b"someone else!"


def test_the_same_size_race_loser_with_other_bytes_is_not_taken_as_same(env):
    tmp, stub, f, e = env
    other = tmp / "other.bin"
    other.write_bytes(b"hello SHARD")                     # same size as the local file
    e["STUB_RACE_FILE"] = str(other)
    r = run_put(env, mode="race_diff")
    assert r.returncode == 1 and "other content" in r.stdout


def test_a_nochecksum_object_with_the_same_bytes_passes_under_errexit(env):
    run_put(env)
    assert run_put(env, mode="nochecksum").returncode == 0


def test_a_file_over_the_declared_object_size_is_refused_before_any_request(env):
    tmp, stub, f, e = env
    e["MAX_PUT_BYTES"] = "5"
    r = run_put(env)
    assert r.returncode == 1 and "MAX_PUT_BYTES" in r.stdout and not (tmp / "bucket" / "k__x.bin").exists()
