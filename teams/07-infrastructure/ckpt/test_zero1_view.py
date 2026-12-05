"""Checkpoints on the production layout for the first V5 run (TSAI, 4 Dec): ZeRO-1 + LogicalView sharded save.

CPU only, gloo, 2 ranks; about 2 min. Runs as is:
    cd teams/07-infrastructure
    python -m pytest -v ckpt/test_zero1_view.py
Each test runs twice: on a folder store, and on S3 through a moto server the test starts itself (pip install
"moto[server]" boto3). The review repository (public) is cloned at REVIEW_SHA and review_fixes.patch
(the same parallel save as ckpt/ckpt.py here) is applied. To use another checkout: V5_REVIEW_REPO=<path>.
V5_TEST_REMOTE=s3://bucket/prefix runs the S3 case on that store instead of moto.

In simple words: under ZeRO-1 each GPU keeps only its share of the optimizer state. The checkpoint must save every
share (no rank's share lost), and a restart must continue on exactly the same loss curve, on the same number of
GPUs or on fewer. Expert parallelism is not covered: v5/dist/ep.py is not in the review repository.
"""
import json
import os
import socket
import struct
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "zero1_view_worker.py")
REVIEW_URL = "https://github.com/theschoolofai/era-v5-review-team-07"
REVIEW_SHA = "7681526730f3c1741c0790c412887c22ae254488"


@pytest.fixture(scope="session")
def review_repo(tmp_path_factory):
    """V5_REVIEW_REPO if set, else the review repository cloned at REVIEW_SHA with our parallel-save patch."""
    if os.environ.get("V5_REVIEW_REPO"):
        return os.environ["V5_REVIEW_REPO"]
    d = str(tmp_path_factory.mktemp("review") / "repo")
    try:
        subprocess.run(["git", "clone", "-q", REVIEW_URL, d], check=True, timeout=300, capture_output=True)
        subprocess.run(["git", "-C", d, "checkout", "-q", REVIEW_SHA], check=True, capture_output=True)
    except (subprocess.SubprocessError, OSError) as e:
        pytest.skip(f"cannot clone {REVIEW_URL} ({e}); set V5_REVIEW_REPO to a checkout")
    subprocess.run(["git", "-C", d, "apply", os.path.join(HERE, "review_fixes.patch")], check=True)
    return d


@pytest.fixture(scope="session")
def moto_endpoint():
    """A moto S3 server for the run (ThreadedMotoServer), bucket v5-ckpt; its URL for the worker processes."""
    pytest.importorskip("boto3")
    server = pytest.importorskip("moto.server")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = server.ThreadedMotoServer(ip_address="127.0.0.1", port=port, verbose=False)
    srv.start()
    url = f"http://127.0.0.1:{port}"
    import boto3
    boto3.client("s3", endpoint_url=url, region_name="us-east-1", aws_access_key_id="test",
                 aws_secret_access_key="test").create_bucket(Bucket="v5-ckpt")
    yield url
    srv.stop()


def rdzv():
    """127.0.0.1 and a free port, not --standalone (the host name may not resolve)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return ["--master-addr", "127.0.0.1", "--master-port", str(s.getsockname()[1])]


@pytest.fixture(params=["folder", "s3"])
def run(request, tmp_path, monkeypatch, review_repo):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    extra = {"V5_REVIEW_REPO": review_repo}
    if request.param == "folder":
        remote = str(tmp_path / "store")
    elif os.environ.get("V5_TEST_REMOTE", "").startswith("s3://"):
        remote = f"{os.environ['V5_TEST_REMOTE'].rstrip('/')}/{tmp_path.name}"
    else:
        remote = f"s3://v5-ckpt/{tmp_path.name}"
        extra.update(V5_S3_ENDPOINT=request.getfixturevalue("moto_endpoint"), V5_S3_REGION="us-east-1",
                     V5_S3_ACCESS_KEY="test", V5_S3_SECRET_KEY="test")   # moto's dummy keys, not real ones

    def go(name, *args, world=2, threads="1", async_save="0", gpu=False):
        out = tmp_path / f"{name}.json"
        cmd = [WORKER] if world == 1 else ["-m", "torch.distributed.run", *rdzv(), f"--nproc_per_node={world}", WORKER]
        env = dict(os.environ, **extra, V5_SAVE_THREADS=threads, V5_ASYNC_SAVE=async_save,
                   OMP_NUM_THREADS="1")   # torchrun sets 1; the checkpoint env check compares it
        env.update(V5_ZERO1_BACKEND="nccl") if gpu else env.update(CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([sys.executable, *cmd, "--ckpt-local", str(tmp_path / f"local_{name}"), "--ckpt-remote", remote,
                            "--ckpt-out", str(out), *map(str, args)], env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(out.read_text())
    go.remote, go.store = remote, request.param
    return go


@pytest.mark.parametrize("threads,async_save", [("1", "0"), ("4", "0"), ("4", "1")])
def test_zero1_kill_and_resume_is_bit_equal(run, threads, async_save):
    """Save at step 6 under ZeRO-1, stop, start again on 2 ranks: steps 7-12 give the same loss bits as a run that
    never stopped. Serial and parallel save (V5_SAVE_THREADS), blocking and async."""
    straight = run("straight", "--ckpt-run-id", "s", "--ckpt-steps", 12, threads=threads, async_save=async_save)
    assert straight["optims"] == ["ZeroMuon", "ZeroAdamW"]
    first = run("first", "--ckpt-run-id", "r", "--ckpt-steps", 6, "--ckpt-save-at", 6, threads=threads, async_save=async_save)
    resumed = run("resumed", "--ckpt-run-id", "r", "--ckpt-steps", 12, "--ckpt-resume", threads=threads, async_save=async_save)
    assert resumed["restore"]["step"] == 6
    assert first["data_files"] == 2 * int(threads)      # 2 ranks x V5_SAVE_THREADS files: the save really ran parallel
    assert {**first["losses"], **resumed["losses"]} == straight["losses"]


def test_zero1_state_is_sharded_and_every_share_saved(run):
    """Rank 0 holds only part of the optimizer state (ZeRO-1), yet the checkpoint has all of it: a restore on 1
    rank with plain Muon/AdamW (the state gathered back to one owner) continues on the same curve as 2 ranks."""
    one = run("one", "--ckpt-run-id", "one", "--ckpt-steps", 1, world=1)
    straight = run("straight", "--ckpt-run-id", "s", "--ckpt-steps", 8)
    assert straight["rank0_state_tensors"] < one["rank0_state_tensors"]
    run("first", "--ckpt-run-id", "w", "--ckpt-steps", 4, "--ckpt-save-at", 4)
    down = run("down", "--ckpt-run-id", "w", "--ckpt-steps", 8, "--ckpt-resume", world=1)
    assert down["restore"]["step"] == 4 and down["restore"].get("resharded") is True
    assert down["rank0_state_tensors"] == one["rank0_state_tensors"]   # every rank's share is back on the one rank
    # World 1 sums the batch in another order than 2 ranks + all-reduce, so not bit for bit. Step 5 is the restored
    # weights, step 6 the first update with the restored optimizer state: both within 1e-5. Later steps drift as two
    # runs with no checkpoint do (1 vs 2 ranks differ by up to ~2.5e-5 by step 7): within 1e-4.
    for step, bits in down["losses"].items():
        a, b = _f(bits), _f(straight["losses"][step])
        assert abs(a - b) <= (1e-5 if int(step) <= 6 else 1e-4) * abs(b), (step, a, b)


def _f(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


@pytest.mark.parametrize("saved,restored", [(2, 3), (3, 2), (2, 4), (4, 2)])
def test_zero1_reshard_to_another_world_size(run, saved, restored):
    """ZeRO-1 state saved on one world size restores on another, uneven splits included (3 ranks): every share is
    found under its logical key. Steps 5-6 within 1e-5 of the run that never stopped (only the summation order
    differs). The folder store is enough here: S3 is covered by the tests above."""
    if run.store != "folder":
        pytest.skip("reshard covered on the folder store")
    straight = run("straight", "--ckpt-run-id", "s", "--ckpt-steps", 6, world=saved)
    run("first", "--ckpt-run-id", "w", "--ckpt-steps", 4, "--ckpt-save-at", 4, world=saved)
    moved = run("moved", "--ckpt-run-id", "w", "--ckpt-steps", 6, "--ckpt-resume", world=restored)
    assert moved["restore"]["step"] == 4 and moved["restore"].get("resharded") is True
    for step in ("5", "6"):
        a, b = _f(moved["losses"][step]), _f(straight["losses"][step])
        assert abs(a - b) <= 1e-5 * abs(b), (saved, restored, step, a, b)


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="needs 2 CUDA GPUs (NCCL); the same steps run on CPU (gloo) above")
def test_zero1_nccl_kill_and_resume_is_bit_equal(run):
    """The GPU run (needs GPU run): ZeRO-1 + LogicalView on 2 GPUs over NCCL, parallel async save. Same checks as the
    gloo test: steps 7-12 after a restart give the same loss bits as a run that never stopped."""
    straight = run("straight", "--ckpt-run-id", "s", "--ckpt-steps", 12, threads="4", async_save="1", gpu=True)
    run("first", "--ckpt-run-id", "r", "--ckpt-steps", 6, "--ckpt-save-at", 6, threads="4", async_save="1", gpu=True)
    resumed = run("resumed", "--ckpt-run-id", "r", "--ckpt-steps", 12, "--ckpt-resume", threads="4", async_save="1",
                  gpu=True)
    assert resumed["restore"]["step"] == 6
    assert resumed["losses"] == {k: v for k, v in straight["losses"].items() if int(k) > 6}
