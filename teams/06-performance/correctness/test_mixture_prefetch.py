"""TSAI review of #991, item 3: an optional one-batch prefetch thread whose errors reach the caller, and per-rank
row hashes that rank 0 combines for the composition log. Written before the code.

What must hold with runtime.prefetch: 1
- the same batches, batch ids and states as without it (the state counts batches next() returned, never the one
  being built ahead);
- an error raised while building a batch ahead (a bad shard, CapReached) is raised again by next() at that batch,
  with the position unchanged, every time it is asked for; never earlier, never swallowed;
- load_state_dict and add_skip drop a batch built ahead; close() stops the thread.

What must hold for the log with dp_group (several processes): each rank hashes only its own rows; rank 0 combines
them into rows_sha256, the same value a single process writes; no rank builds the whole global batch.
next_batch_id() is unchanged (Team 7's contract: sha256 of the whole global batch, the same on every rank).
CPU, synthetic shards.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import pytest
import torch

from dataio.mixture import loader as ml
from test_mixture_loader import _contract, _with_bounds, corpus, run_to_cap  # noqa: F401  (corpus: fixture)

PKG = Path(__file__).resolve().parent.parent           # teams/06-performance
N = 24


def prefetching(cfg, on=1):
    return dict(cfg, runtime=dict(cfg["runtime"], prefetch=on))


def threads():
    return [t for t in threading.enumerate() if t.name.startswith("mixture-prefetch") and t.is_alive()]


def rows_sha256(global_batch: torch.Tensor) -> str:
    """The log's rows_sha256: sha256 over the sha256 digests of each row's bytes, in global row order."""
    return hashlib.sha256(b"".join(hashlib.sha256(r.numpy().tobytes()).digest() for r in global_batch)).hexdigest()


def test_prefetch_config(corpus):
    cfg = corpus.config()
    plain = ml.MixtureLoader(cfg)
    assert ml.MixtureLoader(prefetching(cfg, 0)).config_sha256 == plain.config_sha256
    on = ml.MixtureLoader(prefetching(cfg, 1))
    assert on.config_sha256 == plain.config_sha256                      # runtime: never part of the batches
    on.close()
    for bad in (2, -1, True, "1", 0.5):
        with pytest.raises(ValueError, match="runtime.prefetch"):
            ml.MixtureLoader(prefetching(cfg, bad))


def test_prefetch_gives_the_same_batches_ids_and_states(corpus):
    cfg = corpus.config()
    plain, ahead = ml.MixtureLoader(cfg), ml.MixtureLoader(prefetching(cfg))
    for _ in range(N):
        assert ahead.next_batch_id() == plain.next_batch_id()          # called while a batch is being built ahead
        assert ahead.state_dict() == plain.state_dict()                 # counts returned batches only
        assert torch.equal(ahead.next(), plain.next())
    assert threads()
    ahead.close()


def test_prefetch_resume_skip_and_reload_drop_the_batch_built_ahead(corpus):
    cfg = corpus.config()
    ref = [b for b in (lambda l: [l.next() for _ in range(N)])(ml.MixtureLoader(cfg))]
    a = ml.MixtureLoader(prefetching(cfg))
    for n in range(7):
        assert torch.equal(a.next(), ref[n])
    st = a.state_dict()                                                 # batch 7 is being built ahead
    b = ml.MixtureLoader(prefetching(cfg))
    b.load_state_dict(st)
    assert [torch.equal(b.next(), ref[n]) for n in range(7, 12)] == [True] * 5
    a.add_skip(2)                                                       # 7 and 8 skipped: 7 (built ahead) dropped
    assert torch.equal(a.next(), ref[9])
    a.load_state_dict(st)                                               # back to 7: the batch built ahead (10) dropped
    assert torch.equal(a.next(), ref[7])
    for x in (a, b):
        x.close()


def test_team7_contract_with_prefetch(corpus):
    cfg = prefetching(corpus.config())
    made = []

    def factory(r, w):
        made.append(ml.MixtureLoader(cfg, dp_rank=r, dp_world=w))
        return made[-1]

    for world in (1, 2):
        assert _contract().check(factory, world=world) == []
    for x in made:
        x.close()


def test_a_worker_error_reaches_next_at_its_batch(corpus, monkeypatch):
    """A bad shard while batch 5 is built ahead: next() for 0..4 is untouched, next() for 5 raises the same error
    (from the worker thread), again on a retry, with the position at 5; once the shard is good, batch 5 comes."""
    cfg = corpus.config()
    ref = [ml.MixtureLoader(cfg).global_batch(n) for n in range(8)]
    real, where, target = ml.MixtureLoader.rows, [], 5

    def rows(self, lay, which):
        if lay.n == target:
            where.append(threading.current_thread().name)
            raise OSError(f"bad shard while reading batch {lay.n}")
        return real(self, lay, which)

    monkeypatch.setattr(ml.MixtureLoader, "rows", rows)
    a = ml.MixtureLoader(prefetching(cfg))
    for n in range(target):
        assert torch.equal(a.next(), ref[n])                            # nothing raised early
    notes = []
    for _ in range(2):
        with pytest.raises(OSError, match=f"bad shard while reading batch {target}") as err:
            a.next()
        notes.append(getattr(err.value, "__notes__", []))
        assert a.position == target and a.state_dict()["position"] == target
    assert notes[0] == [f"raised while building batch {target} ahead in the prefetch thread (runtime.prefetch: 1)"]
    assert notes[1] == []                                               # the retry was built inline
    assert where and where[0].startswith("mixture-prefetch")            # the first failure was in the worker
    monkeypatch.setattr(ml.MixtureLoader, "rows", real)
    assert torch.equal(a.next(), ref[target]) and torch.equal(a.next(), ref[target + 1])
    a.close()


def test_a_worker_error_on_a_skipped_batch_is_dropped_with_it(corpus, monkeypatch):
    cfg = corpus.config()
    ref = [ml.MixtureLoader(cfg).global_batch(n) for n in range(6)]
    real = ml.MixtureLoader.rows
    monkeypatch.setattr(ml.MixtureLoader, "rows",
                        lambda self, lay, which: (_ for _ in ()).throw(OSError("bad")) if lay.n == 3
                        else real(self, lay, which))
    a = ml.MixtureLoader(prefetching(cfg))
    for _ in range(3):
        a.next()
    a.add_skip(1)                                                       # the failed batch is never asked for
    assert torch.equal(a.next(), ref[4])
    a.close()


def test_cap_reached_ahead_is_raised_at_its_batch(corpus):
    cfg = corpus.config(caps={"max_source_passes": 2})
    stop = run_to_cap(ml.MixtureLoader(cfg))
    a = ml.MixtureLoader(prefetching(cfg))
    for _ in range(stop):
        a.next()                                                        # CapReached is built ahead after stop - 1
    for _ in range(2):
        with pytest.raises(ml.CapReached):
            a.next()
        assert a.position == stop
    a.close()


def test_bounds_with_prefetch_warn_and_stop_as_without(corpus):
    cfg = corpus.config(rows=8, seq_len=256)
    plain = ml.MixtureLoader(cfg)
    tight = _with_bounds(cfg, plain, 1.0, 100)                          # lanes swing more than 1 point per batch
    got = {}
    for on in (0, 1):
        a = ml.MixtureLoader(prefetching(tight, on))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            [a.next() for _ in range(12)]
        got[on] = [(str(x.message), x.filename) for x in w]
        a.close()
    assert got[0] and got[1] == got[0]                                  # same warnings, raised in next() (main thread)
    first = int(got[0][0][0].split()[1])
    stop = ml.MixtureLoader(prefetching(_with_bounds(cfg, plain, 1.0, 100, on="error")))
    for _ in range(first):
        stop.next()
    with pytest.raises(ml.ShareOutOfBounds, match=f"batch {first}:"):
        stop.next()
    assert stop.position == first
    stop.close()


def test_close_stops_the_thread_and_next_still_works(corpus):
    cfg = corpus.config()
    ref = [ml.MixtureLoader(cfg).global_batch(n) for n in range(3)]
    before = set(threads())
    a = ml.MixtureLoader(prefetching(cfg))
    assert torch.equal(a.next(), ref[0])
    assert set(threads()) - before
    a.close()
    assert not set(threads()) - before
    assert torch.equal(a.next(), ref[1]) and torch.equal(a.next(), ref[2])   # inline after close
    a.close()                                                           # twice is fine


def test_log_rows_sha256(corpus, tmp_path):
    """One process: every log line has rows_sha256 (combinable from per-rank row hashes) and batch_sha256 (the
    whole batch, as next_batch_id); the same lines with and without prefetch."""
    cfg = corpus.config()
    one = ml.MixtureLoader(cfg)
    lines = {}
    for on in (0, 1):
        log = tmp_path / f"log{on}.jsonl"
        a = ml.MixtureLoader(prefetching(cfg, on), log_path=log)
        for _ in range(N):
            a.next()
        a.close()
        lines[on] = [json.loads(x) for x in log.read_text().splitlines()[1:]]
    assert lines[1] == lines[0] and [x["batch"] for x in lines[0]] == list(range(N))
    for x in lines[0]:
        g = one.global_batch(x["batch"])
        assert x["rows_sha256"] == rows_sha256(g) and x["batch_sha256"] == ml.batch_sha256(g)


WORKER = r'''
import json, os, sys
import torch.distributed as dist
from dataio.mixture import loader as ml
cfg, out, mode, steps = json.loads(open(sys.argv[1]).read()), sys.argv[2], sys.argv[3], int(sys.argv[4])
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
dist.init_process_group("gloo", rank=rank, world_size=world)
log = os.environ["G6_TEST_LOG"] if (mode == "log" or (mode == "mismatch" and rank == 0)) else None
calls = []
real = ml.MixtureLoader.global_batch
ml.MixtureLoader.global_batch = lambda self, n: (calls.append(n), real(self, n))[1]
res = {"rank": rank}
try:
    a = ml.MixtureLoader(cfg, dp_rank=rank, dp_world=world, log_path=log, dp_group=dist.group.WORLD)
    res["batches"] = [ml.batch_sha256(a.next()) for _ in range(steps)]
    res["rows"] = [[ml.batch_sha256(r) for r in a.batch(n)] for n in range(steps)]
    a.close()
    res["global_batch_calls"] = len(calls)
except ValueError as e:
    res["error"] = str(e)
json.dump(res, open(out + f".{rank}", "w"))
dist.destroy_process_group()
'''


def _run_ranks(tmp_path, cfg, mode, steps, world=2):
    script, conf, log = tmp_path / "rank_worker.py", tmp_path / "cfg.json", tmp_path / "ranks.jsonl"
    script.write_text(WORKER)
    conf.write_text(json.dumps(cfg))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    procs = []
    for r in range(world):
        env = dict(os.environ, RANK=str(r), WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                   PYTHONPATH=str(PKG), G6_TEST_LOG=str(log))
        procs.append(subprocess.Popen([sys.executable, str(script), str(conf), str(tmp_path / "res"), mode,
                                       str(steps)], env=env, cwd=PKG))
    for p in procs:
        assert p.wait(timeout=300) == 0
    return [json.loads((tmp_path / f"res.{r}").read_text()) for r in range(world)], log


@pytest.mark.parametrize("on", [0, 1])
def test_ranks_hash_their_own_rows_and_rank_0_combines(corpus, tmp_path, on):
    """Two processes (gloo), dp_group given: rank 0's log equals a single process's log except batch_sha256 (no
    rank holds the whole batch), and no rank builds the whole global batch."""
    cfg, steps = prefetching(corpus.config(), on), 10
    ranks, log = _run_ranks(tmp_path, cfg, "log", steps)
    single = tmp_path / "single.jsonl"
    one = ml.MixtureLoader(cfg, log_path=single)
    ref = [one.next() for _ in range(steps)]
    one.close()
    assert all(r["global_batch_calls"] == 0 for r in ranks)
    for n in range(steps):
        assert [ranks[r]["batches"][n] for r in range(2)] == [ml.batch_sha256(ref[n][r::2]) for r in range(2)]
    got = [json.loads(x) for x in log.read_text().splitlines()]
    want = [json.loads(x) for x in single.read_text().splitlines()]
    assert got[0] == want[0]                                            # header
    assert [{k: v for k, v in x.items() if k != "batch_sha256"} for x in want[1:]] == got[1:]
    assert all("batch_sha256" not in x for x in got[1:])


def test_log_path_must_be_given_on_every_rank_with_dp_group(corpus, tmp_path):
    ranks, _ = _run_ranks(tmp_path, corpus.config(), "mismatch", 1)
    assert all("log_path" in r.get("error", "") for r in ranks)
