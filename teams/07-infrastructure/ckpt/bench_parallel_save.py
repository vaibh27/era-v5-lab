"""Parallel save timing (T07 R3): the same state saved with V5_SAVE_THREADS=1 (serial) and N (parallel).

Run from teams/07-infrastructure/:
    python ckpt/bench_parallel_save.py --mb 1024 --threads 1 8 --remote /tmp/bench_store
    python ckpt/bench_parallel_save.py --mb 1024 --threads 1 8 --remote s3://bucket/bench   # V5_S3_* settings
    python ckpt/bench_parallel_save.py --mb 1024 --threads 1 8 --remote s3://bucket/bench --dry-run   # plan only

--mb is the size of the model weights per rank; AdamW adds two more copies (so state = 3 x --mb). At the
production config, pass the per-rank shard size. Prints one JSON line per thread count with the times of
checkpoint.committed: stall_s (training waits), write_s (local disk), upload_s, verify_s, commit_latency_s.
"""
import argparse
import json
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from ckpt.ckpt import Checkpointer  # noqa: E402
from common.events import read_all  # noqa: E402


class Loader:
    """The smallest loader the Checkpointer accepts: one global position."""
    def __init__(self):
        self.position = 0

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, d):
        self.position = d["position"]

    def next_batch_id(self):
        return str(self.position)


def hardware() -> str:
    """The hardware class for the numbers: how many GPUs or CPU cores, never a model or host name (TSAI, 4 Dec)."""
    if torch.cuda.is_available():
        return f"{torch.cuda.device_count()} GPU(s)"
    return f"CPU, {os.cpu_count()} cores"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=256, help="weights per rank in MiB (fp32)")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--remote", default=None, help="folder or s3://bucket/prefix (default: a temp folder)")
    ap.add_argument("--layers", type=int, default=16, help="weight tensors the state is split into")
    ap.add_argument("--dry-run", action="store_true", help="print what would be written where; no tensors, no store")
    a = ap.parse_args()
    side = int((a.mb * 2 ** 20 / 4 / a.layers) ** 0.5)
    gib = 3 * a.layers * side * side * 4 / 2 ** 30          # weights + two AdamW moments, fp32
    if a.dry_run:
        print(json.dumps({"dry_run": True, "remote": a.remote or "<temp folder>", "threads": a.threads,
                          "state_gib": round(gib, 3), "tensors": 3 * a.layers,
                          "writes": [f"bench-t{t}/main/step_00000001-e<epoch>/ (up to {t} .distcp files per rank)" for t in a.threads],
                          "hardware": hardware()}))
        return
    os.environ["V5_ASYNC_SAVE"] = "0"   # time the write directly (async only moves it off the training thread)
    tmp = tempfile.mkdtemp()
    remote = a.remote or os.path.join(tmp, "store")
    os.environ["V5_EVENTS_DIR"] = os.path.join(tmp, "events")
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(side, side, bias=False) for _ in range(a.layers)])
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(2, side)).sum().backward()
    optim.step()                         # AdamW moments exist, as in a real save
    for t in a.threads:
        os.environ["V5_SAVE_THREADS"] = str(t)
        run = f"bench-t{t}"
        ck = Checkpointer(run, os.path.join(tmp, "local"), remote, keep_local=1)
        assert ck.save(1, model, optim, Loader(), lambda m: 0.0) and ck.wait(), "save failed"
        # saves run one after another, so the newest commit event is this one
        e = [e for e in read_all(os.environ["V5_EVENTS_DIR"]) if e.get("event") == "checkpoint.committed"][-1]
        print(json.dumps({"threads": t, "store": e["store"], "hardware": hardware(), "state_gib": round(e["bytes"] / 2 ** 30, 3),
                          **{k: e[k] for k in ("stall_s", "write_s", "upload_s", "verify_s", "commit_latency_s")}}))


if __name__ == "__main__":
    main()
