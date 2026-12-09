#!/usr/bin/env python3
"""Loader wait with runtime.prefetch 0 vs 1, measured on the trainer's own batch path (G6, Sat 5 Dec 2026).

Why: @raj-harit-v2 on #1265, "Prefetch stays off by default until GPU loader wait is measured."
What is timed: Team 5's MixtureStream.next(device) (teams/05-architecture/harness/week2/mixture_source.py), the
call train_week2.py times as perf/batch_fetch_ms: loader.next() for the rows, then a copy to the GPU. Between two
fetches the GPU runs a fixed amount of work (bf16 matmuls, calibrated to --step-ms), the way a training step keeps
it busy while the prefetch thread builds the next batch.

Per (prefetch, step-ms) it reports loader wait (median, p90, max, mean), the step's wall time, scored tokens per
second, and peak RSS. It records no GPU or host name and no local path (lab PR rules 4 and 6).

Real shards (corpus-v1 or sample-v0):
    G6_SHARD_ROOT=<shard folder> python3 scripts/g6_prefetch_wait_bench.py --repo <era-v5-lab checkout> \
        --config teams/06-performance/configs/mixture/stage1_placeholder.yaml --out <result.json>
Dry run on the loader's synthetic test shards (no download), to check the script:
    python3 scripts/g6_prefetch_wait_bench.py --repo <checkout> --fixture --steps 20 --out <result.json>
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def absolute_config(path: Path, shard_root: str | None) -> dict:
    """The loader YAML as a dict with every path absolute (a dict config refuses relative paths)."""
    import yaml

    cfg = yaml.safe_load(path.read_text())
    base = path.parent

    def fix(v):
        v = os.path.expandvars(str(v))
        if "$" in v:
            raise SystemExit(f"{path.name}: {v!r} needs an environment variable that is not set (G6_SHARD_ROOT?)")
        p = Path(v).expanduser()
        return str(p if p.is_absolute() else (base / p).resolve())

    cfg["shards"]["roots"] = [fix(r) for r in cfg["shards"]["roots"]] if not shard_root else [shard_root]
    bt = cfg["byte_table"]                     # Team 4's .npz path, or a plain table {folder, sha256, dictionary_manifest}
    cfg["byte_table"] = (dict(bt, folder=fix(bt["folder"]), dictionary_manifest=fix(bt["dictionary_manifest"]))
                         if isinstance(bt, dict) else fix(bt))
    if cfg.get("sources_file"):
        cfg["sources_file"] = fix(cfg["sources_file"])
    w = cfg["weights"]
    if "file" in w:
        cfg["weights"] = {"file": fix(w["file"])}
    else:
        for e in w.get("always_on", []):
            if e.get("split_csv"):
                e["split_csv"] = fix(e["split_csv"])
    return cfg


def fixture_config(team6: Path, tmp: Path, rows: int, seq_len: int) -> dict:
    """The loader's own synthetic shard-v1 corpus (correctness/test_mixture_loader.py), longer docs."""
    sys.path.insert(0, str(team6 / "correctness"))
    from test_mixture_loader import PACKS, Corpus

    packs = PACKS                                       # ids are unique and below EOS: about 130k tokens in all
    c = Corpus(tmp / "fixture", packs=packs, max_len=280)
    return c.config(rows=rows, seq_len=seq_len)


class GpuStep:
    """bf16 matmuls sized so that `ms` of them keep the GPU busy, then a synchronize: the host waits idle in
    torch.cuda.synchronize, as it does at the end of a training step."""

    def __init__(self, torch, device, n=4096):
        self.torch, self.device = torch, device
        self.a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
        self.b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
        for _ in range(3):
            self._mm(5)
        t = time.perf_counter()
        self._mm(20)
        self.per_mm_ms = (time.perf_counter() - t) * 1000 / 20

    def _mm(self, k):
        for _ in range(k):
            self.a @ self.b
        self.torch.cuda.synchronize()

    def run(self, ms):
        if ms > 0:
            self._mm(max(1, round(ms / self.per_mm_ms)))


def stats(xs):
    s = sorted(xs)
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    return {"median": round(statistics.median(s), 3), "p90": round(p90, 3), "max": round(s[-1], 3),
            "mean": round(statistics.fmean(s), 3)}


def one(stream_cls, loader_cls, cfg, rows, seq_len, prefetch, step_ms, steps, warmup, gpu, torch, device):
    cfg = copy.deepcopy(cfg)
    cfg["runtime"]["prefetch"] = prefetch
    t0 = time.perf_counter()
    loader = loader_cls(cfg)
    startup_s = time.perf_counter() - t0
    stream = stream_cls(loader, rows, seq_len)
    wait, wall, scored = [], [], 0
    # Per-part split of one fetch: wrap (not copy) the trainer's own calls. loader.next() is what prefetch can hide;
    # split_fields and the copy to the GPU always run on the caller's thread. copy = fetch - next - split.
    part, nxt, spl, cpy = {}, [], [], []
    mod = sys.modules[stream_cls.__module__]
    orig_next, orig_split = loader.next, mod.split_fields

    def timed_next():
        t = time.perf_counter(); r = orig_next(); part["next"] = (time.perf_counter() - t) * 1000; return r

    def timed_split(b):
        t = time.perf_counter(); r = orig_split(b); part["split"] = (time.perf_counter() - t) * 1000; return r

    loader.next, mod.split_fields = timed_next, timed_split
    try:
        for i in range(warmup + steps):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            batch = stream.next(device)                 # the trainer's batch_fetch_ms
            fetch = (time.perf_counter() - tick) * 1000
            gpu.run(step_ms)
            done = (time.perf_counter() - tick) * 1000
            if i >= warmup:
                nxt.append(part["next"]); spl.append(part["split"])
                cpy.append(fetch - part["next"] - part["split"])
                wait.append(fetch)
                wall.append(done)
                scored += int((batch[1] != -100).sum())
    finally:
        mod.split_fields = orig_split
        loader.close()
    total_s = sum(wall) / 1000
    return {"prefetch": prefetch, "step_ms_target": step_ms, "steps": steps, "warmup": warmup,
            "startup_s": round(startup_s, 3), "loader_wait_ms": stats(wait),
            "parts_ms": {"loader_next": stats(nxt), "split_fields": stats(spl), "copy_to_gpu": stats(cpy)}, "step_wall_ms": stats(wall),
            "wait_share_of_wall": round(sum(wait) / sum(wall), 4) if sum(wall) else None,
            "scored_tokens_per_s": round(scored / total_s, 1) if total_s else None,
            "manifest": getattr(loader, "manifest", None), "config_sha256": getattr(loader, "config_sha256", None),
            "mix_notes": list(getattr(loader, "notes", []) or [])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="era-v5-lab checkout (class main)")
    ap.add_argument("--config", type=Path, help="loader YAML, relative to --repo or absolute")
    ap.add_argument("--fixture", action="store_true", help="use the loader's synthetic test shards (dry run)")
    ap.add_argument("--shard-root", help="shard folder (else the config's roots, with $G6_SHARD_ROOT)")
    ap.add_argument("--verify", choices=("size", "full"), help="shard check at start-up (default: the config's)")
    ap.add_argument("--allow-missing", action="store_true", help="set shards.missing=renormalise instead of the config's rule")
    ap.add_argument("--split-csv", type=Path, help="override always_on split_csv (relative to --repo or absolute)")
    ap.add_argument("--rows", type=int, help="rows per batch (default: the config's stage)")
    ap.add_argument("--seq-len", type=int, help="positions per row (default: the config's stage)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--step-ms", default="0,100,400", help="GPU work per step, comma list (0 = loader alone)")
    ap.add_argument("--repeats", type=int, default=2, help="runs per setting, prefetch order alternated")
    ap.add_argument("--torch-threads", type=int, help="torch.set_num_threads(N) before the run (default: torch's own, one per core)")
    ap.add_argument("--label", default="measured, one local GPU",
                    help='how the result is labelled in the JSON (e.g. "measured, one cloud GPU"); never a GPU or host name')
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.fixture == bool(a.config):
        ap.error("give exactly one of --config and --fixture")

    import torch
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (the copy to the device is part of the wait)")
    repo = a.repo.resolve()
    team6, harness = repo / "teams" / "06-performance", repo / "teams" / "05-architecture" / "harness"
    sys.path[:0] = [str(team6), str(harness)]
    from dataio.mixture import MixtureLoader
    from week2.mixture_source import MixtureStream

    tmp = tempfile.TemporaryDirectory(prefix="g6-prefetch-")
    if a.fixture:
        cfg = fixture_config(team6, Path(tmp.name), a.rows or 8, a.seq_len or 1024)
        source = "loader test fixture (synthetic shard-v1)"
    else:
        path = a.config if a.config.is_absolute() else repo / a.config
        cfg = absolute_config(path, a.shard_root)
        source = f"config {path.relative_to(repo) if path.is_relative_to(repo) else path.name}"
    if a.verify:
        cfg["shards"]["verify"] = a.verify
    if a.allow_missing:
        cfg["shards"]["missing"] = "renormalise"
    if a.split_csv and not a.fixture:
        import yaml

        split_p = a.split_csv if a.split_csv.is_absolute() else (repo / a.split_csv)
        w = cfg["weights"]
        if "file" in w:
            w = yaml.safe_load(Path(w["file"]).read_text())
        for e in w.get("always_on", []):
            if e.get("split_csv"):
                e["split_csv"] = str(split_p.resolve())
        cfg["weights"] = w
    stage = cfg["stages"][0]
    if a.rows or a.seq_len:
        cfg["stages"] = [{"from_batch": 0, "seq_len": a.seq_len or stage["seq_len"], "rows": a.rows or stage["rows"]}]
        cfg.pop("bounds", None)                         # bounds are set for the config's own batch size
    rows, seq_len = cfg["stages"][0]["rows"], cfg["stages"][0]["seq_len"]

    device = torch.device("cuda")
    gpu = GpuStep(torch, device)
    runs = []
    for step_ms in [float(x) for x in a.step_ms.split(",")]:
        for r in range(a.repeats):
            for prefetch in ((0, 1) if r % 2 == 0 else (1, 0)):
                res = one(MixtureStream, MixtureLoader, cfg, rows, seq_len, prefetch, step_ms, a.steps, a.warmup,
                          gpu, torch, device)
                res["repeat"] = r
                runs.append(res)
                w = res["loader_wait_ms"]
                print(f"step {step_ms:6.0f} ms  prefetch {prefetch}  repeat {r}: wait median {w['median']:8.2f} ms "
                      f"p90 {w['p90']:8.2f}  wall median {res['step_wall_ms']['median']:8.2f} ms  "
                      f"wait share {res['wait_share_of_wall']}  parts next/split/copy "
                      + "/".join(f"{res['parts_ms'][k]['median']:.2f}" for k in ("loader_next", "split_fields", "copy_to_gpu")),
                      flush=True)

    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()
        except OSError:
            return None

    script = Path(__file__).read_bytes()
    out = {"what": "mixture loader wait, runtime.prefetch 0 vs 1, MixtureStream.next(device) between fixed GPU steps",
           "label": a.label, "source": source, "rows": rows, "seq_len": seq_len,
           "repo_commit": git("rev-parse", "HEAD"), "repo_dirty": bool(git("status", "--porcelain", "--", "teams")),
           "script_sha256": hashlib.sha256(script).hexdigest(),
           "gpu_step": {"matmul": "bf16 4096 x 4096", "per_matmul_ms": round(gpu.per_mm_ms, 3)},
           "env": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                   "cpu_count": os.cpu_count(), "os": platform.system(),
                   "torch_threads": torch.get_num_threads()},
           "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "command": " ".join(["python3", "scripts/g6_prefetch_wait_bench.py"] +
                               [Path(x).name if x.startswith("/") else x for x in sys.argv[1:]]),
           "runs": runs}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out.name}")


if __name__ == "__main__":
    main()
