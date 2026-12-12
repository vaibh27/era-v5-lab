#!/usr/bin/env python3
"""V7-PA-001: a real-PyArrow memory canary for the decoded-input paths. Small fixtures that make a Parquet reader's memory jump (a size jump inside one row
group, repeated dictionary text, nested fan-out, one oversized record) are written, then read through the shared read policy (arrowtools.iter_sized) in a
CHILD process; the whole process tree's peak RSS, the elapsed time and the kept rows are measured and compared with a limit declared BEFORE the run.

    python3 memory_canary.py --limit-mb 1500 [--out RESULT.json] [--scale 1.0] [--stages STAGES.json] [--image-id ID]

V8-PA-001: the result is a RAW record with the identities of what was measured (this code, the shared read policy, the python and library versions, a hash of
the installed distributions, the image id and every fixture's sha256), and each measurement carries its sample count and largest gap. A measurement with too
few samples, a gap above 0.5 s or a zero peak is INVALID and the canary exits 2: a limit is never judged against it. With --stages the same fixtures also
go through the SELECTED stage list (stream_v1.run_stages: the extraction, conversion, cleaner and writer commands as deployed), the process tree is measured,
and the kept rows and the output tree digest are recorded.

Exit 1 when a fixture goes over the limit or loses rows. The limit is a per-worker figure from the selected host and its concurrency (host memory divided
by workers, less the OS); do not multiply workers until this fits. The numbers are measured, not claimed: run it on the deployed CPU image.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

READER = r'''
import sys, json
sys.path.insert(0, sys.argv[1])
import pyarrow.parquet as pq
import arrowtools as at
pf = pq.ParquetFile(sys.argv[2])
rows = peak_batch = 0
for batch in at.iter_sized(pf, at.READ_TARGET_BYTES, 8192):
    rows += batch.num_rows
    peak_batch = max(peak_batch, batch.nbytes)
print(json.dumps({"rows": rows, "peak_batch_mb": round(peak_batch / 1048576, 1)}))
'''


def _tree_rss_bytes(root_pid):
    """Resident bytes of a process and all its descendants, read from /proc (Linux). 0 where /proc is missing."""
    try:
        names = [d for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return 0
    parent, rss = {}, {}
    for d in names:
        try:
            st = open(f"/proc/{d}/stat").read()
            parent[int(d)] = int(st[st.rindex(")") + 2:].split()[1])
            for line in open(f"/proc/{d}/status"):
                if line.startswith("VmRSS:"):
                    rss[int(d)] = int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    tree, grow = {root_pid}, True
    while grow:
        grow = False
        for pid, ppid in parent.items():
            if ppid in tree and pid not in tree:
                tree.add(pid)
                grow = True
    return sum(rss.get(p, 0) for p in tree)


def run_measured(cmd):
    """Run cmd; return (returncode, stdout, stderr, peak tree RSS in MiB, seconds). The peak is SAMPLED every 10 ms (VmRSS of the process and its
    descendants), not taken from ru_maxrss, which a fork inherits from the parent's size."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = 0
    import threading
    out = {}
    t = threading.Thread(target=lambda: out.update(zip(("o", "e"), proc.communicate())))
    t.start()
    samples, max_gap, last = 0, 0.0, time.perf_counter()
    while t.is_alive():
        peak = max(peak, _tree_rss_bytes(proc.pid))
        now = time.perf_counter()
        samples, max_gap, last = samples + 1, max(max_gap, now - last), now
        time.sleep(0.01)
    t.join()
    run_measured.last = {"samples": samples, "max_gap_s": round(max_gap, 3)}   # V8-PA-001: how the peak was observed
    return proc.returncode, out.get("o", ""), out.get("e", ""), round(peak / 1048576, 1), time.perf_counter() - t0


MIN_SAMPLES, MAX_GAP_S = 5, 0.5


def measurement_valid(peak_mb, info, min_samples=MIN_SAMPLES):
    """V8-PA-001: a peak counts only when the process tree was really observed: a non-zero reading, enough samples and no long gap."""
    return peak_mb > 0 and info["samples"] >= min_samples and info["max_gap_s"] <= MAX_GAP_S


def argument_problem(limit_mb, scale, min_samples):
    """V9-PA-001: a limit or scale that is not a finite positive number, or a sample count below one, would let an unobserved or unbounded run pass: refuse it
    before any fixture runs."""
    import math
    for name, v in (("--limit-mb", limit_mb), ("--scale", scale)):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
            return f"{name} must be a finite number above zero (got {v!r})"
    if not isinstance(min_samples, int) or min_samples < 1:
        return f"--min-samples must be at least 1 (got {min_samples!r})"
    return None


def output_problem(kept_rows, expected_rows, declared_drops=0):
    """V9-PA-001: what a selected-stage run must produce. A stage that writes nothing, or fewer rows than the fixture holds minus the drops declared for it, has
    lost data: it fails, whatever its exit code and memory peak. `expected_rows` is the fixture's row count; `declared_drops` is how many rows the stage's
    policy is declared to remove (default none)."""
    if not kept_rows:
        return f"the stage produced no output rows (expected {expected_rows - declared_drops})"
    if kept_rows < expected_rows - declared_drops:
        return f"the stage kept {kept_rows} rows but {expected_rows - declared_drops} were expected ({declared_drops} drop(s) declared)"
    return None


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def identities(image_id):
    """What was measured: the canary and the read policy by hash, the interpreter and libraries by version, all installed distributions by one hash."""
    import importlib.metadata as md
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"])
    try:
        import pyarrow
        pa_v = pyarrow.__version__
    except ImportError:
        pa_v = None
    return {"code_sha256": _sha_file(Path(__file__)), "read_policy_sha256": _sha_file(HERE / "arrowtools.py"), "python": sys.version.split()[0], "pyarrow": pa_v,
            "dependencies_sha256": hashlib.sha256("\n".join(dists).encode()).hexdigest(), "dependencies": len(dists), "image_id": image_id}


def _out_rows_digest(out):
    """(rows, bytes, tree digest) of a stage output folder: rows are Parquet rows and JSONL lines."""
    rows = nbytes = 0
    h = hashlib.sha256()
    for f in sorted(x for x in Path(out).rglob("*") if x.is_file() and x.suffix != ".log"):
        nbytes += f.stat().st_size
        h.update(f"{f.relative_to(out).as_posix()}\0{_sha_file(f)}\n".encode())
        if f.suffix == ".parquet":
            import pyarrow.parquet as pq
            rows += pq.ParquetFile(str(f)).metadata.num_rows
        elif f.suffix == ".jsonl":
            rows += sum(1 for _ in open(f, "rb"))
    return rows, nbytes, h.hexdigest()


STAGE_RUNNER = r'''
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import stream_v1 as sv
stages = json.load(open(sys.argv[2]))
stages = stages["stages"] if isinstance(stages, dict) else stages
work, raw = Path(sys.argv[3]), Path(sys.argv[4])
out = sv.run_stages({"part": "canary-part", "files": [], "first_shard": 0}, raw, work, stages)
print(json.dumps({"out": str(out)}))
'''



def make_fixtures(root: Path, scale: float):
    import pyarrow as pa
    import pyarrow.parquet as pq
    mb = lambda n: max(1, int(n * scale))
    out = {}
    # a size jump inside ONE row group: many short texts, then a few huge ones
    texts = ["short"] * 4000 + ["x" * (mb(8) << 20) for _ in range(8)]
    pq.write_table(pa.table({"text": texts}), root / "size_jump.parquet", row_group_size=len(texts))
    out["size_jump"] = len(texts)
    # repeated dictionary text: one 200 KB string repeated, stored as a dictionary (small on disk, large decoded)
    big = "d" * (200 << 10)
    n = mb(600)
    pq.write_table(pa.table({"text": pa.array([big] * n).dictionary_encode()}), root / "dictionary.parquet", row_group_size=n, use_dictionary=True)
    out["dictionary"] = n
    # nested fan-out: a list column whose lists repeat a value
    fan = mb(2000)
    pq.write_table(pa.table({"text": ["t"] * fan, "parts": [["p" * 20000] * 50 for _ in range(fan)]}), root / "nested.parquet", row_group_size=fan)
    out["nested"] = fan
    # one oversized record
    pq.write_table(pa.table({"text": ["ok", "y" * (mb(256) << 20), "ok"]}), root / "oversized.parquet", row_group_size=3)
    out["oversized"] = 3
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit-mb", type=float, required=True, help="the per-worker peak RSS limit, declared before the run")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stages", type=Path, help="the SELECTED stage list (JSON): every fixture is also run through these deployed stages")
    ap.add_argument("--pipeline-dir", type=Path, default=HERE.parents[1] / "02-data-b" / "pipeline", help="where stream_v1.py is (for --stages)")
    ap.add_argument("--image-id", default=os.environ.get("CANARY_IMAGE_ID"), help="the deployed image id (or CANARY_IMAGE_ID); recorded in the raw result")
    ap.add_argument("--require-image-id", action="store_true", help="refuse to run without an image id")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    ap.add_argument("--declared-drops", type=Path, help="JSON {fixture: rows the selected stages are DECLARED to drop}; every other fixture must keep all its rows")
    a = ap.parse_args(argv)
    problem = argument_problem(a.limit_mb, a.scale, a.min_samples)
    if problem:   # V9-PA-001: before any fixture is written or run
        print(f"memory_canary: {problem}", file=sys.stderr)
        return 2
    if a.require_image_id and not a.image_id:
        print("memory_canary: --require-image-id needs --image-id or CANARY_IMAGE_ID", file=sys.stderr)
        return 2
    drops = json.loads(a.declared_drops.read_text()) if a.declared_drops else {}
    results, bad, invalid = [], [], []
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        expected = make_fixtures(root, a.scale)
        for name, rows in expected.items():
            path = root / f"{name}.parquet"
            rc, so, se, peak_mb, seconds = run_measured([sys.executable, "-I", "-c", READER, str(HERE), str(path)])
            info = dict(run_measured.last)
            row = {"fixture": name, "fixture_sha256": _sha_file(path), "expected_rows": rows, "peak_tree_rss_mb": peak_mb, "seconds": round(seconds, 2),
                   "file_mb": round(path.stat().st_size / 1048576, 1), **info, "measurement_valid": measurement_valid(peak_mb, info, a.min_samples)}
            if rc == 0:
                row.update(json.loads(so.strip().splitlines()[-1]))
            else:
                row["error"] = se[-300:]
            results.append(row)
            if not row["measurement_valid"]:
                invalid.append(name)
            elif rc != 0 or row.get("rows") != rows or peak_mb > a.limit_mb:
                bad.append(name)
            if a.stages:   # V8-PA-001: the same fixture through the selected, deployed stages (extraction, conversion, cleaner, writer)
                raw, work = root / f"raw-{name}", root / f"work-{name}"
                raw.mkdir()
                work.mkdir()
                (raw / path.name).write_bytes(path.read_bytes())
                rc2, so2, se2, peak2, sec2 = run_measured([sys.executable, "-I", "-c", STAGE_RUNNER, str(a.pipeline_dir), str(a.stages), str(work), str(raw)])
                info2 = dict(run_measured.last)
                srow = {"fixture": name, "path": "selected-stages", "stages_file_sha256": _sha_file(a.stages), "peak_tree_rss_mb": peak2, "seconds": round(sec2, 2), **info2,
                        "measurement_valid": measurement_valid(peak2, info2, a.min_samples)}
                if rc2 == 0:
                    outdir = Path(json.loads(so2.strip().splitlines()[-1])["out"])
                    r_, b_, dig = _out_rows_digest(outdir)
                    srow.update(kept_rows=r_, output_bytes=b_, output_tree_sha256=dig)
                    srow["declared_drops"] = int(drops.get(name, 0))
                    srow["output_problem"] = output_problem(r_, expected[name], srow["declared_drops"])
                else:
                    srow["error"] = se2[-400:]
                results.append(srow)
                if not srow["measurement_valid"]:
                    invalid.append(name + ":selected-stages")
                elif rc2 != 0 or peak2 > a.limit_mb or srow.get("output_problem"):
                    bad.append(name + ":selected-stages")
    doc = {"schema": "memory-canary-raw-v9", "limit_mb": a.limit_mb, "scale": a.scale, "identities": identities(a.image_id), "fixtures": results,
           "invalid_measurements": invalid, "over_limit_or_lost_rows": bad}
    if a.out:
        a.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc, indent=1))
    if invalid:
        return 2   # a limit is never judged against an unobserved process tree
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
