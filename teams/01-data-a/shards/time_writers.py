r"""Timing step for the shard stage: tokens per second for each number of writers, on the machine the job will run on.

  python -I teams/01-data-a/shards/time_writers.py --input <run>/final --manifest <run>/pipeline_manifest.json \
      --tokenizer <tokenizer.json> --vocab-size N --eos-id ID --tokenizer-sha256 SHA [--special-start ID] \
      --dataset-version corpus-v1 --pack-table <pack table> \
      --work-dir out/time_writers --workers 1 8 16 32 [--pack code-go --pack en-dclm ...] [--strict] [--keep]

Why. stages.shards.workers (run_shards.py --workers N) writes N packs at once. A recommendation such as "workers": 32 comes
from one 12-core Mac (jobs/logs/2026-11-29-b5-shard-writer-twice-mac) and is to be measured on the job machine first: the
best number depends on the vCPUs the job really has, on its memory (a writer peaks at 1 to 4 GB on the sample) and on the
largest pack, which sets the shortest possible run. This script is that measurement. Run it before the job request names "workers".

How many writers really run. run_shards.py makes one job of each (split folder, pack) with its parts in order, and
ThreadPoolExecutor(max_workers=N) runs the jobs, so at most min(N, jobs) writers are ever alive. The script counts the jobs
for the arguments it passes on (--pack, --split, --pack-table, the way run_shards.py does), records concurrency = min(N, jobs)
for every row of the table and of timing.json, and divides tokens per second per writer by the concurrency, not by N. A count
N above the number of jobs adds no writer, and with RAYON_NUM_THREADS unset it only gives each writer fewer tokenizer threads
(CPUs / N), so its figures would lean against a large N: the script warns loudly on stderr for each such N, and with --strict
refuses (exit 2, nothing is written). Give it at least max(N) jobs: no --pack, or a --pack list that makes that many. It writes every part once per
count, so on a full final/ it takes hours (the job README gives corpus-v1's figures).

What it does. For each N in --workers it runs run_shards.py (in this process, --no-verify, so only the writing is timed) into
<work-dir>/w<N>, which must not exist yet, and prints one line per N: wall seconds, tokens, tokens per second, tokens per
second per writer (the figure #1010 gives), the highest peak memory of one writer and the running writers times it (an upper bound for the
run). The same shards must come out for every N: the script compares the files of each run (all but
shards_summary.json, which holds the timings) and says "identical" or "DIFFERENT" (exit 1). Every argument it does not know
(--vocab-size, --eos-id, --tokenizer-sha256, --split, --tokens, --validation-fraction, --any-tokenizer, ...) goes to run_shards.py unchanged. The shards of a run are
deleted once they are compared, unless --keep. A table is also written to <work-dir>/timing.json.

Threads. run_shards.py gives each writer CPUs / N tokenizer threads unless RAYON_NUM_THREADS is set, and it counts CPUs with
sched_getaffinity, which in a container can say the host's. The script prints both CPU counts, the variable and the container's
CPU limit (cgroup v2 cpu.max, or v1 cpu.cfs_quota_us / cpu.cfs_period_us: quota / period vCPUs, "max" when there is none,
"n/a" when the files are not there). On a pod limited by a quota (Runpod) both counts can be the host's; when the limit is
below them and the variable is not set, the script warns: set RAYON_NUM_THREADS (or --threads) explicitly on the job machine.
Set RAYON_NUM_THREADS=1 in the environment to time one thread per writer. The caller's variable is kept for every count.

Nothing here changes a shard: it only calls run_shards.py.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I does not put the script's folder on sys.path
import pack_table  # noqa: E402
import run_shards  # noqa: E402

SUMMARY = run_shards.SUMMARY
THREADS = "RAYON_NUM_THREADS"
CGROUP_ROOT = Path("/sys/fs/cgroup")  # where cgroup_cpu_limit looks; a test points it at a folder of its own


def cpus():
    """(CPUs this process may use, CPUs the machine has): they differ in a container."""
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return usable, os.cpu_count()


def _numbers(path):
    """The whitespace-separated words of a small file, or None when it is not there or unreadable."""
    try:
        return Path(path).read_text(encoding="utf-8").split()
    except OSError:
        return None


def cgroup_cpu_limit(root=None):
    """(vCPU limit, where it came from): a number of vCPUs (quota / period), "max" (no quota) or None (no cgroup file here).
    cgroup v2: <root>/cpu.max ("<quota|max> <period>"); v1: cpu.cfs_quota_us (-1 = none) and cpu.cfs_period_us, in <root>/cpu
    or <root>/cpu,cpuacct. Only the container's own cgroup is read: on a pod this is the pod's quota."""
    root = Path(CGROUP_ROOT if root is None else root)
    words = _numbers(root / "cpu.max")
    if words:
        if words[0] == "max":
            return "max", "cpu.max"
        try:
            quota, period = int(words[0]), int(words[1] if len(words) > 1 else 100000)
            if quota > 0 and period > 0:
                return round(quota / period, 2), "cpu.max"
        except ValueError:
            pass
        return None, "cpu.max (unreadable)"
    for folder in (root / "cpu", root / "cpu,cpuacct", root / "cpuacct,cpu"):
        quota, period = _numbers(folder / "cpu.cfs_quota_us"), _numbers(folder / "cpu.cfs_period_us")
        if quota and period:
            try:
                q, p = int(quota[0]), int(period[0])
            except ValueError:
                return None, "cpu.cfs_quota_us (unreadable)"
            return ("max", "cpu.cfs_quota_us") if q < 0 else (round(q / p, 2) if p > 0 else None, "cpu.cfs_quota_us")
    return None, "none found"


def count_jobs(input_dir, passthrough):
    """How many jobs run_shards.py will make for these arguments: one for each (split folder, pack) that --split leaves in and
    that has a row in the pack table (the others are reported as not_sharded or skipped and get no writer). Reads only the
    arguments that decide it (--pack, --split, --pack-table); the rest is run_shards.py's business."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pack", action="append", default=[])
    ap.add_argument("--split", choices=sorted(run_shards.SPLITS), default="train")
    ap.add_argument("--pack-table", type=Path, default=pack_table.TABLE)
    known, _ = ap.parse_known_args(passthrough)
    table = pack_table.load(known.pack_table)
    jobs = set()
    for split, pack, _ in run_shards.find_parts(input_dir, known.pack):
        if split in run_shards.SPLIT_FOLDERS and split not in run_shards.SPLITS[known.split]:
            continue
        try:
            pack_table.row(pack, table)
        except pack_table.PackTableError:
            continue
        jobs.add((split, pack))
    return len(jobs)


def split_all(passthrough):
    """True when --split all (or --split=all) is among the arguments passed on."""
    return "--split=all" in passthrough or any(a == "--split" and b == "all" for a, b in zip(passthrough, passthrough[1:]))


def files_digest(folder):
    """One sha256 over the name and sha256 of every file under `folder` except the summary (it holds the timings)."""
    h = hashlib.sha256()
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.name != SUMMARY):
        h.update(path.relative_to(folder).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def time_one(n, args, passthrough, work_dir, keep, jobs):
    """Run run_shards.py with n writers into <work_dir>/w<n>; the figures of that run. jobs: what count_jobs found, so that
    concurrency = min(n, jobs) writers were really alive and the per-writer rate divides by that."""
    out = work_dir / f"w{n}"
    if out.exists():
        raise SystemExit(f"time_writers: {out} exists already; use a new --work-dir")
    saved = os.environ.get(THREADS)  # the caller's value stands unless --threads replaces it; unset: run_shards.py uses CPUs / n
    if args.threads is not None:
        os.environ[THREADS] = str(args.threads)
    try:
        argv = ["--input", str(args.input), "--manifest", str(args.manifest), "--tokenizer", str(args.tokenizer),
                "--out", str(out), "--workers", str(n), "--no-verify", *passthrough]
        started = time.monotonic()
        code = run_shards.main(argv)
        wall = time.monotonic() - started
    finally:  # run_shards.py sets the variable itself for more than one writer: put the caller's value back after every count
        os.environ.pop(THREADS, None)
        if saved is not None:
            os.environ[THREADS] = saved
    summary = json.loads((out / SUMMARY).read_text(encoding="utf-8"))
    written = [e for e in summary["parts"].values() if e["status"] == "written"]
    tokens = sum(e["tokens"] for e in written)
    peaks = [e["peak_rss_mb"] for e in written if e.get("peak_rss_mb") is not None]
    wall = round(wall, 1)  # the rates are of the wall time the table shows
    concurrency = max(1, min(n, jobs))
    row = {"workers": n, "jobs": jobs, "concurrency": concurrency,
           "exit_code": code, "parts_written": len(written), "tokens": tokens, "wall_seconds": wall,
           "tokens_per_second": round(tokens / wall) if wall > 0 else None,
           "tokens_per_second_per_writer": round(tokens / wall / concurrency) if wall > 0 else None,
           "writer_seconds_sum": round(sum(e.get("seconds") or 0 for e in written), 1),
           "peak_writer_mib": max(peaks) if peaks else None, "peak_bound_mib": round(concurrency * max(peaks)) if peaks else None,
           "files_sha256": files_digest(out)}
    if not keep:
        shutil.rmtree(out)
    return row


def render(rows):
    lines = [f"{'workers':>7} {'running':>7} {'wall s':>9} {'tokens':>14} {'tokens/s':>12} {'per writer':>11} {'writer peak MiB':>16} "
             f"{'running x peak MiB':>19}"]
    for r in rows:
        lines.append(f"{r['workers']:>7} {r['concurrency']:>7} {r['wall_seconds']:>9} {r['tokens']:>14} {r['tokens_per_second'] or '-':>12} "
                     f"{r['tokens_per_second_per_writer'] or '-':>11} {r['peak_writer_mib'] or '-':>16} {r['peak_bound_mib'] or '-':>19}"
                     + (f"  <- only {r['jobs']} job(s): {r['workers']} writers were never alive" if r["workers"] > r["jobs"] else ""))
    return "\n".join(lines)


def oversubscribed(workers, jobs):
    """The counts that run_shards.py cannot give that many writers: more workers than (split, pack) jobs."""
    return [n for n in workers if n > jobs]


def cgroup_line(limit, source):
    return ("n/a (" + source + ")") if limit is None else ("none (cpu quota is max)" if limit == "max" else f"{limit} vCPU ({source})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Other arguments are passed to run_shards.py.")
    ap.add_argument("--input", type=Path, required=True, help="the run's final folder, as for run_shards.py")
    ap.add_argument("--manifest", type=Path, required=True, help="the run's pipeline_manifest.json")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the tokenizer.json (production: G3's frozen p1536)")
    ap.add_argument("--work-dir", type=Path, required=True, help="a new folder: one subfolder w<N> per writer count")
    ap.add_argument("--workers", type=int, nargs="+", required=True, metavar="N", help="the writer counts to time, e.g. 1 8 16 32")
    ap.add_argument("--threads", type=int, help=f"{THREADS} for every count (default: not set, so run_shards.py uses CPUs / N)")
    ap.add_argument("--keep", action="store_true", help="keep the shards of every count (default: delete them once compared)")
    ap.add_argument("--strict", action="store_true",
                    help="refuse (exit 2, nothing written) when a count in --workers is above the number of (split, pack) jobs, "
                         "which would run fewer writers than the count says (default: warn and go on)")
    args, passthrough = ap.parse_known_args(argv)
    if any(n < 1 for n in args.workers) or len(set(args.workers)) != len(args.workers):
        sys.exit("time_writers: --workers takes different whole numbers >= 1")
    if args.threads is not None and args.threads < 1:
        sys.exit("time_writers: --threads must be a whole number >= 1")
    for flag in ("--out", "--no-verify", "--in-process"):
        if flag in passthrough:
            sys.exit(f"time_writers: {flag} is set by this script")
    usable, total = cpus()
    limit, limit_source = cgroup_cpu_limit()
    threads_set = args.threads is not None or THREADS in os.environ
    print(f"CPUs this process may use: {'n/a' if usable is None else usable}; the machine's: {total}; cgroup CPU limit: "
          f"{cgroup_line(limit, limit_source)}; {THREADS}: "
          f"{args.threads if args.threads is not None else os.environ.get(THREADS, 'not set (run_shards.py uses CPUs / workers)')}")
    cpu_count = usable or total
    if isinstance(limit, float) and cpu_count and limit < cpu_count and not threads_set:
        print(f"time_writers: WARNING: the container is limited to {limit} vCPU but reports {cpu_count} CPUs, so run_shards.py would "
              f"give each writer {cpu_count} / N tokenizer threads, too many for the quota. Set {THREADS} or --threads explicitly "
              "on the job machine (and use the same value in the job).", file=sys.stderr)
    jobs = count_jobs(args.input, passthrough)
    too_many = oversubscribed(args.workers, jobs)
    if too_many:
        print(f"time_writers: WARNING: run_shards.py will make {jobs} job(s) (one for each split folder and pack, with --pack/--split "
              f"as given), so at most {jobs} writer(s) run at once; for --workers {' '.join(map(str, too_many))} the rows run "
              f"min(N, {jobs}) = {jobs} writer(s). A larger N then adds no writer, and with {THREADS} unset it only cuts each "
              "writer's tokenizer threads to CPUs / N, so its time would lean against a large N. Give it at least "
              f"{max(args.workers)} jobs: no --pack, or a --pack list that makes that many"
              f"{'' if split_all(passthrough) else ', or --split all'}.", file=sys.stderr)
        if args.strict:
            sys.exit(2)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in args.workers:
        row = time_one(n, args, passthrough, args.work_dir, args.keep, jobs)
        print(f"workers {n} ({row['concurrency']} running): {row['wall_seconds']} s, {row['tokens']} tokens, exit {row['exit_code']}", flush=True)
        rows.append(row)
    same = len({r["files_sha256"] for r in rows}) == 1 and len({r["tokens"] for r in rows}) == 1
    failed = [r["workers"] for r in rows if r["exit_code"] != 0 or r["tokens"] == 0]
    print(render(rows))
    if all(r["exit_code"] != 0 or r["tokens"] == 0 for r in rows):
        print("shards for every count: no shards to compare (no count wrote tokens)")
    else:
        print("shards for every count: " + ("identical" if same else "DIFFERENT"))
    print("This is a measurement on this machine and these packs; a 'workers' value in a job request is to be taken from it.")
    if too_many:
        print(f"time_writers: WARNING: the rows for workers {too_many} ran {jobs} writer(s) at most (see 'running'); do not read them "
              "as figures for that many writers.", file=sys.stderr)
    if failed:
        print(f"time_writers: run_shards.py failed or wrote no tokens with workers {failed}", file=sys.stderr)
    report = {"cpus_usable": usable, "cpus_total": total, "cgroup_vcpu_limit": limit, "cgroup_limit_source": limit_source,
              "jobs": jobs, "counts_above_jobs": too_many, "identical_shards": same, "rows": rows}
    (args.work_dir / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if same and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
