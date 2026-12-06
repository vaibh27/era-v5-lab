"""R1 alarms (TSAI, G8 3 Dec, and the 08 closure list, 4 Dec 19:20 IST): no new step for 10 minutes, node lost (a
Spot node taken away), a data part that fails twice, and a worker with no event, plus a watcher that runs them with
the row rules of alarms.py (loss spike, NaN or Inf, tokens/s drop).

Every rule in `alarms.py` runs when a metrics row arrives. A hung trainer writes no rows, so none of them runs. The
two rules here check the clock instead: the watcher calls `check(now)` every `interval_s` (60 s).

no_new_step (page)
    Tracks the newest metrics row: its `time` (MetricsWriter writes one per row) or, for a row without one, the
    clock when the watcher read it. Fires once when `now - that time >= stall_s` (default 600 s), naming the last
    step. Any later row re-arms it. It is armed only after the first row, so a slow model load or restore before the
    first step does not page; past `final_step` (the run's last step, if given) it stays quiet.
    Rows reach the file in flushes (MetricsWriter: every 10 steps; Team 5's own JsonWriter: every
    `flush_every_steps`, with no `time` field). With `time`, the stall counts from the newest step on disk; without
    it, from when the watcher read that step, so the page can come up to one check (60 s) later. Steps still in the
    writer's buffer are not on disk, so in a healthy run the newest row on disk can be one flush interval old:
    stall_s must be well above one flush interval, or a healthy run pages.

node_lost (page)
    Tracks when each node last wrote an event line (`v5-event/1`, as `common/events.py` writes them to
    `$V5_EVENTS_DIR`). A node is lost when it has written nothing for `lost_s` (default 300 s) while at least one
    other node wrote in that time. Fires once per node and re-arms when that node writes again. When every node goes
    quiet at once, nothing fires here: that is a stop or a hang, which no_new_step pages.
    Checkpoint lines are minutes apart, so each node needs a steady line: call `node_beacon()` once per step; it
    writes `node.alive` at most once per `every_s` (60 s). A node is named by its `node` field (NODE_RANK,
    GROUP_RANK or SLURM_NODEID), else by the order it was first seen: never by hostname.

data_part_failed (page)
    Data-run parts (Team 2's stream_v1.py). Its store keeps `state/<part>.json` per part: status and attempt; every
    try of a part adds 1 to attempt, and a try that fails writes status "failed". The rule fires once per part when a
    part is "failed" at attempt `fail_limit` (2) or later: it has failed twice, across runs too, and its data is not
    in the run. It also counts `part.failed` / `data.part.failed` event lines that carry `part` (one per attempt).

worker_no_event (page)
    Data-run workers. Each worker writes `worker.alive` with its `worker` id (`worker_beacon(id)`, at most once a
    minute). Fires once per worker that has written no event for `silent_s` (default 600 s), and, for each worker
    named in `expected` (the launcher's worker ids), when it has written none since the watch started. A worker that
    writes `worker.done` or `worker.stopped` is no longer watched (idle shutdown at the end of the run). Re-arms
    when the worker writes again. node_lost ignores lines that carry `worker`, so the two rules never mix.

Watcher
    Reads new lines from metrics.jsonl and the events directory (whole lines only; a torn last line waits for the
    next read), runs the rows through `alarms.AlarmMonitor` (loss spike, NaN or Inf, tokens/s drop, ...) and then
    the two clock rules. Each alarm is printed as one JSON line in the shape `alarms.py` prints, so
    `clickhouse/load_run_events.py --alarms` loads it as it is, and is passed to `notify.Router`.

Usage:
    python -I r1_rules.py --metrics run/metrics.jsonl --events $V5_EVENTS_DIR --run-id <run> --dry-run
    python -I r1_rules.py --metrics run/metrics.jsonl --events $V5_EVENTS_DIR --run-id <run> > alarms.jsonl
    python -I r1_rules.py --metrics run/metrics.jsonl --once --dry-run   (one read and one check, then exit)
    python -I r1_rules.py --parts <store>/state --events $V5_EVENTS_DIR --expect-workers w0,w1 --dry-run   (data run)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from alarms import AlarmMonitor  # noqa: E402

RULES = ("no_new_step", "node_lost", "data_part_failed", "worker_no_event")
PART_FAILED_EVENTS = ("part.failed", "data.part.failed")
WORKER_END_EVENTS = ("worker.done", "worker.stopped")
FAIL_LIMIT = 2
SILENT_S = 600.0
EVENT_SCHEMA = "v5-event/1"
STALL_S = 600.0
LOST_S = 300.0
INTERVAL_S = 60.0
BEACON_S = 60.0
NODE_ENV = ("NODE_RANK", "GROUP_RANK", "SLURM_NODEID")


def _finite(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _step(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _event_time(val):
    """v5-event time (ISO 8601 UTC, '...Z') -> Unix seconds, or None."""
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class NoNewStepMonitor:
    """Page when no new metrics row has arrived for stall_s seconds."""

    def __init__(self, stall_s=STALL_S, final_step=None):
        if stall_s <= 0:
            raise ValueError("stall_s must be > 0")
        self.stall_s = float(stall_s)
        self.final_step = final_step
        self.last_step = None
        self.last_time = None
        self._fired = False

    def observe(self, row, now):
        """One metrics row, read at clock time `now`."""
        step = _step(row.get("step"))
        if step is None:
            return
        t = _finite(row.get("time"))
        if t is None or t > now:   # no time, or a clock ahead of ours: use the time we read it
            t = now
        if self.last_time is None or t >= self.last_time:
            self.last_time = t
            self.last_step = step
            self._fired = False

    def check(self, now):
        if self.last_time is None or self._fired:
            return []
        if self.final_step is not None and self.last_step >= self.final_step:
            return []
        age = now - self.last_time
        if age < self.stall_s:
            return []
        self._fired = True
        return [{
            "step": self.last_step, "metric": "step", "rule": "no_new_step", "severity": "page",
            "value": round(age, 1), "stall_s": self.stall_s,
            "detail": f"no new step for {age:.0f} s (limit {self.stall_s:.0f} s); last step {self.last_step}",
        }]


class NodeLostMonitor:
    """Page when one node stops writing event lines while the others go on."""

    def __init__(self, lost_s=LOST_S):
        if lost_s <= 0:
            raise ValueError("lost_s must be > 0")
        self.lost_s = float(lost_s)
        self._last = {}       # node key -> last seen time
        self._index = {}      # host-only key -> node index shown in alarms
        self._host_nodes = {} # host -> set of known node indices on that host
        self._fired = set()

    def _node_int(self, rec):
        node = rec.get("node")
        if node is not None and not isinstance(node, bool):
            try:
                return int(node)
            except (TypeError, ValueError):
                pass
        return None

    def _name(self, key):
        if key[0] == "node":
            return key[1]
        if key not in self._index:
            used = {k[1] for k in self._last if k[0] == "node"} | set(self._index.values())
            idx = 0
            while idx in used:
                idx += 1
            self._index[key] = idx
        return self._index[key]

    def _record(self, key, t):
        self._name(key)
        if t > self._last.get(key, float("-inf")):
            self._last[key] = t
            self._fired.discard(key)

    def observe(self, rec, now=None):
        """One event line. Its own `time` counts; a line without one counts at `now`."""
        if rec.get("schema") != EVENT_SCHEMA or rec.get("worker") is not None:   # data workers: worker_no_event
            return
        t = _event_time(rec.get("time"))
        if t is None:
            if now is None:
                return
            t = now
        node = self._node_int(rec)
        host = str(rec["host"]) if rec.get("host") else None
        if node is not None:
            key = ("node", node)
            if host:
                self._host_nodes.setdefault(host, set()).add(node)
                host_key = ("host", host)
                if host_key in self._last:
                    prev_t = self._last.pop(host_key)
                    self._fired.discard(host_key)
                    self._index.pop(host_key, None)
                    t = max(t, prev_t)
            self._record(key, t)
        elif host:
            known = self._host_nodes.get(host)
            if known:
                for n in known:
                    self._record(("node", n), t)
            else:
                self._record(("host", host), t)

    def check(self, now, step=None):
        fresh = [k for k, t in self._last.items() if now - t < self.lost_s]
        if not fresh:
            return []
        out = []
        for key, t in sorted(self._last.items(), key=lambda kv: self._name(kv[0])):
            age = now - t
            if age < self.lost_s or key in self._fired:
                continue
            self._fired.add(key)
            name = self._name(key)
            out.append({
                "step": step, "metric": f"node_{name}", "rule": "node_lost", "severity": "page",
                "value": round(age, 1), "lost_s": self.lost_s, "node": name,
                "detail": (f"node {name} wrote no event line for {age:.0f} s (limit {self.lost_s:.0f} s) "
                           f"while {len(fresh)} other node(s) did"),
            })
        return out


class PartFailedMonitor:
    """Page once per data part that has failed `fail_limit` times."""

    def __init__(self, fail_limit=FAIL_LIMIT):
        if fail_limit < 1:
            raise ValueError("fail_limit must be >= 1")
        self.fail_limit = int(fail_limit)
        self._fails = {}      # part -> failed attempts seen (attempt numbers, or event times)
        self._fired = set()

    def observe(self, rec):
        part = rec.get("part")
        if not isinstance(part, str) or not part:
            return []
        if rec.get("schema") == EVENT_SCHEMA:
            if rec.get("event") not in PART_FAILED_EVENTS:
                return []
            attempt = _step(rec.get("attempt"))
            self._fails.setdefault(part, set()).add(attempt if attempt is not None else ("t", rec.get("time")))
            count = len(self._fails[part])
        elif rec.get("status") == "failed":           # stream_v1 state/<part>.json
            attempt = _step(rec.get("attempt"))
            if attempt is None:
                return []
            self._fails.setdefault(part, set()).add(attempt)
            count = max(attempt, len(self._fails[part]))
        else:
            return []
        if count < self.fail_limit or part in self._fired:
            return []
        self._fired.add(part)
        error = str(rec.get("error") or "")[:120]
        return [{
            "step": None, "metric": part, "rule": "data_part_failed", "severity": "page", "value": count,
            "fail_limit": self.fail_limit,
            "detail": (f"data part {part} failed {count} times (limit {self.fail_limit})"
                       + (f": {error}" if error else "")),
        }]


class WorkerSilenceMonitor:
    """Page once per data worker that has written no event for silent_s."""

    def __init__(self, silent_s=SILENT_S, expected=()):
        if silent_s <= 0:
            raise ValueError("silent_s must be > 0")
        self.silent_s = float(silent_s)
        self.expected = [str(w) for w in expected]
        self._last = {}       # worker -> last event time
        self._ended = set()
        self._fired = set()
        self._start = None

    def observe(self, rec, now=None):
        worker = rec.get("worker")
        if rec.get("schema") != EVENT_SCHEMA or worker is None or isinstance(worker, bool):
            return
        worker = str(worker)
        t = _event_time(rec.get("time"))
        if t is None:
            if now is None:
                return
            t = now
        if rec.get("event") in WORKER_END_EVENTS:
            self._ended.add(worker)
        if t > self._last.get(worker, float("-inf")):
            self._last[worker] = t
            self._fired.discard(worker)

    def check(self, now, step=None):
        if self._start is None:
            self._start = now
        out = []
        for worker in sorted(set(self.expected) | set(self._last)):
            if worker in self._ended or worker in self._fired:
                continue
            seen = worker in self._last
            age = now - (self._last[worker] if seen else self._start)
            if age < self.silent_s:
                continue
            self._fired.add(worker)
            what = (f"wrote no event for {age:.0f} s" if seen
                    else f"has written no event since the watch began, {age:.0f} s ago")
            out.append({
                "step": step, "metric": f"worker_{worker}", "rule": "worker_no_event", "severity": "page",
                "value": round(age, 1), "silent_s": self.silent_s, "worker": worker,
                "detail": f"worker {worker} {what} (limit {self.silent_s:.0f} s)",
            })
        return out


class JsonDirReader:
    """JSON files under a folder (a store's state/), each read again when its size or mtime changes."""

    def __init__(self, path):
        self.path = Path(path)
        self._seen = {}

    def read(self):
        out = []
        if not self.path.is_dir():
            return out
        for f in sorted(self.path.rglob("*.json")):
            try:
                st = f.stat()
            except OSError:
                continue
            sig = (st.st_size, st.st_mtime_ns)
            if self._seen.get(f) == sig:
                continue
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue                               # a file being written: read it next time
            self._seen[f] = sig
            if isinstance(rec, dict):
                out.append(rec)
        return out


class JsonlTail:
    """New whole JSON lines from a file, or from every *.jsonl file in a directory, since the last read."""

    def __init__(self, path):
        self.path = Path(path)
        self._pos = {}
        self.torn = 0

    def _files(self):
        if self.path.is_dir():
            return sorted(Path(p) for p in glob.glob(glob.escape(str(self.path)) + "/*.jsonl"))
        return [self.path] if self.path.exists() else []

    def read(self):
        out = []
        for f in self._files():
            pos = self._pos.get(f, 0)
            try:
                size = f.stat().st_size
            except OSError:
                continue
            if size < pos:      # file was replaced or cut: read it again from the start
                pos = 0
            with open(f, "rb") as fh:
                fh.seek(pos)
                data = fh.read()
            end = data.rfind(b"\n")
            if end < 0:
                continue
            self._pos[f] = pos + end + 1
            for line in data[:end].split(b"\n"):
                line = line.strip()
                if not line:
                    continue
                start = line.find(b"{")
                try:
                    rec = json.loads(line[start:]) if start >= 0 else None
                except json.JSONDecodeError:
                    rec = None
                if isinstance(rec, dict):
                    out.append(rec)
                else:
                    self.torn += 1
        return out


class Watcher:
    """Runs all R1 alarms over a run's files. `poll(now)` reads what is new, checks the clock rules, routes alarms."""

    def __init__(self, metrics=None, events=None, router=None, run_id="", stall_s=STALL_S, lost_s=LOST_S,
                 final_step=None, monitor=None, parts=None, fail_limit=FAIL_LIMIT, silent_s=SILENT_S,
                 expect_workers=()):
        self.metrics = JsonlTail(metrics) if metrics else None
        self.events = JsonlTail(events) if events else None
        self.parts = JsonDirReader(parts) if parts else None
        self.part_failed = PartFailedMonitor(fail_limit)
        self.worker_silence = WorkerSilenceMonitor(silent_s, expect_workers)
        self.router = router
        self.run_id = run_id
        self.monitor = monitor if monitor is not None else AlarmMonitor()
        self.no_new_step = NoNewStepMonitor(stall_s, final_step)
        self.node_lost = NodeLostMonitor(lost_s)

    def poll(self, now=None):
        now = time.time() if now is None else now
        alarms = []
        if self.metrics:
            for row in self.metrics.read():
                step = _step(row.get("step"))
                if step is None:
                    continue
                metrics = {k: v for k, v in row.items() if k not in ("step", "time", "run_id")}
                alarms += self.monitor.step(step, **metrics)
                self.no_new_step.observe({**row, "step": step}, now)
        if self.events:
            for rec in self.events.read():
                self.node_lost.observe(rec, now)
                self.worker_silence.observe(rec, now)
                alarms += self.part_failed.observe(rec)
        if self.parts:
            for rec in self.parts.read():
                alarms += self.part_failed.observe(rec)
        alarms += self.no_new_step.check(now)
        alarms += self.node_lost.check(now, step=self.no_new_step.last_step)
        if self.events or self.worker_silence.expected:
            alarms += self.worker_silence.check(now, step=self.no_new_step.last_step)
        if self.router is not None:
            for al in alarms:
                self.router.route(al, run_id=self.run_id)
        return alarms


def node_index():
    for name in NODE_ENV:
        val = os.environ.get(name)
        if val is not None and val.strip().lstrip("-").isdigit():
            return int(val)
    return None


_last_beacon = {}


def node_beacon(every_s=BEACON_S, events_dir=None, clock=time.time, **fields):
    """Write one `node.alive` event line, at most once per every_s. Call it once per step on each node.

    Same line as `common/events.py` emit() writes, to the same place: `$V5_EVENTS_DIR/<host>-<pid>.jsonl`. A no-op
    when V5_EVENTS_DIR is unset. Returns the record written, or None.
    """
    return _beacon("node.alive", {"node": node_index(), **fields}, every_s, events_dir, clock)


def worker_beacon(worker, every_s=BEACON_S, events_dir=None, clock=time.time, end=False):
    """Write one `worker.alive` line for a data worker, at most once per every_s; call it once per part step.
    end=True writes `worker.done` (always), so worker_no_event stops watching this worker."""
    if end:
        _last_beacon.pop("worker.alive", None)
        return _beacon("worker.done", {"worker": str(worker)}, 0, events_dir, clock)
    return _beacon("worker.alive", {"worker": str(worker)}, every_s, events_dir, clock)


def _beacon(event, fields, every_s, events_dir, clock):
    now = clock()
    last = _last_beacon.get(event)
    if last is not None and now - last < every_s:
        return None
    out_dir = events_dir or os.environ.get("V5_EVENTS_DIR")
    if not out_dir:
        return None
    _last_beacon[event] = now
    host = socket.gethostname()
    rec = {
        "schema": EVENT_SCHEMA,
        "time": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "host": host,
        "run_id": os.environ.get("RUN_ID", ""),
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "event": event,
        **fields,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{host}-{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description="Watch a run's metrics.jsonl and event lines; print and route alarms.")
    ap.add_argument("--metrics", help="the run's metrics.jsonl")
    ap.add_argument("--events", help="the run's V5_EVENTS_DIR (event lines, one file per process)")
    ap.add_argument("--run-id", default="", help="shown in each message")
    ap.add_argument("--stall-s", type=float, default=STALL_S, help="no_new_step limit, seconds (default 600)")
    ap.add_argument("--lost-s", type=float, default=LOST_S, help="node_lost limit, seconds (default 300)")
    ap.add_argument("--final-step", type=int, help="the run's last step: no_new_step stays quiet after it")
    ap.add_argument("--parts", help="a data run's state/ folder (stream_v1 state/<part>.json files)")
    ap.add_argument("--fail-limit", type=int, default=FAIL_LIMIT, help="data_part_failed: failures (default 2)")
    ap.add_argument("--silent-s", type=float, default=SILENT_S, help="worker_no_event limit, seconds (default 600)")
    ap.add_argument("--expect-workers", default="", help="comma-separated worker ids that must write events")
    ap.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds between checks (default 60)")
    ap.add_argument("--once", action="store_true", help="read and check once, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print what each sender would send; send nothing")
    ap.add_argument("--rota", help="markdown file with the rota table (default: EVIDENCE_W5.md)")
    ap.add_argument("--no-notify", action="store_true", help="print alarms only; do not route them")
    args = ap.parse_args(argv)
    if not (args.metrics or args.events or args.parts):
        ap.error("give --metrics, --events, --parts or a mix")

    router = None
    if not args.no_notify:
        import notify
        router = notify.router_from_env(dry_run=args.dry_run, rota_path=args.rota)
    w = Watcher(args.metrics, args.events, router, args.run_id, args.stall_s, args.lost_s, args.final_step,
                parts=args.parts, fail_limit=args.fail_limit, silent_s=args.silent_s,
                expect_workers=[x.strip() for x in args.expect_workers.split(",") if x.strip()])
    while True:
        for al in w.poll():
            print(json.dumps(al, sort_keys=True), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
