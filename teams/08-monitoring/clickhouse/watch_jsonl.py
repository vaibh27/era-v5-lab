#!/usr/bin/env python3
"""Load a growing metrics.jsonl into ClickHouse while it is being written (Issue #27).

Usage:
    python -I teams/08-monitoring/clickhouse/watch_jsonl.py runs/r7/g8/metrics.jsonl --poll 2
    python -I teams/08-monitoring/clickhouse/watch_jsonl.py path/metrics.jsonl --run-id dryrun1-watch --idle-exit 10

Every `--poll` seconds the watcher reads the file from the byte where its last batch ended, keeps the complete
lines (the ones ending in a newline), parses them with `load_jsonl.py`'s parser and inserts the rows into
`metrics_raw`. Then it writes one row to `ingest_batches`; `max(end_offset)` of those rows is where a restarted
watcher continues. A half-written last line stays in the file and is read again from its first byte on the next
poll. The watcher never deletes rows.

Run id: `--run-id`, else the `run_id` field of the file's first line, else the parent folder name (the file name
for a file not called `metrics.jsonl`), as in `load_jsonl.py`.

A resumed trainer (#606) starts a new G8 file that repeats the old steps. At startup the watcher reads the
`(step, rank)` pairs already stored for the run and skips lines that repeat one; `ingest_batches.skipped_lines`
counts them. Start the watcher for a new segment after the old segment's watcher has caught up.

Rollbacks (#847). `g5_adapter.py` tags every line with the attempt that wrote the file (`attempt`), the number of
rollbacks in the run so far (`rollback_count`) and the step of the newest one (`rollback_step`). For a tagged file
the watcher:
- records the attempt in `run_attempts` (`run_attempts.sql`) before loading any line. The attempt is a new
  rollback if its `reason` (below) is "rollback", or if its `rollback_count` is higher than any earlier attempt of
  the run has. A restarted watcher reuses the row it wrote, so it never takes its own rollback for a crash resume.
- writes `attempt`, and `branch`, on every `metrics_raw` row. The branch is `rollback_count`, except that a
  rollback whose count did not go up (one to a checkpoint saved before the previous rollback) gets the run's
  highest branch + 1, and a crash resume gets its parent attempt's branch. `run_attempts.rollback_count` stores it.
- skips only the lines the run's surviving branch already has: rows of this branch, and rows of each older branch
  up to the lowest step a rollback above it went back to. So after a rollback to N the new steps above N are
  stored next to the abandoned ones, and a
  crash resume after a rollback is not blocked by the abandoned branch. The view `metrics_branches` marks
  the rows a later rollback cut off as `abandoned`; Grafana hides them unless asked.
A file has one attempt: a line with other tags than the first line stops the watcher. Untagged files load as before.

Attempt lineage (#1479). When the trainer writes an `attempt` block in manifest.json, `g5_adapter.py` puts it on
every line as `written_by` (the attempt's ID), `parent_id`, `reason` and `start_step`, and keeps the trainer's own
`attempt_id` on each line: the attempt that trained the step. The watcher copies the block into the attempt's
`run_attempts` row (as `attempt_id`, `parent_id`, `reason`, `start_step`) and each line's `attempt_id` onto its
`metrics_raw` rows. A replayed line that is stored, because the run had no row for its step, keeps its producer's
ID, not this attempt's. The block is part of the file's attempt tags: a line with another block stops the watcher.

Run one watcher per file. A lock in the temp folder stops a second one on the same machine; two watchers
reading one file would insert its rows twice.

Any ClickHouse error (server down, timeout, rejected SQL) stops the watcher with exit code 1. Restart it and it
resumes from `ingest_batches`. If it stopped between inserting rows and writing their `ingest_batches` row, the
restarted watcher finds those steps already stored and skips them.

Only per-step JSONL metric files are supported (Team 5 `metrics.jsonl`, `MetricsWriter` output). Use
`load_jsonl.py` for Team 6 run JSON and Team 9 eval files.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_jsonl import (  # noqa: E402
    DEFAULT_CH_URL,
    HERE,
    REPO_ROOT,
    _format_utc,
    _parse_jsonl_content,
    ch_Exec,
    ensure_schema,
    execute_sql_file,
)

BATCH_COLUMNS = (
    "run_id", "source_file", "start_offset", "end_offset", "first_step", "last_step",
    "lines", "rows", "skipped_lines", "seen_at", "inserted_at",
)
# Errors that stop the watcher with exit code 1. A ClickHouse error is never retried in place: a watcher that
# keeps polling a dead server looks alive while nothing loads.
STOP_ERRORS = (RuntimeError, urllib.error.URLError, ConnectionError, TimeoutError)


class WatchError(RuntimeError):
    """The file can't be loaded safely; a person has to look at it."""


@dataclass
class Batch:
    start_offset: int
    end_offset: int
    first_step: int
    last_step: int
    lines: int
    rows: int
    skipped_lines: int
    seen_at: str
    inserted_at: str

    def describe(self) -> str:
        return (
            f"steps {self.first_step}..{self.last_step} lines={self.lines} rows={self.rows} "
            f"skipped={self.skipped_lines} bytes {self.start_offset}..{self.end_offset} inserted_at={self.inserted_at}"
        )


def canonical_source(path: Path) -> str:
    """Repo-relative path for files in the repo, absolute path otherwise."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def default_run_id(path: Path) -> str:
    return path.parent.name if path.name == "metrics.jsonl" else path.stem


def sql_str(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def utc_now() -> str:
    return _format_utc(datetime.now(timezone.utc))


def lock_source(path: Path):
    """Hold an exclusive lock for this file, so a second watcher on the same machine can't load it twice.

    Returns the open lock file; the lock lasts until it is closed or the process ends. Raises WatchError if
    another watcher holds it. No lock on systems without `fcntl` (Windows).
    """
    try:
        import fcntl
    except ImportError:
        return None
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    handle = open(Path(tempfile.gettempdir()) / f"watch_jsonl-{digest}.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise WatchError(f"another watch_jsonl.py is already loading {path}") from None
    return handle


def prepare_schema(url: str = DEFAULT_CH_URL) -> None:
    ensure_schema(url=url)
    execute_sql_file(HERE / "ingest_batches.sql", url=url)


def attempt_tags(rec: dict) -> tuple[str, int, int | None] | None:
    """`(attempt, rollback_count, rollback_step)` from a line `g5_adapter.py` tagged, None for an untagged line."""
    attempt = rec.get("attempt")
    if attempt is None:
        return None
    count, step = rec.get("rollback_count", 0), rec.get("rollback_step")
    if not isinstance(attempt, str) or not attempt.strip():
        raise WatchError(f"attempt {attempt!r} is not a name")
    for name, value in (("rollback_count", count), ("rollback_step", step)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise WatchError(f"{name} {value!r} is not a count")
    if count and step is None:
        raise WatchError(f"rollback_count {count} with no rollback_step")
    return attempt, int(count or 0), step


def lineage_tags(rec: dict) -> dict:
    """`run_attempts` columns from #1479's attempt block on a tagged line, {} for a line without it. `parent_id` is
    '' when the trainer could not tell the parent, `reason` '' when it gave none (a growth or puzzle initializer)."""
    written_by = rec.get("written_by")
    if written_by is None:
        return {}
    parent, reason, step = rec.get("parent_id"), rec.get("reason"), rec.get("start_step")
    if not isinstance(written_by, str) or not written_by.strip():
        raise WatchError(f"written_by {written_by!r} is not an attempt ID")
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise WatchError(f"parent_id {parent!r} is not an attempt ID")
    if reason is not None and reason not in ("fresh", "resume", "rollback"):
        raise WatchError(f"reason {reason!r} is not fresh, resume or rollback")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise WatchError(f"start_step {step!r} is not a step number")
    return {"attempt_id": written_by, "parent_id": parent or "", "reason": reason or "", "start_step": step}


def producer(rec: dict) -> str:
    """The `attempt_id` that trained a tagged line's step, '' for a line without one."""
    aid = rec.get("attempt_id")
    if aid is None:
        return ""
    if not isinstance(aid, str) or not aid.strip():
        raise WatchError(f"attempt_id {aid!r} is not an attempt ID")
    return aid


class Watcher:
    """Loads the complete lines a file has gained since the last batch. `exec_fn(sql, data=None)` runs SQL."""

    def __init__(
        self,
        path: str | Path,
        run_id: str | None = None,
        exec_fn: Callable[..., str] | None = None,
        url: str = DEFAULT_CH_URL,
        clock: Callable[[], str] = utc_now,
    ) -> None:
        self.path = Path(path)
        self.source_file = canonical_source(self.path)
        self.run_id_override = run_id
        self.run_id = run_id
        self._exec = exec_fn or (lambda sql, data=None: ch_Exec(sql, data=data, url=url))
        self._clock = clock
        self.offset = 0
        self.line_index = 0
        self.stored: set[tuple[int, int]] = set()
        self.tags: tuple[str, int, int | None] | None = None  # (attempt, rollback_count, rollback_step) if tagged
        self.lineage: dict = {}  # #1479's attempt block from the first line, {} without one
        self.new_rollback = False
        self.branch = 0  # the branch this file's rows go on (see `_start_attempt`)
        self.started = False
        self.totals = {"batches": 0, "lines": 0, "rows": 0, "skipped_lines": 0}

    def _select(self, sql: str) -> list[list[str]]:
        out = self._exec(f"{sql} FORMAT TabSeparated")
        return [ln.split("\t") for ln in out.splitlines() if ln]

    def _first_line(self) -> bytes | None:
        """The file's first non-blank complete line, or None if there is none yet."""
        try:
            with self.path.open("rb") as f:
                data = b""
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        return None
                    data += chunk
                    *complete, _rest = data.split(b"\n")
                    for raw in complete:
                        if raw.strip():
                            return raw
        except FileNotFoundError:
            return None

    def start(self) -> bool:
        """Pick the run id and the attempt, and read the resume point. False while the file has no first line."""
        first = self._first_line()
        if first is None:
            return False
        try:
            rec = json.loads(first)
        except ValueError:
            rec = None
        rec = rec if isinstance(rec, dict) else {}
        if self.run_id is None:
            rid = rec.get("run_id")
            self.run_id = rid.strip() if isinstance(rid, str) and rid.strip() else default_run_id(self.path)
        self.tags = attempt_tags(rec)
        self.lineage = lineage_tags(rec) if self.tags is not None else {}

        run = sql_str(self.run_id)
        resume = self._select(
            f"SELECT max(end_offset), sum(lines) FROM ingest_batches "
            f"WHERE run_id = {run} AND source_file = {sql_str(self.source_file)}"
        )
        self.offset, self.line_index = (int(resume[0][0]), int(resume[0][1])) if resume else (0, 0)
        if self.tags is None:
            stored = self._select(f"SELECT DISTINCT step, rank FROM metrics_raw WHERE run_id = {run}")
            self.stored = {(int(step), int(rank)) for step, rank in stored}
        else:
            self._start_attempt()
            # The surviving branch: this branch, and each older branch up to the lowest step a rollback above it
            # went back to (as the `metrics_branches` view marks it), not only up to the newest rollback's step.
            cuts = self._cuts()
            fallback = self.tags[2] if self.tags[2] is not None else -1
            stored = self._select(f"SELECT DISTINCT step, rank, branch FROM metrics_raw WHERE run_id = {run}")
            self.stored = {(int(step), int(rank)) for step, rank, branch in stored
                           if int(branch) == self.branch
                           or (int(branch) < self.branch and int(step) <= cuts.get(int(branch), fallback))}
        self.started = True
        return True

    def _start_attempt(self) -> None:
        """Find out whether this file's attempt is a new rollback and which branch its rows go on, and record it in
        `run_attempts` if it is new.

        A rollback whose `reason` is "rollback" (#1479) is a new rollback whatever its count, and gets the branch
        above the run's highest: a rollback to a checkpoint saved before the previous rollback restores a history
        with the same count as the previous one (#1480 review item 3). A crash resume (`reason` "resume") goes on
        its parent attempt's branch, else the run's highest. A file without the block keeps the count rule: a count
        above every earlier attempt's is a new rollback, and the branch is the count."""
        attempt, count, step = self.tags
        run, att = sql_str(self.run_id), sql_str(attempt)
        known = self._select(f"SELECT new_rollback, rollback_step, rollback_count FROM run_attempts "
                             f"WHERE run_id = {run} AND attempt = {att} LIMIT 1")
        if known:  # a restarted watcher: keep the answer its first start wrote
            self.new_rollback = known[0][0] == "1"
            self.branch = int(known[0][2])
        else:
            previous = self._select(f"SELECT max(rollback_count) FROM run_attempts WHERE run_id = {run}")
            top = int(previous[0][0]) if previous else 0
            reason = self.lineage.get("reason", "")
            if reason == "rollback":
                self.new_rollback, self.branch = True, max(count, top + 1)
            elif count > top:
                self.new_rollback, self.branch = True, count
            elif reason == "resume":
                self.new_rollback, self.branch = False, self._parent_branch(self.lineage.get("parent_id", ""), top)
            else:
                self.new_rollback, self.branch = False, count
            row = {"run_id": self.run_id, "attempt": attempt, "rollback_count": self.branch, "rollback_step": step,
                   "new_rollback": int(self.new_rollback), "source_file": self.source_file,
                   "first_seen": self._clock(), **self.lineage}
            self._exec("INSERT INTO run_attempts FORMAT JSONEachRow", data=(json.dumps(row) + "\n").encode("utf-8"))

    def _parent_branch(self, parent: str, top: int) -> int:
        """The branch of the attempt whose ID is `parent`, or `top` (the run's newest branch) if none has it."""
        if parent:
            hit = self._select(f"SELECT rollback_count FROM run_attempts WHERE run_id = {sql_str(self.run_id)} "
                               f"AND attempt_id = {sql_str(parent)} LIMIT 1")
            if hit:
                return int(hit[0][0])
        return top

    def _cuts(self) -> dict[int, int]:
        """Branch -> the lowest step a rollback above it went back to: the branch's rows above it are abandoned."""
        cuts: dict[int, int] = {}
        rows = self._select(f"SELECT rollback_count, rollback_step FROM run_attempts "
                            f"WHERE run_id = {sql_str(self.run_id)} AND new_rollback = 1")
        for branch, step in rows:
            if step != "\\N":
                for b in range(int(branch)):
                    cuts[b] = min(cuts.get(b, int(step)), int(step))
        return cuts

    def _parse_lines(self, complete: bytes) -> list[tuple[int, int, list[dict]]]:
        """Parse whole lines into `(step, rank, rows)`; any bad line fails the whole batch."""
        parsed_lines = []
        pos, index = self.offset, self.line_index
        for raw in complete.split(b"\n")[:-1]:
            line_start, pos = pos, pos + len(raw) + 1
            if not raw.strip():
                continue
            where = f"{self.source_file}: line {index + 1} at byte {line_start}"
            try:
                parsed = _parse_jsonl_content(raw.decode("utf-8"), self.run_id, self.run_id_override, start_index=index)
            except (ValueError, TypeError, OverflowError) as exc:
                raise WatchError(f"{where} can't be parsed: {exc}") from exc
            if parsed["jsonl_lines"] != 1:
                raise WatchError(f"{where} holds a line break the writer did not write")
            if parsed["run_id"] != self.run_id:
                raise WatchError(f"{where} has run_id {parsed['run_id']!r}, expected {self.run_id!r}")
            if self.tags is not None:
                rec = json.loads(raw)
                rec = rec if isinstance(rec, dict) else {}
                try:
                    same = attempt_tags(rec) == self.tags and lineage_tags(rec) == self.lineage
                    trained_by = producer(rec)
                except WatchError as exc:
                    raise WatchError(f"{where}: {exc}") from exc
                if not same:
                    raise WatchError(f"{where} has other attempt tags than the file's first line: one file is "
                                     "one attempt")
                for r in parsed["rows"]:
                    r["attempt_id"] = trained_by
            # A wide line always gives a row; a Team 6 event line with no metrics gives none.
            first_row = parsed["rows"][0] if parsed["rows"] else {"step": index, "rank": 0}
            parsed_lines.append((first_row["step"], first_row["rank"], parsed["rows"]))
            index += 1
        return parsed_lines

    def _save_batch(self, batch: Batch) -> None:
        row = {"run_id": self.run_id, "source_file": self.source_file, **batch.__dict__}
        self._exec(
            f"INSERT INTO ingest_batches ({', '.join(BATCH_COLUMNS)}) FORMAT JSONEachRow",
            data=(json.dumps(row) + "\n").encode("utf-8"),
        )
        self.offset = batch.end_offset
        self.line_index += batch.lines
        self.totals["batches"] += 1
        for key in ("lines", "rows", "skipped_lines"):
            self.totals[key] += getattr(batch, key)

    def poll_once(self) -> Batch | None:
        """Load the complete lines added since the last batch. None when there is nothing new."""
        if not self.started and not self.start():
            return None

        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            if self.offset == 0:
                return None
            raise WatchError(f"{self.path} disappeared after {self.offset} bytes were loaded") from None
        if size < self.offset:
            raise WatchError(
                f"{self.path} is {size} bytes, shorter than the resume offset {self.offset}: truncated or replaced"
            )
        if size == self.offset:
            return None

        with self.path.open("rb") as f:
            f.seek(self.offset)
            chunk = f.read(size - self.offset)
        seen_at = self._clock()
        cut = chunk.rfind(b"\n")
        if cut < 0:
            return None  # only a half-written line so far

        parsed_lines = self._parse_lines(chunk[: cut + 1])
        rows: list[dict] = []
        skipped = 0
        for step, rank, line_rows in parsed_lines:
            if (step, rank) in self.stored:
                skipped += 1
            else:
                rows.extend(line_rows)
        if self.tags is not None:
            for r in rows:
                r["attempt"], r["branch"] = self.tags[0], self.branch
        if rows:
            body = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
            self._exec("INSERT INTO metrics_raw FORMAT JSONEachRow", data=body)

        batch = Batch(
            start_offset=self.offset,
            end_offset=self.offset + cut + 1,
            first_step=parsed_lines[0][0] if parsed_lines else 0,
            last_step=parsed_lines[-1][0] if parsed_lines else 0,
            lines=len(parsed_lines),
            rows=len(rows),
            skipped_lines=skipped,
            seen_at=seen_at,
            inserted_at=self._clock(),
        )
        self._save_batch(batch)
        return batch

    def run(
        self,
        poll: float = 2.0,
        idle_exit: float | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """Poll until `idle_exit` seconds pass with no new complete line (forever if None). Errors propagate."""
        last_progress = monotonic()
        while True:
            batch = self.poll_once()
            if batch is not None:
                last_progress = monotonic()
                print(batch.describe(), flush=True)
            elif idle_exit is not None and monotonic() - last_progress >= idle_exit:
                return
            sleep(poll)

    def summary(self) -> str:
        t = self.totals
        text = (
            f"run_id={self.run_id!r} source={self.source_file} batches={t['batches']} lines={t['lines']} "
            f"rows={t['rows']} skipped={t['skipped_lines']} offset={self.offset}"
        )
        try:
            with self.path.open("rb") as f:
                f.seek(self.offset)
                rest = f.read()
        except FileNotFoundError:
            rest = b""
        if b"\n" in rest:
            text += f" NOT LOADED: {len(rest)} bytes after the offset"
        elif rest:
            text += f" ({len(rest)} bytes of an unfinished last line not loaded)"
        return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load a growing metrics.jsonl into ClickHouse as it is written.")
    ap.add_argument("path", help="JSONL file to watch")
    ap.add_argument("--run-id", default=None, help="run_id to store (default: the rows' run_id, else the folder name)")
    ap.add_argument("--poll", type=float, default=2.0, help="seconds between reads (default: 2)")
    ap.add_argument("--idle-exit", type=float, default=None, metavar="SECONDS",
                    help="exit after this many seconds with no new complete line (default: run until stopped)")
    ap.add_argument("--url", default=DEFAULT_CH_URL, help=f"ClickHouse HTTP URL (default: {DEFAULT_CH_URL})")
    args = ap.parse_args(argv)
    if args.poll <= 0:
        ap.error("--poll must be greater than 0")

    try:
        lock = lock_source(Path(args.path))  # noqa: F841  (held until exit)
    except WatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    watcher = Watcher(args.path, run_id=args.run_id, url=args.url)
    print(f"watching {watcher.source_file} every {args.poll:g} s", flush=True)
    try:
        prepare_schema(args.url)
        watcher.run(poll=args.poll, idle_exit=args.idle_exit)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    except WatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(watcher.summary())
        return 1
    except STOP_ERRORS as exc:
        print(f"error: ClickHouse at {args.url} failed, watcher stopped: {exc}", file=sys.stderr)
        print(watcher.summary())
        return 1
    print(watcher.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
