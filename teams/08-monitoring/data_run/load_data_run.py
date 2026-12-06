#!/usr/bin/env python3
"""Load a data run's part states (Team 02's stream_v1.py) into ClickHouse for the data-run dashboard (closure item 2).

In simple words: stream_v1 keeps, for every part of its queue, a claim, a state file and (when it is finished) a done
marker in its store. This reads them for each part of the queue and writes one row per part to `data_run_parts`:
its status, attempt, worker, the times it was claimed, downloaded, done or failed, the raw bytes in and the tokens out.
Run it again at any time (a cron or a loop during the run): each load replaces the part's row, so the dashboard shows
the latest state. It only reads the store, through stream_v1's own `open_store`, so a local folder or `s3://` both work
(S3 credentials from the environment, as stream_v1 reads them).

    status       waiting      no state file yet (not claimed)
                 in_progress  claimed: downloading, downloaded, processed or uploaded, no done marker
                 done         a done marker
                 failed       state status "failed" and no done marker (its claim is released for a retry)
    claimed_at   state `started` (the start of the latest attempt; set right after the claim), else the claim's `at`
    downloaded_at state `downloaded`
    done_at      done marker `at`
    failed_at    state `updated` when the state is failed
    bytes_in     the part's raw bytes from the queue, once its download finished (downloaded_at, or done)
    tokens_out   done marker counts.tokens; docs_out: counts.docs

No host, path, URL or error text is stored: a worker is stream_v1's worker id, and a failure keeps only its attempt.

    python -I load_data_run.py --run-id <id> --queue queue-shared.jsonl --store <store>/corpus/shared
    python -I load_data_run.py --run-id <id> --queue queue.jsonl --store s3://bucket/prefix --dry-run   (prints, loads nothing)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STREAM_V1 = REPO / "teams" / "02-data-b" / "pipeline"
DDL = HERE / "data_run_parts.sql"
DEFAULT_CH_URL = os.environ.get("CLICKHOUSE_URL", "http://127.0.0.1:8123")
IN_PROGRESS = {"downloading", "downloaded", "processed", "uploaded"}


def read_queue(path) -> list[dict]:
    """The queue's parts, one JSON object per line ({"part", "files": [{"bytes", ...}], ...}); a torn last line is skipped."""
    parts, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            p = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(p, dict) and isinstance(p.get("part"), str) and p["part"] not in seen:
            seen.add(p["part"])
            parts.append(p)
    return parts


def _get(store, key):
    try:
        return store.get_json(key) if store.exists(key) else None
    except (OSError, ValueError):
        return None  # a file being written, or not JSON: read again at the next load


def _time(v):
    """stream_v1 writes UTC times as 2026-12-05T08:45:07Z; ClickHouse takes '2026-12-05 08:45:07.000'."""
    if not isinstance(v, str) or len(v) < 19 or v[4] != "-" or v[10] != "T":
        return None
    return v[:10] + " " + v[11:19] + ".000"


def _int(v):
    return int(v) if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def part_row(run_id: str, part: dict, store) -> dict:
    """One `data_run_parts` row for a queue part, from its claim, state and done files in the store."""
    pid = part["part"]
    claim, state, done = (_get(store, f"{k}/{pid}.json") for k in ("claims", "state", "done"))
    state, claim = state or {}, claim or {}
    files = [f for f in part.get("files", []) if isinstance(f, dict)]
    queue_bytes = sum(_int(f.get("bytes")) for f in files)
    stage = state.get("status") if isinstance(state.get("status"), str) else ""
    if done:
        status = "done"
    elif stage == "failed":
        status = "failed"
    elif stage in IN_PROGRESS or claim.get("status") == "claimed":
        status = "in_progress"
    else:
        status = "waiting"
    counts = (done or {}).get("counts") or {}
    downloaded_at = _time(state.get("downloaded"))
    worker = claim.get("worker") if isinstance(claim.get("worker"), str) else ""
    return {
        "run_id": run_id, "part": pid, "worker": worker[:64], "status": status, "stage": stage,
        "attempt": _int(state.get("attempt")), "files": len(files),
        "bytes_in": queue_bytes if (downloaded_at or done) else 0, "queue_bytes": queue_bytes,
        "tokens_out": _int(counts.get("tokens")), "docs_out": _int(counts.get("docs")),
        "claimed_at": _time(state.get("started")) or (_time(claim.get("at")) if status != "waiting" else None),
        "downloaded_at": downloaded_at,
        "done_at": _time((done or {}).get("at")),
        "failed_at": _time(state.get("updated")) if status == "failed" else None,
    }


def rows_for(run_id: str, queue_path, store) -> list[dict]:
    return [part_row(run_id, p, store) for p in read_queue(queue_path)]


def totals(rows: list[dict]) -> dict:
    t = {k: 0 for k in ("parts", "waiting", "in_progress", "done", "failed", "failed_twice", "bytes_in", "tokens_out")}
    for r in rows:
        t["parts"] += 1
        t[r["status"]] += 1
        t["failed_twice"] += r["status"] == "failed" and r["attempt"] >= 2
        t["bytes_in"] += r["bytes_in"]
        t["tokens_out"] += r["tokens_out"]
    t["claimed"] = t["parts"] - t["waiting"]
    return t


def _ch(sql: str, data: bytes | None = None, url: str = DEFAULT_CH_URL) -> str:
    req = urllib.request.Request(f"{url.rstrip('/')}/?" + urllib.parse.urlencode({"query": sql}),
                                 data=data or b"", method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8")


def ensure_table(url: str = DEFAULT_CH_URL) -> None:
    _ch("\n".join(l for l in DDL.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("--")), url=url)


def insert(rows: list[dict], url: str = DEFAULT_CH_URL) -> None:
    if rows:
        _ch("INSERT INTO data_run_parts FORMAT JSONEachRow", "\n".join(map(json.dumps, rows)).encode(), url=url)


def open_store(spec: str):
    sys.path.insert(0, str(STREAM_V1))
    from stream_v1 import open_store as _open  # Team 02's store: a local folder or s3://bucket/prefix
    return _open(spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True, help="the data run's id on the dashboard")
    ap.add_argument("--queue", required=True, help="stream_v1's queue file (JSON lines, one part per line)")
    ap.add_argument("--store", required=True, help="stream_v1's store: a local folder or s3://bucket/prefix")
    ap.add_argument("--url", default=DEFAULT_CH_URL, help="ClickHouse HTTP url (default $CLICKHOUSE_URL or 127.0.0.1:8123)")
    ap.add_argument("--dry-run", action="store_true", help="print the totals; load nothing")
    a = ap.parse_args(argv)
    if not a.run_id.strip():
        ap.error("--run-id is empty")
    rows = rows_for(a.run_id.strip(), a.queue, open_store(a.store))
    t = totals(rows)
    print(f"{a.run_id}: {t['parts']} parts: claimed {t['claimed']} (in progress {t['in_progress']}), done {t['done']}, "
          f"failed {t['failed']} (at attempt 2 or later: {t['failed_twice']}), waiting {t['waiting']}; "
          f"bytes in {t['bytes_in']:,}; tokens out {t['tokens_out']:,}")
    if a.dry_run:
        print("dry run: nothing loaded")
        return 0
    ensure_table(a.url)
    insert(rows, a.url)
    print(f"loaded {len(rows)} rows into data_run_parts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
