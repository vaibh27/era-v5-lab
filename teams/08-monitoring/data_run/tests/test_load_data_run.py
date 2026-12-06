"""Closure item 2: data-run events on the dashboard. The loader (stream_v1 store -> data_run_parts) and the panels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.parse
import urllib.request
import uuid

import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
REPO = TEAM.parents[1]
sys.path.insert(0, str(HERE.parent))
from load_data_run import part_row, read_queue, rows_for, totals  # noqa: E402

LOADER = HERE.parent / "load_data_run.py"
STREAM_V1 = REPO / "teams/02-data-b/pipeline/stream_v1.py"
STAGES = REPO / "teams/02-data-b/pipeline/stages_sample1pct.json"
DASH = TEAM / "grafana" / "data_run_v1.json"


class FakeStore:
    """stream_v1's store interface as the loader uses it: exists(key) and get_json(key)."""

    def __init__(self, files):
        self.files = files

    def exists(self, key):
        return key in self.files

    def get_json(self, key):
        v = self.files[key]
        if isinstance(v, Exception):
            raise v
        return v


def q(pid, *sizes):
    return {"part": pid, "worker": "shared", "files": [{"name": f"{pid}-{i}", "url": f"/data/{pid}-{i}", "bytes": b,
                                                        "sha256": "0" * 64} for i, b in enumerate(sizes)]}


CLAIM = {"part": "p", "worker": "w0", "run": "r", "at": "2026-12-05T08:00:00Z", "expires": 0, "status": "claimed"}


def test_each_status_from_the_store_files():
    store = FakeStore({
        "claims/a.json": dict(CLAIM, part="a"), "state/a.json": {"part": "a", "attempt": 1, "status": "downloading",
                                                                 "started": "2026-12-05T08:00:01Z"},
        "claims/b.json": dict(CLAIM, part="b"), "state/b.json": {"part": "b", "attempt": 1, "status": "uploaded",
                                                                 "started": "2026-12-05T08:00:02Z",
                                                                 "downloaded": "2026-12-05T08:00:03Z"},
        "done/b.json": {"part": "b", "at": "2026-12-05T08:00:09Z", "counts": {"tokens": 700, "docs": 3, "shards": 1}},
        "claims/c.json": dict(CLAIM, part="c", status="released"),
        "state/c.json": {"part": "c", "attempt": 2, "status": "failed", "started": "2026-12-05T08:01:00Z",
                         "updated": "2026-12-05T08:01:05Z", "error": "/scratch/w7/raw/c-0: sha256 mismatch"},
    })
    rows = {r["part"]: r for r in (part_row("run1", q(p, 100, 23), store) for p in "abcd")}
    assert {p: r["status"] for p, r in rows.items()} == {"a": "in_progress", "b": "done", "c": "failed", "d": "waiting"}
    assert rows["a"]["bytes_in"] == 0 and rows["a"]["queue_bytes"] == 123          # still downloading: no bytes in yet
    assert rows["b"]["bytes_in"] == 123 and rows["b"]["tokens_out"] == 700 and rows["b"]["docs_out"] == 3
    assert rows["b"]["claimed_at"] == "2026-12-05 08:00:02.000" and rows["b"]["done_at"] == "2026-12-05 08:00:09.000"
    assert rows["c"]["attempt"] == 2 and rows["c"]["failed_at"] == "2026-12-05 08:01:05.000" and rows["c"]["bytes_in"] == 0
    assert rows["d"]["claimed_at"] is None and rows["d"]["worker"] == "" and rows["d"]["attempt"] == 0
    assert rows["a"]["worker"] == "w0"


def test_no_error_text_path_or_url_is_kept():
    store = FakeStore({"state/c.json": {"part": "c", "attempt": 1, "status": "failed",
                                        "error": "/scratch/w7/raw/c-0 on build-box-7: failed", "updated": "x"}})
    row = part_row("run1", q("c", 5), store)
    text = json.dumps(row)
    assert "/scratch" not in text and "build-box" not in text and "/data/" not in text
    assert set(row) == {"run_id", "part", "worker", "status", "stage", "attempt", "files", "bytes_in", "queue_bytes",
                        "tokens_out", "docs_out", "claimed_at", "downloaded_at", "done_at", "failed_at"}


def test_a_file_being_written_or_bad_values_do_not_stop_the_load():
    store = FakeStore({"state/a.json": ValueError("half written"), "done/b.json": {"at": "soon", "counts": {"tokens": -5}},
                       "state/b.json": {"attempt": "two", "status": 7}})
    a, b = part_row("r", q("a", 1), store), part_row("r", q("b", 1), store)
    assert a["status"] == "waiting"
    assert b["status"] == "done" and b["tokens_out"] == 0 and b["attempt"] == 0 and b["done_at"] is None


def test_queue_reading_skips_torn_and_repeated_lines(tmp_path):
    f = tmp_path / "queue.jsonl"
    f.write_text(json.dumps(q("a", 1)) + "\n\n" + json.dumps(q("a", 2)) + "\n" + json.dumps(q("b", 3)) + '\n{"part": "c", "fi',
                 encoding="utf-8")
    assert [p["part"] for p in read_queue(f)] == ["a", "b"]


def test_totals():
    rows = [{"status": s, "attempt": a, "bytes_in": b, "tokens_out": t} for s, a, b, t in
            (("done", 1, 10, 100), ("failed", 2, 0, 0), ("failed", 1, 0, 0), ("in_progress", 1, 5, 0), ("waiting", 0, 0, 0))]
    t = totals(rows)
    assert t == {"parts": 5, "waiting": 1, "in_progress": 1, "done": 1, "failed": 2, "failed_twice": 1, "bytes_in": 15,
                 "tokens_out": 100, "claimed": 4}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def test_end_to_end_with_team02_stream_v1(tmp_path):
    """stream_v1 itself writes the store: a part with a wrong sha256 fails twice over two runs; the loader reads it."""
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"x" * 1000)
    part = {"part": "bad-part", "worker": "shared",
            "files": [{"name": "raw.bin", "url": str(raw), "bytes": 1000, "sha256": "0" * 64}]}
    queue = tmp_path / "queue.jsonl"
    queue.write_text(json.dumps(part) + "\n", encoding="utf-8")
    store = tmp_path / "store" / "corpus" / "shared"
    for _ in range(2):
        r = subprocess.run([sys.executable, "-I", str(STREAM_V1), "run", "--queue", str(queue), "--worker-class", "shared",
                            "--stages", str(STAGES), "--store", str(store), "--work", str(tmp_path / "work"),
                            "--idle-shutdown", "0", "--poll", "0", "--part-retries", "0", "--download-attempts", "1",
                            "--script-commit", "0" * 40],  # any 40 hex: the test must not depend on the checkout being clean
                           capture_output=True, text=True, timeout=120)
        assert "failed 1" in r.stdout + r.stderr, r.stdout + r.stderr
    out = subprocess.run([sys.executable, "-I", str(LOADER), "--run-id", "e2e", "--queue", str(queue), "--store",
                          str(store), "--dry-run"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "1 parts: claimed 1 (in progress 0), done 0, failed 1 (at attempt 2 or later: 1), waiting 0" in out.stdout
    assert "dry run: nothing loaded" in out.stdout
    sys.path.insert(0, str(STREAM_V1.parent))
    from stream_v1 import open_store
    (row,) = rows_for("e2e", queue, open_store(str(store)))
    assert row["status"] == "failed" and row["attempt"] == 2 and row["worker"] and row["failed_at"]


# --- the dashboard ---

def _dash():
    return json.loads(DASH.read_text(encoding="utf-8"))


def test_dashboard_reads_data_run_parts_only_and_is_private():
    d = _dash()
    assert d["uid"] == "era-v5-data-run-v1" and "private" in d["title"].lower()
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids))
    boxes = [(p["gridPos"]["x"], p["gridPos"]["y"], p["gridPos"]["w"], p["gridPos"]["h"]) for p in d["panels"]]
    for i, a in enumerate(boxes):
        assert a[0] + a[2] <= 24
        for b in boxes[i + 1:]:
            assert not (a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]), (a, b)
    sqls = [t["rawSql"] for p in d["panels"] for t in p.get("targets", [])]
    assert len(sqls) == 11
    for s in sqls:
        assert "data_run_parts FINAL WHERE run_id IN ($data_run)" in s
    titles = {p["title"] for p in d["panels"]}
    for need in ("Parts claimed", "Parts done", "Parts failed", "Bytes in", "Tokens out"):
        assert need in titles
    public = (TEAM / "grafana" / "public_v1.json").read_text(encoding="utf-8")
    assert "data_run_parts" not in public


def _ch(sql, data=None):
    url = "http://127.0.0.1:8123/?" + urllib.parse.urlencode({"query": sql})
    with urllib.request.urlopen(urllib.request.Request(url, data=data or b"", method="POST"), timeout=20) as r:
        return r.read().decode("utf-8")


def _ch_up():
    try:
        return _ch("SELECT 1").strip() == "1"
    except Exception:
        return False


@pytest.mark.skipif(not _ch_up(), reason="ClickHouse server is not reachable on 127.0.0.1:8123")
def test_panels_on_clickhouse():
    from load_data_run import ensure_table, insert
    ensure_table("http://127.0.0.1:8123")
    run = f"test-datarun-{uuid.uuid4().hex[:8]}"
    store = FakeStore({
        "claims/a.json": CLAIM, "state/a.json": {"attempt": 1, "status": "uploaded", "started": "2026-12-05T08:00:00Z",
                                                 "downloaded": "2026-12-05T08:00:01Z"},
        "done/a.json": {"at": "2026-12-05T08:00:05Z", "counts": {"tokens": 500, "docs": 2}},
        "claims/b.json": CLAIM, "state/b.json": {"attempt": 2, "status": "failed", "started": "2026-12-05T08:00:02Z",
                                                 "updated": "2026-12-05T08:00:03Z"},
        "claims/c.json": CLAIM, "state/c.json": {"attempt": 1, "status": "processed", "started": "2026-12-05T08:00:04Z",
                                                 "downloaded": "2026-12-05T08:00:06Z"},
    })
    rows = [part_row(run, q(p, 100), store) for p in "abcd"]
    try:
        insert(rows, "http://127.0.0.1:8123")
        insert([dict(rows[2], status="done", tokens_out=50, done_at="2026-12-05 08:00:09.000")], "http://127.0.0.1:8123")
        res = {}
        for p in _dash()["panels"]:
            for t in p.get("targets", []):
                out = _ch(t["rawSql"].replace("$data_run", f"'{run}'") + " FORMAT JSONEachRow").strip().splitlines()
                res[p["id"]] = [json.loads(x) for x in out]
        val = lambda pid: float(res[pid][0]["value"])
        # the second load of part c replaced its row (FINAL): it is done now
        assert (val(2), val(3), val(4), val(5), val(6), val(7)) == (4, 3, 2, 1, 200, 550)
        last = {r["series"].split(" ", 1)[1]: float(r["value"]) for r in res[8]}
        assert last == {"claimed": 3, "done": 2, "failed": 1}
        flow = {r["series"].split(" ", 1)[1]: float(r["value"]) for r in res[9]}
        assert flow == {"bytes in": 200, "tokens out": 550}
        assert [(r["part"], r["failed twice"]) for r in res[10]] == [("b", "yes")]
        assert res[12] == []
    finally:
        _ch(f"ALTER TABLE data_run_parts DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2")
