"""Tests for watch_jsonl.py (Issue #27).

The offline tests use FakeClickHouse, which keeps INSERTs in lists and answers the watcher's two SELECTs.
The last test loads the full dry run 1 log into a real ClickHouse on CLICKHOUSE_URL. It runs only when
CLICKHOUSE_URL is set (lab rule: no red tests on main), and then it fails, never skips, if that server is down, so a
run with CLICKHOUSE_URL set always means the live load was checked.
"""

import json
import os
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_jsonl import REPO_ROOT, _parse_jsonl_content, ch_Exec  # noqa: E402
from watch_jsonl import Watcher, WatchError, lock_source, main, prepare_schema  # noqa: E402

DRYRUN1 = REPO_ROOT / "teams/05-architecture/jobs/evidence/2026-11-15-dryrun1-full/metrics.jsonl"


class FakeClickHouse:
    def __init__(self):
        self.metrics: list[dict] = []
        self.batches: list[dict] = []
        self.attempts: list[dict] = []
        self.fail_batch_inserts = 0

    def __call__(self, sql, data=None):
        if sql.startswith("INSERT INTO metrics_raw"):
            self.metrics.extend(json.loads(ln) for ln in data.decode().splitlines())
            return ""
        if sql.startswith("INSERT INTO run_attempts"):
            self.attempts.append(json.loads(data))
            return ""
        if sql.startswith("INSERT INTO ingest_batches"):
            if self.fail_batch_inserts:
                self.fail_batch_inserts -= 1
                raise ConnectionError("connection refused")
            self.batches.append(json.loads(data))
            return ""
        if "FROM run_attempts" in sql:
            run_id = re.search(r"run_id = '([^']*)'", sql).group(1)
            mine = [a for a in self.attempts if a["run_id"] == run_id]
            null = "\\N"  # TabSeparated NULL
            if "attempt_id = " in sql:
                parent = re.search(r"attempt_id = '([^']*)'", sql).group(1)
                hit = [a for a in mine if a.get("attempt_id") == parent][:1]
                return "".join(f"{a['rollback_count']}\n" for a in hit)
            if "new_rollback = 1" in sql:
                return "".join(f"{a['rollback_count']}\t{null if a['rollback_step'] is None else a['rollback_step']}\n"
                               for a in mine if a["new_rollback"])
            if "attempt = " in sql:
                attempt = re.search(r"attempt = '([^']*)'", sql).group(1)
                hit = [a for a in mine if a["attempt"] == attempt][:1]
                return "".join(f"{a['new_rollback']}\t{null if a['rollback_step'] is None else a['rollback_step']}"
                               f"\t{a['rollback_count']}\n" for a in hit)
            return f"{max((a['rollback_count'] for a in mine), default=0)}\n"
        if "FROM metrics_raw" in sql and "branch" in sql:
            run_id = re.search(r"run_id = '([^']*)'", sql).group(1)
            triples = {(r["step"], r["rank"], r.get("branch", 0)) for r in self.metrics if r["run_id"] == run_id}
            return "".join(f"{s}\t{r}\t{b}\n" for s, r, b in sorted(triples))
        run_id = re.search(r"run_id = '([^']*)'", sql).group(1)
        if "FROM ingest_batches" in sql:
            source = re.search(r"source_file = '([^']*)'", sql).group(1)
            mine = [b for b in self.batches if b["run_id"] == run_id and b["source_file"] == source]
            return f"{max((b['end_offset'] for b in mine), default=0)}\t{sum(b['lines'] for b in mine)}\n"
        if "FROM metrics_raw" in sql:
            pairs = {(r["step"], r["rank"]) for r in self.metrics if r["run_id"] == run_id}
            return "".join(f"{s}\t{r}\n" for s, r in sorted(pairs))
        raise AssertionError(f"unexpected SQL: {sql}")

    def duplicate_pairs(self, run_id):
        keys = [(r["step"], r["name"], r["rank"]) for r in self.metrics if r["run_id"] == run_id]
        return len(keys) - len(set(keys))


def line(step, **extra):
    """One JSONL line with two metrics, loss and lr."""
    return json.dumps({"step": step, "loss": 3.0 - step / 100, "lr": 0.001, **extra}) + "\n"


def append(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)


def full_parse_rows(path, run_id):
    return _parse_jsonl_content(Path(path).read_text(encoding="utf-8"), run_id, run_id)["rows"]


def test_half_written_line_waits_for_its_newline(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0) + line(1) + line(2) + '{"step": 3, "loss": 3.')
    ch = FakeClickHouse()
    w = Watcher(path, run_id="r1", exec_fn=ch)

    b1 = w.poll_once()
    assert (b1.first_step, b1.last_step, b1.lines) == (0, 2, 3)
    assert w.offset == len((line(0) + line(1) + line(2)).encode())
    assert w.poll_once() is None  # still no newline after step 3

    append(path, '14}\n')
    b2 = w.poll_once()
    assert (b2.first_step, b2.last_step, b2.lines, b2.start_offset) == (3, 3, 1, b1.end_offset)
    assert [r["value"] for r in ch.metrics if r["step"] == 3] == [3.14]
    assert ch.metrics == full_parse_rows(path, "r1")


def test_batches_chain_and_rows_match_a_full_parse(tmp_path):
    dry_lines = DRYRUN1.read_text(encoding="utf-8").splitlines(keepends=True)[:25]
    path = tmp_path / "metrics.jsonl"
    path.write_text("")
    ch = FakeClickHouse()
    w = Watcher(path, run_id="dry", exec_fn=ch)

    for chunk in (dry_lines[:1], dry_lines[1:11], dry_lines[11:21], dry_lines[21:]):  # flushes at 0, 10, 20, end
        append(path, "".join(chunk))
        assert w.poll_once() is not None
        assert w.poll_once() is None  # nothing new

    assert [b["start_offset"] for b in ch.batches[1:]] == [b["end_offset"] for b in ch.batches[:-1]]
    assert ch.batches[-1]["end_offset"] == path.stat().st_size
    assert sum(b["lines"] for b in ch.batches) == 25
    assert ch.metrics == full_parse_rows(path, "dry")  # same invented times as a one-shot load
    assert len({r["time"] for r in ch.metrics}) == 25
    assert ch.duplicate_pairs("dry") == 0


def test_restart_continues_at_the_saved_offset_and_line_number(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(line(s) for s in range(12)))
    ch = FakeClickHouse()
    Watcher(path, run_id="r1", exec_fn=ch).poll_once()

    append(path, "".join(line(s) for s in range(12, 25)))
    w2 = Watcher(path, run_id="r1", exec_fn=ch)
    batch = w2.poll_once()
    assert (batch.first_step, batch.lines, batch.skipped_lines) == (12, 13, 0)
    assert w2.line_index == 25
    assert ch.metrics == full_parse_rows(path, "r1")
    assert ch.duplicate_pairs("r1") == 0


def test_resumed_segment_loads_only_steps_not_yet_stored(tmp_path):
    # Segment A flushed steps 0..7, then the job died; the checkpoint held history to step 9 (#606, #512).
    seg_a = tmp_path / "a" / "g8" / "metrics.jsonl"
    seg_b = tmp_path / "b" / "g8" / "metrics.jsonl"
    seg_a.parent.mkdir(parents=True)
    seg_b.parent.mkdir(parents=True)
    seg_a.write_text("".join(line(s, run_id="r7", time=1000 + s) for s in range(8)))
    seg_b.write_text("".join(line(s, run_id="r7", time=2000 + s) for s in range(15)))
    ch = FakeClickHouse()

    Watcher(seg_a, exec_fn=ch).poll_once()
    batch = Watcher(seg_b, exec_fn=ch).poll_once()

    assert (batch.lines, batch.skipped_lines, batch.rows) == (15, 8, 7 * 2)
    assert sorted({r["step"] for r in ch.metrics}) == list(range(15))
    assert {r["run_id"] for r in ch.metrics} == {"r7"}
    assert ch.duplicate_pairs("r7") == 0


def test_run_id_comes_from_the_rows_then_the_folder(tmp_path):
    with_id = tmp_path / "g8" / "metrics.jsonl"
    with_id.parent.mkdir()
    with_id.write_text(line(0, run_id="r9") + line(1, run_id="r9"))
    w = Watcher(with_id, exec_fn=FakeClickHouse())
    w.poll_once()
    assert w.run_id == "r9"

    no_id = tmp_path / "dryrun1-full" / "metrics.jsonl"
    no_id.parent.mkdir()
    no_id.write_text(line(0))
    w = Watcher(no_id, exec_fn=FakeClickHouse())
    w.poll_once()
    assert w.run_id == "dryrun1-full"


def test_a_second_run_id_in_the_same_file_stops_the_watcher(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0, run_id="r9") + line(1, run_id="other"))
    ch = FakeClickHouse()
    with pytest.raises(WatchError, match="run_id 'other'"):
        Watcher(path, exec_fn=ch).poll_once()
    assert ch.metrics == []


def test_broken_complete_line_inserts_nothing_and_names_the_byte(tmp_path):
    path = tmp_path / "metrics.jsonl"
    good = line(0) + line(1)
    path.write_text(good + '{"step": 2, "loss": }\n')
    ch = FakeClickHouse()
    w = Watcher(path, run_id="r1", exec_fn=ch)
    with pytest.raises(WatchError, match=f"line 3 at byte {len(good.encode())}"):
        w.poll_once()
    assert ch.metrics == [] and ch.batches == [] and w.offset == 0


def test_truncated_file_stops_the_watcher(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0) + line(1))
    w = Watcher(path, run_id="r1", exec_fn=FakeClickHouse())
    w.poll_once()
    path.write_text(line(0))
    with pytest.raises(WatchError, match="shorter than the resume offset"):
        w.poll_once()


def test_crash_between_the_two_inserts_does_not_double_rows(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0) + line(1))
    ch = FakeClickHouse()
    ch.fail_batch_inserts = 1  # rows go in, the ingest_batches row does not
    with pytest.raises(ConnectionError):
        Watcher(path, run_id="r1", exec_fn=ch).poll_once()
    assert len(ch.metrics) == 4 and ch.batches == []

    append(path, line(2))
    batch = Watcher(path, run_id="r1", exec_fn=ch).poll_once()  # the restart
    assert (batch.first_step, batch.lines, batch.skipped_lines) == (0, 3, 2)
    assert sorted({r["step"] for r in ch.metrics}) == [0, 1, 2]
    assert ch.duplicate_pairs("r1") == 0


def test_clickhouse_down_stops_the_watcher_instead_of_polling(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))

    def down(sql, data=None):
        raise ConnectionError("connection refused")

    def no_sleep(seconds):
        raise AssertionError("the watcher kept polling a dead server")

    with pytest.raises(ConnectionError):
        Watcher(path, run_id="r1", exec_fn=down).run(poll=2, sleep=no_sleep)


def test_main_exits_1_and_says_why_when_clickhouse_is_down(tmp_path, capsys):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))
    assert main([str(path), "--run-id", "r1", "--url", "http://127.0.0.1:1"]) == 1
    out = capsys.readouterr()
    assert "error: ClickHouse at http://127.0.0.1:1 failed, watcher stopped" in out.err
    assert f"NOT LOADED: {len(line(0))} bytes after the offset" in out.out


def test_summary_tells_an_unfinished_line_from_unloaded_lines(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0) + '{"step": 1, "lo')
    w = Watcher(path, run_id="r1", exec_fn=FakeClickHouse())
    w.poll_once()
    assert w.summary().endswith("(15 bytes of an unfinished last line not loaded)")


def test_waits_for_a_missing_file_then_exits_when_idle(tmp_path):
    path = tmp_path / "live" / "metrics.jsonl"
    ch = FakeClickHouse()
    w = Watcher(path, run_id="r1", exec_fn=ch)
    assert w.poll_once() is None

    clock = [0.0]
    writes = {2.0: line(0), 4.0: line(1)}

    def sleep(seconds):
        clock[0] += seconds
        if clock[0] in writes:
            path.parent.mkdir(exist_ok=True)
            append(path, writes[clock[0]])

    w.run(poll=2, idle_exit=6, sleep=sleep, monotonic=lambda: clock[0])
    assert [b["last_step"] for b in ch.batches] == [0, 1]
    assert clock[0] == 10.0  # last line at t=4, then idle for 6 s


def test_second_watcher_on_the_same_file_is_refused(tmp_path):
    pytest.importorskip("fcntl")
    path = tmp_path / "metrics.jsonl"
    path.write_text("")
    first = lock_source(path)
    try:
        with pytest.raises(WatchError, match="already loading"):
            lock_source(path)
    finally:
        first.close()
    lock_source(path).close()  # free again once the first watcher is gone


@pytest.mark.skipif(
    not os.environ.get("CLICKHOUSE_URL"),
    reason="set CLICKHOUSE_URL to run the live ClickHouse catch-up load of dry run 1 (needs a running server; "
           "skipped otherwise so main has no red tests)",
)
def test_live_dryrun1_catch_up_load():
    run_id = f"pytest_watch_{os.getpid()}"
    prepare_schema()
    try:
        Watcher(DRYRUN1, run_id=run_id).run(poll=0.2, idle_exit=0.5)
        assert Watcher(DRYRUN1, run_id=run_id).poll_once() is None  # a restart finds nothing new

        def one(sql):
            return ch_Exec(f"{sql} FORMAT TabSeparated").strip()

        where = f"run_id = '{run_id}'"
        assert one(f"SELECT uniqExact(step), count(), countIf(value IS NULL) FROM metrics_raw WHERE {where}") == (
            "1222\t19753\t0"
        )
        assert one(
            f"SELECT count() FROM (SELECT step, name, rank FROM metrics_raw WHERE {where} "
            f"GROUP BY step, name, rank HAVING count() > 1)"
        ) == "0"
        assert one(f"SELECT sum(lines), max(end_offset) FROM ingest_batches WHERE {where}") == (
            f"1222\t{DRYRUN1.stat().st_size}"
        )
    finally:
        for table in ("metrics_raw", "ingest_batches"):
            ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run_id}' SETTINGS mutations_sync = 2")


# --- #847: one file per attempt, tagged by g5_adapter.py with attempt, rollback_count and rollback_step ---

def tagged(step, attempt, count, rollback_step=None, loss=None):
    tags = {"run_id": "v5main", "attempt": attempt, "rollback_count": count}
    if rollback_step is not None:
        tags["rollback_step"] = rollback_step
    return json.dumps({"step": step, **tags, "loss": 3.0 - step / 100 if loss is None else loss, "lr": 0.001}) + "\n"


def attempt_file(tmp_path, attempt, steps, count, rollback_step=None, loss=None):
    path = tmp_path / attempt / "g8" / "metrics.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(tagged(s, attempt, count, rollback_step, loss) for s in steps))
    return path


def load(path, ch):
    w = Watcher(path, exec_fn=ch)
    while w.poll_once() is not None:
        pass
    return w


def stored(ch, attempt, name="loss"):
    return sorted(r["step"] for r in ch.metrics if r.get("attempt") == attempt and r["name"] == name)


def test_tags_are_not_metrics_and_go_on_every_row(tmp_path):
    ch = FakeClickHouse()
    load(attempt_file(tmp_path, "4101.0", range(3), 0), ch)
    assert {r["name"] for r in ch.metrics} == {"loss", "lr"}
    assert {(r["attempt"], r["branch"]) for r in ch.metrics} == {("4101.0", 0)}
    assert ch.attempts == [{"run_id": "v5main", "attempt": "4101.0", "rollback_count": 0, "rollback_step": None,
                            "new_rollback": 0, "source_file": ch.attempts[0]["source_file"],
                            "first_seen": ch.attempts[0]["first_seen"]}]


def test_rollback_then_crash_resume(tmp_path):
    """Step 6's example at 1/50 scale: attempt 1 trains 0..20, attempt 2 rolls back to 10 (replays 0..10, trains
    11..15, crashes), attempt 3 resumes from its commit at 13 (replays 0..13, trains 14..18)."""
    ch = FakeClickHouse()
    load(attempt_file(tmp_path, "4101.0", range(21), 0, loss=9.0), ch)
    w2 = load(attempt_file(tmp_path, "4188.0", range(16), 1, 10, loss=2.0), ch)
    w3 = load(attempt_file(tmp_path, "4188.1", range(19), 1, 10, loss=2.0), ch)

    assert stored(ch, "4101.0") == list(range(21))       # kept: steps 11..20 are the abandoned branch, still there
    assert stored(ch, "4188.0") == list(range(11, 16))   # replayed 0..10 skipped, 11..15 are new training
    assert stored(ch, "4188.1") == list(range(16, 19))   # replayed 0..13 and 14..15 (attempt 2 has them) skipped
    assert (w2.totals["skipped_lines"], w3.totals["skipped_lines"]) == (11, 16)
    assert [(a["attempt"], a["rollback_count"], a["rollback_step"], a["new_rollback"]) for a in ch.attempts] == [
        ("4101.0", 0, None, 0), ("4188.0", 1, 10, 1), ("4188.1", 1, 10, 0)]
    assert {r["branch"] for r in ch.metrics if r["attempt"] == "4101.0"} == {0}
    assert {r["branch"] for r in ch.metrics if r["attempt"] in ("4188.0", "4188.1")} == {1}


def test_restarted_loader_keeps_its_rollback_and_stores_nothing_twice(tmp_path):
    ch = FakeClickHouse()
    load(attempt_file(tmp_path, "4101.0", range(21), 0), ch)
    path = attempt_file(tmp_path, "4188.0", range(16), 1, 10)
    ch.fail_batch_inserts = 1  # stops between the metrics_raw insert and its ingest_batches row
    with pytest.raises(ConnectionError):
        Watcher(path, exec_fn=ch).poll_once()
    load(path, ch)  # the restart: run_attempts already says "new rollback"; the rows it inserted are not repeated
    assert [a["attempt"] for a in ch.attempts] == ["4101.0", "4188.0"]
    assert stored(ch, "4188.0") == list(range(11, 16))
    assert ch.duplicate_pairs("v5main") == 5 * 2  # steps 11..15 once per branch, loss and lr; no other repeats


def test_second_rollback(tmp_path):
    ch = FakeClickHouse()
    load(attempt_file(tmp_path, "a1", range(21), 0), ch)
    load(attempt_file(tmp_path, "a2", range(19), 1, 10), ch)
    load(attempt_file(tmp_path, "a3", range(17), 2, 14), ch)
    assert stored(ch, "a2") == list(range(11, 19))
    assert stored(ch, "a3") == list(range(15, 17))
    assert [a["new_rollback"] for a in ch.attempts] == [0, 1, 1]


def test_attempt_changes_mid_file_is_refused(tmp_path):
    path = attempt_file(tmp_path, "4101.0", range(2), 0)
    append(path, tagged(2, "4188.0", 0))
    with pytest.raises(WatchError, match="attempt"):
        load(path, FakeClickHouse())


def test_rollback_without_step_is_refused(tmp_path):
    ch = FakeClickHouse()
    load(attempt_file(tmp_path, "4101.0", range(3), 0), ch)
    with pytest.raises(WatchError, match="rollback_step"):
        load(attempt_file(tmp_path, "4188.0", range(3), 1), ch)


def test_untagged_file_sends_no_attempt_sql(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0) + line(1))
    sent = []
    ch = FakeClickHouse()
    load(path, lambda sql, data=None: sent.append(sql) or ch(sql, data))
    assert not any("run_attempts" in sql or "branch" in sql for sql in sent)
    assert all("attempt" not in r and "branch" not in r for r in ch.metrics)



@pytest.mark.skipif(not os.environ.get("CLICKHOUSE_URL"),
                    reason="set CLICKHOUSE_URL to run the live rollback load (needs a running server)")
def test_live_rollback_and_abandoned_view(tmp_path):
    """The rollback-then-crash example through a real ClickHouse: the SQL, `run_attempts` and `metrics_branches`."""
    run_id = f"pytest_rollback_{os.getpid()}"

    def file(attempt, steps, count, rollback_step=None):
        path = tmp_path / attempt / "g8" / "metrics.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(tagged(s, attempt, count, rollback_step).replace('"v5main"', f'"{run_id}"')
                                for s in steps))
        return path

    def one(sql):
        return ch_Exec(f"{sql} FORMAT TabSeparated").strip()

    prepare_schema()
    try:
        for args in (("a1", range(21), 0), ("a2", range(16), 1, 10), ("a3", range(19), 1, 10)):
            Watcher(file(*args)).run(poll=0.1, idle_exit=0.2)
        where = f"run_id = '{run_id}' AND name = 'loss'"
        assert one(f"SELECT attempt, min(step), max(step), count(), any(branch) FROM metrics_raw WHERE {where} "
                   "GROUP BY attempt ORDER BY attempt") == "a1\t0\t20\t21\t0\na2\t11\t15\t5\t1\na3\t16\t18\t3\t1"
        assert one(f"SELECT attempt, rollback_count, rollback_step, new_rollback FROM run_attempts "
                   f"WHERE run_id = '{run_id}' ORDER BY attempt") == "a1\t0\t\\N\t0\na2\t1\t10\t1\na3\t1\t10\t0"
        # Abandoned: attempt 1's steps 11..20 only. The run as it is: one row per step 0..18.
        assert one(f"SELECT attempt, min(step), max(step), count() FROM metrics_branches WHERE {where} "
                   "AND abandoned = 1 GROUP BY attempt") == "a1\t11\t20\t10"
        assert one(f"SELECT count(), uniqExact(step), min(step), max(step) FROM metrics_branches WHERE {where} "
                   "AND abandoned = 0") == "19\t19\t0\t18"
    finally:
        for table in ("metrics_raw", "ingest_batches", "run_attempts"):
            ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run_id}' SETTINGS mutations_sync = 2")


# --- #1479: Team 5's attempt block (written_by, parent_id, reason, start_step) and each row's attempt_id ---

A, B, C = "5b91d04a" * 4, "a7f3c2e1" * 4, "c0ffee00" * 4


def lineage_file(tmp_path, attempt, count, rollback_step, block, producers):
    """A g8 file as g5_adapter.py writes it with #1479's manifest block: `producers` maps step -> attempt_id
    (None for a legacy row without one)."""
    lines = []
    for step, producer in producers.items():
        rec = json.loads(tagged(step, attempt, count, rollback_step))
        rec.update({k: v for k, v in block.items() if v is not None})
        if producer is not None:
            rec["attempt_id"] = producer
        lines.append(json.dumps(rec) + "\n")
    path = tmp_path / attempt / "g8" / "metrics.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(lines))
    return path


def fresh(tmp_path, steps):
    block = {"written_by": A, "parent_id": None, "reason": "fresh", "start_step": 0}
    return lineage_file(tmp_path, "4101.0", 0, None, block, {s: A for s in steps})


def rolled_back(tmp_path, replayed, new):
    block = {"written_by": B, "parent_id": A, "reason": "rollback", "start_step": 10}
    return lineage_file(tmp_path, "4188.0", 1, 10, block, {**{s: A for s in replayed}, **{s: B for s in new}})


def test_lineage_goes_to_run_attempts_and_each_row(tmp_path):
    ch = FakeClickHouse()
    load(fresh(tmp_path, range(21)), ch)
    load(rolled_back(tmp_path, range(11), range(11, 16)), ch)
    assert [(a["attempt_id"], a["parent_id"], a["reason"], a["start_step"]) for a in ch.attempts] == [
        (A, "", "fresh", 0), (B, A, "rollback", 10)]
    assert {r["attempt_id"] for r in ch.metrics if r["attempt"] == "4101.0"} == {A}
    assert {r["attempt_id"] for r in ch.metrics if r["attempt"] == "4188.0"} == {B}
    assert stored(ch, "4188.0") == list(range(11, 16))


def test_stored_replay_keeps_its_producer(tmp_path):
    # Attempt 1's watcher loaded only steps 0..5. Attempt 2 replays 0..10: steps 6..10 are stored now, from
    # attempt 2's file, but were trained by attempt 1, and say so.
    ch = FakeClickHouse()
    load(fresh(tmp_path, range(6)), ch)
    load(rolled_back(tmp_path, range(11), range(11, 13)), ch)
    got = {r["step"]: r["attempt_id"] for r in ch.metrics if r["attempt"] == "4188.0" and r["name"] == "loss"}
    assert got == {**{s: A for s in range(6, 11)}, 11: B, 12: B}


def test_legacy_rows_and_files_without_lineage(tmp_path):
    ch = FakeClickHouse()
    load(attempt_file(tmp_path, "4101.0", range(3), 0), ch)  # no #1479 block: as before
    block = {"written_by": B, "parent_id": None, "reason": "resume", "start_step": 2}
    load(lineage_file(tmp_path, "4188.0", 0, None, block, {0: None, 1: None, 2: None, 3: B}), ch)
    assert "attempt_id" not in ch.attempts[0]
    assert (ch.attempts[1]["attempt_id"], ch.attempts[1]["parent_id"]) == (B, "")
    assert {r["attempt_id"] for r in ch.metrics if r["attempt"] == "4101.0"} == {""}
    assert {r["attempt_id"] for r in ch.metrics if r["attempt"] == "4188.0"} == {B}


def test_attempt_block_changes_mid_file_is_refused(tmp_path):
    path = rolled_back(tmp_path, range(2), range(2, 3))
    rec = json.loads(path.read_text().splitlines()[-1])
    append(path, json.dumps({**rec, "step": 3, "written_by": "c" * 32}) + "\n")
    with pytest.raises(WatchError, match="attempt"):
        load(path, FakeClickHouse())


def test_lineage_fields_are_not_metrics(tmp_path):
    path = rolled_back(tmp_path, range(1), range(1, 2))
    assert {r["name"] for r in full_parse_rows(path, "v5main")} == {"loss", "lr"}


@pytest.mark.skipif(not os.environ.get("CLICKHOUSE_URL"),
                    reason="set CLICKHOUSE_URL to run the live lineage load (needs a running server)")
def test_live_lineage_columns(tmp_path):
    run_id = f"pytest_lineage_{os.getpid()}"

    def one(sql):
        return ch_Exec(f"{sql} FORMAT TabSeparated").strip()

    prepare_schema()
    try:
        for path in (fresh(tmp_path, range(6)), rolled_back(tmp_path, range(11), range(11, 13))):
            path.write_text(path.read_text().replace('"v5main"', f'"{run_id}"'))
            Watcher(path).run(poll=0.1, idle_exit=0.2)
        assert one(f"SELECT attempt, attempt_id, parent_id, reason, start_step FROM run_attempts "
                   f"WHERE run_id = '{run_id}' ORDER BY attempt") == (
            f"4101.0\t{A}\t\tfresh\t0\n4188.0\t{B}\t{A}\trollback\t10")
        assert one(f"SELECT attempt, attempt_id, min(step), max(step) FROM metrics_branches "
                   f"WHERE run_id = '{run_id}' AND name = 'loss' GROUP BY attempt, attempt_id ORDER BY 1, 3") == (
            f"4101.0\t{A}\t0\t5\n4188.0\t{A}\t6\t10\n4188.0\t{B}\t11\t12")
    finally:
        for table in ("metrics_raw", "ingest_batches", "run_attempts"):
            ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run_id}' SETTINGS mutations_sync = 2")


def test_initializer_without_reason_is_stored_as_unknown(tmp_path):
    # #1479: growth and puzzle initializers omit reason; the watcher stores '' and does not guess one.
    ch = FakeClickHouse()
    block = {"written_by": A, "parent_id": None, "start_step": 0}
    load(lineage_file(tmp_path, "4101.0", 0, None, block, {0: A, 1: A}), ch)
    assert (ch.attempts[0]["attempt_id"], ch.attempts[0]["reason"], ch.attempts[0]["start_step"]) == (A, "", 0)
    assert {r["attempt_id"] for r in ch.metrics} == {A}


def test_attempt_killed_before_its_first_commit(tmp_path):
    """Team 7's case (CAP, 6 Dec): commits every 5 steps. Attempt 1 trains 0..12 and crashes. Attempt 2 resumes from
    the commit at 10, trains 11..14 and is killed before its first commit at 15, mid-line. Attempt 3 resumes from
    10 again; its parent is attempt 1, so no attempt names attempt 2. The watcher loads all three and flags nothing."""
    ch = FakeClickHouse()
    load(lineage_file(tmp_path, "4101.0", 0, None,
                      {"written_by": A, "parent_id": None, "reason": "fresh", "start_step": 0},
                      {s: A for s in range(13)}), ch)
    killed = lineage_file(tmp_path, "4101.1", 0, None,
                          {"written_by": B, "parent_id": A, "reason": "resume", "start_step": 10},
                          {**{s: A for s in range(11)}, **{s: B for s in range(11, 15)}})
    with killed.open("a") as f:
        f.write('{"step": 15, "run_id": "v5main", "attempt": "4101.1"')  # SIGKILL mid-write: no newline
    load(killed, ch)
    load(lineage_file(tmp_path, "4101.2", 0, None,
                      {"written_by": C, "parent_id": A, "reason": "resume", "start_step": 10},
                      {**{s: A for s in range(11)}, **{s: C for s in range(11, 21)}}), ch)

    assert [(a["attempt_id"], a["parent_id"], a["new_rollback"]) for a in ch.attempts] == [
        (A, "", 0), (B, A, 0), (C, A, 0)]
    assert B not in {a["parent_id"] for a in ch.attempts}  # no attempt names attempt 2 as parent
    loss = {r["step"]: r["attempt_id"] for r in ch.metrics if r["name"] == "loss"}
    assert loss == {**{s: A for s in range(13)}, 13: B, 14: B, **{s: C for s in range(15, 21)}}
    assert {r["branch"] for r in ch.metrics} == {0}  # no rollback, so metrics_branches hides nothing


# --- #1480 review item 3: a second rollback to a checkpoint saved before the first one ---------------------------

D = "d00dfeed" * 4


def second_rollback_files(tmp_path):
    """Attempt A trains 0..20. B rolls back to 10 and trains 11..18. C rolls back to 10 again: it restores A's
    checkpoint, whose history has no rollback event, so its manifest holds 1 event, as B's does. D is a crash resume
    of C from C's checkpoint at 15, trains 16..25. Count 1 on B, C and D."""
    a = lineage_file(tmp_path, "4101.0", 0, None, {"written_by": A, "parent_id": None, "reason": "fresh",
                                                   "start_step": 0}, {s: A for s in range(21)})
    b = lineage_file(tmp_path, "4188.0", 1, 10, {"written_by": B, "parent_id": A, "reason": "rollback",
                                                 "start_step": 10}, {**{s: A for s in range(11)},
                                                                     **{s: B for s in range(11, 19)}})
    c = lineage_file(tmp_path, "4190.0", 1, 10, {"written_by": C, "parent_id": A, "reason": "rollback",
                                                 "start_step": 10}, {**{s: A for s in range(11)},
                                                                     **{s: C for s in range(11, 21)}})
    d = lineage_file(tmp_path, "4190.1", 1, 10, {"written_by": D, "parent_id": C, "reason": "resume",
                                                 "start_step": 15}, {**{s: A for s in range(11)},
                                                                     **{s: C for s in range(11, 16)},
                                                                     **{s: D for s in range(16, 26)}})
    return a, b, c, d


def surviving(ch, name="loss"):
    """The `metrics_branches` view in Python: {step: attempt} of the rows no later rollback cut off."""
    cuts: dict[int, int] = {}
    for a in ch.attempts:
        if a["new_rollback"]:
            for b in range(a["rollback_count"]):
                cuts[b] = min(cuts.get(b, a["rollback_step"]), a["rollback_step"])
    rows = [r for r in ch.metrics if r["name"] == name and r["step"] <= cuts.get(r["branch"], 10**9)]
    assert len({r["step"] for r in rows}) == len(rows), "two surviving rows for one step"
    return {r["step"]: r["attempt"] for r in rows}


def test_second_rollback_to_an_earlier_checkpoint_is_a_new_branch(tmp_path):
    ch = FakeClickHouse()
    a, b, c, _ = second_rollback_files(tmp_path)
    for path in (a, b, c):
        load(path, ch)
    assert [(x["attempt"], x["new_rollback"], x["rollback_count"]) for x in ch.attempts] == [
        ("4101.0", 0, 0), ("4188.0", 1, 1), ("4190.0", 1, 2)]
    assert stored(ch, "4190.0") == list(range(11, 21))  # before the fix: none, all taken for repeats of B's
    assert {r["branch"] for r in ch.metrics if r["attempt"] == "4190.0"} == {2}
    assert surviving(ch) == {**{s: "4101.0" for s in range(11)}, **{s: "4190.0" for s in range(11, 21)}}


def test_crash_resume_after_the_second_rollback_stays_on_its_branch(tmp_path):
    ch = FakeClickHouse()
    for path in second_rollback_files(tmp_path):
        load(path, ch)
    assert (ch.attempts[-1]["new_rollback"], ch.attempts[-1]["rollback_count"]) == (0, 2)  # C's branch, by parent_id
    assert stored(ch, "4190.1") == list(range(21, 26))  # 16..20 repeat C's rows
    assert surviving(ch) == {**{s: "4101.0" for s in range(11)}, **{s: "4190.0" for s in range(11, 21)},
                             **{s: "4190.1" for s in range(21, 26)}}


def test_restarted_watcher_keeps_the_branch_it_chose(tmp_path):
    ch = FakeClickHouse()
    a, b, c, _ = second_rollback_files(tmp_path)
    for path in (a, b, c):
        load(path, ch)
    rows = len(ch.metrics)
    w = load(c, ch)  # the watcher for C restarts: it reads its run_attempts row, not the count on the line
    assert (w.branch, w.new_rollback, len(ch.attempts), len(ch.metrics)) == (2, True, 3, rows)


def test_resume_with_unknown_parent_goes_on_the_newest_branch(tmp_path):
    ch = FakeClickHouse()
    a, b, c, _ = second_rollback_files(tmp_path)
    for path in (a, b, c):
        load(path, ch)
    load(lineage_file(tmp_path, "4190.2", 1, 10, {"written_by": D, "parent_id": None, "reason": "resume",
                                                  "start_step": 20}, {s: D for s in range(21, 23)}), ch)
    assert ch.attempts[-1]["rollback_count"] == 2


@pytest.mark.skipif(not os.environ.get("CLICKHOUSE_URL"),
                    reason="set CLICKHOUSE_URL to run the live second-rollback load (needs a running server)")
def test_live_second_rollback_view(tmp_path):
    """The same four attempts through a real ClickHouse: `metrics_branches` hides all of B and A above 10."""
    run_id = f"pytest_rollback2_{os.getpid()}"

    def one(sql):
        return ch_Exec(f"{sql} FORMAT TabSeparated").strip()

    prepare_schema()
    try:
        for path in second_rollback_files(tmp_path):
            path.write_text(path.read_text().replace('"v5main"', f'"{run_id}"'))
            Watcher(path).run(poll=0.1, idle_exit=0.2)
        where = f"run_id = '{run_id}' AND name = 'loss'"
        assert one(f"SELECT attempt, rollback_count, new_rollback FROM run_attempts WHERE run_id = '{run_id}' "
                   "ORDER BY attempt") == "4101.0\t0\t0\n4188.0\t1\t1\n4190.0\t2\t1\n4190.1\t2\t0"
        assert one(f"SELECT attempt, min(step), max(step), count() FROM metrics_branches WHERE {where} "
                   "AND abandoned = 0 GROUP BY attempt ORDER BY attempt") == (
            "4101.0\t0\t10\t11\n4190.0\t11\t20\t10\n4190.1\t21\t25\t5")
        assert one(f"SELECT attempt, min(step), max(step) FROM metrics_branches WHERE {where} AND abandoned = 1 "
                   "GROUP BY attempt ORDER BY attempt") == "4101.0\t11\t20\n4188.0\t11\t18"
    finally:
        for table in ("metrics_raw", "ingest_batches", "run_attempts"):
            ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run_id}' SETTINGS mutations_sync = 2")
