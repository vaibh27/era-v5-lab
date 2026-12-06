"""R1 alarms (TSAI, G8 3 Dec, and the 08 closure list, 4 Dec): one fake-metric test per alarm, plus a clean run.

Every test writes a fake run to disk (metrics.jsonl rows, and event lines in an events directory as
`common/events.py` writes them) and drives `r1_rules.Watcher` with a fake clock, so a 10-minute stall takes no time.
No network, no GPU.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import pytest

ALARMS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ALARMS))
sys.path.insert(0, str(ALARMS.parent / "clickhouse"))
from load_run_events import alarm_row  # noqa: E402
from r1_rules import (JsonlTail, NodeLostMonitor, NoNewStepMonitor, PartFailedMonitor, Watcher,  # noqa: E402
                      WorkerSilenceMonitor, main, node_beacon, worker_beacon)

T0 = 1_796_000_000.0   # fixed start, Unix seconds (Dec 2026)
STEP_S = 2.0           # one training step every 2 s
HOSTS = ["host-a", "host-b", "host-c", "host-d"]


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def row(step, **m):
    base = {"step": step, "time": T0 + step * STEP_S, "loss_ntp": 3.0 - step * 1e-4, "tokens_per_second": 50_000.0}
    base.update(m)
    return base


def write_rows(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def beat(events, host, t, node=None):
    rec = {"schema": "v5-event/1", "time": iso(t), "host": host, "run_id": "r1-test", "job_id": "4242",
           "event": "node.alive"}
    if node is not None:
        rec["node"] = node
    with open(events / f"{host}-1000.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


@pytest.fixture
def run(tmp_path):
    events = tmp_path / "events"
    events.mkdir()
    return tmp_path / "metrics.jsonl", events


# No new step for 10 minutes -----------------------------------------------------------------------------------------

def test_no_new_step_pages_once_after_600_s(run):
    metrics, _ = run
    write_rows(metrics, [row(s) for s in range(1, 103)])
    w = Watcher(metrics=metrics)
    last = T0 + 102 * STEP_S
    assert w.poll(last + 5) == []                   # rows read, run healthy
    assert w.poll(last + 599) == []                 # 599 s: under the limit
    hits = w.poll(last + 600)
    assert [(h["rule"], h["severity"], h["step"]) for h in hits] == [("no_new_step", "page", 102)]
    assert "last step 102" in hits[0]["detail"]
    assert w.poll(last + 660) == []                 # one page per stall, not one per check


def test_no_new_step_rearms_when_steps_come_back(run):
    metrics, _ = run
    write_rows(metrics, [row(s) for s in range(1, 103)])
    w = Watcher(metrics=metrics)
    last = T0 + 102 * STEP_S
    w.poll(last)
    assert len(w.poll(last + 600)) == 1
    write_rows(metrics, [row(s, time=last + 600 + s) for s in range(103, 110)])   # last row at last + 709
    assert w.poll(last + 720) == []
    assert w.poll(last + 709 + 599) == []
    hits = w.poll(last + 709 + 600)
    assert [(h["rule"], h["step"]) for h in hits] == [("no_new_step", 109)]


def test_no_new_step_quiet_before_first_step_and_after_final_step():
    m = NoNewStepMonitor(stall_s=600, final_step=500)
    assert m.check(T0 + 10_000) == []               # model load or restore: not armed yet
    m.observe({"step": 500, "time": T0}, T0)
    assert m.check(T0 + 10_000) == []               # run finished at its last step


def test_no_new_step_row_without_time_uses_read_time():
    m = NoNewStepMonitor(stall_s=600)
    m.observe({"step": 7}, now=T0)
    assert m.check(T0 + 599) == []
    assert m.check(T0 + 600)[0]["step"] == 7


# Node lost ----------------------------------------------------------------------------------------------------------

def test_node_lost_pages_once_for_the_silent_node(run):
    _, events = run
    for t in range(0, 1201, 60):                    # nodes 0 to 2 beat every 60 s for 20 min
        for i in range(3):
            beat(events, HOSTS[i], T0 + t, node=i)
        if t <= 300:                                # node 3 stops after 300 s
            beat(events, HOSTS[3], T0 + t, node=3)
    w = Watcher(events=events)
    assert w.poll(T0 + 300 + 299) == []
    hits = w.poll(T0 + 300 + 300)
    assert [(h["rule"], h["severity"], h["node"]) for h in hits] == [("node_lost", "page", 3)]
    assert "node 3" in hits[0]["detail"] and "3 other node(s)" in hits[0]["detail"]
    assert w.poll(T0 + 1200) == []                  # once per node


def test_node_lost_quiet_when_every_node_stops(run):
    _, events = run
    for t in range(0, 301, 60):
        for i in range(4):
            beat(events, HOSTS[i], T0 + t, node=i)
    w = Watcher(events=events)
    assert w.poll(T0 + 3600) == []                  # a stop or hang of the whole run is no_new_step's page


def test_node_lost_names_nodes_by_index_never_by_host(run):
    _, events = run
    for t in range(0, 601, 60):
        beat(events, HOSTS[0], T0 + t)              # no node field: named by first-seen order
        if t == 0:
            beat(events, HOSTS[1], T0 + t)
    hits = Watcher(events=events).poll(T0 + 600)
    assert [h["node"] for h in hits] == [1]
    text = json.dumps(hits)
    assert not any(h in text for h in HOSTS)


def test_node_lost_rearms_when_node_comes_back():
    m = NodeLostMonitor(lost_s=300)
    ev = lambda node, t: {"schema": "v5-event/1", "time": iso(t), "host": "h", "event": "node.alive",  # noqa: E731
                          "node": node}
    m.observe(ev(0, T0), T0)
    m.observe(ev(1, T0), T0)
    m.observe(ev(0, T0 + 300), T0 + 300)
    assert [h["node"] for h in m.check(T0 + 300)] == [1]
    m.observe(ev(1, T0 + 400), T0 + 400)
    m.observe(ev(0, T0 + 700), T0 + 700)
    assert [h["node"] for h in m.check(T0 + 700)] == [1]


def test_node_lost_quiet_when_beacons_mix_with_host_only_events():
    """Reproduces code-review #1: beacons carry host+node while Team 7 emit() writes host only."""
    m = NodeLostMonitor(lost_s=300)
    for t in range(0, 1661, 60):
        for i in range(2):
            m.observe({"schema": "v5-event/1", "time": iso(T0 + t), "host": HOSTS[i],
                       "event": "node.alive", "node": i}, T0 + t)
        if t == 1000 // 60 * 60:
            for i in range(2):
                m.observe({"schema": "v5-event/1", "time": iso(T0 + 1000), "host": HOSTS[i],
                           "event": "checkpoint.saved"}, T0 + 1000)
    assert m.check(T0 + 1660) == []


def test_node_lost_merges_host_only_event_before_first_beacon():
    m = NodeLostMonitor(lost_s=300)
    m.observe({"schema": "v5-event/1", "time": iso(T0), "host": HOSTS[0], "event": "checkpoint.saved"}, T0)
    m.observe({"schema": "v5-event/1", "time": iso(T0), "host": HOSTS[1], "event": "checkpoint.saved"}, T0)
    for t in range(60, 661, 60):
        for i in range(2):
            m.observe({"schema": "v5-event/1", "time": iso(T0 + t), "host": HOSTS[i],
                       "event": "node.alive", "node": i}, T0 + t)
    assert m.check(T0 + 660) == []


def test_node_lost_host_only_fallback_index_never_collides_with_node_index():
    m = NodeLostMonitor(lost_s=300)
    m.observe({"schema": "v5-event/1", "time": iso(T0), "host": HOSTS[0], "event": "node.alive", "node": 0}, T0)
    m.observe({"schema": "v5-event/1", "time": iso(T0), "host": HOSTS[2], "event": "checkpoint.saved"}, T0)
    m.observe({"schema": "v5-event/1", "time": iso(T0 + 300), "host": HOSTS[0], "event": "node.alive", "node": 0},
              T0 + 300)
    hits = m.check(T0 + 300)
    assert [(h["rule"], h["node"]) for h in hits] == [("node_lost", 1)]
    assert HOSTS[2] not in json.dumps(hits)


# The three alarms from alarms.py, through the same watcher ----------------------------------------------------------

def test_loss_spike_pages_at_the_spike(run):
    metrics, _ = run
    rows = [row(s, loss_ntp=3.0 + 0.01 * ((s * 7919) % 13 - 6)) for s in range(1, 701)]
    rows[499]["loss_ntp"] = 30.0                    # loss jumps 10x at step 500
    write_rows(metrics, rows)
    hits = Watcher(metrics=metrics).poll(T0 + 700 * STEP_S)
    assert [(h["rule"], h["severity"], h["step"], h["metric"]) for h in hits] == [
        ("spike_score", "page", 500, "loss_ntp")]


def test_nan_stops_at_once(run):
    metrics, _ = run
    write_rows(metrics, [row(s) for s in range(1, 300)] + [row(300, loss_ntp="nan")])
    hits = Watcher(metrics=metrics).poll(T0 + 300 * STEP_S)
    assert [(h["rule"], h["severity"], h["step"]) for h in hits] == [("non_finite", "stop", 300)]


def test_tokens_per_second_drop_warns(run):
    metrics, _ = run
    write_rows(metrics, [row(s, tokens_per_second=50_000.0 if s < 300 else 35_000.0) for s in range(1, 501)])
    hits = Watcher(metrics=metrics).poll(T0 + 500 * STEP_S)
    assert [(h["rule"], h["severity"], h["step"]) for h in hits] == [("throughput_drop", "warn", 399)]


def test_clean_run_fires_nothing(run):
    metrics, events = run
    w = Watcher(metrics=metrics, events=events)
    fired = []
    for s in range(1, 1301):                        # 1,300 steps, read every 30 steps (60 s)
        write_rows(metrics, [row(s, loss_ntp=3.0 + 0.01 * ((s * 7919) % 13 - 6),
                                 tokens_per_second=50_000.0 + 200.0 * ((s * 31) % 5 - 2))])
        if s % 30 == 0:
            now = T0 + s * STEP_S
            for i in range(4):
                beat(events, HOSTS[i], now, node=i)
            fired += w.poll(now + 1)
    assert fired == []


# Output: loads into run_events as it is, routes, reads whole lines only ---------------------------------------------

def test_alarm_hits_load_into_run_events_unchanged(run):
    metrics, events = run
    write_rows(metrics, [row(s) for s in range(1, 103)])
    for i in range(2):
        beat(events, HOSTS[i], T0, node=i)
    beat(events, HOSTS[0], T0 + 700, node=0)      # node 0 still writes; node 1 went quiet at T0
    hits = Watcher(metrics=metrics, events=events).poll(T0 + 204 + 600)
    assert {h["rule"] for h in hits} == {"no_new_step", "node_lost"}
    rows = [alarm_row(json.loads(json.dumps(h)), "r1-test") for h in hits]
    assert {r["event"] for r in rows} == {"alarm.no_new_step", "alarm.node_lost"}
    assert all(r["kind"] == "alarm" and r["severity"] == "page" and r["step"] == 102 for r in rows)
    assert len({r["event_key"] for r in rows}) == 2


def test_watcher_routes_each_alarm(run):
    metrics, _ = run
    write_rows(metrics, [row(s) for s in range(1, 103)])

    class Fake:
        def __init__(self):
            self.got = []

        def route(self, alarm, run_id=""):
            self.got.append((alarm["rule"], run_id))

    fake = Fake()
    Watcher(metrics=metrics, router=fake, run_id="r1-test").poll(T0 + 204 + 600)
    assert fake.got == [("no_new_step", "r1-test")]


def test_tail_reads_whole_lines_only(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"step": 1}\n{"step": 2')
    tail = JsonlTail(p)
    assert tail.read() == [{"step": 1}]
    with open(p, "a") as f:
        f.write(', "x": 1}\n')
    assert tail.read() == [{"step": 2, "x": 1}]
    assert tail.read() == []


def test_beacon_writes_one_event_line_per_interval(tmp_path, monkeypatch):
    import r1_rules
    monkeypatch.setattr(r1_rules, "_last_beacon", {})
    monkeypatch.setenv("NODE_RANK", "2")
    clock = iter([T0, T0 + 30, T0 + 61])
    recs = [node_beacon(events_dir=str(tmp_path), clock=lambda: next(clock)) for _ in range(3)]
    assert [r is not None for r in recs] == [True, False, True]
    lines = [json.loads(x) for f in tmp_path.glob("*.jsonl") for x in f.read_text().splitlines()]
    assert len(lines) == 2 and all(x["event"] == "node.alive" and x["node"] == 2 for x in lines)
    m = NodeLostMonitor()
    for x in lines:
        m.observe(x)
    assert list(m._last) == [("node", 2)]


def test_cli_once_prints_alarm_lines(run, capsys):
    metrics, _ = run
    write_rows(metrics, [row(1, loss_ntp="nan", time=time.time())])
    assert main(["--metrics", str(metrics), "--once", "--no-notify"]) == 0
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [(h["rule"], h["step"]) for h in out] == [("non_finite", 1)]


# A data part that fails twice (stream_v1 state/<part>.json) ---------------------------------------------------------

def put_state(state_dir, part, **state):
    p = state_dir / f"{part}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"part": part, **state}))


def test_part_failed_twice_pages_once(tmp_path):
    state = tmp_path / "state"
    part = "train/ind-sa-fw2/000_00001.parquet"
    put_state(state, part, attempt=1, status="downloading")
    w = Watcher(parts=state)
    assert w.poll(T0) == []
    put_state(state, part, attempt=1, status="failed", error="sha256 mismatch")
    assert w.poll(T0 + 60) == []                    # first failure: the run retries it
    put_state(state, part, attempt=2, status="downloading")
    assert w.poll(T0 + 120) == []
    put_state(state, part, attempt=2, status="failed", error="sha256 mismatch")
    hits = w.poll(T0 + 180)
    assert [(h["rule"], h["severity"], h["metric"], h["value"]) for h in hits] == [
        ("data_part_failed", "page", part, 2)]
    assert "failed 2 times" in hits[0]["detail"] and "sha256 mismatch" in hits[0]["detail"]
    put_state(state, part, attempt=3, status="failed", error="again")
    assert w.poll(T0 + 240) == []                   # once per part


def test_part_failed_seen_late_and_parts_kept_apart(tmp_path):
    state = tmp_path / "state"
    put_state(state, "train/a/1.parquet", attempt=2, status="failed")      # watcher started after both tries
    put_state(state, "train/a/2.parquet", attempt=1, status="failed")
    put_state(state, "train/a/3.parquet", attempt=2, status="uploaded")    # second try worked
    hits = Watcher(parts=state).poll(T0)
    assert [h["metric"] for h in hits] == ["train/a/1.parquet"]


def test_part_failed_from_event_lines(run):
    _, events = run
    with open(events / "host-a-1.jsonl", "a") as f:
        for attempt in (1, 2):
            f.write(json.dumps({"schema": "v5-event/1", "time": iso(T0 + attempt), "host": "host-a",
                                "event": "part.failed", "part": "heldout/b/7.parquet", "attempt": attempt}) + "\n")
    hits = Watcher(events=events).poll(T0 + 10)
    assert [(h["rule"], h["metric"]) for h in hits] == [("data_part_failed", "heldout/b/7.parquet")]


def test_part_failed_limit_is_config():
    m = PartFailedMonitor(fail_limit=3)
    assert m.observe({"part": "p", "attempt": 2, "status": "failed"}) == []
    assert len(m.observe({"part": "p", "attempt": 3, "status": "failed"})) == 1


# A worker with no event ---------------------------------------------------------------------------------------------

def worker_line(events, worker, t, event="worker.alive"):
    with open(events / f"data-{worker}.jsonl", "a") as f:
        f.write(json.dumps({"schema": "v5-event/1", "time": iso(t), "host": "host-x", "event": event,
                            "worker": worker}) + "\n")


def test_worker_with_no_event_pages_once(run):
    _, events = run
    for t in range(0, 1201, 60):
        worker_line(events, "w0", T0 + t)
        if t <= 300:
            worker_line(events, "w1", T0 + t)       # w1 stops after 300 s
    w = Watcher(events=events)
    assert w.poll(T0 + 300 + 599) == []
    hits = w.poll(T0 + 300 + 600)
    assert [(h["rule"], h["severity"], h["worker"]) for h in hits] == [("worker_no_event", "page", "w1")]
    assert w.poll(T0 + 1200) == []
    assert not any("host-x" in json.dumps(h) for h in hits)


def test_expected_worker_that_never_writes_pages(run):
    _, events = run
    worker_line(events, "w0", T0)
    w = Watcher(events=events, expect_workers=["w0", "w2"])
    assert w.poll(T0) == []                         # the watch starts
    worker_line(events, "w0", T0 + 540)
    hits = w.poll(T0 + 600)
    assert [h["worker"] for h in hits] == ["w2"]
    assert "since the watch began" in hits[0]["detail"]


def test_worker_done_is_not_paged_and_worker_back_rearms():
    m = WorkerSilenceMonitor(silent_s=600)
    rec = lambda w, t, ev="worker.alive": {"schema": "v5-event/1", "time": iso(t), "event": ev, "worker": w}  # noqa: E731
    m.observe(rec("w0", T0))
    m.observe(rec("w1", T0))
    m.observe(rec("w1", T0 + 10, "worker.done"))    # idle shutdown at the end of the run
    assert [h["worker"] for h in m.check(T0 + 600)] == ["w0"]
    m.observe(rec("w0", T0 + 700))
    assert m.check(T0 + 1000) == []
    assert [h["worker"] for h in m.check(T0 + 1300)] == ["w0"]


def test_worker_lines_do_not_count_as_nodes(run):
    _, events = run
    for t in range(0, 601, 60):
        beat(events, HOSTS[0], T0 + t, node=0)
        worker_line(events, "w0", T0 + t)
    beat(events, HOSTS[1], T0, node=1)
    hits = Watcher(events=events).poll(T0 + 600)
    assert [(h["rule"], h.get("node"), h.get("worker")) for h in hits] == [("node_lost", 1, None)]


def test_worker_beacon_alive_and_done(tmp_path, monkeypatch):
    import r1_rules
    monkeypatch.setattr(r1_rules, "_last_beacon", {})
    clock = iter([T0, T0 + 30, T0 + 61, T0 + 62])
    tick = lambda: next(clock)  # noqa: E731
    out = [worker_beacon("w3", events_dir=str(tmp_path), clock=tick) for _ in range(3)]
    out.append(worker_beacon("w3", events_dir=str(tmp_path), clock=tick, end=True))
    assert [r["event"] if r else None for r in out] == ["worker.alive", None, "worker.alive", "worker.done"]
    m = WorkerSilenceMonitor(silent_s=600)
    for f in tmp_path.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            m.observe(json.loads(line))
    assert m.check(T0 + 10_000) == []


def test_new_rule_hits_load_into_run_events(tmp_path):
    state = tmp_path / "state"
    put_state(state, "train/a/1.parquet", attempt=2, status="failed")
    hits = Watcher(parts=state, expect_workers=["w9"]).poll(T0)
    m = WorkerSilenceMonitor(silent_s=60, expected=["w9"])
    m.check(T0)
    hits += m.check(T0 + 60)
    rows = [alarm_row(h, "r1-test") for h in hits]
    assert {r["event"] for r in rows} == {"alarm.data_part_failed", "alarm.worker_no_event"}
    assert all(r["kind"] == "alarm" and r["severity"] == "page" for r in rows)
