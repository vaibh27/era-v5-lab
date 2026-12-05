"""Private panels 39-43: alarm state, events list, expert load distribution and router balance (Week 5, item 3)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import urllib.parse
import urllib.request
import uuid

import pytest

HERE = Path(__file__).resolve().parent
PRIVATE_JSON = HERE / "private_v1.json"
ALARM_STATE, EVENTS, DISTRIBUTION, BALANCE = 39, 40, 42, 43


def _dash():
    return json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))


def _panels():
    return {p["id"]: p for p in _dash()["panels"]}


def _sql(pid):
    return _panels()[pid]["targets"][0]["rawSql"]


def test_panels_and_layer_variable():
    d = _dash()
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids))
    p = _panels()
    assert p[ALARM_STATE]["type"] == p[EVENTS]["type"] == "table"
    assert p[DISTRIBUTION]["type"] == p[BALANCE]["type"] == "trend"
    assert "FROM run_events FINAL" in _sql(ALARM_STATE) and "FROM run_events FINAL" in _sql(EVENTS)
    assert "'${layer}'" in _sql(DISTRIBUTION) and "expert_load.%.%" in _sql(BALANCE)
    layer = next(v for v in d["templating"]["list"] if v["name"] == "layer")
    assert not layer["multi"] and "expert_load.%.%" in layer["query"]


def test_panel_32_counts_checkpoints_from_commits_but_not_restarts():
    sql = _panels()[32]["targets"][0]["rawSql"]
    assert sql.count("countIf(event IN ('events.loaded', 'commits.loaded')) = 0") == 2   # checkpoints, failed checkpoints
    assert ("multiIf(countIf(event = 'events.loaded') > 0, countIf(kind = 'restart'), countIf(event = 'commits.loaded') > 0 "
            "AND countIf(kind = 'restart') > 0, countIf(kind = 'restart'), NULL) AS restarts") in sql
    assert "if(countIf(event = 'events.loaded') = 0, NULL, countIf(kind = 'restart_failed')) AS failed_restores" in sql


def test_even_share_line_is_dashed():
    ov = next(o for o in _panels()[DISTRIBUTION]["fieldConfig"]["overrides"] if o["matcher"]["options"] == ".* even share$")
    props = {p["id"]: p["value"] for p in ov["properties"]}
    assert props["custom.lineStyle"]["fill"] == "dash"


def _ch(sql: str, data: bytes | None = None) -> str:
    url = "http://127.0.0.1:8123/?" + urllib.parse.urlencode({"query": sql})
    with urllib.request.urlopen(urllib.request.Request(url, data=data or b"", method="POST"), timeout=10) as r:
        return r.read().decode("utf-8")


def _ch_up() -> bool:
    try:
        return _ch("SELECT 1").strip() == "1"
    except Exception:
        return False


def _rule_rows(run, statuses):
    """run_events coverage rows as load_run_events.py --alarm-coverage writes them."""
    return [{"run_id": run, "event_time": None, "step": None, "kind": "coverage", "event": f"rule.{rule}",
             "severity": "", "source": "alarms", "event_key": f"{run}-rule-{rule}",
             "detail": json.dumps({"status": status, "rows_evaluated": 0 if status != "evaluated" else 10,
                                   "reason": "test: never readable" if status == "not_evaluated" else ""})}
            for rule, status in statuses.items()]


def _rows(sql: str, run: str, layer: str = "0"):
    q = sql.replace("$event_run", f"'{run}'").replace("$run", f"'{run}'").replace("${layer}", layer)
    return [json.loads(x) for x in _ch(q + " FORMAT JSONEachRow").strip().splitlines()]


@pytest.mark.skipif(not _ch_up(), reason="ClickHouse server is not reachable on 127.0.0.1:8123")
def test_panel_sql_on_clickhouse():
    sys.path.insert(0, str(HERE.parent / "clickhouse"))
    from load_jsonl import ensure_schema
    from load_run_events import alarm_row, coverage_row, ensure_table, insert_rows, parse_alarm_coverage  # noqa: F401
    ensure_schema()
    ensure_table()
    run = f"test-evx-{uuid.uuid4().hex[:8]}"
    events = [alarm_row({"step": 50, "metric": "indic_share", "rule": "indic_share", "severity": "page"}, run),
              alarm_row({"step": 120, "metric": "tokens_per_second", "rule": "throughput_drop", "severity": "warn"}, run),
              alarm_row({"step": 180, "metric": "tokens_per_second", "rule": "throughput_drop", "severity": "warn"}, run),
              coverage_row(run, "alarms"), coverage_row(run, "commits"),
              *_rule_rows(run, {"non_finite": "evaluated", "spike_score": "evaluated", "ema_z": "off",
                                "throughput_drop": "evaluated", "moe_routing": "not_evaluated", "static_bound": "off",
                                "val_regression": "off", "indic_share": "evaluated"}),
              coverage_row(f"{run}-old", "alarms"),  # alarm hits loaded without alarms.py --coverage
              {"run_id": run, "event_time": "2026-11-27 10:00:00.000", "step": 100, "kind": "checkpoint",
               "event": "checkpoint.committed", "severity": "", "detail": "{}", "source": "commits", "event_key": f"{run}-c100"}]
    metrics = [{"run_id": run, "step": s, "time": "2026-11-27 00:00:00.000", "name": "loss_ntp", "value": 5.0 - s / 100}
               for s in (0, 50, 100, 120, 180)]
    metrics[0]["value"] = 0.0  # the record's placeholder at step 0
    for step, loads in ((50, [[8, 0, 0, 0], [1, 1, 1, 1]]), (100, [[2, 2, 2, 2], [4, 2, 1, 1]])):
        for layer, row in enumerate(loads):
            for expert, v in enumerate(row):
                metrics.append({"run_id": run, "step": step, "time": "2026-11-27 00:00:00.000",
                                "name": f"expert_load.{layer}.{expert}", "value": float(v)})
    try:
        insert_rows(events)
        _ch("INSERT INTO metrics_raw FORMAT JSONEachRow", "\n".join(map(json.dumps, metrics)).encode())

        state = {r["rule"]: r for r in _rows(_sql(ALARM_STATE), run)}
        assert state["indic_share"]["state"] == "fired" and int(state["indic_share"]["first_step"]) == 50
        assert state["throughput_drop"]["state"] == "fired" and int(state["throughput_drop"]["hits"]) == 2
        assert int(state["throughput_drop"]["last_step"]) == 180 and state["throughput_drop"]["severity"] == "warn"
        assert state["non_finite"]["state"] == "ok" and int(state["non_finite"]["hits"]) == 0
        assert state["ema_z"]["state"] == "off"
        assert state["moe_routing"]["state"] == "could not evaluate"
        assert state["moe_routing"]["reason"] == "test: never readable"
        old = {r["rule"]: r["state"] for r in _rows(_sql(ALARM_STATE), f"{run}-old")}
        assert set(old.values()) == {"not recorded"} and len(old) == 13
        assert len(state) == 13 and state["eval_lag"]["state"] == "not recorded"  # no eval_lag data loaded
        assert {state[r]["state"] for r in ("no_new_step", "node_lost", "data_part_failed", "worker_no_event")} == {
            "not recorded"}  # R1, r1_rules.py

        ev = _rows(_sql(EVENTS), run)
        assert [(int(r["step"]), r["kind"]) for r in ev] == [(50, "alarm"), (100, "checkpoint"), (120, "alarm"), (180, "alarm")]
        assert math.isclose(float(ev[1]["training_loss"]), 4.0)

        dist = _rows(_sql(DISTRIBUTION), run, layer="0")
        at50 = {r["series"]: float(r["value"]) for r in dist if int(r["step"]) == 50}
        assert math.isclose(at50[f"{run} expert 00"], 1.0) and math.isclose(at50[f"{run} even share"], 0.25)
        for step in (50, 100):
            shares = [float(r["value"]) for r in dist if int(r["step"]) == step and "expert" in r["series"]]
            assert math.isclose(sum(shares), 1.0)

        bal = {(int(r["step"]), r["series"]): float(r["value"]) for r in _rows(_sql(BALANCE), run)}
        assert math.isclose(bal[(50, f"{run} layer 0")], 25.0)    # avg 2 / max 8: one expert takes every pick
        assert math.isclose(bal[(50, f"{run} layer 1")], 100.0)   # perfectly even
        assert math.isclose(bal[(100, f"{run} layer 1")], 50.0)   # avg 2 / max 4
    finally:
        _ch(f"ALTER TABLE run_events DELETE WHERE run_id LIKE '{run}%' SETTINGS mutations_sync = 2")
        _ch(f"ALTER TABLE metrics_raw DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2")


DRYRUN2 = HERE.parents[1] / "05-architecture/results/dryrun2-1234/metrics.jsonl"


@pytest.mark.skipif(not _ch_up(), reason="ClickHouse server is not reachable on 127.0.0.1:8123")
def test_dryrun2_raw_log_shows_moe_routing_could_not_evaluate(tmp_path):
    """The replay TSAI asked for, end to end: dry run 2's raw log through alarms.py --coverage and load_run_events.py,
    then panel 39's own SQL. With the default settings moe_routing must read 'could not evaluate', not 'ok'."""
    import subprocess
    if not DRYRUN2.exists():
        pytest.skip("dry run 2 record not in this checkout")
    alarms, cov = tmp_path / "alarms.jsonl", tmp_path / "cov.jsonl"
    with open(alarms, "w", encoding="utf-8") as out:
        subprocess.run([sys.executable, "-I", str(HERE.parent / "alarms" / "alarms.py"), "--jsonl", str(DRYRUN2),
                        "--coverage", str(cov)], stdout=out, check=True, capture_output=False, stderr=subprocess.DEVNULL)
    run = f"test-raw-dr2-{uuid.uuid4().hex[:8]}"
    subprocess.run([sys.executable, "-I", str(HERE.parent / "clickhouse" / "load_run_events.py"), "--run-id", run,
                    "--alarms", str(alarms), "--alarm-coverage", str(cov)], check=True, capture_output=True)
    try:
        state = {r["rule"]: r for r in _rows(_sql(ALARM_STATE), run)}
        assert state["moe_routing"]["state"] == "could not evaluate"
        assert "needs 1000 in a row" in state["moe_routing"]["reason"]  # readable, but 50-step logging never gives 1,000
        assert state["indic_share"]["state"] == "could not evaluate"
        assert state["spike_score"]["state"] == "fired" and state["throughput_drop"]["state"] == "fired"
        assert state["non_finite"]["state"] == "ok"
        assert {state[r]["state"] for r in ("ema_z", "static_bound", "val_regression")} == {"off"}
    finally:
        _ch(f"ALTER TABLE run_events DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2")



@pytest.mark.skipif(not _ch_up(), reason="ClickHouse server is not reachable on 127.0.0.1:8123")
def test_panel_32_restarts_blank_from_dryrun2_commits_alone():
    """TSAI review: dry run 2's commits.jsonl alone shows 9 checkpoints; restarts stay blank, not 0."""
    import subprocess
    commits = HERE.parents[1] / "05-architecture/results/dryrun2-1234/commits.jsonl"
    if not commits.exists():
        pytest.skip("dry run 2 record not in this checkout")
    run = f"test-commits-{uuid.uuid4().hex[:8]}"
    subprocess.run([sys.executable, "-I", str(HERE.parent / "clickhouse" / "load_run_events.py"), "--run-id", run,
                    "--commits", str(commits)], check=True, capture_output=True)
    try:
        row, = _rows(_sql(32), run)
        assert row["restarts"] is None and row["failed_restores"] is None
        assert int(row["checkpoints"]) == 9 and int(row["failed_checkpoints"]) == 0
    finally:
        _ch(f"ALTER TABLE run_events DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2")


def test_panel_6_reads_both_gpu_memory_names():
    sql = _panels()[6]["targets"][0]["rawSql"]
    assert "name IN ('gpu_alloc_gib', 'gpu_alloc_gb')" in sql   # metrics_writer.py name / the trainer's own name


def test_private_step_time_panel():
    p = _panels()[47]
    assert p["title"] == "Step time (ms, perf/step_ms)" and p["type"] == "trend"
    assert "name IN ('perf/step_ms', 'step_time_ms')" in p["targets"][0]["rawSql"]
    assert p["fieldConfig"]["defaults"]["unit"] == "ms"


def test_every_chart_shows_current_min_max_mean():
    for p in _dash()["panels"]:
        if p["type"] in ("trend", "timeseries"):
            calcs = p.get("options", {}).get("legend", {}).get("calcs") or []
            assert {"lastNotNull", "min", "max", "mean"} <= set(calcs), (p["id"], p["title"])
