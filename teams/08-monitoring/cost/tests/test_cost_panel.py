"""T08 R2: running cost and cost per billion tokens, the module and private dashboard panel 49 (CPU tests)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import urllib.parse
import urllib.request
import uuid

import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from cost_panel import step_costs, summary  # noqa: E402

COST_PY = HERE.parent / "cost_panel.py"
PRIVATE_JSON = TEAM / "grafana" / "private_v1.json"
DRYRUN2 = TEAM.parents[1] / "teams/05-architecture/results/dryrun2-1234/metrics.jsonl"
T0 = 1_764_900_000.0  # 2026-12-05 UTC, any fixed time
UNIT_PRICE = 1.0       # a price of 1 per node-hour: the cost then reads in node-hours (no real price in the repo)


def row(step, ms=2000.0, tokens=1000, scored=500, t=None, rank=None):
    r = {"step": step, "perf/step_ms": ms, "train/input_positions": tokens, "train/scored_tokens": scored}
    if t is not None:
        r["time"] = t
    if rank is not None:
        r["rank"] = rank
    return r


# Config is an input, so the same tests run at the production price and node count once they are set.
CONFIGS = [(36.0, 1), (36.0, 2), (12.5, 8)]


@pytest.mark.parametrize("price, nodes", CONFIGS)
def test_no_timestamps_bills_step_time(price, nodes):
    s = step_costs([row(i) for i in range(1, 11)], price, nodes)
    assert math.isclose(s[-1]["billed_s"], 20.0)
    assert math.isclose(s[-1]["cost_usd"], 20 / 3600 * nodes * price)
    assert math.isclose(s[-1]["usd_per_billion_tokens"], s[-1]["cost_usd"] / 10_000 * 1e9)
    assert math.isclose(s[-1]["usd_per_billion_scored_tokens"], s[-1]["cost_usd"] / 5_000 * 1e9)


@pytest.mark.parametrize("price, nodes", CONFIGS)
def test_wall_clock_gap_counts_evaluations_and_saves(price, nodes):
    # steps of 2 s, but logged 5 s apart: the 3 s between them (evaluation, save, data wait) is paid for too
    s = step_costs([row(i, t=T0 + 5 * i) for i in range(1, 5)], price, nodes)
    assert [round(x["billed_s"], 6) for x in s] == [2.0, 7.0, 12.0, 17.0]   # the first step: its step time


def test_step_time_is_the_floor_when_the_clock_gap_is_shorter():
    s = step_costs([row(1, t=T0), row(2, ms=4000, t=T0 + 1)], 10.0)
    assert math.isclose(s[-1]["billed_s"], 2 + 4)


def test_a_long_stop_is_capped_and_a_short_restart_is_billed():
    rows = [row(1, t=T0), row(2, t=T0 + 600), row(3, t=T0 + 600 + 7200)]   # a 10 min restart, then a 2 h stop
    s = step_costs(rows, 10.0, max_gap_s=1800)
    assert [x["billed_s"] for x in s] == [2.0, 602.0, 2402.0]


def test_ranks_are_combined_per_step():
    # two ranks: tokens add up, step time is the slower rank's (they run in lockstep), billed once
    rows = [row(1, ms=2000, tokens=1000, rank=0), row(1, ms=2500, tokens=1000, rank=1)]
    s = step_costs(rows, 36.0, 1)
    assert len(s) == 1 and s[0]["tokens"] == 2000 and math.isclose(s[0]["billed_s"], 2.5)


def test_rows_out_of_order_are_billed_in_wall_clock_order():
    rows = [row(2, t=T0 + 5), row(1, t=T0)]
    assert [x["step"] for x in step_costs(rows, 1.0)] == [1, 2]


def test_evaluation_only_rows_and_bad_values_are_skipped():
    rows = [{"step": 0, "val/bpb": 2.1}, row(1), {"step": 2, "perf/step_ms": float("nan"),
                                                     "train/input_positions": None}, "junk", {"no_step": 1}]
    s = step_costs(rows, 36.0)
    assert [x["step"] for x in s] == [1]


def test_iso_times_work_like_epoch_seconds():
    a = step_costs([row(1, t=T0), row(2, t=T0 + 5)], 10.0)
    b = step_costs([row(1, t="2026-12-05T02:00:00Z"), row(2, t="2026-12-05T02:00:05.000Z")], 10.0)
    assert [x["billed_s"] for x in a] == [x["billed_s"] for x in b]


def test_empty_run_and_no_tokens():
    assert summary([], 36.0)["cost_usd"] == 0.0 and summary([], 36.0)["steps"] == 0
    s = step_costs([{"step": 1, "perf/step_ms": 1000.0}], 36.0)
    assert s[0]["usd_per_billion_tokens"] is None and s[0]["cost_usd"] > 0


@pytest.mark.parametrize("price, nodes, gap", [(0, 1, 1800), (-1, 1, 1800), (float("nan"), 1, 1800), (None, 1, 1800),
                                               (36.0, 0, 1800), (36.0, 1.5, 1800), (36.0, True, 1800), (36.0, 1, 0)])
def test_bad_config_is_refused(price, nodes, gap):
    with pytest.raises(ValueError):
        step_costs([row(1)], price, nodes, gap)


def test_cli_prints_the_numbers_and_refuses_no_price(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text("\n".join(json.dumps(row(i, t=T0 + 4 * i)) for i in range(1, 4)) + '\n{"step": 4, "perf', encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", str(COST_PY), "--jsonl", str(f), "--node-hour-usd", "36", "--nodes", "2",
                          "--json", str(tmp_path / "o.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "running cost:                 $0.20" in out.stdout   # (2 + 4 + 4) s x 2 nodes x $36 / 3600
    assert json.loads((tmp_path / "o.json").read_text())["summary"]["steps"] == 3
    bad = subprocess.run([sys.executable, "-I", str(COST_PY), "--jsonl", str(f), "--node-hour-usd", "0"],
                         capture_output=True, text=True)
    assert bad.returncode != 0 and "node_hour_usd" in bad.stderr


def test_dryrun2_numbers():
    """Dry run 2 logged no timestamps: billed time is its step time, 3,638 s against 4,788 s on the wall clock."""
    if not DRYRUN2.exists():
        pytest.skip("dry run 2 record not in this checkout")
    rows = [json.loads(line) for line in DRYRUN2.read_text(encoding="utf-8").splitlines() if line.strip()]
    s = summary(rows, UNIT_PRICE, 1)
    assert s["steps"] == 1221 and s["steps_with_time"] == 0
    assert round(s["billed_s"], 1) == 3638.2
    assert s["tokens"] == 20_004_864 and s["scored_tokens"] == 8_365_665
    assert math.isclose(s["cost_usd"], 3638.172097966983 / 3600)              # node-hours at a unit price
    assert math.isclose(s["usd_per_billion_tokens"], s["cost_usd"] / 20_004_864 * 1e9)


# --- private dashboard panel 49: layout here, and the same numbers as the module on ClickHouse ---

def _dash():
    return json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))


def _panel():
    return next(p for p in _dash()["panels"] if p["id"] == 49)


def test_panel_49_and_its_variables():
    d, p = _dash(), _panel()
    assert p["type"] == "trend" and p["options"]["xField"] == "step"
    assert p["options"]["legend"]["calcs"] == ["lastNotNull", "min", "max", "mean"]
    sql = p["targets"][0]["rawSql"]
    assert "FROM metrics_raw" in sql and "run_id IN ($run)" in sql and "least(greatest(" in sql and "1800" in sql
    assert "${node_hour_usd}" in sql and "${nodes}" in sql
    vars_ = {v["name"]: v for v in d["templating"]["list"]}
    assert vars_["node_hour_usd"]["type"] == "textbox" and vars_["node_hour_usd"]["query"] == "0"  # no price in the repo
    assert vars_["nodes"]["type"] == "textbox"
    row = next(x for x in d["panels"] if x["id"] == 48)
    assert row["type"] == "row" and row["gridPos"]["y"] + 1 == p["gridPos"]["y"]


def test_no_cost_on_the_public_dashboard():
    public = (TEAM / "grafana" / "public_v1.json").read_text(encoding="utf-8")
    assert "node_hour_usd" not in public and "currencyUSD" not in public


def _ch(sql: str, data: bytes | None = None) -> str:
    url = "http://127.0.0.1:8123/?" + urllib.parse.urlencode({"query": sql})
    with urllib.request.urlopen(urllib.request.Request(url, data=data or b"", method="POST"), timeout=20) as r:
        return r.read().decode("utf-8")


def _ch_up() -> bool:
    try:
        return _ch("SELECT 1").strip() == "1"
    except Exception:
        return False


def _panel_last(run, price, nodes):
    sql = (_panel()["targets"][0]["rawSql"].replace("$run", f"'{run}'").replace("${node_hour_usd}", str(price))
           .replace("${nodes}", str(nodes)))
    out = [json.loads(x) for x in _ch(sql + " FORMAT JSONEachRow").strip().splitlines()]
    last = {}
    for r in out:
        last[r["series"].split(" ", 1)[1]] = (int(r["step"]), r["value"])
    return last, len(out)


@pytest.mark.skipif(not _ch_up(), reason="ClickHouse server is not reachable on 127.0.0.1:8123")
def test_panel_matches_the_module_on_clickhouse():
    sys.path.insert(0, str(TEAM / "clickhouse"))
    from load_jsonl import _parse_jsonl_content, ensure_schema
    ensure_schema()
    run = f"test-cost-{uuid.uuid4().hex[:8]}"
    # real timestamps, two ranks, a 10 min restart and a 2 h stop
    times = [T0 + 5 * i for i in range(1, 6)] + [T0 + 25 + 600, T0 + 25 + 600 + 7200]
    rows = [row(i + 1, ms=2000 + 500 * r, tokens=1000, t=t, rank=r) for i, t in enumerate(times) for r in (0, 1)]
    text = "\n".join(json.dumps(r) for r in rows)
    try:
        _ch("INSERT INTO metrics_raw FORMAT JSONEachRow",
            "\n".join(map(json.dumps, _parse_jsonl_content(text, run, run)["rows"])).encode())
        want = summary(rows, 36.0, 2)
        last, _ = _panel_last(run, 36.0, 2)
        assert last["running cost (USD)"][0] == 7
        assert math.isclose(last["running cost (USD)"][1], want["cost_usd"], rel_tol=1e-9)
        assert math.isclose(last["cost per billion tokens (USD)"][1], want["usd_per_billion_tokens"], rel_tol=1e-9)
        assert _panel_last(run, 0, 2)[1] == 0      # no price set: the panel is empty, not $0
    finally:
        _ch(f"ALTER TABLE metrics_raw DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2")


@pytest.mark.skipif(not _ch_up() or not DRYRUN2.exists(), reason="needs ClickHouse and the dry run 2 record")
def test_panel_matches_the_module_on_dryrun2():
    sys.path.insert(0, str(TEAM / "clickhouse"))
    from load_jsonl import _parse_jsonl_content, ensure_schema
    ensure_schema()
    run = f"test-cost-dr2-{uuid.uuid4().hex[:8]}"
    text = DRYRUN2.read_text(encoding="utf-8")
    try:
        _ch("INSERT INTO metrics_raw FORMAT JSONEachRow",
            "\n".join(map(json.dumps, _parse_jsonl_content(text, run, run)["rows"])).encode())
        want = summary([json.loads(x) for x in text.splitlines() if x.strip()], UNIT_PRICE, 1)
        last, _ = _panel_last(run, UNIT_PRICE, 1)
        assert last["running cost (USD)"][0] == 1221
        assert math.isclose(last["running cost (USD)"][1], want["cost_usd"], rel_tol=1e-9)
        assert math.isclose(last["cost per billion tokens (USD)"][1], want["usd_per_billion_tokens"], rel_tol=1e-9)
    finally:
        _ch(f"ALTER TABLE metrics_raw DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2")
