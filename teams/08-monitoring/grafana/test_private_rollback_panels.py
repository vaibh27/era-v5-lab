"""Private panels 2 and 3 (the loss curves) after a rollback (#847).

The panels read `metrics_branches` (`clickhouse/run_attempts.sql`): `metrics_raw` with an `abandoned` flag on the rows
a rollback cut off. The dashboard switch `abandoned` hides them (default) or shows them as their own dashed series.
The static tests check the JSON. The live test runs the panel SQL on a rollback loaded by `watch_jsonl.py`; it needs
CLICKHOUSE_URL, as the other live tests.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

import pytest

HERE = Path(__file__).resolve().parent
PRIVATE_JSON = HERE / "private_v1.json"
LOSS_PANELS = {2: "loss_ntp", 3: "loss_mtp"}


def _dash():
    return json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))


def _sql(panel_id):
    return next(p for p in _dash()["panels"] if p["id"] == panel_id)["targets"][0]["rawSql"]


def test_switch_hides_abandoned_rows_by_default():
    var = next(v for v in _dash()["templating"]["list"] if v["name"] == "abandoned")
    assert var["type"] == "custom" and var["query"] == "hide,show"
    assert var["current"]["value"] == "hide"


@pytest.mark.parametrize("panel_id", sorted(LOSS_PANELS))
def test_loss_panels_read_the_view_and_obey_the_switch(panel_id):
    sql = _sql(panel_id)
    assert "FROM metrics_branches" in sql and f"name = '{LOSS_PANELS[panel_id]}'" in sql
    assert "(abandoned = 0 OR '${abandoned}' = 'show')" in sql
    # ClickHouse lets WHERE see SELECT aliases: a column called run_id here would turn `run_id IN ($run)` into a
    # test of the relabelled series and drop every abandoned row, so the switch would show nothing.
    assert not re.search(r"\bAS run_id\b", sql)
    panel = next(p for p in _dash()["panels"] if p["id"] == panel_id)
    split = next(t for t in panel["transformations"] if t["id"] == "partitionByValues")
    assert split["options"]["fields"] == ["series"]
    abandoned = {"id": "byRegexp", "options": ".*abandoned.*"}
    dashed = [o for o in panel["fieldConfig"]["overrides"] if o["matcher"] == abandoned]
    assert dashed and any(p["id"] == "custom.lineStyle" for p in dashed[0]["properties"])


@pytest.mark.skipif(not os.environ.get("CLICKHOUSE_URL"),
                    reason="set CLICKHOUSE_URL to run the loss panels on a live rollback (needs a running server)")
def test_live_switch_shows_and_hides_the_abandoned_branch(tmp_path):
    sys.path.insert(0, str(HERE.parent / "clickhouse"))
    from load_jsonl import ch_Exec
    from watch_jsonl import Watcher, prepare_schema

    run_id = f"pytest_panel_{os.getpid()}"

    def attempt(name, steps, count, rollback_step, loss):
        path = tmp_path / name / "g8" / "metrics.jsonl"
        path.parent.mkdir(parents=True)
        tags = {"run_id": run_id, "attempt": name, "rollback_count": count}
        if rollback_step is not None:
            tags["rollback_step"] = rollback_step
        path.write_text("".join(json.dumps({"step": s, **tags, "loss_ntp": loss}) + "\n" for s in steps))
        Watcher(path).run(poll=0.1, idle_exit=0.2)

    prepare_schema()
    try:
        attempt("4101.0", range(21), 0, None, 5.0)  # trains to 20, then the spike
        attempt("4188.0", range(16), 1, 10, 2.0)    # rolled back to 10: replays 0..10, trains 11..15
        for mode, want in (("hide", {run_id: (16, 0, 15)}),
                           ("show", {run_id: (16, 0, 15), f"{run_id} attempt 4101.0 abandoned": (10, 11, 20)})):
            sql = _sql(2).replace("$run", f"'{run_id}'").replace("${abandoned}", mode)
            out = ch_Exec(f"SELECT series, count(), min(step), max(step) FROM ({sql}) GROUP BY series "
                          "FORMAT TabSeparated")
            got = {s: (int(n), int(lo), int(hi)) for s, n, lo, hi in (ln.split("\t") for ln in out.splitlines())}
            assert got == want, mode
    finally:
        for table in ("metrics_raw", "ingest_batches", "run_attempts"):
            ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run_id}' SETTINGS mutations_sync = 2")
