#!/usr/bin/env python3
"""Running cost and cost per billion tokens from the metrics a run logs (T08 R2).

In simple words: nodes are paid for every hour they are rented. Each logged step is billed for the time it took on the
wall clock, so cost so far = billed hours x nodes x price per node-hour, and cost per billion tokens = cost so far /
tokens trained so far x 1e9. The price and the node count are inputs: no price, provider or hardware is in the repo.

Billed seconds for a step (the same rule as private dashboard panel 49, so the panel and this module agree):

    billed = min(max(wall-clock gap since the previous logged step, the step's own perf/step_ms), max_gap_s)

- The wall-clock gap counts evaluations, saves and data waits between steps, which are paid for too.
- perf/step_ms is the floor: a row with no real `time` (dry run 2 logged none) is billed its step time only, so a run
  without timestamps reads low. Dry run 2: 3,638 s of steps against 4,788 s on the wall clock (76%).
- max_gap_s caps one gap (default 1,800 s): a stop longer than that is taken as nodes not rented, not as cost.
  A restart shorter than the cap is billed, as Team 07 counts restart node-hours.
- The first logged step has no previous step: it is billed its step time.
- Steps are taken in wall-clock order (logging order when there are no timestamps). A step logged twice (replayed
  after a rollback) is one entry at its first time, with both attempts' tokens: the replay's time is not billed until
  per-attempt ingestion (#847 follow-up) gives each attempt its own rows.
- A row with no real `time` is billed its step time; in ClickHouse the loader gives such rows invented times 1 s apart,
  so the panel bills at least 1 s a step. The two agree for steps of 1 s or longer (dry run 2: about 3 to 4 s).
- Tokens: train/input_positions summed over ranks (the same count as data_tokens_seen); scored tokens are reported too.

    python -I teams/08-monitoring/cost/cost_panel.py --jsonl metrics.jsonl --node-hour-usd <PRICE> --nodes <NODES>
    python -I teams/08-monitoring/cost/cost_panel.py --jsonl metrics.jsonl --node-hour-usd <PRICE> --nodes <NODES> --json out.json

Only the standard library is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import sys

TOKENS = "train/input_positions"
SCORED = "train/scored_tokens"
STEP_MS = "perf/step_ms"
MAX_GAP_S = 1800.0


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _time(v):
    """Seconds since the epoch from a number or an ISO string; None when the row has no usable time."""
    if _num(v) is not None:
        return float(v)
    if isinstance(v, str) and v.strip():
        try:
            return datetime.fromisoformat(v.strip().replace("Z", "+00:00").replace(" UTC", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def check_config(node_hour_usd, nodes, max_gap_s=MAX_GAP_S):
    if _num(node_hour_usd) is None or node_hour_usd <= 0:
        raise ValueError("node_hour_usd must be a positive price per node-hour")
    if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 1:
        raise ValueError("nodes must be a whole number >= 1")
    if _num(max_gap_s) is None or max_gap_s <= 0:
        raise ValueError("max_gap_s must be positive")


def _steps(rows):
    """One entry per logged step (ranks combined), in wall-clock order, or logging order without timestamps."""
    by_step, order = {}, []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or _num(r.get("step")) is None:
            continue
        tok, ms = _num(r.get(TOKENS)), _num(r.get(STEP_MS))
        if tok is None and ms is None:
            continue  # an evaluation-only row: not a training step
        key = int(r["step"])
        if key not in by_step:
            by_step[key] = {"step": key, "tokens": 0.0, "scored": 0.0, "step_s": 0.0, "time": None, "order": i}
            order.append(key)
        s = by_step[key]
        s["tokens"] += tok or 0.0
        s["scored"] += _num(r.get(SCORED)) or 0.0
        s["step_s"] = max(s["step_s"], (ms or 0.0) / 1000)     # ranks run in lockstep: the slowest rank's time
        t = _time(r.get("time", r.get("timestamp")))
        if t is not None:
            s["time"] = t if s["time"] is None else min(s["time"], t)
    steps = [by_step[k] for k in order]
    if all(s["time"] is not None for s in steps):
        steps.sort(key=lambda s: (s["time"], s["order"]))
    return steps


def step_costs(rows, node_hour_usd, nodes=1, max_gap_s=MAX_GAP_S):
    """Cumulative cost per logged step: a list of dicts, one per step, in billing order.

    rows: metrics.jsonl records (dicts). node_hour_usd: price of one node for one hour. nodes: nodes rented.
    """
    check_config(node_hour_usd, nodes, max_gap_s)
    out, billed, tokens, scored, prev_t = [], 0.0, 0.0, 0.0, None
    for s in _steps(rows):
        gap = s["time"] - prev_t if s["time"] is not None and prev_t is not None else 0.0
        billed += min(max(gap, s["step_s"]), max_gap_s)
        tokens += s["tokens"]
        scored += s["scored"]
        if s["time"] is not None:
            prev_t = s["time"]
        cost = billed / 3600 * nodes * node_hour_usd
        out.append({"step": s["step"], "billed_s": billed, "tokens": tokens, "scored_tokens": scored,
                    "cost_usd": cost,
                    "usd_per_billion_tokens": cost / tokens * 1e9 if tokens > 0 else None,
                    "usd_per_billion_scored_tokens": cost / scored * 1e9 if scored > 0 else None})
    return out


def summary(rows, node_hour_usd, nodes=1, max_gap_s=MAX_GAP_S):
    """The latest numbers: what the panel's legend shows as last value."""
    series = step_costs(rows, node_hour_usd, nodes, max_gap_s)
    last = series[-1] if series else {"step": None, "billed_s": 0.0, "tokens": 0.0, "scored_tokens": 0.0,
                                      "cost_usd": 0.0, "usd_per_billion_tokens": None,
                                      "usd_per_billion_scored_tokens": None}
    timed = sum(1 for s in _steps(rows) if s["time"] is not None)
    return {**last, "steps": len(series), "steps_with_time": timed, "node_hour_usd": node_hour_usd, "nodes": nodes,
            "max_gap_s": max_gap_s}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jsonl", required=True, help="the run's metrics.jsonl")
    ap.add_argument("--node-hour-usd", type=float, required=True, help="price of one node for one hour (USD)")
    ap.add_argument("--nodes", type=int, default=1, help="nodes rented (default 1)")
    ap.add_argument("--max-gap", type=float, default=MAX_GAP_S, help="longest gap billed, seconds (default 1800)")
    ap.add_argument("--json", default=None, help="also write the per-step series and summary here")
    a = ap.parse_args(argv)
    rows = []
    with open(a.jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a torn last line from a live run
    try:
        s = summary(rows, a.node_hour_usd, a.nodes, a.max_gap)
    except ValueError as exc:
        ap.error(str(exc))
    per_b = lambda v: f"${v:,.2f}" if v is not None else "n/a"
    print(f"steps billed:                 {s['steps']:,} ({s['steps_with_time']:,} with a wall-clock time)")
    print(f"billed time:                  {s['billed_s']:,.1f} s ({s['billed_s'] / 3600:,.3f} h) x {s['nodes']} node(s)"
          f" at ${s['node_hour_usd']:,.2f} per node-hour")
    print(f"running cost:                 ${s['cost_usd']:,.2f}")
    print(f"tokens trained:               {s['tokens']:,.0f} (scored {s['scored_tokens']:,.0f})")
    print(f"cost per billion tokens:      {per_b(s['usd_per_billion_tokens'])}")
    print(f"cost per billion scored:      {per_b(s['usd_per_billion_scored_tokens'])}")
    if s["steps"] and s["steps_with_time"] == 0:
        print("note: no row has a wall-clock time, so each step is billed its step time only (a lower bound)")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"summary": s, "steps": step_costs(rows, a.node_hour_usd, a.nodes, a.max_gap)}, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
