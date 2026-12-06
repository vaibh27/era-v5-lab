# Cost panel (T08 R2)

Running cost and cost per billion tokens, from the metrics a run already logs. Two parts that use the same rule:

- `cost_panel.py`: the function interface (`step_costs`, `summary`) and a CLI. Standard library only.
- Private dashboard panel 49 (`../grafana/private_v1.json`, row "Cost"): the same numbers live from `metrics_raw`.
  It is on the **private** dashboard only. The public page has no cost counter (TSAI decides that later).

## The rule

Nodes are paid for every hour they are rented, so:

    billed seconds for a step = min(max(wall-clock gap since the previous logged step, perf/step_ms), 1800)
    running cost             = billed hours so far x nodes x price per node-hour
    cost per billion tokens  = running cost / tokens trained so far x 1e9

- **Wall-clock gap:** evaluations, saves and data waits between steps are paid for too.
- **perf/step_ms is the floor.** A run with no `time` in its rows (dry run 2) is billed its step time only, so it reads
  low: dry run 2 has 3,638 s of steps against 4,788 s on the wall clock (76%). `MetricsWriter` writes `time` on every
  row, so a run that logs through it is billed on the wall clock.
- **One gap is capped at 1,800 s.** A longer stop is taken as nodes not rented. A shorter restart is billed, as Team 07
  counts restart node-hours (`teams/07-infrastructure/support/cost/gpu_cost.py` uses the same price x time model).
- **Tokens:** `train/input_positions` summed over ranks, the same count as `data_tokens_seen` (panel 37). The CLI also
  prints cost per billion scored tokens (`train/scored_tokens`).
- **Ranks:** combined per step; the step time is the slowest rank's.
- **A step logged twice** (replayed after a rollback) is one entry at its first time, with both attempts' tokens, until
  per-attempt ingestion (#847 follow-up) gives each attempt its own rows.

## Price and node count are inputs

No price, provider or hardware is in the repo.

- Dashboard: set `node_hour_usd` (price of one node for one hour, USD) and `nodes` at the top of the private
  dashboard. The saved price is 0, and with no price the panel is empty rather than showing $0.
- CLI and functions: `--node-hour-usd` and `--nodes`, or the `node_hour_usd` and `nodes` arguments. The tests take
  them as inputs, so they run at the production price and node count once those are set.

## Run

`<PRICE>` is the price of one node for one hour in USD and `<NODES>` the nodes rented; TSAI sets both. No price is
in the repo, so no example dollar figures are given here.

```bash
python -I teams/08-monitoring/cost/cost_panel.py --jsonl teams/05-architecture/results/dryrun2-1234/metrics.jsonl --node-hour-usd <PRICE> --nodes <NODES>
# tests (the two panel-vs-module tests need ClickHouse on 127.0.0.1:8123, otherwise they skip)
python -m pytest teams/08-monitoring/cost -q
```

What it prints for dry run 2 (the price-free lines; the cost lines are the formulas below):

```
steps billed:                 1,221 (0 with a wall-clock time)
billed time:                  3,638.2 s (1.011 h) x <NODES> node(s) at <PRICE> per node-hour
running cost:                 1.011 h x <NODES> x <PRICE>
tokens trained:               20,004,864 (scored 8,365,665)
cost per billion tokens:      running cost / 20,004,864 x 1e9
cost per billion scored:      running cost / 8,365,665 x 1e9
note: no row has a wall-clock time, so each step is billed its step time only (a lower bound)
```
