# Events view and expert load charts (Week 5, design task 3)

Capstone Lab 5 asks for a training dashboard with an **Events** view (as in the V4 LightningLM dashboard: checkpoints,
restarts, alarms with their state) and an **expert load distribution** chart (load per expert over steps, a dashed line
at the even share, an "even %" readout), plus router balance per layer. This file shows them on the real dry run 2
record (#869). Panels are in `grafana/private_v1.json`.

## 1. What is built

| Part | Where | What it does |
|---|---|---|
| `--commits` input | `clickhouse/load_run_events.py` | Reads Team 07's `commits.jsonl` (`ckpt/ckpt.py`): one `checkpoint` row per commit, with its real commit time; a rise in `epoch` (a new attempt took over the run) is a `restart` row. For runs with no event files, such as dry run 2. Store paths are not stored. |
| Panel 32 | infra health per run | Checkpoint columns count when either event files or `commits.jsonl` were loaded. Restarts come from event files; from `commits.jsonl` alone a restart shows only when the attempt epoch rises, otherwise the cell stays blank (a commit log cannot show a restart that never committed). Failed restores need event files. |
| Panel 39 | Alarm state per rule | Every `alarms.py` rule for each run whose alarms were loaded: **fired** (hits, first and last step, severity), **ok** (evaluated the data, did not fire), **could not evaluate** (input missing, unreadable, or too few consecutive steps for its patience; with the reason), **off** (disabled by default) or **not recorded** (alarms loaded without `alarms.py --coverage`). See section 5. |
| Panel 40 | Events list | Checkpoints, restarts and alarm hits in step order, with the training loss (`loss_ntp`) at that step. |
| Panel 42 | Expert load distribution, layer `$layer` | Each expert's share of its layer's picks per logged step, with the even share (1 / experts) dashed. |
| Panel 43 | Router balance per layer | **even %** = 100 × average expert load / busiest expert load per layer (100% even; 50% = busiest gets twice the average). Equals 100 / `expert_load_imbalance`. The legend's current value is the "even %" readout. |

## 2. Dry run 2 on the panels (28 Nov, local ClickHouse 24.8)

Loaded: `commits.jsonl` (9 lines) and the alarm hits of the composition replay
([`alarms/replay_dryrun2_indic_share.log`](../alarms/replay_dryrun2_indic_share.log)), both under `dryrun2-1234`.

**Panel 32:** restarts blank (commits only, no epoch rise), 9 checkpoints, 0 failed; alarm hits 0 stop, 2 page, 1 warn; last event step 1,221.

**Panel 39 (alarm state):**

| Rule | State | Hits | First / last step |
|---|---|---:|---|
| non_finite | ok | 0 | |
| spike_score | fired (page) | 1 | 1,184 |
| ema_z | off by default | 0 | |
| throughput_drop | fired (warn) | 1 | 226 |
| moe_routing | **could not evaluate** (section 4) | 0 | |
| static_bound | off by default | 0 | |
| val_regression | off by default | 0 | |
| indic_share | fired (page) | 1 | 50 |

**Panel 40 (events):** checkpoints at steps 0, 195, 350, 513, 672, 836, 993, 1,150 and 1,221 (commit times
27 Nov 09:44:55 to 11:08:54 UTC, reasons start / interval / final, all attempt 1, so no restart), and the three alarm
hits at 50, 226 and 1,184 (indic_share at 50: its first full 50-batch window). Training loss at the checkpoints falls from 6.80 (step 195) to 5.24 (step 1,221).
Checkpoint duration and size are not in `commits.jsonl`, so they are not shown for this run.

**Panels 42 and 43 (expert load, logged every 50 steps).** The busiest expert's share of its layer's picks, per layer
(panel 42 shows every expert; panel 43 shows the same balance as even %):

| Step | Busiest expert's share of the layer's picks, layers 0 to 7 |
|---:|---|
| 50 | 49.8%, 49.7%, 49.8%, 49.4%, 47.0%, 50.0%, 49.4%, 49.3% |
| 150 | 28.2%, 21.8%, 29.1%, 27.6%, 45.4%, 36.8%, 33.3%, 32.6% |
| 600 | 8.2%, 16.2%, 10.3%, 12.6%, 7.9%, 10.1%, 9.4%, 10.7% |
| 1,200 | 11.2%, 15.2%, 14.2%, 9.2%, 10.3%, 10.6%, 8.7%, 15.5% |

## 3. Finding: early routing is concentrated, then spreads

At step 50 the busiest expert in every layer takes 47% to 50% of its layer's picks. By step 150 it is 22% to 45%, and from
step 600 on 8% to 16% (table above). The run's own alarms did not show this (section 4). Model design detail (layer and
expert counts) is left to TSAI's architecture notes; this file gives shares only.

## 4. Finding: `moe_routing` was blind on dry run 2's `expert_load` (fixed)

`alarms.py` rule 5 (`moe_routing`) did not fire on dry run 2, although at step 50 every layer's MaxVio was far over its
limit of 1.0 (the busiest expert had about half of the picks). Two reasons, both reproduced on the record:

1. **Format.** The rule treated only a dict as per-layer data. The trainer logs a list of per-layer lists, which became
   one "layer" whose values were lists; they failed the number check and the streak reset on every row, so nothing was
   ever evaluated.
2. **Sparse logging.** A gap in step numbers resets the streak. With `expert_load` every 50 steps the streak never
   passes 1, so any `moe_patience` above 1 cannot fire.

**Fix (TSAI evidence review, defect 11).** The rule now reads a list of per-layer lists (or a 2-D array) the same as
`{layer: list}`; nothing that worked before changes. For sparse logging, `moe_gap_steps` (`--moe-gap STEPS`, default 1,
so the default behaviour is unchanged) counts snapshots up to that many steps apart as consecutive. Dry run 2's raw log:

| Settings | `moe_routing` hits |
|---|---:|
| before the fix, any patience | **0** (the format was not read) |
| defaults (patience 1,000, gap 1) | 0: 1,000 snapshots in a row never happen; panel 39 reads **could not evaluate** (section 5) |
| `--moe-patience 1` | **113**, from step 50, in every layer |
| `--moe-patience 3` (gap 1, #990's setting) | 0 (#990's replay is unchanged) |
| `--moe-patience 3 --moe-gap 50` | fires at **step 150** in every layer: three snapshots in a row (50, 100, 150) over the limit |

Every layer over the MaxVio limit in the early snapshots is worth a look by Team 05, but 24 snapshots of one dry run are
not proof of a sustained fault (TSAI review). For the main run, set `--moe-gap` to the `expert_load` logging interval
and `--moe-patience` to a number of snapshots, not steps.

The unified replay [#990](https://github.com/theschoolofai/era-v5-lab/pull/990) still records 0 unmodified
`moe_routing` firings at its setting (patience 3, gap 1) and injects a dead expert to show the rule fire.

## 5. Three alarm states: ok, fired, could not evaluate

TSAI review of #1087: a rule that did not fire is "ok" only if it could evaluate the data. `AlarmMonitor` now records,
for each rule, whether its input was on a row and whether the rule reached the point where it could fire, and for rules
with a patience (`moe_routing`, `throughput_drop`) the longest run of consecutive evaluated steps. `coverage()` gives
each rule `evaluated`, `not_evaluated` (with the reason) or `off`; firing is unchanged, and the counts are saved in
`state_dict()`.

```bash
python -I teams/08-monitoring/alarms/alarms.py --jsonl metrics.jsonl --coverage coverage.jsonl > alarms.jsonl
python -I teams/08-monitoring/clickhouse/load_run_events.py --run-id RUN --alarms alarms.jsonl --alarm-coverage coverage.jsonl
```

Dry run 2's raw log (#869), as panel 39 shows it:

| Rule | State | Rows evaluated | Reason |
|---|---|---:|---|
| non_finite | ok | 1,222 | |
| spike_score | fired (page, step 1,184) | 1,122 | |
| ema_z | off | 0 | off by default |
| throughput_drop | fired (warn, step 226) | 1,201 | |
| moe_routing | **could not evaluate** | 24 of 24 rows with `expert_load`, at most 1 in a row | readable since the defect 11 fix, but logged every 50 steps it never gives the default 1,000 consecutive snapshots (with `--moe-gap 50 --moe-patience 3` it evaluates and fires at step 150, section 4) |
| static_bound | off | 0 | off by default |
| val_regression | off | 0 | off by default |
| indic_share | **could not evaluate** | 0 | no row has indic_share (the raw log has no composition) |

With the default gap, a `moe_patience` above 1 on 50-step logging reads "could not evaluate: ... at most 1 consecutive at
most 1 steps apart; it needs N in a row (... set --moe-gap to the logging interval)".
Tests: `alarms/tests/test_alarm_coverage.py` (including the raw dry run 2 replay) and
`grafana/test_private_events_expert_panels.py::test_dryrun2_raw_log_shows_moe_routing_could_not_evaluate` (end to end on
ClickHouse).

## 6. Reproduce

```bash
python -I teams/08-monitoring/metrics_logger/dryrun2_composition.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --out ./out/dryrun2-1234/metrics.jsonl
python -I teams/08-monitoring/alarms/alarms.py --jsonl ./out/dryrun2-1234/metrics.jsonl > ./out/dryrun2-1234/alarms.jsonl
python -I teams/08-monitoring/clickhouse/load_jsonl.py --run-id dryrun2-1234 ./out/dryrun2-1234/metrics.jsonl
python -I teams/08-monitoring/clickhouse/load_run_events.py --run-id dryrun2-1234 \
  --commits teams/05-architecture/results/dryrun2-1234/commits.jsonl --alarms ./out/dryrun2-1234/alarms.jsonl
# then panels 32 and 39-43 in grafana/private_v1.json (run / event run = dryrun2-1234, layer = 0)
PYTHONPATH=teams/08-monitoring pytest teams/08-monitoring/clickhouse/tests/test_run_events.py \
  teams/08-monitoring/grafana/test_private_events_expert_panels.py -q
```
