# Team 08 (Monitoring): Lab 5 evidence list

Capstone Lab 5 brief (28 Nov), Team 08 block. Evidence owner: `sandeepkunkunuru` (Team 08 lead). Every row gives the
merged PR, its merge commit on `main`, the file, and the command that reproduces the number. Checked on `main` at
`9b25ed41` (2 Dec 2026). Run the Team 08 suite with `PYTHONPATH=teams/08-monitoring pytest teams/08-monitoring/ -q`.

The open items are listed as such: [delivery blockers](#delivery-blockers), [known defects on
main](#known-defects-on-main), [not built yet](#not-built-yet) and [pending feeds](#pending-feeds).

## Dashboard link

| What | Link | Status on 2 Dec 2026 (checked, commands below) |
|---|---|---|
| Public dashboard (`grafana/public_v1.json`, uid `era-v5-public-v1`) | https://training.theschoolofai.in → `https://training.theschoolofai.in/public-dashboards/efd2bc8757df4ed4aac1c8d740307ed3` | **Live, but behind `main`.** It serves 7 panels with auto-refresh off and **dry run 1's data** (Training Loss panel: last value 4.8906 at step 1,221 = `loss_ntp` of `teams/05-architecture/jobs/evidence/2026-11-15-dryrun1-full/metrics.jsonl`; dry run 2 ends at 5.2447). `main`'s `public_v1.json` has 10 panels and a 10 s refresh. |
| Private dashboard (`grafana/private_v1.json`, 70 panels, 58 charts and tables) | on the same host; needs a login | Not reachable without an account, so not checkable from the repo. |

To load dry run 2 on the host, from the repo root:

```bash
python -I teams/08-monitoring/metrics_logger/dryrun2_composition.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --out ./out/dryrun2-1234/metrics.jsonl
python -I teams/08-monitoring/clickhouse/load_jsonl.py --run-id dryrun2-1234 ./out/dryrun2-1234/metrics.jsonl --url $CLICKHOUSE_URL
python -I teams/08-monitoring/alarms/alarms.py --jsonl ./out/dryrun2-1234/metrics.jsonl --coverage ./out/dryrun2-1234/coverage.jsonl > ./out/dryrun2-1234/alarms.jsonl
python -I teams/08-monitoring/clickhouse/load_run_events.py --run-id dryrun2-1234 --url $CLICKHOUSE_URL \
  --commits teams/05-architecture/results/dryrun2-1234/commits.jsonl \
  --alarms ./out/dryrun2-1234/alarms.jsonl --alarm-coverage ./out/dryrun2-1234/coverage.jsonl
# then import grafana/private_v1.json and grafana/public_v1.json (grafana/README.md sections 3-4) and pick run dryrun2-1234
```

How the status was checked (anonymous, Grafana's public-dashboard API):

```bash
curl -s https://training.theschoolofai.in | grep -o 'public-dashboards/[0-9a-f]*'
curl -s https://training.theschoolofai.in/api/public/dashboards/efd2bc8757df4ed4aac1c8d740307ed3   # title, uid, panels, refresh
# Training Loss (panel 2), last 60 days: last row = step 1221, value 4.890637489035726
curl -s -X POST -H 'Content-Type: application/json' \
  https://training.theschoolofai.in/api/public/dashboards/efd2bc8757df4ed4aac1c8d740307ed3/panels/2/query \
  -d '{"intervalMs":60000,"maxDataPoints":2000,"timeRange":{"from":"<now - 60 d, ms>","to":"<now, ms>"}}'
```

## Delivery blockers

1. **The public dashboard shows dry run 1 on the old 7-panel version; the brief needs dry run 2.** This depends on TSAI
   deploying `main`'s dashboards and loading dry run 2 on the host (commands above). Team 08 asked how to deploy (PR to
   main vs. Grafana editor access) and has no answer yet. Team 08 will recheck the link with the commands above after
   TSAI deploys. Team 08's own parts are done on its branch (dashboard fixes PR): the public run variable now saves
   `dryrun2-1234` as its default (a public view cannot change variables and otherwise showed the first run alphabetically,
   dry run 1), and the public MoE load balance panel reads the raw `expert_load` when a run has no `expert_load_imbalance`.
   **When the main run starts, change this saved default to the main run's id** (`public_v1.json` templating `run`,
   then re-import), or the public page keeps showing dry run 2.
2. **Rota: resolved.** Every day of the week has a person on watch and a backup, each confirmed in the
   Team 08 channel ([Rota](#rota)).

## Tasks

| # | Task (brief) | Evidence | Merge commit | How to check |
|---|---|---|---|---|
| T1 | Log per-batch composition (Indic share, lane shares) and the data position next to loss | #925: `metrics_logger/composition.py`, `docs/composition_w5.md`; private panels 35-37 | `c2959217` | `pytest teams/08-monitoring/metrics_logger/test_composition.py -q`; dry run 2: 20,004,864 tokens seen at step 1,221 (`metrics_logger/dryrun2_composition.py`) |
| T2 | Alarm if native Indic share leaves 8% ± a tolerance we propose | #925: `alarms/alarms.py` rule 8; tolerance **8% ± 1 point over 50 batches**, set for Team 06's MixtureLoader (worst batch 0.057 points off 8% on real shards, 0.156 on synthetic) and justified by the measured false-alarm rate (`alarms/indic_share_false_alarm.py` and `.log`, #1232 and this PR: 0 false pages in 200,000 clean batches with that loader; a lost Indic lane pages in 7 batches, a drift to 6% in 25). Fallback for a loader that does not hold the share: 100 batches, ± 3 points. `alarms/replay_dryrun2_indic_share.log` (sha256 `153425ab…`) | `c2959217`, `ae325196`, this PR | `python -I teams/08-monitoring/alarms/alarms.py --jsonl <dryrun2 + composition>`: `indic_share` page at **step 50** (first full 50-batch window) |
| T3 | Show the rota and one test alarm | This file: [Rota](#rota) (handles confirmed) and [Test alarm](#test-alarm) | `110702c7` (#1233) | below |

## Design tasks from TSAI

| # | Task | Evidence | Merge commit | How to check |
|---|---|---|---|---|
| 1 | Build the training dashboard (V4 reference) | `grafana/private_v1.json` (70 panels, ids unique, no overlaps: #1064's all-pairs test) and `grafana/public_v1.json` (10 panels); open items in [known defects](#known-defects-on-main) and [not built yet](#not-built-yet) | panels from #925 `c2959217`, #988 `5ab11e68`, #1031 `c904404f`, #1064 `897e6a4e`, #1087 `7d9e3465`, #997 `37128b38`, #1155 `a2e138b0`, #1168 `97cce479` | `pytest teams/08-monitoring/grafana -q` |
| 2 | Research: panels a training dashboard needs, why, which failure | #903: `docs/dashboard_research_w5.md` (V4 audit, panel table) | `804506e6` | read the file |
| 3 | Deliver: running dashboard on dry run 2 at a link; each alarm firing once on a replay | Link: [above](#dashboard-link) ([blocker 1](#delivery-blockers)). Replay: #990 `alarms/replay_dryrun2_all_alarms.py` and `.log` (sha256 **`9057e443…`**, regenerated by this PR), 9 of 9 rules | `6bb1e523`, `ae325196` | `python -I teams/08-monitoring/alarms/replay_dryrun2_all_alarms.py` |
| 4 | Bits per byte as the main loss line, and why loss per position is not enough | #988: private BPB panels 44-46, `docs/training_bpb.md`; #903 section 3 (proof on dry run 2) | `5ab11e68`, `804506e6` | `pytest teams/08-monitoring/grafana/test_private_bpb.py -q` |

**Replay log, 9 of 9 rules** (#990, input `dryrun2-1234/metrics.jsonl` sha256 `2b764501…`; log sha256 `9057e443…`):
`indic_share` page at **50**, `throughput_drop` warn at 226, `spike_score` page at 1,184 (natural, default settings);
`ema_z` warn at 544, `val_regression` warn at 50 (natural, opt-in settings); `non_finite` stop at 1,221, `moe_routing`
warn at 1,221, `static_bound` warn at 1,221, `eval_lag` page at 590 (one injected fault each). Panel 39 shows each rule's
state on the raw log as fired / ok / **could not evaluate** / off (#1168 `97cce479`; `moe_routing` could not evaluate the
raw `expert_load`, defect 11 below).

## Rota

Who looks at the dashboard and answers its pages during the main run. Each member confirmed their days in the Team 08
channel (2 to 3 Dec). Where two members asked for the same day, one is on watch and the other is the backup; swaps are
agreed in the channel and this table is updated in the same week.

| Day (IST) | On watch | Backup |
|---|---|---|
| Monday | `sandeepkunkunuru` | `rajiviyer` |
| Tuesday | `rajiviyer` | `sandeepkunkunuru`, `nitinranjansharma` |
| Wednesday | `nikshrimali` | `rajiviyer` |
| Thursday | `sandeepkunkunuru` | `rajiviyer` |
| Friday | `nitinranjansharma` | `sandeepkunkunuru` |
| Saturday | `nikshrimali` | `chapanduk` |
| Sunday | `chapanduk` | `nikshrimali` |

The backup takes the page when the member on watch has not answered it in the channel within 30 minutes.

What the person on watch does: open the private dashboard at the start, middle and end of their day; for a **page**
(spike_score, indic_share, eval_lag) or a **stop** (non_finite), post in the Team 08 channel within 30 minutes with the
rule, step and panel, and tell the team that owns the cause (Team 05 for loss and routing, Team 07 for restarts and
system, Team 09 for evaluation); for a **warn**, note it in the day's update. A rule that reads **could not evaluate**
on panel 39 is reported like a warn: the alarm is blind, not quiet.

## Test alarm

One test alarm, end to end, from the replay to the alarm-state panel:

```bash
python -I teams/08-monitoring/metrics_logger/dryrun2_composition.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --out /tmp/dr2/metrics.jsonl
python -I teams/08-monitoring/alarms/alarms.py --jsonl /tmp/dr2/metrics.jsonl --coverage /tmp/dr2/coverage.jsonl > /tmp/dr2/alarms.jsonl
```

Its log line (`alarms/replay_dryrun2_indic_share.log`, sha256 `153425ab…`):

```
{"step": 50, "metric": "indic_share", "rule": "indic_share", "severity": "page", "value": 0.0, "target": 0.08, "tolerance": 0.01, "window": 50, "detail": "native Indic share 0.00% over the last 50 batches is outside 8% +/- 1 points"}
```

Under the rota above, the person on watch posts it as a page. Loaded with `load_run_events.py --alarms ... --alarm-coverage`,
it shows on private panel 39 as `indic_share` **fired** (page, step 50), and on panel 40 as an event at step 50.

## Known defects on main

Found on `main` `9b25ed41` (`grafana/private_v1.json` unless said otherwise). 5 to 10 are fixed by the dashboard fixes PR and
11 by the MoE alarm PR (each checked on dry run 2 and covered by a test).

| # | Defect | Status |
|---|---|---|
| 5 | Panel 6 "GPU memory allocated (GB)" read `gpu_alloc_gib`, but the trainer writes `gpu_alloc_gb`: always empty | **Fixed:** reads both names; dry run 2: 1,222 points |
| 6 | No step-time panel on the private dashboard, though `perf/step_ms` is loaded | **Fixed:** panel 47; dry run 2: 1,221 points, median 3,010 ms |
| 7 | Panel 39's rule list left out `eval_lag` | **Fixed:** listed; reads "not recorded" until its data is loaded |
| 8 | Panel 32 showed 0 restarts from `commits.jsonl` alone | **Fixed:** blank unless event files are loaded or an attempt epoch rises; dry run 2: blank, 9 checkpoints |
| 9 | Panel 37's training bits per byte did not combine GPU ranks | **Fixed:** pairs each rank's loss with its counts, as panel 44 does; dry run 2: 1.6668 at step 1,221, equal to panel 44 |
| 10 | 26 charts had no current / min / max / mean, including the main BPB line (panel 44) | **Fixed:** every chart now shows all four (28 updated: the 26 without them, panel 28 that had two, and the new panel 47) |
| 11 | `alarms.py` `moe_routing` could not read the trainer's `expert_load` format (a list of per-layer lists), and with `expert_load` logged every 50 steps a `moe_patience` above 1 could not fire | **Fixed** (MoE alarm PR): it reads the trainer's format, and `--moe-gap 50` counts 50-step snapshots as consecutive (default 1, unchanged). Dry run 2: with `--moe-patience 1` every layer is over the MaxVio limit from step 50; with `--moe-patience 3 --moe-gap 50` it fires at step 150. Worth a look by Team 05, not proof of a sustained fault. With the defaults (1,000 snapshots) panel 39 reads could not evaluate |

## Not built yet

- **System panels have no proof on training data (12).** Team 07's `teams/07-infrastructure/results/dashboard_feed/dryrun5-sys.jsonl`
  (116 lines) loads and fills panels 50-73, but it is a tiny run, not training telemetry.
- **Dashboard features (13):** tabs, metric search, step range, smoothing and the "paused, no new data" state.
  **Panels:** activation outliers, idle time and loss spikes.

## Pending feeds

The data Team 08 needs from other teams that has not arrived (14):

| From | What | Status |
|---|---|---|
| Team 09 | evaluation rows (`eval_mini`) for the run on the dashboard | pending |
| Team 10 | RL metrics (`metrics/metric_list_v1.yaml` RL list) | pending |
| Team 06 | composition log (`dataio/mixture` `MixtureLoader`, one line per batch) | pending: no training run has written one yet; until then panels 35-37 stay empty for a live run |

## Done since #1233

- **#925 review follow-up** (#1232, `ae325196`): the trainer keys, the measured false-alarm rate, and the dry run 2 finding
  at the top of `docs/composition_w5.md`. #1232 set 8% ± 3 points over 100 batches; this PR sets **8% ± 1 point over 50
  batches** again, because Team 06's MixtureLoader holds the share within 0.16 points per batch (0 false pages measured
  with it), and keeps 100 batches, ± 3 points as the fallback for a loader that does not.
