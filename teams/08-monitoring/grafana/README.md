# Team 08 private Grafana dashboard (`private_v1.json`)

A private dashboard that reads training metrics from ClickHouse. Panels:

- Training, per step from `metrics_raw`: next-token loss, MTP loss, learning rate, tokens/s, GPU memory, MFU.
- After a rollback (#847), panels 2 and 3 (next-token and MTP loss) read `metrics_branches` and hide the branch the rollback threw away. Set the `abandoned` switch to show to draw it next to the new branch, dashed and grey, as `<run> attempt <attempt> abandoned`. The other panels still read `metrics_raw`, which holds both branches after a rollback. See `../clickhouse/README.md`, "Rollbacks".
- Validation loss (panel 20, `metrics_raw`): `validation_loss` as points at each validation run, with the training `loss_ntp` as a thin line on the same axis (both nats per token). Worked out by `metrics_logger/metrics_writer.py` from G5's `val/nll_nats` / `val/scored_tokens`; for G5's own `metrics.jsonl` (no `validation_loss` field) the query works it out from those two rows.
- Validation bits per byte (panel 25, `metrics_raw`): `validation_bpb`, held-out bits per UTF-8 byte (G5's `val/bpb`), as points at each validation run, one series per run. It counts bytes, not tokens, so runs with different G3 tokenizers can be compared here; `validation_loss` (panel 20) only between runs with the same tokenizer. Worked out by `metrics_logger/metrics_writer.py` as `val/nll_nats / (ln(2) * val/utf8_bytes)`. For G5's own `metrics.jsonl` the query takes `val/bpb`, or works it out from `val/nll_nats` and `val/utf8_bytes`; one value per run and step.
- Rollups from `metrics_rollup_<N>`: mean loss per 10 / 100 / 1000 / 10000 step bucket (pick with the `bucket` variable).
- GPU telemetry from `gpu_telemetry_1s`: power and temperature.
- GPU memory used (panel 26, `gpu_telemetry_1s`): `gpu_memory_used`, the memory nvidia-smi reports in use on the whole GPU (all processes), in bytes, shown as GiB. One line per run and GPU, the largest value in each 10-second window. Readings arrive in MiB (`mem_used_mib`); `clickhouse/load_jsonl.py` and `metrics_logger/metrics_writer.py` (`gpu_memory_used`) multiply them by 1,048,576. It is higher than `gpu_alloc_gib` (panel 6), which counts only PyTorch's allocations.
- GPU temperature and thermal throttle per step (panel 22, `metrics_raw`): `gpu_temp_c` with green / yellow / red at 75 C and 85 C, and `gpu_thermal_throttle` (0/1) on the right axis. Written by `metrics_logger/gpu_thermal.py`.
- Gradient norm per step (panel 17, `metrics_raw`): `gradient_norm`, the norm before clipping, with a dashed red line at `run.grad_clip` = 1.0. Written by `teams/05-architecture/harness/train.py`.
- Gradient clipping rate (panel 19, `metrics_raw`): share of steps with `gradient_clipping_applied` = 1 per `bucket`-step bucket (yellow from 0.5). Worked out by `metrics_logger/metrics_writer.py` from `gradient_norm` and `grad_clip`, or written by G5's `train_week2.py` as true / false.
- MoE expert load imbalance (panel 27, `metrics_raw`), next to Router MaxVio (panel 21): `expert_load_imbalance`, busiest expert / average expert (`max(shares) * num_experts`) in the worst MoE layer, per step and run. 1.0 is perfectly balanced; orange from 1.5, red from 2.0 (the busiest expert gets twice the average share). It equals `router_max_vio` + 1. Worked out by `metrics_logger/metrics_writer.py` `expert_load_imbalance` from `expert_load`.
- Update-to-weight ratio (panel 24, `metrics_raw`): `update_weight_ratio`, global L2 `||lr * update|| / ||W||` (default every 10 steps). Worked out by `metrics_logger/metrics_writer.py` `compute_update_weight_ratio`.

- Eval-mini score per checkpoint (panel 28, `eval_mini`): Team 9's eval-mini score of each lab checkpoint, filled by Team 9's `eval_watcher.py`. x is `checkpoint_step`, y the task's primary metric in percent (`primary = 1`, `teams/09-evaluation/results/eval_mini_v1_schema.md`), one line per run and task. Rows with no checkpoint step (the Hugging Face reference models) are left out. When one checkpoint has more than one row (scored again, or the same step after a restart, also across loader `run_id`s), the query keeps the row with the highest `checkpoint_epoch`, then the latest `loaded_at`. Pick runs and tasks with the `eval_run` and `eval_task` variables.
- Open infrastructure health (panels 32 and 33, `run_events`): panel 32 is a table per run of restarts (`restore.done`), failed restores, committed and failed checkpoints (Team 07 `v5-event/1` lines) and alarm hits by severity (`alarms.py` output); panel 33 plots the cumulative count of each kind against the step, so the step where a restart or alarm happened is visible. Pick runs with the `event_run` variable (run ids in `run_events`). Counts come from stored rows, so they do not reset on refresh; a blank cell means that input (Team 07 events, or alarms) was never loaded for the run, not zero. Loaded by `clickhouse/load_run_events.py` (see `../clickhouse/README.md` section 9). Not on the public dashboard yet.
- Data composition and position (panels 35 to 37, `metrics_raw`): native Indic share per batch with its 50-batch mean and the `indic_share` alarm's band (7% to 9%), lane shares by tokens, and the data position (`data_tokens_seen`) next to training bits per byte. Logged by `metrics_logger/composition.py`; see `../docs/composition_w5.md`.
- Events and expert load (panels 39 to 43): alarm state per rule (fired / ok / could not evaluate / off / not recorded, with the reason) and an events list (checkpoints, restarts, alarm hits with the training loss at that step) from `run_events`; expert load distribution for one layer (`layer` variable) with a dashed even-share line; router balance per layer as even % (100 x average / busiest expert = 100 / `expert_load_imbalance`). See `../docs/events_expert_load_w5.md`.
- Fixes from TSAI's evidence review: panel 6 (GPU memory allocated) reads `gpu_alloc_gib` or the trainer's own `gpu_alloc_gb`; panel 47 shows step time (`perf/step_ms`, or `step_time_ms`), just above the system feed; panel 39 lists `eval_lag` too (not recorded until its data is loaded); panel 32 leaves restarts blank from `commits.jsonl` alone unless an attempt epoch rises; panel 37 combines training bits per byte over GPU ranks as panel 44 does; every chart shows current, min, max and mean.
- Cost (panel 49, `metrics_raw`, private only): running cost and cost per billion tokens. Each step is billed the longer of the wall-clock gap and its `perf/step_ms`, one gap capped at 1,800 s; set `node_hour_usd` and `nodes` at the top (empty until a price is set). Same rule as `../cost/cost_panel.py`; see `../cost/README.md`.
- System feed from Team 07's `metrics/sysmon.py` (panels 50 to 73, `metrics_raw`, run ids ending `-sys`, a sample every 10 s): at a glance (GPUs reporting, CPU and disk now, checkpoints, restarts, last checkpoint time), per GPU (utilization, memory used vs total and in percent, clocks; power and temperature stay panels 11 and 12), per node (CPU percent and frequency, disk used and free, network rx and tx), and per checkpoint (duration and training stall, size, loss, a table of checkpoints and a table of restarts). Pick the `-sys` run in the `run_id` variable. The panels read `metrics_raw` directly because `gpu_telemetry_1s` does not list the node and checkpoint names; `test_private_system_panels.py` checks that every name a query asks for is one the sampler writes.

MFU, GPU and eval panels stay empty until a run that logs those metrics is loaded.

## Public dashboard rules (`public_v1.json`)

`test_public_dashboard.py` enforces the rules in `../docs/dashboard_content_decisions_w4.md` section 1:

- The `run` variable saves `dryrun2-1234` as its default, because a public view cannot change variables. **When the main run starts, change the default to the main run's id and re-import**, or the public page keeps showing dry run 2.
- Read-only, IST (`Asia/Kolkata`), and auto-refresh at 30 s or less (`10s` now) so a live run reaches the page within the 60 s target.
- Public queries read only `metrics_raw`, `metrics_rollup_<N>`, `eval_mini`, `shard_composition` and `run_events`, and never use cost, GPU, MFU, node or host terms.
- No compute-cost counter: no currency unit on any panel, and no money or GPU-hours in any text.
- No hardware or machine names or specs anywhere a viewer can read (titles, descriptions, text panels, variable labels) or in a query: accelerator models and vendors, clouds and hosting, VRAM, TFLOPS, host names. Prose that says the page does *not* show the cost or the machines is allowed.
- Each panel's text is Team 11's approved sentence in `teams/11-release/dashboard/dashboard_text.md`; no placeholder text, no em or en dash, team names only.

## 1. Start ClickHouse and load the data

Follow `../clickhouse/README.md`: start the container, apply `schema_v1.sql` and `rollups_v1.sql`, then load runs with `load_jsonl.py`.

## 2. Start Grafana in Docker

Save this as `datasource.yaml` in a folder, for example `./provisioning/datasources/`:

```yaml
apiVersion: 1
datasources:
  - name: ClickHouse
    uid: era-v5-clickhouse
    type: grafana-clickhouse-datasource
    isDefault: true
    jsonData:
      host: host.docker.internal
      port: 9000
      protocol: native
      username: default
      defaultDatabase: default
```

Then run Grafana. Anonymous admin access is only for a local machine. Do not expose this port.

```bash
docker run -d --name era-v5-grafana -p 127.0.0.1:3000:3000 \
  -e GF_INSTALL_PLUGINS=grafana-clickhouse-datasource \
  -e GF_AUTH_ANONYMOUS_ENABLED=true -e GF_AUTH_ANONYMOUS_ORG_ROLE=Admin \
  -v "$PWD/provisioning/datasources:/etc/grafana/provisioning/datasources" \
  grafana/grafana:latest
```

On Linux, add `--add-host=host.docker.internal:host-gateway` to the command.

Check that the datasource works:

```bash
curl -s localhost:3000/api/datasources/uid/era-v5-clickhouse/health
# {"message":"Data source is working","status":"OK"}
```

## 3. Import the dashboard

In Grafana: Dashboards > New > Import > upload `private_v1.json`. Or with the API:

```bash
python3 -c "import json;print(json.dumps({'dashboard': json.load(open('private_v1.json')), 'overwrite': True}))" \
  | curl -s -X POST localhost:3000/api/dashboards/db -H 'Content-Type: application/json' -d @-
```

Open http://localhost:3000/d/era-v5-private-v1. Choose a ClickHouse datasource in the `ClickHouse` variable if the picker is empty, then pick `run_id`.

The data-run dashboard (`data_run_v1.json`, private, closure item 2) is imported the same way and opens at http://localhost:3000/d/era-v5-data-run-v1. It reads `data_run_parts`, which `../data_run/load_data_run.py` fills from Team 02's stream_v1 store: parts claimed, done and failed, bytes in and tokens out (`../data_run/README.md`).

## 4. Export after changes

Save changes in Grafana, then export the dashboard JSON (Dashboard > Export > Save to file). Remove the numeric `id` field before committing so the file imports cleanly.

## Adding a panel

Open a separate small pull request that edits only your panel in `private_v1.json`. Use a unique panel `id`. Query `metrics_raw` for per-step values or `metrics_rollup_<N>` for buckets, and filter with `run_id IN ($run)`.
