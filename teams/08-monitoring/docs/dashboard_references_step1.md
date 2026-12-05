# Public Dashboard References: Step 1 Comparison

**Owner:** Team 08 (Monitoring & Records)

**Due:** Friday 4 Dec 2026, 6:00 PM IST

**Goal:** Make the public Grafana dashboard (`grafana/public_v1.json`) informative, approachable and polished. There are four priorities:
- a notices feed
- a run header
- stat tiles (held-out bits per byte, tokens trained, step, tokens per second)
- clean theme.

No public cost counter for now. All times on the dashboard are in IST.

**Sources:** Xiaomi's dashboard first, then the Week 5 list (`dashboard_research_w5.md`: W&B, TensorBoard, Aim, MLflow, Grafana, OLMo, Megatron, DeepSeek), plus additional references identified during exploration.

**Evidence labels:**

- **Observed:** Checked directly in the page, its source or its data.
- **Documented:** Described in official documentation or the project README, but not seen running.
- **Inferred:** A conclusion drawn from the available evidence.
- **Not reviewed:** The page could not be read; the reason is noted.

## 1. Current public dashboard (baseline)

The public dashboard has training charts and a table arranged in two columns. It is read-only, uses IST and refreshes every 10 seconds. It does not yet have a run header, headline stat tiles or a notices feed. Event panels are currently private, and the public dashboard uses Grafana defaults for its theme and colours.

## 2. Xiaomi MiMo-V2.6 RL dashboard (studied first)

URL: https://mimo.xiaomi.com/rl/ (write-up: https://dev.to/axrisi/xiaomi-ai-training-live-what-the-mimo-26-rl-dashboard-shows-3ioh). The dashboard shows recorded results.

The following observations are based on a review of the dashboard and its published data.

| Aspect | What it does |
|---|---|
| Notices feed | The overview begins with a notices feed, with the newest entry first. Each notice has a UTC timestamp and a short sentence. The six notices cover restarts and their reasons, data changes, and a benchmark update. |
| Run header | Each run has a header showing its name, colour, status, current step, elapsed time and UTC start time. While a run is live, a progress bar also shows the current step and phase. |
| Stat tiles | Six tiles show the headline score, cost so far, tokens in the current step, total tokens, samples trained, and batch size with rollouts. The headline score includes its change since the first step; chart cards show the change from the previous point. |
| Navigation | Three tabs organize the page: Overview, Metrics and About. The Metrics tab has a searchable folder tree. Viewers can change the chart axis, scale and smoothing, or open a chart fullscreen to see summary statistics. |
| About | A short introduction describes the runs. Each pinned chart also has a one-line description. |
| Charts | The overview has 18 pinned charts and a batch composition view. The composition view shows counts or shares by data source, along with changes in share. |
| Evaluation points | Two benchmarks, DeepSWE v1.1 and an in-house coding benchmark, appear as points at their evaluated steps. The points are entered by hand, so not every step has one. |
| Visual style | The light theme uses a white background, near-black text and a blue accent. The dark theme uses a near-black background. Text uses Inter, while numbers use a monospace font. Cards have thin borders, rounded corners and generous spacing. |
| Theme, mobile | The theme follows the device setting, can be changed with a toggle, and is remembered. The layout has breakpoints for smaller screens, but it was not tested on a phone. |
| Refresh | While a run is live, the dashboard checks for updates every 10 seconds. It shows a reconnecting message if updates fail. |
| Cost | The navigation bar shows total cost, and each run has a cost-so-far tile based on a rate and elapsed time. A public cost counter is not planned for Team 8 until TSAI decides. |

## 3. Step 1 comparison table

| Reference | What it is | Layout and style | Headline metrics | How run events are explained | Idea to adapt in Grafana | Limitation for Team 8 | Evidence |
|---|---|---|---|---|---|---|---|
| **Xiaomi MiMo RL** | Public live page for two RL runs; now a static archive | Notices first, then run header, stat tiles, benchmarks and pinned charts; Overview, Metrics and About tabs. Minimal, lots of white space, monospace numbers, one accent colour, light and dark themes | Pass rate with its change, tokens, samples, batch size; cost | One-line timestamped notices with reasons; benchmark points by step | Notices table at the top; one-line run header; four stat tiles; About panel; evaluation points on the step axis | Most restarts had no written reason; the headline change is measured from step 1, which is easy to misread; cost is out of scope; custom HTML, not Grafana | Observed |
| **BLOOM-176B (BigScience)** | Public TensorBoard on the Hugging Face Hub, a "chronicles" log on GitHub, a Twitter bot | Model card with a TensorBoard tab; chronicles is one long markdown file with dated headings. Plain text, raw log lines and PNG charts | Training log line: iteration of total, tokens consumed, loss, gradient norm, skipped and NaN iterations, samples per second | Dated chronicle entries give the cause, the fix and the hours lost ("we lost 7.3h of work ... Will switch to more frequent checkpoint saving") | Each restart notice gives the cause, the action taken and the steps lost; show "step N of M" | Written for experts; no standing percent done or finish estimate; two different token totals (341.6B, 450B) on public pages | Observed (card, chronicles); Not reviewed (TensorBoard tab did not render) |
| **OLMo 2 (AI2)** | W&B links for each model and training stage in the README | README table: stage, tokens, checkpoint, W&B link | Checkpoint names carry step and tokens (`stage1-step928646-tokens3896B`); checkpoints every 1000 steps | Not reviewed | Show tokens trained next to the step | The 7B report link returns 404; repository marked no longer active; public links go stale | Observed (README); Not reviewed (W&B report 404, project page needs JavaScript) |
| **Weights & Biases** | Hosted tracker; Reports mix charts with written commentary | Reports: choose panels, publish to the project, share | Not reviewed | Reports have a "Describe your findings" text block beside the charts | Put one sentence of context beside each chart (panel description, Team 11 text) | Run page docs need a login; hosted service, not our stack | Documented (Reports); Not reviewed (run page) |
| **TensorBoard** | Local or hosted log viewer | Tabs (Scalars, Graphs, Histograms ...), run selector on the left, refresh button | Whatever scalars are logged | Not described in the two pages reviewed (Get started, Scalars) | Smoothing control and run selector (Grafana already has both) | Engineering tool; no narrative, header or tiles in the pages reviewed | Documented |
| **Aim** | Open-source tracker | Explorers (Runs, Metrics, Images), single run page, query search | Runs Explorer shows the latest value of each metric and the parameters | Run tags; saved views shared with the team | A "latest value" summary per metric (Grafana stat panel or legend) | Public read-only sharing not described in the page reviewed | Documented (UI overview page) |
| **MLflow** | Open-source experiment tracking UI; local or server-hosted | Run lists, run details and run comparison | Logged metrics and parameters; start and end times | Run notes can record findings; no live notices feed found | Clear run details (name, start time) in the header | Engineering tool; public narrative and live sharing not found in the docs reviewed | Documented (Tracking UI, tracking API and run notes docs); Not reviewed (running UI) |
| **Megatron-LM** | Training framework; logs to TensorBoard or W&B, no public dashboard of its own | Not applicable | Iteration, tokens consumed, loss, gradient norm, skipped and NaN counts (seen in BLOOM's logs) | Log lines only | Mention skipped or NaN steps in notices | Not a presentation layer | Observed (via BLOOM log line); Inferred (no public UI) |
| **DeepSeed** | Single-file D3 dashboard; the GitHub Pages demo replays a recorded BERT run; live mode needs a tunnel | Tabs: Dashboard, Jobs, Compare, Notebook; status line with step count and time | 12 charts: GPU use, loss with validation accuracy, learning rate, throughput, step time, gradient norms, memory | Evaluation points drawn as dots on the loss chart; no restart or checkpoint markers | Evaluation points on the loss or bits-per-byte chart | Demo uses recorded data; hardware panels break our public rules | Observed (Pages demo, README) |
| **TrainDash** | Self-hosted Next.js and FastAPI dashboard | Live dashboard page and a history page with run list, filters and multi-run comparison | Progress bar and finish estimate when total steps is set; a chart per metric | Not described in the README | Progress bar with finish estimate in the run header | Events and public sharing not described in the README | Documented (README) |
| **Flyte distributed pretraining** | Tutorial; a Flyte Reports dashboard inside the Flyte UI | Report inside the Flyte run page | Step, training loss, learning rate, validation loss, validation perplexity | Restarts handled by a restart policy and checkpoints, but not shown in the report | Record restarts and resumes as events, not only in logs | Platform-specific; no public sharing documented; no tokens per second or tokens trained | Documented |

**Also checked, nothing to adapt:**

- **DeepSeek-V3:** only technical report figures; no dashboard found this round (Not reviewed).
- **LLM Experiments Lab:** a local teaching tool with Start, Pause and Stop controls, not a public monitor (Documented).
- **Prime Intellect INTELLECT:** the dashboard linked from the INTELLECT-1 blog returns 404 (Not reviewed).
- **Nous Psyche:** the site refused the connection. An article names run phases (Warmup, Training, Witness, Cooldown), which supports a one-word status in the run header (Documented).

**What the table tells us:**

- **Notices:** Xiaomi shows the format (newest first, time, one sentence). BLOOM shows the content that makes a notice useful: cause, action taken and work lost.
- **Run header:** Xiaomi (name, status, step, elapsed, start) and TrainDash (progress and finish estimate once the total steps are known).
- **Stat tiles:** Xiaomi, OLMo (tokens beside step) and Aim (latest value). Show the change from the previous evaluation, not from step 1.
- **Theme:** Xiaomi is the only reference with a deliberate public design. The tracker tools (W&B, TensorBoard, Aim, MLflow) are built for engineers and offer no public narrative. Grafana covers the charts; the notices, header and plain-language text are ours to add.

## 4. Proposed Changes to Grafana (for team agreement)

1. **Notices feed at the top of the dashboard.**
   - **What it shows:** a table, newest first, with the time (IST), the step and one sentence.
   - **What it covers:** restarts (cause, action taken, steps lost), data or config changes, checkpoints, alarms and evaluation points.
   - **Data:** the `run_events` table.
     - Checkpoints and alarms are already there. Alarms record a step but no time; the query takes the time from the `metrics_raw` row at that step.
     - Restarts are already there too: `clickhouse/load_run_events.py` turns Team 07's `restore.done` events into `restart` rows and keeps their `cause` code. Team 07's `common/reasons.py` gives a plain title for every cause (for example `loss_spike`, `crash`, `saved_and_stopped`), so the notice reads "Restart at step N: loss spike". Steps lost is the gap between the failed step and the restored checkpoint.
     - Data or config changes have no source yet. The feed has a place for them; how they are recorded is a later task outside this design.
   - **Checks before a notice is shown:** length limit, IST time and step present, and a text check for names, hardware, cost and dash characters. The dashboard tests only check the dashboard file, not text loaded later, so the loader must do this.
   - **Wording:** each notice type uses a fixed sentence template that Team 11 approves once (for example "Restart at step N: <cause>"). Team 11's current checklist for panel text says "No number in the text", so templates with a step number need Team 11's agreement.

2. **Run header.**
   - **What it shows:** a row of stat panels with run name, status, "step N of M", elapsed time and start time (IST).
   - **Ready now:** run name and current step.
   - **Start time, elapsed time and status:** Team 07's job events (`job.started`, `job.ended`, `job.requeued`, `job.held`, each with a cause) give the real start time and a status of running, restarting, held or finished. The loader already stores them as kind `other`; the header needs a query on them. Confirm the main run writes these events. The dry run data has a synthetic clock, so the preview uses sample values.
   - **Which run is shown:** the host serves a Grafana public dashboard (`teams/08-monitoring/EVIDENCE_W5.md`), so viewers cannot change variables. The run is fixed by the saved default, which must change to the main run's id when it starts.
   - **Planned total steps:** not set yet, so the header shows "step N" until it is.
   - Use stat panels. Text panels that run queries are still a preview feature in Grafana 13.3.

3. **Four stat tiles.**
   - **Held-out bits per byte:** the latest value plus the change from the previous evaluation, for example "−0.037 vs previous eval", worked out in the query. Lower is better. Grafana's built-in percent change compares against the start of the time range, so it is not used.
   - **Tokens trained:** the running sum of `train/scored_tokens`, which leaves out padding. This matches Team 05's "real tokens" in its go/no-go gates (`teams/05-architecture/lab5/go_no_go/check_gates.py`). Dry run 2: 8,365,665. Do not use `data_tokens_seen` (20,004,864), which counts padding.
   - **Step:** the latest training step.
   - **Tokens per second:** scored tokens divided by step time, as Team 05 measures it (dry run 2: 2,299 for the whole run). The tile shows the rate over the last 10 steps.
   - **Style:** value only, same size on every tile, no background colour, one accent colour, thousands separators.

4. **Clean theme and plain text.**
   - Light theme by default; dark is available through the Grafana theme setting.
   - One accent colour; red only for alarms; fewer section rows.
   - Every chart has a one-line description written with Team 11.
   - An About panel: what this run is, what the curves show and what they do not claim.
   - All text follows the public rules: team names only, no hardware or cost, no dash characters, IST times.

5. **Evaluation points and restart marks on charts.**
   - Show `eval_mini` pooled Tier A accuracy as points on the step axis, beside training loss (Week 4 decision; private panel 28). Units are points out of 100, rounded to one decimal (Team 11 score format).
   - Early scores sit in the chance band (22.2 to 27.8), and TSAI approves each public score (Team 09 `eval_schedule.md`). Add the public panel once TSAI approves; until then it would show only chance.
   - Restart marks on the charts are not possible on the host: it serves a Grafana public dashboard, which shows only built-in annotations. The notices feed carries restarts instead.

6. **Navigation.** Use three tabs: Overview (notices, run header, stat tiles), Metrics (charts and composition) and About. Tested on local Grafana 13.3.1 with the `dashboardNewLayouts` flag, and each tab has its own link (`&dtab=Metrics`). Adding tabs changes the dashboard file to Grafana's newer format, so `public_v1.json` and its tests would need converting. Fallback: three linked dashboards, or collapsed rows.

7. **Not now:** cost counter (TSAI decides later), city clocks, custom HTML pages.

**Separate Team 8 task:** A cost panel for running cost and cost per billion tokens is part of production readiness. Confirm its placement with the team; do not add it to the public dashboard until TSAI decides.

## 5. Feasibility and open questions

### 5.1 Feasibility

A local preview dashboard was built on Grafana 13.3.1 with the dry run 2 data to test the proposed changes. `public_v1.json` was not changed.

| Proposed change | Status in the preview | Note |
|---|---|---|
| Notices from checkpoints and alarms | Works | Real `run_events` rows. Alarm times can be taken from `metrics_raw` at the alarm's step. |
| Restart notices with a cause | Data ready, not shown | The loader already stores `restart` rows with the cause code; dry run 2 had no restart. |
| Notices for data and config changes | Later | No source yet; outside this design. |
| Run header: name and step | Works | |
| Run header: start time, elapsed time, status | Sample values only | Real values need a query on Team 07's job events; dry run 2 has none and a synthetic clock. |
| Run header: "step N of M" | Not possible yet | Planned total steps not set. |
| Four stat tiles | Works | Real queries. Tokens trained and tokens per second must switch to scored tokens (proposal 3). |
| Light and dark theme | Works | Server default (`default_theme`) or `?theme=light` in the URL; the URL works for logged-out viewers locally. |
| Evaluation points on charts | Not built | Waiting for TSAI approval of public scores. |
| Restart marks on charts | Not possible on the host | Public dashboards show only built-in annotations. |
| Overview, Metrics and About tabs | Works | Tested in a copy of the preview; depends on how the host serves the dashboard (section 5.2). |
| Run selector (`$run`) on the host | To confirm | Depends on how the host serves the dashboard (section 5.2). |
| Phone layout | Works | Panels stack in one column; the notices text wraps. |

### 5.2 Open questions

| Question | Why it matters | Ask |
|---|---|---|
| Which Grafana version and feature flags does the host run, and can it serve the dashboard to logged-out visitors as a normal dashboard rather than a public link? | Our JSON uses `schemaVersion` 39 and the preview was tested on 13.3.1. Tabs need the `dashboardNewLayouts` flag; colour inversion for the change needs 11.1 or later. Tabs and the `$run` variable depend on how the dashboard is served. | TSAI admin |
| Can the host default theme be set to light, and does `?theme=light` work on the public dashboard? | Proposal 4. It works locally; confirm on the host. | TSAI admin |
| Can notice templates with a step number be approved once? | Team 11's panel text checklist says "No number in the text", and approval runs through a pull request with TSAI sign-off, which is too slow for notices written during the run. | Team 11 (template list, style rule), then TSAI (one-time approval) |
| Will the main run write Team 07's job events where the loader can read them? | The run header's real start time and status depend on them. | Team 07, with the TSAI admin for the loading part |

## 6. Sources

- Xiaomi: https://mimo.xiaomi.com/rl/ (HTML, CSS, JS and `data.04135c89/*.json`); https://dev.to/axrisi/xiaomi-ai-training-live-what-the-mimo-26-rl-dashboard-shows-3ioh
- BLOOM: https://huggingface.co/bigscience/tr11-176B-logs ; https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md
- OLMo: https://github.com/allenai/OLMo (README W&B links)
- W&B Reports: https://docs.wandb.ai/guides/reports (now redirects to docs.coreweave.com)
- TensorBoard: https://www.tensorflow.org/tensorboard/get_started ; Aim: https://aimstack.readthedocs.io/en/latest/ui/overview.html
- MLflow: Tracking UI, tracking API and run notes documentation
- Grafana: https://grafana.com/docs/grafana/latest/dashboards/share-dashboards-panels/shared-dashboards/ ; https://grafana.com/docs/grafana/latest/panels-visualizations/visualizations/stat/ ; Grafana 11.1 release notes (percent-change colours); Grafana 12 release notes and feature toggles (`dashboardNewLayouts`); Grafana 13.3 text panel preview announcement
- DeepSeed: https://github.com/sugeerth/deepseed ; TrainDash: https://github.com/Glicmack/traindash ; LLM Experiments Lab: https://github.com/NnamdiOdozi/llm_experiments_lab ; Flyte: https://www.union.ai/docs/v2/flyte/tutorials/frontier-ai/distributed-pretraining/
- Other teams' work: Team 05 `teams/05-architecture/lab5/go_no_go/check_gates.py` (scored tokens, tokens per second); Team 07 `teams/07-infrastructure/adr/0002-job-queue-slurm.md` (job events) and `teams/07-infrastructure/common/reasons.py` (cause titles); Team 09 `teams/09-evaluation/eval_schedule.md` (evaluation units, chance band, approval); Team 11 `teams/11-release/dashboard/score_text_format.md` (score format) and `teams/11-release/dashboard/dashboard_text_new_panels.md` (text approval process); Team 08 `teams/08-monitoring/EVIDENCE_W5.md` (host setup)
