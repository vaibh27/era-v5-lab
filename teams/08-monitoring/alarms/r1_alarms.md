# T08 R1: Alarms

TSAI's R1 task (G8, 3 Dec): alarms for loss spike, NaN or Inf, no new step for 10 minutes, node lost and a tokens per
second drop. For each one: the rule, where it goes, and a test with a fake metric. TSAI's closure list for 08 (4 Dec
19:20 IST, item 1) adds Spot loss, a data part that fails twice and a worker with no event.

## The alarms

| Alarm | Rule | Code | Severity | Goes to |
|---|---|---|---|---|
| Loss spike | `spike_score`: `loss_ntp`, `loss_mtp` or `gradient_norm` at least 7 sigma above the trailing 1,000-step mean | `alarms.py` (unchanged) | page | Telegram, email, G8 channel |
| NaN or Inf | `non_finite`: any metric is NaN or Inf; `MetricsWriter` flushes that row at once | `alarms.py` (unchanged) | stop | Telegram, email, G8 channel |
| Tokens/s drop | `throughput_drop`: `tokens_per_second` more than 10% under the trailing 100-step mean for 100 steps in a row | `alarms.py` (unchanged) | warn | G8 channel |
| No new step for 10 min | `no_new_step`: newest metrics row is `stall_s` (600 s) old | `r1_rules.py` (new) | page | Telegram, email, G8 channel |
| Node lost, Spot loss | `node_lost`: one node wrote no event line for `lost_s` (300 s) while another node did | `r1_rules.py` (new) | page | Telegram, email, G8 channel |
| Data part fails twice | `data_part_failed`: a data-run part is `failed` at attempt `fail_limit` (2) or later | `r1_rules.py` (new) | page | Telegram, email, G8 channel |
| Worker with no event | `worker_no_event`: a data worker wrote no event for `silent_s` (600 s), or an expected worker wrote none since the watch began | `r1_rules.py` (new) | page | Telegram, email, G8 channel |

The first three rules run when a metrics row arrives. A hung trainer writes no rows, so the new rules check the
clock instead: `r1_rules.Watcher` reads new rows, event lines and part states every 60 s, runs `AlarmMonitor` on the
rows, then asks the clock rules whether time has run out.

- `no_new_step` arms at the first row, so a slow model load or restore before step 1 does not page. It pages once per
  stall, names the last step, and re-arms when a row arrives. `--final-step` keeps it quiet after the run's last step.
  Rows reach the file every 10 steps (both writers), so `stall_s` must stay well above 10 step times.
- `node_lost` reads the `v5-event/1` lines that `common/events.py` writes to `$V5_EVENTS_DIR`. Checkpoint lines are
  minutes apart, so each node calls `node_beacon()` once per step; it writes a `node.alive` line at most once a
  minute, in the same format and file. When every node goes quiet at once, `node_lost` stays quiet and
  `no_new_step` pages. A node is named by its index (`NODE_RANK`, `GROUP_RANK` or `SLURM_NODEID`), never by hostname.
  A Spot reclaim takes the node away, so it shows as `node_lost`.
- `data_part_failed` reads Team 2's data run (`stream_v1.py`). Its store keeps `state/<part>.json` per part; each try
  adds 1 to `attempt`, and a failed try writes `status: failed`. Failed at attempt 2 means the part failed twice
  (across runs too) and its data is missing from the run. Point `--parts` at the store's `state/` folder. It also
  counts `part.failed` or `data.part.failed` event lines that carry `part`, once data-run events exist (closure item 2).
  An interrupted try also adds 1 to `attempt`, so an interrupt followed by one failure also pages.
- `worker_no_event` reads `worker.alive` lines with a `worker` id: each data worker calls `worker_beacon(<id>)` once
  per part step (at most one line a minute) and `worker_beacon(<id>, end=True)` at idle shutdown, which stops the
  watch on it. `--expect-workers w0,w1` names the launcher's workers, so a worker that never starts also pages.
  `node_lost` ignores lines with a `worker` id, so the two rules stay apart.

Each alarm is printed as one JSON line in the shape `alarms.py` prints, so `clickhouse/load_run_events.py --alarms`
loads it with no change. Panel 39 ("Alarm state per rule") now lists the four new rules. A data part has no training
step, so the panel now takes the latest severity with `ifNull(step, 0)`; before, a hit without a step showed a blank
severity. On a local ClickHouse, a fake run with one hit of each shows all four as `fired`, `page`.

Known gap, from #839 finding 5: a slow slide (30% over 300 steps) does not fire `throughput_drop`, because the
trailing mean slides down with it. A sudden 30% drop fires 100 steps later (test below).

## Routing (`notify.py`)

```text
stop, page -> Telegram and email to today's rota (on watch and backup), and a post in the G8 channel
warn       -> the G8 channel only
```

- Today's rota is read from the Rota table in `EVIDENCE_W5.md`, by the day in IST. `TBD` rows give no handles; the
  fixed recipients below still get every page.
- One message per alarm, not per step. `non_finite`, `spike_score` and `ema_z` can fire on every row of one incident,
  so the same run, rule and metric within 30 minutes is sent once. The other rules fire once per episode and re-arm,
  so each of their alarms is sent (a second stall 15 minutes after the first still pages).
- Each sender runs on its own. A Telegram failure is logged and email and channel still send.
- The repo holds GitHub handles only. Tokens, chat ids and addresses come from the environment:

| Variable | What |
|---|---|
| `ALARM_CONTACTS` | path of a private JSON file `{"<handle>": {"telegram": "<chat id>", "email": "<address>"}}` |
| `ALARM_TELEGRAM_TOKEN` | bot token |
| `ALARM_TELEGRAM_CHAT` | optional group chat id that gets every stop and page |
| `ALARM_GMAIL_TOKEN` | optional: path of a Google OAuth token file with the `gmail.send` scope; email then goes through the Gmail API instead of SMTP. A token from an OAuth app in Testing mode expires after 7 days |
| `ALARM_SMTP_URL`, `ALARM_EMAIL_FROM` | `smtps://user:password@host:465` (or `smtp://...:587` with STARTTLS), sender address |
| `ALARM_EMAIL_TO` | optional comma-separated addresses that get every stop and page |
| `ALARM_CHANNEL_WEBHOOK` | URL that takes a POST of `{"text": ...}` and posts it in the G8 channel |

A sender with its variables unset sends nothing and says so. `--dry-run` prints each message with handles only.

## Run it

```bash
python -I teams/08-monitoring/alarms/r1_rules.py --metrics <run>/metrics.jsonl --events $V5_EVENTS_DIR --run-id <run> > alarms.jsonl
python -I teams/08-monitoring/clickhouse/load_run_events.py --alarms alarms.jsonl --run-id <run>
# data run: the store's part states, the workers' event lines, and the workers the launcher starts
python -I teams/08-monitoring/alarms/r1_rules.py --parts <store>/state --events $V5_EVENTS_DIR --expect-workers w0,w1 --run-id <data-run>
```

Add `--dry-run` to print messages instead of sending them, and `--once` for one check. Thresholds are flags
(`--stall-s`, `--lost-s`, `--final-step`, `--fail-limit`, `--silent-s`, `--interval`), so the production values set on Sat 5 Dec go in without a
code change. In the trainer, on every node:

```python
from r1_rules import node_beacon
...
node_beacon()   # after each optimizer step; writes at most one line a minute; no-op without V5_EVENTS_DIR
```

In each data worker (`stream_v1.py`):

```python
from r1_rules import worker_beacon
...
worker_beacon(worker_id)              # once per part step: at most one worker.alive line a minute
worker_beacon(worker_id, end=True)    # at idle shutdown: worker.done, so the end of the run does not page
```

`--parts` reads a local folder. For an S3 store, sync `state/` to a local folder first; reading S3 directly waits for
TSAI's store and credentials.

## Tests

A fake run on disk (metrics rows and event lines) and a fake clock, so a 10-minute stall takes no time. No network.

```bash
PYTHONPATH=teams/08-monitoring python -m pytest teams/08-monitoring/alarms/tests/test_r1_alarms.py teams/08-monitoring/alarms/tests/test_notify.py -q
```

```text
...............................................                          [100%]
47 passed in 0.18s
```

| Alarm | Fake metric | Result |
|---|---|---|
| No new step | rows stop after step 102 | nothing at 599 s; one page at 600 s naming step 102; nothing more at 660 s; re-arms when rows return |
| Node lost | 4 nodes beat every 60 s; node 3 stops at 300 s | nothing at 599 s; one page for node 3 at 600 s; no hostname in the alarm. All 4 nodes stop: nothing |
| Loss spike | `loss_ntp` jumps 10x at step 500 | `spike_score` page at step 500 |
| NaN | `loss_ntp` is `"nan"` at step 300 | `non_finite` stop at step 300 |
| Tokens/s drop | 50,000 to 35,000 tok/s at step 300 | `throughput_drop` warn at step 399 |
| Data part fails twice | part fails at attempt 1, then at attempt 2 | nothing after the first failure; one page naming the part and its error after the second; nothing on a third. Seen late (both tries already failed): one page. A part that worked on try 2: nothing |
| Worker with no event | workers w0 and w1 beat every 60 s; w1 stops at 300 s | nothing at 599 s; one page for w1 at 600 s. Expected w2 never writes: one page at 600 s. A worker that wrote `worker.done`: nothing |
| Clean run | 1,300 steps with noise, 4 nodes beating | nothing |

`test_notify.py`: a page or stop reaches Telegram, email and channel; a warn reaches the channel only; ten NaN rows
send one message; a second stall 15 minutes later sends again; a failing Telegram sender leaves email and channel sending; the rota follows the IST day (Friday
21:00 UTC is Saturday); the dry run never prints a token or address.

Dry run of the router on four sample alarms (Saturday 02:30 IST; `EVIDENCE_W5.md` on `main` still has `TBD` in the
rota, so no handles yet):

```bash
python -I teams/08-monitoring/alarms/notify.py --dry-run --demo
```

```text
--- telegram (dry run) to no rota handle (fixed recipients only)
[PAGE] no_new_step (run r1-demo step 102): no new step for 600 s (limit 600 s); last step 102
--- email (dry run) to no rota handle (fixed recipients only)
[PAGE] no_new_step (run r1-demo step 102): no new step for 600 s (limit 600 s); last step 102
--- channel (dry run) to the G8 channel
[PAGE] no_new_step (run r1-demo step 102): no new step for 600 s (limit 600 s); last step 102
no_new_step      page -> telegram sent 1
no_new_step      page -> email    sent 1
no_new_step      page -> channel  sent 1
--- telegram (dry run) to no rota handle (fixed recipients only)
[PAGE] node_lost (run r1-demo step 102): node 3 wrote no event line for 300 s (limit 300 s) while 3 other node(s) did
--- email (dry run) to no rota handle (fixed recipients only)
[PAGE] node_lost (run r1-demo step 102): node 3 wrote no event line for 300 s (limit 300 s) while 3 other node(s) did
--- channel (dry run) to the G8 channel
[PAGE] node_lost (run r1-demo step 102): node 3 wrote no event line for 300 s (limit 300 s) while 3 other node(s) did
node_lost        page -> telegram sent 1
node_lost        page -> email    sent 1
node_lost        page -> channel  sent 1
--- telegram (dry run) to no rota handle (fixed recipients only)
[STOP] non_finite (run r1-demo step 300): loss_ntp is nan at step 300; stop at once
--- email (dry run) to no rota handle (fixed recipients only)
[STOP] non_finite (run r1-demo step 300): loss_ntp is nan at step 300; stop at once
--- channel (dry run) to the G8 channel
[STOP] non_finite (run r1-demo step 300): loss_ntp is nan at step 300; stop at once
non_finite       stop -> telegram sent 1
non_finite       stop -> email    sent 1
non_finite       stop -> channel  sent 1
--- channel (dry run) to the G8 channel
[WARN] throughput_drop (run r1-demo step 399): tokens_per_second dropped 30.0% below baseline 50000.0 for 100 consecutive steps
throughput_drop  warn -> channel  sent 1
```

## Testing the real senders

The tests above use fake senders. The real Telegram and Gmail senders were checked once, on the author's own accounts:
an existing personal Telegram bot sending to the author's own chat, and the author's own Gmail account sending to itself
through the Gmail API. No rota member was paged, and nobody else's chat id or address was collected (the Admin, G8 4
Dec 22:49 IST: no live page to the rota until Rohan decides credentials and accounts).

1. Put the settings in an env file that git never sees. Here it is `.env.alarms` in the repo root, listed in
   `.git/info/exclude` (not `.gitignore`: the file name itself stays out of the public repo too), readable by the
   owner only (`chmod 600`):

   ```bash
   ALARM_TELEGRAM_TOKEN=<bot token>
   ALARM_TELEGRAM_CHAT=<your own chat id; message the bot once first, or Telegram refuses>
   ALARM_GMAIL_TOKEN=<path of a Google OAuth token file with the gmail.send scope>
   ALARM_EMAIL_FROM=<the Gmail address of that token>
   ALARM_EMAIL_TO=<your own address>
   ```

2. Make a fake run that stopped 700 s ago and run the watcher once with those settings:

   ```bash
   set -a; . ./.env.alarms; set +a
   RUN_DIR=$(mktemp -d)
   python3 -c "
   import json, sys, time
   t = time.time() - 700
   with open(sys.argv[1] + '/metrics.jsonl', 'w') as f:
       for s in range(1, 103):
           f.write(json.dumps({'step': s, 'time': t - (102 - s) * 2, 'loss_ntp': 3.0}) + '\n')
   " "$RUN_DIR"
   python -I teams/08-monitoring/alarms/r1_rules.py --metrics "$RUN_DIR/metrics.jsonl" --run-id r1-live-test --once
   ```

Result (Fri 4 Dec, 22:40 to 23:10 IST): one `no_new_step` page. The Telegram message and the email both arrived, with
this text:

```text
[PAGE] no_new_step (run r1-live-test step 102): no new step for 700 s (limit 600 s); last step 102
```

The watcher printed the alarm line, and the one sender left unset said so:

```text
notify: channel did not send no_new_step: NotConfigured: ALARM_CHANNEL_WEBHOOK is unset
{"detail": "no new step for 700 s (limit 600 s); last step 102", "metric": "step", "rule": "no_new_step", "severity": "page", "stall_s": 600.0, "step": 102, "value": 700.1}
```

Two things the check found:
- The first Gmail try failed with `HTTP 400 invalid_grant`: the token file's refresh token had expired. The error now
  says "Gmail token refresh failed ...; sign in again", and a new sign-in fixed it.
- A token from a Google OAuth app in Testing mode lasts 7 days. That is fine for a check, not for the main run: the
  lab's sending account and its credentials are open question 1.

## Open questions for TSAI

1. Email: which SMTP (SES?), and who holds the login?
2. Can a bot post to the G8 Axiom channel? `ChannelSender` posts `{"text": ...}` to a webhook; it changes if Axiom
   needs another call.
3. Telegram: one G8 group (`ALARM_TELEGRAM_CHAT`) or each person on the rota (`ALARM_CONTACTS`)? Both work now.
4. Node lost reads `events.py` lines plus `node_beacon()`. Should it read Team 7's system rows instead?
