"""Send each alarm to the right places by severity (R1, TSAI, G8 3 Dec).

    stop, page -> Telegram and email to today's rota (on watch and backup), and a post in the G8 channel
    warn       -> the G8 channel only (no phone ping)

One message per alarm, not per step. The rules in REPEAT_RULES fire on every row of one incident (a NaN on every row
after it, a spike that lasts), so a second hit with the same run, rule and metric within `cooldown_s` (30 min) is not
sent again. Every other rule already fires once per episode and re-arms, so each of its alarms is sent. Each sender runs on its own, so one sender that fails does not stop the others; `route()` returns
what each one did.

Who is on the rota comes from the Rota table in `EVIDENCE_W5.md` ("| Day (IST) | On watch | Backup |", GitHub
handles in backticks), for the day in IST. The repo holds handles only. Where to reach each handle is private and
comes from the environment:

    ALARM_CONTACTS        path of a JSON file {"<handle>": {"telegram": "<chat id>", "email": "<address>"}}
    ALARM_TELEGRAM_TOKEN  Telegram bot token
    ALARM_TELEGRAM_CHAT   optional chat id (a group) that gets every stop and page as well
    ALARM_GMAIL_TOKEN     path of a Google OAuth token file (authorized-user JSON with refresh_token and the
                          gmail.send scope): email goes through the Gmail API. Used instead of ALARM_SMTP_URL.
    ALARM_SMTP_URL        smtps://user:password@host:465 or smtp://user:password@host:587 (STARTTLS)
    ALARM_EMAIL_FROM      sender address
    ALARM_EMAIL_TO        optional comma-separated addresses that get every stop and page as well
    ALARM_CHANNEL_WEBHOOK URL that takes a POST of {"text": ...} and posts it in the G8 channel

A sender whose variables are unset is reported as not configured and sends nothing. With --dry-run every sender
prints what it would send, with handles only; no address, chat id or token is printed.

Usage:
    python -I notify.py --dry-run --demo        route four sample alarms through dry-run senders
    python -I notify.py --test                  send one test page through every configured sender
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import json
import os
from pathlib import Path
import re
import smtplib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "EVIDENCE_W5.md"
IST = timezone(timedelta(hours=5, minutes=30))
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
ROUTES = {
    "stop": ("telegram", "email", "channel"),
    "page": ("telegram", "email", "channel"),
    "warn": ("channel",),
}
COOLDOWN_S = 1800.0
REPEAT_RULES = ("non_finite", "spike_score", "ema_z")
TIMEOUT_S = 10.0


class NotConfigured(Exception):
    pass


# Rota ---------------------------------------------------------------------------------------------------------------

def parse_rota(text):
    """The rota table of a markdown file -> {day: {"on_watch": [handles], "backup": [handles]}}.

    The table's header row starts "| Day"; it has On watch and Backup columns. A day cell may name more than one
    day ("Saturday, Sunday"). Handles are the backticked words in a cell; "TBD" gives none.
    """
    rota = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        cells = [c.strip().lower() for c in line.strip().strip("|").split("|")]
        if not (line.lstrip().startswith("|") and cells and cells[0].startswith("day")
                and "on watch" in cells and "backup" in cells):
            continue
        watch_col, backup_col = cells.index("on watch"), cells.index("backup")
        for row in lines[i + 1:]:
            if not row.lstrip().startswith("|"):
                break
            parts = [c.strip() for c in row.strip().strip("|").split("|")]
            if set(parts[0]) <= set("-: "):
                continue
            days = [d for d in DAYS if d.lower() in parts[0].lower()]
            for day in days:
                rota[day] = {
                    "on_watch": re.findall(r"`([A-Za-z0-9-]+)`", parts[watch_col]) if watch_col < len(parts) else [],
                    "backup": re.findall(r"`([A-Za-z0-9-]+)`", parts[backup_col]) if backup_col < len(parts) else [],
                }
        break
    return rota


def load_rota(path=None):
    path = Path(path) if path else EVIDENCE
    try:
        return parse_rota(path.read_text(encoding="utf-8"))
    except OSError:
        return {}


def on_call(rota, now):
    """Handles on watch, then backup, for the IST day of Unix time `now`; each handle once."""
    day = DAYS[datetime.fromtimestamp(now, IST).weekday()]
    entry = rota.get(day, {})
    out = []
    for h in entry.get("on_watch", []) + entry.get("backup", []):
        if h not in out:
            out.append(h)
    return out


# Message ------------------------------------------------------------------------------------------------------------

def format_text(alarm, run_id="", handles=()):
    sev = str(alarm.get("severity", "")).upper()
    step = alarm.get("step")
    where = " ".join(x for x in (f"run {run_id}" if run_id else "", f"step {step}" if step is not None else "") if x)
    head = f"[{sev}] {alarm.get('rule')}" + (f" ({where})" if where else "")
    text = f"{head}: {alarm.get('detail', '')}"
    if handles:
        text += "\nOn call: " + ", ".join(f"@{h}" for h in handles)
    return text


# Senders ------------------------------------------------------------------------------------------------------------
# A sender is a callable send(text, handles) that raises on failure and returns how many messages it sent.

def _contacts(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _post(url, data, headers, opener):
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with opener(req, timeout=TIMEOUT_S) as resp:
        if resp.status >= 300:
            raise RuntimeError(f"HTTP {resp.status}")


class TelegramSender:
    def __init__(self, token, contacts=None, extra_chats=(), opener=urllib.request.urlopen):
        if not token:
            raise NotConfigured("ALARM_TELEGRAM_TOKEN is unset")
        self.token, self.contacts, self.extra, self.opener = token, contacts or {}, list(extra_chats), opener

    def __call__(self, text, handles):
        chats = [self.contacts[h]["telegram"] for h in handles if self.contacts.get(h, {}).get("telegram")]
        chats += [c for c in self.extra if c not in chats]
        if not chats:
            raise NotConfigured("no Telegram chat for today's rota and no ALARM_TELEGRAM_CHAT")
        for chat in chats:
            body = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
            _post(f"https://api.telegram.org/bot{self.token}/sendMessage", body,
                  {"Content-Type": "application/x-www-form-urlencoded"}, self.opener)
        return len(chats)


class EmailSender:
    def __init__(self, smtp_url, from_addr, contacts=None, extra_to=(), smtp_factory=None):
        if not smtp_url or not from_addr:
            raise NotConfigured("ALARM_SMTP_URL or ALARM_EMAIL_FROM is unset")
        u = urllib.parse.urlparse(smtp_url)
        if u.scheme not in ("smtp", "smtps") or not u.hostname:
            raise ValueError("ALARM_SMTP_URL must be smtp://... or smtps://...")
        self.u, self.from_addr, self.contacts, self.extra = u, from_addr, contacts or {}, list(extra_to)
        self.smtp_factory = smtp_factory

    def __call__(self, text, handles):
        to = [self.contacts[h]["email"] for h in handles if self.contacts.get(h, {}).get("email")]
        to += [a for a in self.extra if a not in to]
        if not to:
            raise NotConfigured("no email for today's rota and no ALARM_EMAIL_TO")
        msg = EmailMessage()
        msg["Subject"] = text.splitlines()[0][:150]
        msg["From"], msg["To"] = self.from_addr, ", ".join(to)
        msg.set_content(text)
        u = self.u
        if self.smtp_factory is not None:
            smtp = self.smtp_factory(u)
        elif u.scheme == "smtps":
            smtp = smtplib.SMTP_SSL(u.hostname, u.port or 465, timeout=TIMEOUT_S)
        else:
            smtp = smtplib.SMTP(u.hostname, u.port or 587, timeout=TIMEOUT_S)
            smtp.starttls()
        with smtp:
            if u.username:
                smtp.login(urllib.parse.unquote(u.username), urllib.parse.unquote(u.password or ""))
            smtp.send_message(msg)
        return 1


class GmailApiSender:
    """Email through the Gmail API, with an OAuth token file. Refreshes the access token in memory only: the file is
    read once and never written."""

    SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"

    def __init__(self, token_path, from_addr, contacts=None, extra_to=(), opener=urllib.request.urlopen,
                 clock=time.time):
        if not token_path or not from_addr:
            raise NotConfigured("ALARM_GMAIL_TOKEN or ALARM_EMAIL_FROM is unset")
        with open(os.path.expanduser(token_path), encoding="utf-8") as f:
            self.cred = json.load(f)
        missing = [k for k in ("refresh_token", "client_id", "client_secret") if not self.cred.get(k)]
        if missing:
            raise ValueError(f"ALARM_GMAIL_TOKEN file lacks {', '.join(missing)}")
        self.from_addr, self.contacts, self.extra = from_addr, contacts or {}, list(extra_to)
        self.opener, self.clock = opener, clock
        self._access, self._expires = None, 0.0

    def _access_token(self):
        if self._access and self.clock() < self._expires - 60:
            return self._access
        body = urllib.parse.urlencode({
            "grant_type": "refresh_token", "refresh_token": self.cred["refresh_token"],
            "client_id": self.cred["client_id"], "client_secret": self.cred["client_secret"],
        }).encode()
        req = urllib.request.Request(self.cred.get("token_uri") or "https://oauth2.googleapis.com/token", data=body,
                                     headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
        try:
            with self.opener(req, timeout=TIMEOUT_S) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                why = json.loads(e.read()).get("error", "")
            except (ValueError, AttributeError):
                why = ""
            raise RuntimeError(f"Gmail token refresh failed (HTTP {e.code} {why}); sign in again to renew "
                               "the ALARM_GMAIL_TOKEN file") from None
        self._access = data["access_token"]
        self._expires = self.clock() + float(data.get("expires_in", 3600))
        return self._access

    def __call__(self, text, handles):
        to = [self.contacts[h]["email"] for h in handles if self.contacts.get(h, {}).get("email")]
        to += [a for a in self.extra if a not in to]
        if not to:
            raise NotConfigured("no email for today's rota and no ALARM_EMAIL_TO")
        msg = EmailMessage()
        msg["Subject"] = text.splitlines()[0][:150]
        msg["From"], msg["To"] = self.from_addr, ", ".join(to)
        msg.set_content(text)
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
        _post(self.SEND_URL, json.dumps({"raw": raw}).encode(),
              {"Content-Type": "application/json", "Authorization": f"Bearer {self._access_token()}"}, self.opener)
        return 1


class ChannelSender:
    def __init__(self, webhook, opener=urllib.request.urlopen):
        if not webhook:
            raise NotConfigured("ALARM_CHANNEL_WEBHOOK is unset")
        self.webhook, self.opener = webhook, opener

    def __call__(self, text, handles):
        _post(self.webhook, json.dumps({"text": text}).encode(), {"Content-Type": "application/json"}, self.opener)
        return 1


class DryRunSender:
    def __init__(self, name, out=sys.stderr):
        self.name, self.out = name, out

    def __call__(self, text, handles):
        if self.name == "channel":
            to = "the G8 channel"
        else:
            to = ", ".join(handles) + " (rota)" if handles else "no rota handle (fixed recipients only)"
        print(f"--- {self.name} (dry run) to {to}\n{text}", file=self.out)
        return 1


class Unconfigured:
    def __init__(self, reason):
        self.reason = reason

    def __call__(self, text, handles):
        raise NotConfigured(self.reason)


# Router -------------------------------------------------------------------------------------------------------------

class Router:
    def __init__(self, senders, rota=None, cooldown_s=COOLDOWN_S, clock=time.time):
        self.senders = dict(senders)
        self.rota = rota or {}
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._sent = {}

    def route(self, alarm, run_id=""):
        """Send one alarm. Returns one result per sender: {"sender", "sent", "error"}; [] when held back."""
        severity = alarm.get("severity")
        names = ROUTES.get(severity)
        if names is None:
            return []
        now = self.clock()
        if alarm.get("rule") in REPEAT_RULES:
            key = (run_id, alarm.get("rule"), alarm.get("metric"))
            last = self._sent.get(key)
            if last is not None and now - last < self.cooldown_s:
                return []
            self._sent[key] = now
        handles = on_call(self.rota, now)
        text = format_text(alarm, run_id, handles if severity in ("stop", "page") else ())
        results = []
        for name in names:
            send = self.senders.get(name)
            res = {"sender": name, "sent": 0, "error": None}
            if send is None:
                res["error"] = "no sender"
            else:
                try:
                    res["sent"] = send(text, handles if name != "channel" else ())
                except Exception as e:   # one sender down must not stop the others
                    res["error"] = f"{type(e).__name__}: {e}"
            if res["error"]:
                print(f"notify: {name} did not send {alarm.get('rule')}: {res['error']}", file=sys.stderr)
            results.append(res)
        return results


def router_from_env(dry_run=False, rota_path=None, env=None, out=sys.stderr):
    env = os.environ if env is None else env
    rota = load_rota(rota_path)
    if dry_run:
        senders = {n: DryRunSender(n, out) for n in ("telegram", "email", "channel")}
        return Router(senders, rota)
    contacts = _contacts(env.get("ALARM_CONTACTS"))
    split = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]  # noqa: E731
    makers = {
        "telegram": lambda: TelegramSender(env.get("ALARM_TELEGRAM_TOKEN"), contacts,
                                           split(env.get("ALARM_TELEGRAM_CHAT"))),
        "email": (lambda: GmailApiSender(env.get("ALARM_GMAIL_TOKEN"), env.get("ALARM_EMAIL_FROM"), contacts,
                                         split(env.get("ALARM_EMAIL_TO"))))
        if env.get("ALARM_GMAIL_TOKEN") else
        (lambda: EmailSender(env.get("ALARM_SMTP_URL"), env.get("ALARM_EMAIL_FROM"), contacts,
                             split(env.get("ALARM_EMAIL_TO")))),
        "channel": lambda: ChannelSender(env.get("ALARM_CHANNEL_WEBHOOK")),
    }
    senders = {}
    for name, make in makers.items():
        try:
            senders[name] = make()
        except NotConfigured as e:
            senders[name] = Unconfigured(str(e))
    return Router(senders, rota)


DEMO = [
    {"step": 102, "metric": "step", "rule": "no_new_step", "severity": "page", "value": 600.0,
     "detail": "no new step for 600 s (limit 600 s); last step 102"},
    {"step": 102, "metric": "node_3", "rule": "node_lost", "severity": "page", "value": 300.0,
     "detail": "node 3 wrote no event line for 300 s (limit 300 s) while 3 other node(s) did"},
    {"step": 300, "metric": "loss_ntp", "rule": "non_finite", "severity": "stop", "value": "nan",
     "detail": "loss_ntp is nan at step 300; stop at once"},
    {"step": 399, "metric": "tokens_per_second", "rule": "throughput_drop", "severity": "warn", "value": 35000.0,
     "detail": "tokens_per_second dropped 30.0% below baseline 50000.0 for 100 consecutive steps"},
]
DEMO_TIME = datetime(2026, 12, 5, 2, 30, tzinfo=IST).timestamp()   # Saturday 02:30 IST


def main(argv=None):
    ap = argparse.ArgumentParser(description="Route alarms to Telegram, email and the G8 channel by severity.")
    ap.add_argument("--dry-run", action="store_true", help="print what each sender would send; send nothing")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true",
                      help="print four sample alarms (Saturday 02:30 IST; always dry-run, sends nothing)")
    mode.add_argument("--test", action="store_true", help="send one test page through every configured sender")
    ap.add_argument("--rota", help="markdown file with the rota table (default: EVIDENCE_W5.md)")
    ap.add_argument("--run-id", default="r1-demo")
    args = ap.parse_args(argv)
    router = router_from_env(dry_run=args.dry_run or args.demo, rota_path=args.rota, out=sys.stdout)
    if args.demo:
        router.clock = lambda: DEMO_TIME
        alarms = DEMO
    else:
        alarms = [{"step": None, "metric": "test", "rule": "test_alarm", "severity": "page",
                   "detail": "R1 test page; nothing is wrong"}]
    failed = 0
    for al in alarms:
        for res in router.route(al, run_id=args.run_id):
            status = f"sent {res['sent']}" if not res["error"] else f"not sent ({res['error']})"
            print(f"{al['rule']:16s} {al['severity']:4s} -> {res['sender']:8s} {status}")
            failed += bool(res["error"])
    return 1 if (args.test and failed) else 0


if __name__ == "__main__":
    sys.exit(main())
