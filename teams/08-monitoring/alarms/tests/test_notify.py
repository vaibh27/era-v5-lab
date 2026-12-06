"""notify.py: routes by severity, one message per alarm, one sender down does not stop the others.

Fake senders and fake transports only: no network, no SMTP server, no real address or token.
"""
from __future__ import annotations

import base64
from datetime import datetime
import io
import json
from pathlib import Path
import sys
import urllib.parse

import pytest

ALARMS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ALARMS))
import notify  # noqa: E402
from notify import (IST, ChannelSender, EmailSender, GmailApiSender, NotConfigured, Router, TelegramSender, format_text,  # noqa: E402
                    load_rota, on_call, parse_rota, router_from_env)

ROTA_MD = """
## Rota

| Day (IST) | On watch | Backup |
|---|---|---|
| Monday | `alpha` | `bravo` |
| Wednesday | `charlie` | `bravo`, `delta` |
| Saturday, Sunday | `echo` | TBD |

The backup takes the page after 30 minutes.
"""
SAT_0230 = datetime(2026, 12, 5, 2, 30, tzinfo=IST).timestamp()
WED_2330 = datetime(2026, 12, 2, 23, 30, tzinfo=IST).timestamp()
PAGE = {"step": 102, "metric": "step", "rule": "no_new_step", "severity": "page", "detail": "no new step for 600 s"}
STOP = {"step": 300, "metric": "loss_ntp", "rule": "non_finite", "severity": "stop", "detail": "loss_ntp is nan"}
WARN = {"step": 399, "metric": "tokens_per_second", "rule": "throughput_drop", "severity": "warn",
        "detail": "tokens_per_second dropped 30%"}


class Rec:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, text, handles):
        if self.fail:
            raise ConnectionError("telegram down")
        self.calls.append((text, list(handles)))
        return 1


def senders(**fail):
    return {n: Rec(fail.get(n, False)) for n in ("telegram", "email", "channel")}


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def test_parse_rota_days_handles_and_tbd():
    rota = parse_rota(ROTA_MD)
    assert rota["Monday"] == {"on_watch": ["alpha"], "backup": ["bravo"]}
    assert rota["Wednesday"] == {"on_watch": ["charlie"], "backup": ["bravo", "delta"]}
    assert rota["Saturday"] == rota["Sunday"] == {"on_watch": ["echo"], "backup": []}
    assert "Tuesday" not in rota


def test_on_call_uses_the_ist_day():
    rota = parse_rota(ROTA_MD)
    assert on_call(rota, SAT_0230) == ["echo"]           # Friday 21:00 UTC is Saturday in IST
    assert on_call(rota, WED_2330) == ["charlie", "bravo", "delta"]
    assert on_call(rota, datetime(2026, 12, 1, 12, tzinfo=IST).timestamp()) == []   # Tuesday: nobody listed


def test_rota_in_evidence_file_parses():
    rota = load_rota()                                   # TBD rows give no handles; the file must still parse
    assert set(rota) <= set(notify.DAYS)


@pytest.mark.parametrize("alarm", [PAGE, STOP])
def test_stop_and_page_reach_telegram_email_and_channel(alarm):
    s = senders()
    res = Router(s, parse_rota(ROTA_MD), clock=Clock(WED_2330)).route(alarm, run_id="r1")
    assert [(r["sender"], r["sent"], r["error"]) for r in res] == [
        ("telegram", 1, None), ("email", 1, None), ("channel", 1, None)]
    assert s["telegram"].calls[0][1] == s["email"].calls[0][1] == ["charlie", "bravo", "delta"]
    assert s["channel"].calls[0][1] == []
    assert "@charlie, @bravo, @delta" in s["channel"].calls[0][0]


def test_warn_reaches_the_channel_only():
    s = senders()
    res = Router(s, parse_rota(ROTA_MD), clock=Clock(WED_2330)).route(WARN, run_id="r1")
    assert [r["sender"] for r in res] == ["channel"]
    assert s["telegram"].calls == s["email"].calls == []
    assert "On call" not in s["channel"].calls[0][0]


def test_one_message_per_alarm_not_per_step():
    s, clock = senders(), Clock(WED_2330)
    r = Router(s, parse_rota(ROTA_MD), cooldown_s=1800, clock=clock)
    for step in range(300, 310):                         # NaN on every row after 300
        r.route({**STOP, "step": step}, run_id="r1")
    assert len(s["telegram"].calls) == len(s["email"].calls) == len(s["channel"].calls) == 1
    r.route({**STOP, "metric": "loss_mtp"}, run_id="r1")      # another metric is another alarm
    clock.t += 1800
    r.route(STOP, run_id="r1")                           # same alarm after the cooldown
    assert len(s["channel"].calls) == 3


def test_episode_rules_send_every_episode():
    s, clock = senders(), Clock(WED_2330)
    r = Router(s, parse_rota(ROTA_MD), cooldown_s=1800, clock=clock)
    r.route(PAGE, run_id="r1")                           # stall after step 102
    clock.t += 900
    r.route({**PAGE, "step": 140}, run_id="r1")          # steps came back, then a second stall 15 min later
    assert len(s["telegram"].calls) == len(s["channel"].calls) == 2


def test_failing_telegram_does_not_stop_email_and_channel(capsys):
    s = senders(telegram=True)
    res = Router(s, parse_rota(ROTA_MD), clock=Clock(WED_2330)).route(PAGE, run_id="r1")
    assert [(r["sender"], r["sent"]) for r in res] == [("telegram", 0), ("email", 1), ("channel", 1)]
    assert "ConnectionError" in res[0]["error"]
    assert "telegram did not send no_new_step" in capsys.readouterr().err


def test_unknown_severity_is_not_routed():
    s = senders()
    assert Router(s).route({**PAGE, "severity": "info"}) == []
    assert all(x.calls == [] for x in s.values())


def test_format_text():
    assert format_text(PAGE, "r1", ["charlie"]) == (
        "[PAGE] no_new_step (run r1 step 102): no new step for 600 s\nOn call: @charlie")
    assert format_text({**WARN, "step": None}) == "[WARN] throughput_drop: tokens_per_second dropped 30%"


# Real senders with fake transports ----------------------------------------------------------------------------------

class FakeOpener:
    def __init__(self):
        self.reqs = []

    def __call__(self, req, timeout):
        self.reqs.append(req)

        class Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return Resp()


CONTACTS = {"charlie": {"telegram": "111", "email": "charlie@example.invalid"}, "bravo": {"telegram": "222"}}


def test_telegram_sends_to_rota_chats_and_the_group():
    op = FakeOpener()
    n = TelegramSender("TOKEN", CONTACTS, ["-999"], opener=op)("hello", ["charlie", "bravo", "delta"])
    assert n == 3
    chats = [urllib.parse.parse_qs(r.data.decode())["chat_id"][0] for r in op.reqs]
    assert chats == ["111", "222", "-999"]
    assert op.reqs[0].full_url == "https://api.telegram.org/botTOKEN/sendMessage"


def test_telegram_with_nobody_to_reach_is_not_configured():
    with pytest.raises(NotConfigured):
        TelegramSender("TOKEN", {}, [], opener=FakeOpener())("hello", ["delta"])
    with pytest.raises(NotConfigured):
        TelegramSender("", CONTACTS)


def test_email_logs_in_and_sends_one_message():
    sent = []

    class FakeSMTP:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def login(self, user, password):
            sent.append(("login", user, password))

        def send_message(self, msg):
            sent.append(("send", msg["To"], msg["Subject"]))

    e = EmailSender("smtps://alarm%40bot:s3cret@smtp.example.invalid:465", "alarms@example.invalid", CONTACTS,
                    ["ops@example.invalid"], smtp_factory=lambda u: FakeSMTP())
    assert e("[PAGE] no_new_step: x\nOn call: @charlie", ["charlie", "bravo"]) == 1
    assert sent == [("login", "alarm@bot", "s3cret"),
                    ("send", "charlie@example.invalid, ops@example.invalid", "[PAGE] no_new_step: x")]


def test_gmail_api_refreshes_once_and_sends_raw_message(tmp_path):
    token = tmp_path / "token.json"
    token.write_text(json.dumps({"refresh_token": "R", "client_id": "C", "client_secret": "S",
                                 "token_uri": "https://oauth2.example.invalid/token"}))
    reqs = []

    def opener(req, timeout):
        reqs.append(req)

        class Resp:
            status = 200

            def read(self):
                return json.dumps({"access_token": "A", "expires_in": 3600}).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return Resp()

    g = GmailApiSender(str(token), "alarms@example.invalid", CONTACTS, ["ops@example.invalid"], opener=opener,
                       clock=lambda: 1000.0)
    assert g("[PAGE] no_new_step: x", ["charlie"]) == 1
    assert g("[STOP] non_finite: y", []) == 1
    assert [r.full_url for r in reqs] == ["https://oauth2.example.invalid/token", GmailApiSender.SEND_URL,
                                          GmailApiSender.SEND_URL]              # one refresh, two sends
    assert urllib.parse.parse_qs(reqs[0].data.decode())["grant_type"] == ["refresh_token"]
    assert reqs[1].get_header("Authorization") == "Bearer A"
    raw = base64.urlsafe_b64decode(json.loads(reqs[1].data)["raw"]).decode()
    assert "To: charlie@example.invalid, ops@example.invalid" in raw and "Subject: [PAGE] no_new_step: x" in raw
    assert json.loads(token.read_text())["refresh_token"] == "R"               # file never written


def test_gmail_token_file_needs_refresh_fields(tmp_path):
    token = tmp_path / "token.json"
    token.write_text(json.dumps({"client_id": "C"}))
    with pytest.raises(ValueError):
        GmailApiSender(str(token), "alarms@example.invalid")


def test_channel_posts_json_text():
    op = FakeOpener()
    ChannelSender("https://hooks.example.invalid/g8", opener=op)("hello", [])
    assert json.loads(op.reqs[0].data) == {"text": "hello"}


def test_router_from_env_without_variables_sends_nothing(capsys):
    r = router_from_env(env={})
    res = r.route(PAGE, run_id="r1")
    assert all(x["sent"] == 0 and "unset" in x["error"] for x in res)


def test_dry_run_prints_handles_never_addresses(tmp_path):
    rota = tmp_path / "rota.md"
    rota.write_text(ROTA_MD)
    out = io.StringIO()
    r = router_from_env(dry_run=True, rota_path=rota, out=out,
                        env={"ALARM_TELEGRAM_TOKEN": "TOKEN", "ALARM_EMAIL_TO": "ops@example.invalid"})
    r.clock = Clock(WED_2330)
    assert all(x["sent"] == 1 for x in r.route(PAGE, run_id="r1"))
    text = out.getvalue()
    assert "charlie, bravo, delta (rota)" in text
    assert "TOKEN" not in text and "@example" not in text


def test_demo_cli_runs(capsys):
    assert notify.main(["--dry-run", "--demo"]) == 0
    out = capsys.readouterr().out
    assert "throughput_drop  warn -> channel  sent 1" in out
    assert "non_finite       stop -> telegram sent 1" in out


def test_demo_without_dry_run_never_uses_live_senders(monkeypatch, capsys):
    """Reproduces code-review #6: --demo without --dry-run must never page the real rota."""
    def boom(*_args, **_kwargs):
        raise AssertionError("live sender must not be constructed for --demo")

    for name in ("TelegramSender", "EmailSender", "GmailApiSender", "ChannelSender"):
        monkeypatch.setattr(notify, name, boom)
    monkeypatch.setenv("ALARM_TELEGRAM_TOKEN", "LIVE_TOKEN")
    monkeypatch.setenv("ALARM_CHANNEL_WEBHOOK", "https://hooks.example.invalid/live")

    assert notify.main(["--demo"]) == 0
    out = capsys.readouterr().out
    assert "(dry run)" in out
    assert "non_finite       stop -> telegram sent 1" in out
    assert "LIVE_TOKEN" not in out


def test_demo_and_test_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        notify.main(["--demo", "--test"])
