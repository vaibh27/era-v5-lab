"""V8-PK-001 (a restored ledger cannot spend a used grant again) and V8-PK-002 (the documented grant CLI makes a ledger the paid guard can open)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REG = Path(__file__).resolve().parents[1]
RL = REG.parents[1] / "10-post-training" / "rl-loop"
sys.path.insert(0, str(REG))
sys.path.insert(0, str(RL))
import campaign_authority as ca  # noqa: E402
import exposure_guard as eg  # noqa: E402
import exposure_ledger as el  # noqa: E402

CLI = REG / "campaign_authority.py"


def cli(*args):
    return subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True)


def block(tmp, name="l", cap=1_000, stage="pretrain"):
    return {"ledger_path": str(tmp / f"{name}.jsonl"), "cap": cap, "contract": "axiom-10t-v1", "stage": stage, "source": "s", "language": "en",
            "authority_path": str(tmp / "auth.db")}


def test_v8_pk002_a_fresh_directory_grant_then_a_paid_launch_works(tmp_path):
    r = cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "l.jsonl"), "--stage", "pretrain", "--allowance", "1000")
    assert r.returncode == 0, r.stderr
    g = eg.from_config(block(tmp_path), "run", paid_launch=True)
    g.reserve(1, 100)
    g.record(processed=90, padding=10)
    g.ledger.db.close()
    again = eg.from_config(block(tmp_path), "run", paid_launch=True)                  # reopen under the same immutable contract
    assert again.totals()["processed"] == 90


def test_v8_pk002_bad_grants_are_refused_and_do_not_touch_an_existing_ledger(tmp_path):
    ok = cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "l.jsonl"), "--stage", "pretrain", "--allowance", "1000")
    assert ok.returncode == 0
    for bad in ("0", "-5", str(10**14)):
        assert cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "x.jsonl"), "--stage", "s", "--allowance", bad).returncode != 0
    assert not (tmp_path / "x.jsonl.db").exists()                                     # an invalid allowance never creates a ledger
    other = cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "l.jsonl"), "--stage", "pretrain", "--allowance", "2000")
    assert other.returncode != 0                                                      # a changed cap on an existing ledger
    g = eg.from_config(block(tmp_path), "run", paid_launch=True)                       # the existing ledger still opens
    assert g.totals()["processed"] == 0


def test_v8_pk001_a_ledger_restored_from_a_snapshot_cannot_spend_the_grant_again(tmp_path):
    assert cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "l.jsonl"), "--stage", "pretrain", "--allowance", "1000").returncode == 0
    g = eg.from_config(block(tmp_path), "run", paid_launch=True)
    g.reserve(1, 400); g.record(processed=400)
    snap = tmp_path / "snap.jsonl"
    g.ledger.snapshot(snap)                                                           # the supported snapshot, taken at 400 spent
    g.reserve(2, 500); g.record(processed=500)                                        # 900 spent in the original
    g.ledger.db.close()
    for ext in ("", ".db"):                                                           # restore the old snapshot over the ledger
        shutil.copyfile(f"{snap}{ext}", f"{tmp_path / 'l.jsonl'}{ext}")
    with pytest.raises(eg.ExposureRefused, match="older snapshot"):
        eg.from_config(block(tmp_path), "run2", paid_launch=True)                      # refused at launch: it shows 400, the authority has seen 900
    r = cli("--authority", str(tmp_path / "auth.db"), "reconcile", "--ledger", str(tmp_path / "l.jsonl"))
    assert r.returncode == 0 and json.loads(r.stdout)["burned"] == 500                 # the difference is burned, not refunded
    g2 = eg.from_config(block(tmp_path), "run2", paid_launch=True)
    assert g2.totals()["processed"] == 900
    with pytest.raises(eg.ExposureRefused):
        g2.reserve(1, 200)                                                             # only 100 of the grant is left


def test_v8_pk001_an_older_copy_running_beside_a_newer_one_is_refused_at_reserve(tmp_path):
    assert cli("--authority", str(tmp_path / "auth.db"), "grant", "--ledger", str(tmp_path / "l.jsonl"), "--stage", "pretrain", "--allowance", "1000").returncode == 0
    new = eg.from_config(block(tmp_path), "run", paid_launch=True)
    snap = tmp_path / "snap.jsonl"
    new.ledger.snapshot(snap)                                                         # old incarnation: nothing spent
    new.reserve(1, 300); new.record(processed=300)
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    for ext in ("", ".db"):
        if Path(f"{snap}{ext}").exists():
            shutil.copyfile(f"{snap}{ext}", f"{old_dir / 'l.jsonl'}{ext}")
    old_block = dict(block(tmp_path), ledger_path=str(old_dir / "l.jsonl"))
    with pytest.raises(eg.ExposureRefused, match="older snapshot|stale incarnation"):
        old = eg.from_config(old_block, "runold", paid_launch=True)
        old.reserve(1, 100)
    assert new.totals()["processed"] == 300


def test_v8_pk001_the_authority_watermark_never_goes_down_and_total_stays_within_the_grant(tmp_path):
    auth = ca.CampaignAuthority(tmp_path / "a.db")
    led = el.ExposureLedger(tmp_path / "l.jsonl", 100, None, auth.contract)
    auth.grant(led.ledger_id, "s", 100)
    auth.note(led.ledger_id, 60)
    with pytest.raises(ca.AuthorityRefused):
        auth.note(led.ledger_id, 50)
    assert auth.watermark(led.ledger_id) == 60
    with pytest.raises(ca.AuthorityRefused, match="above its grant"):
        auth.note(led.ledger_id, 60, 50)
