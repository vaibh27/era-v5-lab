"""V10-PK-001: permission to dispatch is single use, and one live process owns it.

An idempotent hold lookup is not permission to run. Two ordinary copies of one ledger (same ledger id, same incarnation, same resumable run id) used to
get the same hold back and both ran the update. Now the owner is checked before an existing hold is looked at, a hold made by another process is
"in flight elsewhere", and a retry of a request the owner already made is an acknowledgement that does not run anything.

The two-process test starts real child processes and uses file barriers so that both copies are opened before either reserves, and both have reserved
(or been refused) before either records. Spending is counted by what each child actually "executes" after its reserve call returns."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REG = Path(__file__).resolve().parents[1]
RL = REG.parents[1] / "10-post-training" / "rl-loop"
sys.path.insert(0, str(REG))
sys.path.insert(0, str(RL))
import campaign_authority as ca  # noqa: E402
import exposure_guard as eg  # noqa: E402
import exposure_ledger as el  # noqa: E402

GRANT = 10_000
CONTRACT = "axiom-10t-v1"


def make_ledger(root, name="a", grant=GRANT):
    path = root / f"{name}.jsonl"
    led = el.ExposureLedger(path, grant, None, CONTRACT)
    authority = ca.CampaignAuthority(root / "authority.db")
    authority.grant(led.ledger_id, "pretrain", grant)
    lid = led.ledger_id
    led.db.close()
    authority.db.close()
    return path, lid


def block(root, path):
    return {"ledger_path": str(path), "cap": GRANT, "contract": CONTRACT, "stage": "pretrain", "source": "fixture", "language": "en",
            "authority_path": str(root / "authority.db")}


def copy_ledger(src, dst):
    shutil.copyfile(f"{src}.db", f"{dst}.db")
    if Path(src).exists():
        shutil.copyfile(src, dst)


def holds(root, state=None):
    db = sqlite3.connect(str(root / "authority.db"))
    q = "SELECT hold_id, ledger_id, state, owner, generation FROM holds" + (" WHERE state=?" if state else "")
    rows = db.execute(q, (state,) if state else ()).fetchall()
    db.close()
    return rows


CHILD = textwrap.dedent("""
    import json, os, sys, time
    from pathlib import Path
    cfg = json.loads(sys.argv[1]); root = Path(sys.argv[2]); label = sys.argv[3]; run = sys.argv[4]
    sys.path[:0] = json.loads(sys.argv[5])
    import exposure_guard as eg
    def wait(name):
        end = time.monotonic() + 30
        while not (root / name).exists():
            if time.monotonic() > end:
                raise TimeoutError(name)
            time.sleep(0.005)
    g = eg.from_config(cfg, run, paid_launch=True)
    (root / (label + ".ready")).write_text("x")
    wait("reserve.go")
    executed = 0
    outcome = "new"
    try:
        g.reserve(1, 6000)
        executed = 1                       # the model update would run here
    except eg.ExposureRefused as e:
        outcome = getattr(e, "outcome", "refused")
        err = str(e)
    (root / (label + ".reserved")).write_text(outcome)
    wait("record.go")
    if executed:
        g.record(processed=6000)
    print(json.dumps({"label": label, "executed": executed, "outcome": outcome, "spent": g.summary()["spent"]}))
""")


def wait_for(root, names, procs, seconds=30):
    end = time.monotonic() + seconds
    while not all((root / n).exists() for n in names):
        assert all(p.poll() is None for p in procs), [p.communicate() for p in procs if p.poll() is not None]
        assert time.monotonic() < end, names
        time.sleep(0.005)


# ---------------------------------------------------------------------------------------------------- the reproduced schedule
def test_two_real_processes_with_coherent_copies_and_one_run_id_execute_at_most_one_update(tmp_path):
    src, lid = make_ledger(tmp_path)
    boot = eg.from_config(block(tmp_path, src), "resumable-run", paid_launch=True)   # one stable incarnation, then duplicated while idle
    boot.ledger.db.close()
    twin = tmp_path / "b.jsonl"
    copy_ledger(src, twin)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    procs = [subprocess.Popen([sys.executable, "-B", "-c", CHILD, json.dumps(block(tmp_path, path)), str(tmp_path), label, "resumable-run", json.dumps([str(REG), str(RL)])],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
             for label, path in (("a", src), ("b", twin))]
    try:
        wait_for(tmp_path, ["a.ready", "b.ready"], procs)                  # both copies are open before either reserves
        (tmp_path / "reserve.go").write_text("go")
        wait_for(tmp_path, ["a.reserved", "b.reserved"], procs)            # both have asked before either records
        (tmp_path / "record.go").write_text("go")
        rows = []
        for p in procs:
            out, err = p.communicate(timeout=30)
            assert p.returncode == 0, err
            rows.append(json.loads(out))
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=10)
    assert rows[0]["executed"] + rows[1]["executed"] == 1                  # one update ran, not two
    assert sum(r["spent"] for r in rows) == 6000                          # one charge across both copies
    refused = [r for r in rows if not r["executed"]][0]
    assert refused["outcome"] != "new"
    a = ca.CampaignAuthority(tmp_path / "authority.db")
    assert a.watermark(lid) == 6000 and len(holds(tmp_path)) == 1


def test_a_second_process_cannot_open_a_ledger_whose_dispatch_is_in_flight_and_may_recover_it_once_that_process_is_gone(tmp_path):
    src, lid = make_ledger(tmp_path)
    twin = tmp_path / "b.jsonl"
    boot = eg.from_config(block(tmp_path, src), "r", paid_launch=True)
    boot.ledger.db.close()
    copy_ledger(src, twin)
    code = textwrap.dedent(f"""
        import json, os, sys, time
        from pathlib import Path
        sys.path[:0] = {[str(REG), str(RL)]!r}
        import exposure_guard as eg
        g = eg.from_config({block(tmp_path, src)!r}, "r", paid_launch=True)
        g.reserve(1, 600)
        Path({str(tmp_path / 'held')!r}).write_text("x")
        while not Path({str(tmp_path / 'die')!r}).exists():
            time.sleep(0.005)
        os._exit(91)
    """)
    p = subprocess.Popen([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for(tmp_path, ["held"], [p])
        with pytest.raises(eg.ExposureRefused, match="in flight"):
            eg.from_config(block(tmp_path, twin), "r", paid_launch=True)
        assert [h[2] for h in holds(tmp_path)] == ["open"]                 # the live dispatch was not burned by the second opener
        (tmp_path / "die").write_text("x")
        assert p.wait(timeout=30) == 91
    finally:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=10)
    g = eg.from_config(block(tmp_path, src), "r", paid_launch=True)       # its process is gone: the unresolved dispatch is charged whole
    assert g.summary()["spent"] == 600 and [h[2] for h in holds(tmp_path)] == ["settled"] and ca.CampaignAuthority(tmp_path / "authority.db").watermark(lid) == 600


# ---------------------------------------------------------------------------------------------------- the four answers
def test_dispatch_says_new_acknowledged_in_flight_elsewhere_or_settled(tmp_path):
    path, lid = make_ledger(tmp_path)
    g = eg.from_config(block(tmp_path, path), "run", paid_launch=True)
    a, inc = g._auth, g.ledger.incarnation
    first = a.dispatch(lid, inc, "run:step1:a0", "pretrain", 500, 0)
    assert first.outcome == ca.NEW and first.seq == 1
    again = a.dispatch(lid, inc, "run:step1:a0", "pretrain", 500, 0)
    assert again.outcome == ca.ACKNOWLEDGED and again.seq == 1
    other = a.dispatch(lid, inc, "run:step1:a0", "pretrain", 500, 0, owner="another-process")
    assert other.outcome == ca.IN_FLIGHT_ELSEWHERE
    a.settle(lid, inc, "run:step1:a0", 400, 0)
    assert a.dispatch(lid, inc, "run:step1:a0", "pretrain", 500, 0).outcome == ca.SETTLED
    assert a.dispatch(lid, inc, "run:step1:a0", "pretrain", 500, 0, owner="another-process").outcome == ca.SETTLED
    assert len(holds(tmp_path)) == 1 and a.watermark(lid) == 400


def test_the_owner_is_checked_before_an_existing_hold_is_returned(tmp_path):
    path, lid = make_ledger(tmp_path)
    g = eg.from_config(block(tmp_path, path), "run", paid_launch=True)
    g.reserve(1, 500)
    a = g._auth
    with pytest.raises(g._auth_mod.AuthorityRefused, match="not owned"):
        a.dispatch(lid, "a-copy-with-another-incarnation", "run:step1:a0", "pretrain", 500, 0)
    with pytest.raises(g._auth_mod.AuthorityRefused, match="not owned"):
        a.reserve(lid, "a-copy-with-another-incarnation", "run:step1:a0", "pretrain", 500, 0)
    with pytest.raises(g._auth_mod.AuthorityRefused, match="fenced"):
        a.dispatch(lid, g.ledger.incarnation, "run:step1:a0", "pretrain", 500, 0, generation=g._generation + 1)


def test_a_retried_request_is_acknowledged_and_does_not_permit_another_update(tmp_path):
    path, lid = make_ledger(tmp_path)
    g = eg.from_config(block(tmp_path, path), "run", paid_launch=True)
    updates = []
    g.reserve(1, 500)
    updates.append("step1")                                               # the one update the first request permits
    with pytest.raises(eg.ExposureRefused) as e:
        g._authority_hold("run:step1:a0", 500)                            # the same request delivered again
    assert e.value.outcome == ca.ACKNOWLEDGED
    assert updates == ["step1"] and len(holds(tmp_path)) == 1
    g.record(processed=500)
    with pytest.raises(eg.ExposureRefused) as e:
        g._authority_hold("run:step1:a0", 500)                            # and once it is settled
    assert e.value.outcome == ca.SETTLED
    assert g.summary()["spent"] == 500 and ca.CampaignAuthority(tmp_path / "authority.db").watermark(lid) == 500


def test_two_copies_in_one_process_get_one_permission(tmp_path):
    src, lid = make_ledger(tmp_path)
    boot = eg.from_config(block(tmp_path, src), "same", paid_launch=True)
    boot.ledger.db.close()
    twin = tmp_path / "b.jsonl"
    copy_ledger(src, twin)
    a = eg.from_config(block(tmp_path, src), "same", paid_launch=True)
    b = eg.from_config(block(tmp_path, twin), "same", paid_launch=True)
    ran = []
    for g in (a, b):
        try:
            g.reserve(1, 6000)
            ran.append(g)
        except eg.ExposureRefused:
            pass
    assert len(ran) == 1
    ran[0].record(processed=6000)
    assert ca.CampaignAuthority(tmp_path / "authority.db").watermark(lid) == 6000


# ---------------------------------------------------------------------------------------------------- hold ids are namespaced by ledger
def test_two_granted_ledgers_with_one_run_name_each_get_their_own_hold(tmp_path):
    pa, la = make_ledger(tmp_path, "a")
    pb, lb = make_ledger(tmp_path, "b")
    ga = eg.from_config(block(tmp_path, pa), "same-run-name", paid_launch=True)
    gb = eg.from_config(block(tmp_path, pb), "same-run-name", paid_launch=True)
    ga.reserve(1, 100)
    ga.record(processed=100)
    gb.reserve(1, 100)                                                     # no collision with the first ledger's hold of the same name
    gb.record(processed=100)
    rows = holds(tmp_path)
    assert sorted((r[0], r[1]) for r in rows) == sorted([("same-run-name:step1:a0", la), ("same-run-name:step1:a0", lb)])
    assert all(r[2] == "settled" for r in rows)


def test_an_authority_made_before_hold_ids_were_namespaced_keeps_its_holds(tmp_path):
    path = tmp_path / "authority.db"
    db = sqlite3.connect(str(path))
    db.executescript("""
        CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE grants (ledger_id TEXT PRIMARY KEY, stage TEXT NOT NULL, allowance INTEGER NOT NULL);
        CREATE TABLE watermarks (ledger_id TEXT PRIMARY KEY, high_water INTEGER NOT NULL);
        CREATE TABLE owners (ledger_id TEXT PRIMARY KEY, incarnation TEXT NOT NULL, seq INTEGER NOT NULL, pid INTEGER, host TEXT);
        CREATE TABLE holds (hold_id TEXT PRIMARY KEY, ledger_id TEXT NOT NULL, incarnation TEXT NOT NULL, stage TEXT NOT NULL, tokens INTEGER NOT NULL,
            seq INTEGER NOT NULL, state TEXT NOT NULL, spent INTEGER);
        INSERT INTO holds VALUES ('r:step1:a0', 'L1', 'i1', 'pretrain', 70, 1, 'open', NULL);
        INSERT INTO owners VALUES ('L1', 'i1', 1, NULL, NULL);
    """)
    contract = ca.load_contract()
    db.execute("INSERT INTO meta VALUES ('contract', ?)", (contract["contract"],))
    db.execute("INSERT INTO meta VALUES ('total_cap', ?)", (str(contract["total_cap"]),))
    db.commit()
    db.close()
    a = ca.CampaignAuthority(path)
    assert [(h["hold_id"], h["tokens"]) for h in a.open_holds("L1")] == [("r:step1:a0", 70)]
    a.db.execute("INSERT INTO holds (hold_id, ledger_id, incarnation, stage, tokens, seq, state) VALUES ('r:step1:a0', 'L2', 'i2', 'pretrain', 5, 1, 'open')")
    assert a.generation_of("L1") == 0
