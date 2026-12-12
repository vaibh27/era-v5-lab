"""The one spending authority of the 10T campaign (V7-PK-004).

A ledger path is a local file; the same campaign label on two paths is two budgets. The authority is a small SQLite store that GRANTS each ledger
(by its own id, written into the ledger when it is made) a bounded allowance. The grants of all ledgers add up to at most the campaign total, so
two paid jobs that use different ledger files can never hold 10T each. A paid launch must hold a grant that covers its cap.

    python3 campaign_authority.py --authority AUTH.db grant --ledger LEDGER_PATH --stage pretrain --allowance 8300000000000
    python3 campaign_authority.py --authority AUTH.db show
"""
from __future__ import annotations

import argparse
import json
import os
import fcntl
import socket
import sqlite3
import sys
import types
import uuid
from collections import namedtuple
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "campaign_contract_v1.json"


class AuthorityRefused(ValueError):
    pass


# V10-PK-001: what a dispatch request means. Only NEW lets the caller run a model update.
NEW = "new"                                 # a new hold was made: this caller may execute it, once
ACKNOWLEDGED = "acknowledged"               # the same owner asked again for a hold it already has: nothing new, no execution
IN_FLIGHT_ELSEWHERE = "in_flight_elsewhere"  # the hold is open and belongs to another process: that process executes it, not this one
SETTLED = "settled"                         # the hold is already closed (settled, burned or canceled): nothing to execute
Dispatch = namedtuple("Dispatch", "outcome seq")

# This file is loaded by path more than once in one process (the trainers' guard does it), so the process identity and the held locks live in one shared
# place, not in this module's own globals: two copies of the module in one process are still ONE process.
_STATE = sys.modules.setdefault("_campaign_authority_process_state", types.SimpleNamespace(token=(None, None), locks={}))
_LOCKS = _STATE.locks                       # lock file -> open descriptor, held by this process while it has a dispatch open on that ledger


def process_token() -> str:
    """The identity of this process as a dispatch owner (host, pid and a random part, so a reused pid is never mistaken for an earlier process)."""
    pid = os.getpid()
    if _STATE.token[0] != pid:
        _STATE.token = (pid, f"{socket.gethostname()}:{pid}:{uuid.uuid4().hex}")
        _LOCKS.clear()                      # a forked child shares the parent's descriptors but is not the owner of its locks
    return _STATE.token[1]


def load_contract(path=CONTRACT) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CampaignAuthority:
    def __init__(self, path, contract_file=CONTRACT):
        c = load_contract(contract_file)
        self.contract, self.total_cap = c["contract"], int(c["total_cap"])
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=60, isolation_level=None)
        self._migrate_holds()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS grants (ledger_id TEXT PRIMARY KEY, stage TEXT NOT NULL, allowance INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS watermarks (ledger_id TEXT PRIMARY KEY, high_water INTEGER NOT NULL);
            -- V9-PK-001: ONE owner per granted ledger (the incarnation that claimed it) and every dispatch as a durable, uniquely identified hold.
            -- V10-PK-001: the owner row also names the process that claimed it and a fencing generation; a hold is keyed by ledger AND hold id, so two
            -- ledgers that share a human run name never share a hold, and it records the generation and the process it was made under.
            CREATE TABLE IF NOT EXISTS owners (ledger_id TEXT PRIMARY KEY, incarnation TEXT NOT NULL, seq INTEGER NOT NULL, pid INTEGER, host TEXT,
                generation INTEGER NOT NULL DEFAULT 0, owner TEXT);
            CREATE TABLE IF NOT EXISTS holds (hold_id TEXT NOT NULL, ledger_id TEXT NOT NULL, incarnation TEXT NOT NULL, stage TEXT NOT NULL, tokens INTEGER NOT NULL,
                seq INTEGER NOT NULL, state TEXT NOT NULL, spent INTEGER, generation INTEGER NOT NULL DEFAULT 0, owner TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (ledger_id, hold_id));
            CREATE INDEX IF NOT EXISTS holds_open ON holds(ledger_id) WHERE state='open';
        """)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(owners)")}
        for name, ddl in (("generation", "INTEGER NOT NULL DEFAULT 0"), ("owner", "TEXT")):
            if name not in cols:
                try:
                    self.db.execute(f"ALTER TABLE owners ADD COLUMN {name} {ddl}")
                except sqlite3.OperationalError:    # another opener added it first
                    if name not in {r[1] for r in self.db.execute("PRAGMA table_info(owners)")}:
                        raise
        self.generations: dict = {}                 # ledger id -> the fencing generation this object's last claim took
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT v FROM meta WHERE k='contract'").fetchone()
            if row is None:
                self.db.execute("INSERT INTO meta VALUES ('contract', ?)", (self.contract,))
                self.db.execute("INSERT INTO meta VALUES ('total_cap', ?)", (str(self.total_cap),))
            elif row[0] != self.contract or int(self.db.execute("SELECT v FROM meta WHERE k='total_cap'").fetchone()[0]) != self.total_cap:
                raise AuthorityRefused(f"{self.path} belongs to another contract or total cap")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _migrate_holds(self) -> None:
        """An authority made before V10-PK-001 keyed a hold by its id alone. Rebuild it keyed by (ledger, id) and keep every row."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            cols = [r[1] for r in self.db.execute("PRAGMA table_info(holds)")]
            if cols and "owner" not in cols:
                self.db.execute("ALTER TABLE holds RENAME TO holds_old")
                self.db.execute("DROP INDEX IF EXISTS holds_open")
                self.db.execute("""CREATE TABLE holds (hold_id TEXT NOT NULL, ledger_id TEXT NOT NULL, incarnation TEXT NOT NULL, stage TEXT NOT NULL,
                    tokens INTEGER NOT NULL, seq INTEGER NOT NULL, state TEXT NOT NULL, spent INTEGER, generation INTEGER NOT NULL DEFAULT 0,
                    owner TEXT NOT NULL DEFAULT '', PRIMARY KEY (ledger_id, hold_id))""")
                self.db.execute("INSERT INTO holds (hold_id, ledger_id, incarnation, stage, tokens, seq, state, spent) "
                                "SELECT hold_id, ledger_id, incarnation, stage, tokens, seq, state, spent FROM holds_old")
                self.db.execute("DROP TABLE holds_old")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    # -- V10-PK-001: one live dispatch owner per ledger on this host ------------------------------------------------------------------------------
    def _lock_file(self, ledger_id: str) -> str:
        return str(self.path) + f".{ledger_id}.owner.lock"

    def _take_lock(self, ledger_id: str) -> bool:
        """The host-wide lock of one ledger's dispatch. This process keeps it while it has a hold open; the operating system drops it if the process dies.
        True when this process holds it (also when it already did); False when another live process does. One host only: this is not a network lock."""
        f = self._lock_file(ledger_id)
        if f in _LOCKS:
            return True
        fd = os.open(f, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except BaseException:
            os.close(fd)
            raise
        _LOCKS[f] = fd
        return True

    def _drop_lock_if_idle(self, ledger_id: str) -> None:
        """After a hold closes: give the lock back once no hold is left open on that ledger (this process's own, or one it took over from a process that is gone)."""
        f = self._lock_file(ledger_id)
        if f not in _LOCKS:
            return
        if self.db.execute("SELECT 1 FROM holds WHERE ledger_id=? AND state='open' LIMIT 1", (ledger_id,)).fetchone() is None:
            os.close(_LOCKS.pop(f))

    def granted(self) -> int:
        return int(self.db.execute("SELECT COALESCE(SUM(allowance),0) FROM grants").fetchone()[0])

    def grant(self, ledger_id: str, stage: str, allowance: int) -> int:
        """Give a ledger an allowance. The same grant twice is a no-op; a different allowance for the same ledger, or a total above the campaign cap, is refused."""
        if isinstance(allowance, bool) or not isinstance(allowance, int) or allowance <= 0:
            raise AuthorityRefused(f"allowance must be a whole number > 0, not {allowance!r}")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT stage, allowance FROM grants WHERE ledger_id=?", (ledger_id,)).fetchone()
            if row is not None:
                if row != (stage, allowance):
                    raise AuthorityRefused(f"ledger {ledger_id[:12]} already holds {row[1]:,} for stage {row[0]!r}; a grant is never changed")
            else:
                if self.granted() + allowance > self.total_cap:
                    raise AuthorityRefused(f"granting {allowance:,} would put the grants at {self.granted() + allowance:,}, above the campaign total {self.total_cap:,}")
                self.db.execute("INSERT INTO grants VALUES (?,?,?)", (ledger_id, stage, allowance))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return allowance

    def allowance_of(self, ledger_id: str):
        row = self.db.execute("SELECT allowance FROM grants WHERE ledger_id=?", (ledger_id,)).fetchone()
        return None if row is None else int(row[0])

    def require(self, ledger_id: str, cap: int) -> int:
        """The allowance of a ledger that wants to spend up to `cap`; refused when it holds no grant or the grant is smaller than the cap."""
        a = self.allowance_of(ledger_id)
        if a is None:
            raise AuthorityRefused(f"ledger {ledger_id[:12]} holds no grant from the campaign authority {self.path.name}")
        if cap > a:
            raise AuthorityRefused(f"ledger {ledger_id[:12]} is granted {a:,} and asks for a cap of {cap:,}")
        return a


    # -- V8-PK-001: spending is monotonic across a restore ---------------------------------------------------------------------------------------
    def watermark(self, ledger_id: str) -> int:
        """The most this authority has ever seen a ledger hold (spent plus open reservations). It never goes down."""
        row = self.db.execute("SELECT high_water FROM watermarks WHERE ledger_id=?", (ledger_id,)).fetchone()
        return 0 if row is None else int(row[0])

    def check_resume(self, ledger_id: str, committed: int) -> None:
        """Refuse a ledger that shows LESS committed work than this authority has seen for it: it was restored from an older snapshot (or a second copy of an
        older incarnation is running). Letting it run would spend the same allowance again. Reconcile it first (`reconcile`), which burns the difference."""
        seen = self.watermark(ledger_id)
        if committed < seen:
            raise AuthorityRefused(f"ledger {ledger_id[:12]} shows {committed:,} committed tokens but the authority has seen {seen:,}: it is an older snapshot or an older copy. "
                                   f"Run `campaign_authority.py reconcile` on it (the difference is burned, never refunded)")

    def note(self, ledger_id: str, committed: int, reserved: int = 0) -> None:
        """Record that the ledger has SPENT `committed` tokens (spent never goes down; an open reservation is not spent and may shrink when it is recorded) and holds
        `reserved` more. A ledger BEHIND the watermark is refused; the watermark only rises; spent plus reserved may not pass the grant."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            seen = self.watermark(ledger_id)
            if committed < seen:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} shows {committed:,} committed tokens but the authority has seen {seen:,}: a stale incarnation is refused")
            allowance = self.allowance_of(ledger_id)
            if allowance is not None and committed + reserved > allowance:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} holds {committed + reserved:,} tokens, above its grant of {allowance:,}")
            if committed > seen:
                self.db.execute("INSERT INTO watermarks VALUES (?,?) ON CONFLICT(ledger_id) DO UPDATE SET high_water=excluded.high_water", (ledger_id, committed))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    # -- V9-PK-001: dispatch is a durable reservation before any work, bound to one owner ---------------------------------------------------------
    def owner_seq(self, ledger_id: str) -> int:
        row = self.db.execute("SELECT seq FROM owners WHERE ledger_id=?", (ledger_id,)).fetchone()
        return 0 if row is None else int(row[0])

    def owner_of(self, ledger_id: str):
        return self.db.execute("SELECT incarnation, seq, pid, host FROM owners WHERE ledger_id=?", (ledger_id,)).fetchone()

    def open_holds(self, ledger_id: str) -> list:
        rows = self.db.execute("SELECT hold_id, incarnation, stage, tokens, seq, owner, generation FROM holds WHERE ledger_id=? AND state='open' ORDER BY seq", (ledger_id,)).fetchall()
        return [dict(hold_id=r[0], incarnation=r[1], stage=r[2], tokens=int(r[3]), seq=int(r[4]), owner=r[5], generation=int(r[6])) for r in rows]

    def generation_of(self, ledger_id: str) -> int:
        row = self.db.execute("SELECT generation FROM owners WHERE ledger_id=?", (ledger_id,)).fetchone()
        return 0 if row is None else int(row[0])

    @staticmethod
    def _alive(pid) -> bool:
        if not pid:
            return False
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def claim(self, ledger_id: str, incarnation: str, local_seq: int) -> list:
        """Take (or keep) the one ownership of a granted ledger for `incarnation`, whose own record says it has seen dispatch number `local_seq`. Refused
        when another incarnation owns the grant (a snapshot restore or copy: reconcile it first), or when the ledger is an older copy (a dispatch it has not seen was already settled). Returns the unresolved holds the ledger has no trace of (a crash between the
        authority's reservation and the local one): the caller burns them.
        V10-PK-001: an incarnation is not proof that this process may dispatch (an ordinary copy has the same one). A claim by a new process takes a new fencing
        generation, so an earlier process that never dispatched is fenced out, and a claim is refused while another LIVE process has a dispatch open on this ledger:
        that work is in flight, not unresolved. Only a hold whose process is gone (the host lock is free) is recovered."""
        token = process_token()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT incarnation, seq, pid, host, generation, owner FROM owners WHERE ledger_id=?", (ledger_id,)).fetchone()
            recoverable = []
            if row is not None:
                inc, seq, pid, host, gen, holder = row
                if inc != incarnation:
                    raise AuthorityRefused(f"ledger {ledger_id[:12]} is owned by another incarnation: this one is a restored snapshot or a copy. Run `campaign_authority.py reconcile` on it "
                                           "(its unresolved dispatch is burned, never refunded)")
                if local_seq > seq:
                    raise AuthorityRefused(f"ledger {ledger_id[:12]} claims dispatch {local_seq} but the authority has seen {seq}")
                if local_seq < seq:
                    later = self.db.execute("SELECT hold_id, stage, tokens, seq, state FROM holds WHERE ledger_id=? AND seq>? ORDER BY seq", (ledger_id, local_seq)).fetchall()
                    if len(later) < seq - local_seq or any(h[4] != "open" for h in later):
                        raise AuthorityRefused(f"ledger {ledger_id[:12]} is an older copy: the owner already dispatched and settled work it has not seen")
                    recoverable = [dict(hold_id=h[0], stage=h[1], tokens=int(h[2]), seq=int(h[3])) for h in later]
            foreign = self.db.execute("SELECT 1 FROM holds WHERE ledger_id=? AND state='open' AND owner<>? LIMIT 1", (ledger_id, token)).fetchone()
            if foreign is not None and not self._take_lock(ledger_id):
                raise AuthorityRefused(f"ledger {ledger_id[:12]} has a dispatch in flight in another process: it is executing, not unresolved. Wait for it to finish; "
                                       "an unresolved dispatch is recovered only after its process is gone")
            if row is None:
                gen = 1
                self.db.execute("INSERT INTO owners (ledger_id, incarnation, seq, pid, host, generation, owner) VALUES (?,?,?,?,?,?,?)",
                                (ledger_id, incarnation, int(local_seq), os.getpid(), socket.gethostname(), gen, token))
            else:
                gen = int(row[4]) + (0 if row[5] == token else 1)
                self.db.execute("UPDATE owners SET pid=?, host=?, generation=?, owner=? WHERE ledger_id=?", (os.getpid(), socket.gethostname(), gen, token, ledger_id))
            self.db.execute("COMMIT")
            self.generations[ledger_id] = gen
            return recoverable
        except BaseException:
            self.db.execute("ROLLBACK")
            self._drop_lock_if_idle(ledger_id)
            raise

    def dispatch(self, ledger_id: str, incarnation: str, hold_id: str, stage: str, tokens: int, expected_seq: int, generation: int | None = None, owner: str | None = None) -> Dispatch:
        """Ask for permission to run ONE dispatch and say which of four things happened (V10-PK-001). The owner is checked BEFORE any existing hold is looked at:
          NEW                  a hold was made now, bound to the ledger, the owner incarnation, the fencing generation, the stage and an upper bound: execute it once;
          ACKNOWLEDGED         the same owner asked again for a hold it already holds open: nothing new may run;
          IN_FLIGHT_ELSEWHERE  the hold is open and another process made it: that process runs it, this one must not;
          SETTLED              the hold is closed already (settled, burned or canceled): there is nothing to run.
        Refused when the caller is not the owner or is fenced (a newer generation claimed the ledger), when its view of the dispatch sequence is behind (a
        second copy at the same watermark), or when spent plus open holds plus this one would pass the grant. A hold id belongs to its ledger: the same run
        name on two ledgers is two holds."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise AuthorityRefused(f"a hold needs a whole number of tokens >= 0, not {tokens!r}")
        owner = owner or process_token()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT incarnation, seq, generation FROM owners WHERE ledger_id=?", (ledger_id,)).fetchone()
            if row is None or row[0] != incarnation:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} is not owned by this incarnation: claim it before dispatching")
            if generation is not None and int(generation) != int(row[2]):
                raise AuthorityRefused(f"ledger {ledger_id[:12]} is at owner generation {row[2]} but this process holds {generation}: a newer owner claimed it, this one is fenced")
            old = self.db.execute("SELECT stage, tokens, seq, state, owner FROM holds WHERE ledger_id=? AND hold_id=?", (ledger_id, hold_id)).fetchone()
            if old is not None:
                if (old[0], old[1]) != (stage, tokens):
                    raise AuthorityRefused(f"hold {hold_id} came again with other numbers")
                self.db.execute("COMMIT")
                if old[3] != "open":
                    return Dispatch(SETTLED, int(old[2]))
                return Dispatch(ACKNOWLEDGED if old[4] == owner else IN_FLIGHT_ELSEWHERE, int(old[2]))
            if int(row[1]) != int(expected_seq):
                raise AuthorityRefused(f"ledger {ledger_id[:12]} is at dispatch {row[1]} but this copy is at {expected_seq}: another copy dispatched first")
            allowance = self.allowance_of(ledger_id)
            if allowance is None:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} holds no grant")
            open_total = int(self.db.execute("SELECT COALESCE(SUM(tokens),0) FROM holds WHERE ledger_id=? AND state='open'", (ledger_id,)).fetchone()[0])
            if self.watermark(ledger_id) + open_total + tokens > allowance:
                raise AuthorityRefused(f"ledger {ledger_id[:12]}: spent {self.watermark(ledger_id):,} plus open holds {open_total:,} plus {tokens:,} would pass its grant of {allowance:,}")
            if not self._take_lock(ledger_id):
                raise AuthorityRefused(f"ledger {ledger_id[:12]} has a dispatch in flight in another process")
            seq = int(row[1]) + 1
            self.db.execute("INSERT INTO holds (hold_id, ledger_id, incarnation, stage, tokens, seq, state, spent, generation, owner) VALUES (?,?,?,?,?,?,'open',NULL,?,?)",
                            (hold_id, ledger_id, incarnation, stage, tokens, seq, int(row[2]), owner))
            self.db.execute("UPDATE owners SET seq=? WHERE ledger_id=?", (seq, ledger_id))
            self.db.execute("COMMIT")
            return Dispatch(NEW, seq)
        except BaseException:
            self.db.execute("ROLLBACK")
            self._drop_lock_if_idle(ledger_id)
            raise

    def reserve(self, ledger_id: str, incarnation: str, hold_id: str, stage: str, tokens: int, expected_seq: int) -> int:
        """The older call: the dispatch number of the hold. The same request delivered again returns its number (a no-op); a hold that another process has
        open is refused. Callers that decide whether to RUN anything use dispatch(), which says which of the four cases it was."""
        d = self.dispatch(ledger_id, incarnation, hold_id, stage, tokens, expected_seq)
        if d.outcome == IN_FLIGHT_ELSEWHERE:
            raise AuthorityRefused(f"hold {hold_id} of ledger {ledger_id[:12]} is in flight in another process")
        return d.seq

    def settle(self, ledger_id: str, incarnation: str, hold_id: str, committed: int, reserved: int = 0, burned: bool = False) -> None:
        """Close a hold after the local record: the ledger has SPENT `committed` (the watermark rises to it). Idempotent: a hold that is no longer open is left
        alone, so a settlement delivered twice, or after a crash, changes nothing. `burned` marks a hold that was charged whole because its work is unknown."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            h = self.db.execute("SELECT incarnation, state FROM holds WHERE hold_id=? AND ledger_id=?", (hold_id, ledger_id)).fetchone()
            if h is None:
                raise AuthorityRefused(f"unknown hold {hold_id} for ledger {ledger_id[:12]}")
            if h[1] != "open":
                self.db.execute("COMMIT")
                return
            seen = self.watermark(ledger_id)
            if committed < seen:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} shows {committed:,} committed tokens but the authority has seen {seen:,}: a stale incarnation is refused")
            allowance = self.allowance_of(ledger_id)
            if allowance is not None and committed + reserved > allowance:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} holds {committed + reserved:,} tokens, above its grant of {allowance:,}")
            if committed > seen:
                self.db.execute("INSERT INTO watermarks VALUES (?,?) ON CONFLICT(ledger_id) DO UPDATE SET high_water=excluded.high_water", (ledger_id, committed))
            self.db.execute("UPDATE holds SET state=?, spent=? WHERE hold_id=? AND ledger_id=?", ("burned" if burned else "settled", committed, hold_id, ledger_id))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self._drop_lock_if_idle(ledger_id)

    def cancel(self, ledger_id: str, incarnation: str, hold_id: str) -> None:
        """Close a hold whose dispatch never ran (V10-PK-002): the local ledger refused it after the authority numbered it. No spend, so the watermark does not move
        and the held tokens are free again; the dispatch number stays used. Idempotent: a hold that is no longer open is left alone."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            h = self.db.execute("SELECT state FROM holds WHERE hold_id=? AND ledger_id=?", (hold_id, ledger_id)).fetchone()
            if h is None:
                raise AuthorityRefused(f"unknown hold {hold_id} for ledger {ledger_id[:12]}")
            if h[0] == "open":
                self.db.execute("UPDATE holds SET state='canceled', spent=NULL WHERE hold_id=? AND ledger_id=?", (hold_id, ledger_id))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self._drop_lock_if_idle(ledger_id)

    def adopt(self, ledger_id: str, incarnation: str, seq: int) -> None:
        """Reconcile's last step: this incarnation becomes the one owner (a restored snapshot, once its difference and open holds are burned). The previous
        owner can no longer dispatch: its fencing generation is no longer the current one."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            cur = self.owner_seq(ledger_id)
            gen = self.generation_of(ledger_id) + 1
            self.db.execute("INSERT INTO owners (ledger_id, incarnation, seq, pid, host, generation, owner) VALUES (?,?,?,NULL,NULL,?,NULL) ON CONFLICT(ledger_id) DO UPDATE SET "
                            "incarnation=excluded.incarnation, seq=excluded.seq, pid=NULL, host=NULL, generation=excluded.generation, owner=NULL",
                            (ledger_id, incarnation, max(int(seq), cur), gen))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise


def recover_hold(auth, led, hold: dict, source: str = "burn", language: str = "n/a") -> str:
    """Resolve ONE open authority hold against this ledger, whatever state the two stores were left in (V10-PK-002). Idempotent: run it again after a kill and it
    finishes the same step. The states, in the order they are told apart:
      local record exists      the work is on the ledger: the hold is settled from it. Nothing is charged again.
      canceled before dispatch the ledger refused the attempt and said so: the hold is canceled. Nothing is charged.
      local reservation        authority and ledger both held it, nothing was recorded: the reservation is consumed in the SAME ledger transaction that records its
                               conservative charge (the whole hold), so it is one charge and no reservation is left beside it.
      authority only           the process died between the two: the whole hold is charged, recorded as a burn event. Unknown work is never refunded.
    Returns "settled", "canceled" or "burned"."""
    rid, lid = hold["hold_id"], led.ledger_id
    if led.db.execute("SELECT 1 FROM events WHERE event_id IN (?,?)", (rid, f"burn:{rid}")).fetchone() is not None:
        kind = "settled"
    elif led.is_canceled(rid):
        auth.cancel(lid, hold["incarnation"], rid)
        return "canceled"
    else:
        held = led.db.execute("SELECT tokens FROM reservations WHERE rid=?", (rid,)).fetchone()
        n = int(held[0]) if held else hold["tokens"]
        if held:
            led.record(reservation_id=rid, unresolved=True, event_id=rid, stage=hold["stage"], source=source, language=language, loaded=n, processed=n)
        else:
            led.record(unresolved=True, event_id=f"burn:{rid}", stage=hold["stage"], source="burn", language="n/a", loaded=n, processed=n)
        kind = "burned"
    s = led.summary()
    auth.settle(lid, hold["incarnation"], rid, int(s["processed"]), int(s["reserved"]), burned=(kind == "burned"))
    return kind


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--authority", required=True, type=Path)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grant")
    g.add_argument("--ledger", required=True, type=Path)
    g.add_argument("--stage", required=True)
    g.add_argument("--allowance", required=True, type=int)
    r = sub.add_parser("reconcile", help="burn the difference between the authority's watermark and a restored ledger, so it cannot spend the same allowance again. Run it only after the old owner is gone.")
    r.add_argument("--ledger", required=True, type=Path)
    sub.add_parser("show")
    a = ap.parse_args(argv)
    auth = CampaignAuthority(a.authority)
    if a.cmd == "show":
        print(json.dumps({"total_cap": auth.total_cap, "granted": auth.granted()}))
        return 0
    sys.path.insert(0, str(HERE))
    import exposure_ledger as el
    if a.cmd == "grant":
        if isinstance(a.allowance, bool) or a.allowance <= 0 or a.allowance > auth.total_cap:
            sys.exit(f"refused: allowance must be between 1 and the campaign total {auth.total_cap:,}")
    if a.cmd == "grant":
        # the ledger is made with the authority's own contract and the allowance as its immutable cap (V8-PK-002); a ledger that already exists must match
        try:
            led = el.ExposureLedger(a.ledger, a.allowance, None, auth.contract)
            auth.grant(led.ledger_id, a.stage, a.allowance)
        except (AuthorityRefused, el.ExposureRefused) as e:
            sys.exit(f"refused: {e}")
        print(json.dumps({"ledger_id": led.ledger_id, "stage": a.stage, "allowance": a.allowance, "granted": auth.granted(), "contract": auth.contract}))
        return 0
    # reconcile
    try:
        import sqlite3
        db = sqlite3.connect(str(a.ledger) + ".db")
        row = db.execute("SELECT v FROM meta WHERE k='ledger_id'").fetchone()
        db.close()
        if row is None:
            sys.exit("refused: that is not an exposure ledger")
        lid = row[0]
        allowance = auth.allowance_of(lid)
        if allowance is None:
            sys.exit(f"refused: ledger {lid[:12]} holds no grant")
        led = el.ExposureLedger(a.ledger, allowance, None, auth.contract)
        for rid, in led.db.execute("SELECT rid FROM reservations").fetchall():   # V10-PK-002: a copy's reservation whose dispatch the authority already closed
            row = auth.db.execute("SELECT state FROM holds WHERE ledger_id=? AND hold_id=?", (lid, rid)).fetchone()
            if row is not None and row[0] != "open":     # is charged in the authority's watermark, which the burn below brings into this copy: free it, charge nothing
                led.release(rid)
        t = led.summary()
        committed = int(t["processed"])
        seen = auth.watermark(lid)
        burn = max(0, seen - committed)
        if burn:
            led.record(event_id=f"reconcile:{lid[:12]}:{seen}", stage="reconcile", source="burn", language="n/a", loaded=burn, processed=burn)
        auth.note(lid, committed + burn, int(led.summary()["reserved"]))
        for h in auth.open_holds(lid):          # V9-PK-001: an unresolved dispatch is uncertainty: it is charged whole, never refunded
            recover_hold(auth, led, h)           # V10-PK-002: one lifecycle for every state the two stores can be left in; a local reservation is consumed by its charge
        committed = int(led.summary()["processed"])
        led.set_auth_seq(max(auth.owner_seq(lid), led.auth_seq))
        auth.adopt(lid, led.incarnation, led.auth_seq)
    except (AuthorityRefused, el.ExposureRefused) as e:
        sys.exit(f"refused: {e}")
    print(json.dumps({"ledger_id": lid, "burned": burn, "committed": committed}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
