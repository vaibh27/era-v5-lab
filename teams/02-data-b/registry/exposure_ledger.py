"""Global exposure budget (V2-PK-007, V3-PK-005): the 10T counter that training updates must pass through.

State is a small SQLite database (<path>.db): one row of maintained totals plus one row per event id, updated in one transaction, so a record costs
O(log N) however many events came before (the old design replayed the whole file for every record). <path> itself is an append-only JSONL audit log of
every accepted event, checkpoint and rollback; `replay(path)` rebuilds the totals from it off the hot path and `verify()` compares them.

SQLite is the canonical state (V4-PK-006). The JSONL file is an AUDIT export, written from a transactional outbox: every log line is first stored in the
same SQLite transaction as the state change, then appended to the file with a gap-free sequence number (`seq`). A crash between COMMIT and the append
loses nothing: the next transaction or the next open appends the missing lines, so a retry repairs the export and never double charges. The log does not
hold reservations or checkpoint accepted totals, so LOG-ONLY RECOVERY OF A MODERN LEDGER IS REFUSED: restore the database (see `snapshot()`), not the log.
Only an older log without `seq` lines is imported when its database is missing.
The budget identity (meter version, total cap, stage caps) is stored at creation and compared on every open (V4-PK-005): a ledger reopened with another
cap or other stage caps is refused, whatever the contract string says. A legitimate change of budget needs a new ledger.

Unit (the proposed meter of TOKEN_BUDGET_AND_LANGUAGE_CONTRACT.md): native, non-padding input tokens a learner update attempt processed, before TST merging.
`contract` (any string: unit, stage shares, model/run id) is bound at creation; a ledger opened with another contract is refused.

Lineage assumes ONE training branch is writing at a time (a single pending set); parallel branches need separate ledgers. Two counters are kept apart:
  spent      every real attempt, monotonic, never reduced by a rollback (this is what the cap protects);
  accepted   the attempts inside the active checkpoint lineage: checkpoint(ckpt, parent) adds the pending attempts of the current branch to the parent's
             accepted total; rollback(ckpt) moves the frontier to an earlier checkpoint and abandons the pending attempts (they stay spent).
reserve(reservation_id, stage, tokens) holds allowance before work is dispatched; record(..., reservation_id=...) turns it into spent. A reservation
that would pass the cap (spent + reserved) is refused. tst_members and aux_targets are reported beside the meter and never added to it.

An event: {event_id, stage, source, language, attempt, loaded, processed, padding, supervised_targets, tst_members, aux_targets}.
  loaded == processed + padding; supervised_targets <= processed. The same event id with the same numbers is a no-op (telemetry delivered twice counts
  once); with other numbers it is refused; a rerun after a rollback has a new attempt id and counts again.
"""
import json
import uuid
import os
import sqlite3
import fcntl
from collections import defaultdict
from pathlib import Path

METER_VERSION = 1
FIELDS = ("loaded", "processed", "padding", "supervised_targets", "tst_members", "aux_targets")


class ExposureRefused(ValueError):
    pass


class ExposureLedger:
    def __init__(self, path, cap, stage_caps=None, contract=None, adopt_legacy_budget=False):
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            raise ExposureRefused(f"cap must be a whole number >= 0, not {cap!r}")
        stage_caps = dict(stage_caps or {})
        for k, v in stage_caps.items():
            if not isinstance(k, str) or not k or isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ExposureRefused(f"stage cap {k!r}: {v!r} must be a whole number >= 0 for a named stage")
        self.path, self.cap, self.stage_caps = Path(path), cap, stage_caps
        self._budget = json.dumps({"meter": METER_VERSION, "cap": cap, "stage_caps": dict(sorted(stage_caps.items()))}, sort_keys=True)
        self._last_logged = None
        self._recovering = True                       # while opening, an append that a crash cut off is finished (the tail of the log tells which)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_tail()                           # V5-PK-005: a torn last line is cut back before anything is appended
        self.db = sqlite3.connect(str(self.path) + ".db", timeout=60, isolation_level=None)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, stage TEXT, source TEXT, language TEXT, loaded INT, processed INT, padding INT,
                supervised_targets INT, tst_members INT, aux_targets INT, committed INT DEFAULT 0, pending INT DEFAULT 1, abandoned INT DEFAULT 0);
            CREATE TABLE IF NOT EXISTS dim (kind TEXT, name TEXT, processed INT, PRIMARY KEY (kind, name));
            CREATE TABLE IF NOT EXISTS reservations (rid TEXT PRIMARY KEY, stage TEXT, tokens INT);
            CREATE TABLE IF NOT EXISTS checkpoints (ckpt TEXT PRIMARY KEY, parent TEXT, accepted INT);
            CREATE TABLE IF NOT EXISTS canceled (rid TEXT PRIMARY KEY, stage TEXT, auth_seq INT);
            CREATE TABLE IF NOT EXISTS outbox (seq INTEGER PRIMARY KEY AUTOINCREMENT, obj TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS ev_pending ON events(processed) WHERE pending=1;
        """)
        fresh = self.db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone() is not None and self.db.execute("SELECT 1 FROM meta WHERE k='contract'").fetchone() is None
        with self._txn():
            existed = self.db.execute("SELECT 1 FROM meta WHERE k='contract'").fetchone() is not None
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('ledger_id', ?)", (uuid.uuid4().hex,))   # V7-PK-004: the id the campaign authority grants to
            if not existed:
                self.db.execute("INSERT INTO meta VALUES ('contract', ?)", (contract or "",))
                for k in FIELDS + ("reserved", "events"):
                    self.db.execute("INSERT OR IGNORE INTO meta VALUES (?, '0')", (k,))
                self.db.execute("INSERT OR IGNORE INTO meta VALUES ('frontier', '')")
                self.db.execute("INSERT OR IGNORE INTO meta VALUES ('exported', '0')")
                if fresh and self.path.exists() and self.path.stat().st_size:
                    self._import_log(adopt_legacy_budget)   # V3-PK-005 review: an older JSONL log is the history; never start from zero
                    self.db.execute("INSERT OR REPLACE INTO meta VALUES ('budget_adopted', ?)", ("legacy JSONL import: " + self._budget,))
            elif contract is not None and self._meta("contract") != contract:
                raise ExposureRefused(f"the budget was created with contract {self._meta('contract')!r}, not {contract!r}")
            stored = self._meta("budget")
            if stored is None:                        # a new ledger, or one made before the identity was stored
                if existed and not adopt_legacy_budget:
                    # V5-PK-006: a ledger that already holds history but no stored budget identity must not adopt whoever opens it first
                    raise ExposureRefused("this ledger was made before the budget identity was stored, so its cap was never recorded. Opening it with a cap would let "
                                          "the first opener choose the ceiling. Migrate it on purpose: open it once with adopt_legacy_budget=True and the intended cap and stage caps")
                self.db.execute("INSERT INTO meta VALUES ('budget', ?)", (self._budget,))
                if existed:
                    self.db.execute("INSERT OR REPLACE INTO meta VALUES ('budget_adopted', ?)", ("legacy migration: " + self._budget,))
                self.db.execute("INSERT OR IGNORE INTO meta VALUES ('exported', '0')")
            elif stored != self._budget:
                raise ExposureRefused(f"the budget was created as {stored}, not {self._budget}: a changed cap or stage cap needs a new ledger")
        with self._txn():                             # finishes an append that a crash cut off
            pass
        self._recovering = False

    # -- plumbing ------------------------------------------------------------------------------------------------
    def _txn(self):
        ledger = self

        class T:
            def __enter__(self):
                self.fd = os.open(str(ledger.path) + ".lock", os.O_CREAT | os.O_RDWR)
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX)
                    ledger.db.execute("BEGIN IMMEDIATE")
                except BaseException:
                    os.close(self.fd)                  # a failed BEGIN must not leak the lock
                    raise

            def __exit__(self, et, ev, tb):
                try:
                    ledger.db.execute("ROLLBACK" if et else "COMMIT")
                    if not et:
                        ledger._flush()                   # the audit log is written only after the commit; what a crash cut off is appended next time
                finally:
                    os.close(self.fd)                  # also when COMMIT raised or the append failed
        return T()

    @property
    def ledger_id(self) -> str:
        """The id written into this ledger when it was made. The campaign authority grants an allowance to this id, not to a path."""
        return self._meta("ledger_id")

    @property
    def incarnation(self) -> str:
        """V9-PK-001: which physical lineage of this ledger this is. Made on first use; a supported snapshot gets its own, so a copy is never the owner."""
        v = self._meta("incarnation")
        if v is None:
            with self._txn():
                self.db.execute("INSERT OR IGNORE INTO meta VALUES ('incarnation', ?)", (uuid.uuid4().hex,))
            v = self._meta("incarnation")
        return v

    @property
    def auth_seq(self) -> int:
        """The number of the last dispatch the campaign authority numbered for this ledger, as this copy saw it."""
        return int(self._meta("auth_seq") or 0)

    def set_auth_seq(self, n: int) -> None:
        with self._txn():
            self.db.execute("INSERT INTO meta VALUES ('auth_seq', ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (str(int(n)),))

    def _meta(self, k):
        row = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def _add(self, k, n):
        self.db.execute("UPDATE meta SET v = CAST(v AS INTEGER) + ? WHERE k=?", (n, k))

    def _log(self, obj):
        self.db.execute("INSERT INTO outbox (obj) VALUES (?)", (json.dumps(obj, sort_keys=True),))   # same transaction as the state change

    def _tail_seq(self):
        if not self.path.exists() or not self.path.stat().st_size:
            return 0
        with open(self.path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            lines = [x for x in f.read().splitlines() if x.strip()]
        for line in reversed(lines):
            try:
                seq = json.loads(line).get("seq")
            except ValueError:
                continue                                  # a half-written first line of the window
            if seq is not None:
                return int(seq)
        return 0

    def _flush(self):
        """Append the outbox rows the log does not hold yet, in order, advancing the cursor per line. The caller holds the database lock.
        V6-PK-005: the append is also one critical section across PROCESSES (an exclusive lock on <log>.lock), the tail is re-read under that lock (another
        opener may have appended meanwhile) and a torn last line (a failed write in this very process, or another's crash) is cut back before anything is added."""
        done = int(self._meta("exported"))
        rows = self.db.execute("SELECT seq, obj FROM outbox WHERE seq > ? ORDER BY seq", (done,)).fetchall()
        if not rows:
            return
        # the caller's transaction (_txn) already holds the cross-process lock on <log>.lock, so this append is one critical section across processes
        self._repair_tail(locked=True)                                   # a torn last line (a failed write in this process, or another's crash) is cut back first
        size = self.path.stat().st_size if self.path.exists() else 0
        if self._last_logged is not None and self._last_logged[0] == size:
            tail = self._last_logged[1]                       # the file is exactly as this instance left it: no re-read
        else:
            tail = self._tail_seq()                           # another opener appended (or a failure left it unknown): what is really in the file now
        try:
            for seq, obj in rows:
                if seq > tail:
                    self._write_log(dict(json.loads(obj), seq=seq))
                    tail = seq
                self.db.execute("UPDATE meta SET v=? WHERE k='exported'", (str(seq),))
            self.db.execute("DELETE FROM outbox WHERE seq <= ?", (rows[-1][0],))
            self._last_logged = (self.path.stat().st_size if self.path.exists() else 0, tail)
        except BaseException:
            self._last_logged = None
            self._repair_tail(locked=True)                               # a write that failed half way leaves no torn line behind
            raise

    def _repair_tail(self, locked=False):
        """V5-PK-005, V6-PK-005, V7-PK-005: a crash or a failed write can leave a torn last line (no newline). It is cut back to the last complete line; its
        record is still in the outbox (rows are deleted only after every line is written), so it is written again whole. Cheap on the hot path: one byte is
        read. The cut is made under the same cross-process lock the appends use (`locked=True` when the caller already holds it), so a second opener waits for
        a live, fragmented write instead of truncating it. The last newline is found by reading backwards in chunks, never the whole file."""
        if not self.path.exists() or not self.path.stat().st_size:
            return
        fd = None
        if not locked:
            fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR)
            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            with open(self.path, "rb+") as f:
                size = f.seek(0, 2)
                if size == 0:
                    return
                f.seek(-1, 2)
                if f.read(1) == b"\n":
                    return
                pos, cut = size, 0
                while pos > 0:                                  # backwards, 1 MiB at a time, to the last newline
                    start = max(0, pos - (1 << 20))
                    f.seek(start)
                    chunk = f.read(pos - start)
                    i = chunk.rfind(b"\n")
                    if i >= 0:
                        cut = start + i + 1
                        break
                    pos = start
                f.truncate(cut)
        finally:
            if fd is not None:
                os.close(fd)

    def _write_log(self, obj):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, sort_keys=True) + "\n")

    def _import_log(self, adopt_legacy_budget=False):
        """Rebuild the state from an older JSONL log that has no database yet (events without the audit marker, and the old commit lines)."""
        committed = set()
        lines = self.path.read_text(encoding="utf-8").splitlines()
        if any('"seq"' in line for line in lines):
            raise ExposureRefused(f"{self.path} is the audit log of a ledger whose database is gone. It holds no reservations and no checkpoint "
                                  "totals, so it cannot recover the budget. Restore the database from a snapshot.")
        if not adopt_legacy_budget:       # V6-PK-006: an older JSONL history has no stored cap; the first opener must not choose it silently
            raise ExposureRefused(f"{self.path} is an older JSONL history with no stored budget identity. Importing it would let the first opener choose the "
                                  "ceiling. Migrate it on purpose: open it once with adopt_legacy_budget=True and the intended cap and stage caps")
        for line in lines:
            if not line.strip():
                continue
            e = json.loads(line)
            if "commit" in e:
                committed.update(e["commit"])
            elif "event_id" in e and self.db.execute("SELECT 1 FROM events WHERE event_id=?", (e["event_id"],)).fetchone() is None:
                self.db.execute("INSERT INTO events (event_id,stage,source,language,loaded,processed,padding,supervised_targets,tst_members,aux_targets,pending) VALUES (?,?,?,?,?,?,?,?,?,?,0)",
                                (e["event_id"], e["stage"], e["source"], e["language"]) + tuple(e.get(k, 0) for k in FIELDS))
                for k in FIELDS:
                    self._add(k, e.get(k, 0))
                self._add("events", 1)
                for kind in ("stage", "source", "language"):
                    self._dim(kind, e[kind], e.get("processed", 0))
        self.db.executemany("UPDATE events SET committed=1 WHERE event_id=?", [(i,) for i in committed])

    def _dim(self, kind, name, n):
        self.db.execute("INSERT INTO dim VALUES (?,?,?) ON CONFLICT(kind, name) DO UPDATE SET processed = processed + ?", (kind, name, n, n))

    # -- allowance -----------------------------------------------------------------------------------------------
    def _headroom(self, stage, extra, stage_ceiling=True):
        spent, reserved = int(self._meta("processed")), int(self._meta("reserved"))
        if spent + reserved + extra > self.cap:
            raise ExposureRefused(f"{extra:,} tokens on top of {spent:,} spent and {reserved:,} reserved pass the cap {self.cap:,}")
        sc = self.stage_caps.get(stage) if stage_ceiling else None
        if sc is not None:
            used = (self.db.execute("SELECT processed FROM dim WHERE kind='stage' AND name=?", (stage,)).fetchone() or (0,))[0]
            held = (self.db.execute("SELECT COALESCE(SUM(tokens),0) FROM reservations WHERE stage=?", (stage,)).fetchone() or (0,))[0]
            if used + held + extra > sc:
                raise ExposureRefused(f"stage {stage} would pass its ceiling {sc:,}")

    def reserve(self, reservation_id, stage, tokens, auth_seq=None):
        """Hold `tokens` of allowance before dispatching work. Idempotent per reservation id; refused when spent + reserved would pass the cap."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ExposureRefused(f"reservation {reservation_id}: tokens must be a whole number >= 0, not {tokens!r}")
        if not reservation_id or not isinstance(reservation_id, str) or not isinstance(stage, str) or not stage:
            raise ExposureRefused("a reservation needs a reservation id and a stage name")
        refusal = None
        with self._txn():
            old = self.db.execute("SELECT stage, tokens FROM reservations WHERE rid=?", (reservation_id,)).fetchone()
            if old:
                if old == (stage, tokens):
                    return False
                raise ExposureRefused(f"reservation {reservation_id} came again with other numbers")
            try:
                self._headroom(stage, tokens)
            except ExposureRefused as e:
                if auth_seq is None:
                    raise
                # V10-PK-002: the authority already numbered this dispatch. The refusal and the fact that nothing ran are ONE local commit, so no kill can leave
                # the authority's number used here with no trace of why.
                self.db.execute("INSERT OR IGNORE INTO canceled VALUES (?,?,?)", (reservation_id, stage, int(auth_seq)))
                self.db.execute("INSERT INTO meta VALUES ('auth_seq', ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v WHERE CAST(excluded.v AS INTEGER) > CAST(v AS INTEGER)", (str(int(auth_seq)),))
                self._log({"canceled": reservation_id})
                refusal = e
            else:
                self.db.execute("INSERT INTO reservations VALUES (?,?,?)", (reservation_id, stage, tokens))
                self._add("reserved", tokens)
                if auth_seq is not None:      # V9-PK-001: the authority's dispatch number is kept in the same local transaction as the hold it numbers
                    self.db.execute("INSERT INTO meta VALUES ('auth_seq', ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (str(int(auth_seq)),))
        if refusal is not None:
            raise refusal
        return True

    def cancel(self, reservation_id, stage, auth_seq=None):
        """V10-PK-002: a dispatch the campaign authority numbered was refused here, so NOTHING ran. Record that durably: the attempt id is retired (a later request
        gets a new one) and, in the same transaction, this ledger's dispatch number catches up with the authority's. Idempotent. Refused when the attempt did
        reserve or record here: then it is not a cancellation, and recovery charges it."""
        if not reservation_id or not isinstance(reservation_id, str) or not isinstance(stage, str) or not stage:
            raise ExposureRefused("a cancellation needs the attempt id and a stage name")
        with self._txn():
            if self.db.execute("SELECT 1 FROM reservations WHERE rid=?", (reservation_id,)).fetchone() or \
                    self.db.execute("SELECT 1 FROM events WHERE event_id=?", (reservation_id,)).fetchone():
                raise ExposureRefused(f"{reservation_id} holds a reservation or a record here: it is not canceled")
            made = self.db.execute("INSERT OR IGNORE INTO canceled VALUES (?,?,?)", (reservation_id, stage, None if auth_seq is None else int(auth_seq))).rowcount == 1
            if auth_seq is not None:
                self.db.execute("INSERT INTO meta VALUES ('auth_seq', ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v WHERE CAST(excluded.v AS INTEGER) > CAST(v AS INTEGER)",
                                (str(int(auth_seq)),))
            if made:
                self._log({"canceled": reservation_id})
            return made

    def is_canceled(self, reservation_id) -> bool:
        return self.db.execute("SELECT 1 FROM canceled WHERE rid=?", (reservation_id,)).fetchone() is not None

    def release(self, reservation_id):
        """V10-PK-002: free a reservation WITHOUT charging it. Only for work that is already charged elsewhere (its dispatch settled in the authority and the
        difference was burned into this ledger). Spent never changes. Idempotent."""
        with self._txn():
            r = self.db.execute("SELECT tokens FROM reservations WHERE rid=?", (reservation_id,)).fetchone()
            if r is None:
                return False
            self.db.execute("DELETE FROM reservations WHERE rid=?", (reservation_id,))
            self._add("reserved", -r[0])
            self._log({"released": reservation_id})
            return True

    def record(self, reservation_id=None, unresolved=False, **ev):
        for k in FIELDS:
            ev.setdefault(k, 0)
            if isinstance(ev[k], bool) or not isinstance(ev[k], int) or ev[k] < 0:
                raise ExposureRefused(f"{k} must be a whole number >= 0, not {ev[k]!r}")
        for k in ("event_id", "stage", "source", "language"):
            if not ev.get(k):
                raise ExposureRefused(f"event has no {k}")
        if ev["loaded"] != ev["processed"] + ev["padding"]:
            raise ExposureRefused(f"event {ev['event_id']}: loaded {ev['loaded']} is not processed {ev['processed']} + padding {ev['padding']}")
        if ev["supervised_targets"] > ev["processed"]:
            raise ExposureRefused(f"event {ev['event_id']}: more supervised targets than processed tokens")
        with self._txn():
            old = self.db.execute("SELECT " + ",".join(FIELDS) + ",stage,source,language FROM events WHERE event_id=?", (ev["event_id"],)).fetchone()
            if old is not None:
                if dict(zip(FIELDS + ("stage", "source", "language"), old)) == {k: ev[k] for k in FIELDS + ("stage", "source", "language")}:
                    return False                     # the same event delivered twice: counted once
                raise ExposureRefused(f"event id {ev['event_id']} came again with other numbers")
            held = 0
            if reservation_id:
                r = self.db.execute("SELECT tokens, stage FROM reservations WHERE rid=?", (reservation_id,)).fetchone()
                if r:
                    if r[1] != ev["stage"]:
                        raise ExposureRefused(f"reservation {reservation_id} was held for stage {r[1]}, not {ev['stage']}")
                    held = r[0]
                    self.db.execute("DELETE FROM reservations WHERE rid=?", (reservation_id,))
                    self._add("reserved", -held)
            self._headroom(ev["stage"], ev["processed"], stage_ceiling=not unresolved)   # V10-PK-002: unknown work is charged even past a stage ceiling
            self.db.execute("INSERT INTO events (event_id,stage,source,language,loaded,processed,padding,supervised_targets,tst_members,aux_targets) VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (ev["event_id"], ev["stage"], ev["source"], ev["language"]) + tuple(ev[k] for k in FIELDS))
            for k in FIELDS:
                self._add(k, ev[k])
            self._add("events", 1)
            for kind in ("stage", "source", "language"):
                self._dim(kind, ev[kind], ev["processed"])
            self._log(dict(ev, event=True))
            return True

    # -- lineage -------------------------------------------------------------------------------------------------
    def commit(self, event_ids):
        """Mark events as committed (kept for the older call sites). The lineage counters are checkpoint() and rollback()."""
        with self._txn():
            unknown = [i for i in event_ids if self.db.execute("SELECT 1 FROM events WHERE event_id=?", (i,)).fetchone() is None]
            if unknown:
                raise ExposureRefused(f"commit of unknown event(s): {unknown[:3]}")
            self.db.executemany("UPDATE events SET committed=1 WHERE event_id=?", [(i,) for i in event_ids])
            self._log({"commit": sorted(event_ids)})

    def checkpoint(self, ckpt_id, parent=None):
        """An accepted checkpoint: the pending attempts of this branch join the parent's accepted total (parent defaults to the frontier)."""
        with self._txn():
            if self.db.execute("SELECT 1 FROM checkpoints WHERE ckpt=?", (ckpt_id,)).fetchone():
                return False
            parent = self._meta("frontier") if parent is None else parent
            base = 0
            if parent:
                row = self.db.execute("SELECT accepted FROM checkpoints WHERE ckpt=?", (parent,)).fetchone()
                if row is None:
                    raise ExposureRefused(f"checkpoint {ckpt_id}: unknown parent {parent}")
                base = row[0]
            pend = self.db.execute("SELECT COALESCE(SUM(processed),0) FROM events WHERE pending=1").fetchone()[0]
            self.db.execute("INSERT INTO checkpoints VALUES (?,?,?)", (ckpt_id, parent or None, base + pend))
            self.db.execute("UPDATE events SET pending=0 WHERE pending=1")
            self.db.execute("UPDATE meta SET v=? WHERE k='frontier'", (ckpt_id,))
            self._log({"checkpoint": ckpt_id, "parent": parent or None})
            return True

    def rollback(self, ckpt_id):
        """Move the frontier to an earlier accepted checkpoint. Attempts since then stay spent; they leave the accepted lineage."""
        ckpt_id = ckpt_id or ""    # V5-PK-009: "" / None is the ORIGIN (no accepted checkpoint yet): a failure before the first checkpoint abandons its attempts too
        with self._txn():
            if ckpt_id and self.db.execute("SELECT 1 FROM checkpoints WHERE ckpt=?", (ckpt_id,)).fetchone() is None:
                raise ExposureRefused(f"rollback to unknown checkpoint {ckpt_id}")
            self.db.execute("UPDATE events SET pending=0, abandoned=1 WHERE pending=1")
            self.db.execute("UPDATE meta SET v=? WHERE k='frontier'", (ckpt_id,))
            self._log({"rollback": ckpt_id or None})

    # -- reports -------------------------------------------------------------------------------------------------
    def totals(self):
        """{"processed" (spent), "accepted_lineage", "committed", counters, "reserved", "by_stage", "by_source", "by_language", "cap", "events"}."""
        out = {k: int(self._meta(k)) for k in FIELDS}
        out["committed"] = self.db.execute("SELECT COALESCE(SUM(processed),0) FROM events WHERE committed=1 AND abandoned=0").fetchone()[0]
        fr = self._meta("frontier")
        out["accepted_lineage"] = (self.db.execute("SELECT accepted FROM checkpoints WHERE ckpt=?", (fr,)).fetchone() or (0,))[0] if fr else 0
        out["frontier"] = fr
        out["reserved"] = int(self._meta("reserved"))
        for kind in ("stage", "source", "language"):
            out["by_" + kind] = dict(sorted(self.db.execute("SELECT name, processed FROM dim WHERE kind=?", (kind,)).fetchall()))
        out["cap"] = self.cap
        out["events"] = int(self._meta("events"))
        return out

    def summary(self):
        """The cheap hot-path report: a few indexed reads, never a scan of the event history (V4-PF-002)."""
        fr = self._meta("frontier")
        acc = (self.db.execute("SELECT accepted FROM checkpoints WHERE ckpt=?", (fr,)).fetchone() or (0,))[0] if fr else 0
        return {"processed": int(self._meta("processed")), "reserved": int(self._meta("reserved")), "accepted_lineage": acc, "cap": self.cap,
                "events": int(self._meta("events")), "frontier": fr}

    def ids_with_prefix(self, table, column, prefix):
        """Ids of `table` that start with `prefix`: an index range read on the primary key, cost grows with the matches, not with the history."""
        if table not in ("events", "reservations", "checkpoints", "canceled") or column not in ("event_id", "rid", "ckpt"):
            raise ValueError("unknown table")
        rows = self.db.execute(f"SELECT {column} FROM {table} WHERE {column} >= ? AND {column} < ?", (prefix, prefix + "\U0010ffff")).fetchall()
        return [r for (r,) in rows if r.startswith(prefix)]

    def snapshot(self, dest):
        """A consistent copy of the canonical state (database) and its audit log at `dest` (+ '.db'): restore by opening a ledger at `dest`."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)               # no writer runs while the copy is made; the export is brought up to date first
            self._flush()
            out = sqlite3.connect(str(dest) + ".db")
            try:
                self.db.backup(out)
                out.execute("INSERT INTO meta VALUES ('incarnation', ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (uuid.uuid4().hex,))   # a copy is a new incarnation (V9-PK-001)
                out.commit()
            finally:
                out.close()
            if self.path.exists():
                dest.write_bytes(self.path.read_bytes())
        finally:
            os.close(fd)

    def verify(self):
        """Replay the audit log off the hot path and compare it with the maintained totals: [] when they agree."""
        got, problems = replay(self.path), []
        problems += audit_sequence(self.path, int(self._meta("exported")))
        if self.db.execute("SELECT 1 FROM outbox LIMIT 1").fetchone():
            problems.append("the audit export is behind the state (the next transaction or open appends the rest)")
        want = self.totals()
        for k in FIELDS:
            if got[k] != want[k]:
                problems.append(f"{k}: log {got[k]}, state {want[k]}")
        if got["accepted_lineage"] != want["accepted_lineage"]:
            problems.append(f"accepted_lineage: log {got['accepted_lineage']}, state {want['accepted_lineage']}")
        return problems


def audit_sequence(path, exported=None):
    """Gap or order errors in the `seq` numbers of the audit log (fail closed): [] when they run 1, 2, 3 ... with no repeat."""
    last, problems = 0, []
    for line in Path(path).read_text(encoding="utf-8").splitlines() if Path(path).exists() else []:
        if not line.strip():
            continue
        seq = json.loads(line).get("seq")
        if seq is None:
            continue
        if seq != last + 1:
            problems.append(f"audit log sequence: {seq} after {last}")
        last = max(last, seq)
    if exported is not None and last != exported:
        problems.append(f"audit log ends at seq {last}, the state exported {exported}")
    return problems


def replay(path):
    """Totals from the JSONL audit log alone (no database): spent counters and the accepted lineage."""
    tot = defaultdict(int)
    seen, pending, ckpts, frontier = set(), [], {}, ""
    last_seq = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines() if Path(path).exists() else []:
        e = json.loads(line)
        if e.get("seq") is not None:
            if e["seq"] <= last_seq:
                continue                                  # a line appended twice by a crash
            last_seq = e["seq"]
        if e.get("event") or ("event_id" in e and "commit" not in e):
            if e["event_id"] in seen:
                continue
            seen.add(e["event_id"])
            for k in FIELDS:
                tot[k] += e.get(k, 0)
            pending.append(e.get("processed", 0))
        elif "checkpoint" in e:
            parent = e["parent"] or ""
            ckpts[e["checkpoint"]] = (ckpts[parent] if parent else 0) + sum(pending)
            pending, frontier = [], e["checkpoint"]
        elif "rollback" in e:
            pending, frontier = [], e["rollback"]
    out = {k: tot[k] for k in FIELDS}
    out["accepted_lineage"] = ckpts.get(frontier, 0) if frontier else 0
    return out
