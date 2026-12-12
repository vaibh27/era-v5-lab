"""The trainers' door to the global exposure budget (V3-PK-005): teams/02-data-b/registry/exposure_ledger.py behind a config block that is OFF by default.

Block (`train.exposure_budget` in the RL trainer, `--exposure-budget FILE.json` in the SFT job):
    {ledger_path, cap, contract, stage, source, language[, stage_caps]}
Absent or empty: no guard, nothing changes. Present: the trainer reserves the tokens of a step before dispatching it, records what the update really
processed, checkpoints the ledger with its own saved state (the checkpoint id is stored in that state), and rolls the ledger back to the last
checkpoint when a step fails (the attempt stays spent).

What is counted (V4-PK-004): learner input exposures, one per attempted update pass. A step's reservation is an upper bound taken before the step (every
prompt of the step times its longest prompt plus the completion limit, times `repeats`: the optimizer passes the step makes, ppo_epochs in RL). What is
recorded afterwards is what the update really processed: the prompt and trained-completion tokens of the groups the policy kept, times `repeats`.
Groups dropped by the policy (equal rewards, too few members) are NOT counted, and a step that drops every group records zero. Four things stay apart:
spent work (this meter), accepted checkpoint lineage (checkpoint/rollback), supervised targets (`supervised`, beside the meter), and generation or
verifier cost (not in this meter; it needs its own cost counter).

Unknown work is never recorded as zero. A hard kill (SIGKILL, out of memory, spot loss) or a failed step may have run optimizer passes that no
completion record shows. The reservation is the upper bound of that attempt, so opening the guard (for this run's own stale reservations) and fail()
charge the whole reservation as spent, with the supervised part unknown (0). fail(charged=N) states a smaller number when the caller knows that
less (for example 0 before any optimizer step) ran. A crash never costs headroom for ever and never makes spent disappear. Another run's holds are never touched.
Ledger checkpoint ids carry an attempt counter (`<run>:<tag>.a<N>`, N counted from the ledger so it survives restarts): a checkpoint made for a state
file that was lost can never be mistaken for the one the rerun makes, so the accepted lineage always follows the state that is really on disk. A restart opens the same ledger path: the spent total, the open reservations and an older JSONL log are
read back, so a restart never resets the budget. A refused reservation raises ExposureRefused before any work is dispatched.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

TEAM = Path(__file__).resolve().parents[1]
_LEDGER = None
KEYS = {"ledger_path", "cap", "contract", "stage", "source", "language", "stage_caps", "adopt_legacy_budget", "authority_path"}
REQUIRED = ("ledger_path", "cap", "contract", "stage", "source", "language")


def _ledger_module():
    global _LEDGER
    if _LEDGER is None:
        spec = importlib.util.spec_from_file_location("g10_exposure_ledger", TEAM.parent / "02-data-b" / "registry" / "exposure_ledger.py")
        _LEDGER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_LEDGER)
    return _LEDGER


class ExposureConfigError(ValueError):
    pass


def __getattr__(name):           # ExposureRefused is the ledger's own class (one identity for the trainer and its tests)
    if name == "ExposureRefused":
        return _ledger_module().ExposureRefused
    raise AttributeError(name)


def _check(block: dict) -> dict:
    unknown = set(block) - KEYS
    if unknown:
        raise ExposureConfigError(f"unknown exposure_budget keys {sorted(unknown)}")
    for k in REQUIRED:
        if block.get(k) in (None, ""):
            raise ExposureConfigError(f"exposure_budget.{k} is required")
    cap = block["cap"]
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ExposureConfigError("exposure_budget.cap must be a positive integer")
    for k in ("contract", "stage", "source", "language", "ledger_path"):
        if not isinstance(block[k], str):
            raise ExposureConfigError(f"exposure_budget.{k} must be a string")
    return block


def identity_of(block: dict) -> dict:
    """The budget declaration a saved state must agree on (part of the resume identity); the ledger path is a place, not an identity."""
    b = _check(dict(block))
    return {"contract": b["contract"], "cap": b["cap"], "stage": b["stage"], "source": b["source"], "language": b["language"],
            "stage_caps": dict(sorted((b.get("stage_caps") or {}).items()))}


def paid_launch_requested(flag=None) -> bool:
    """V5-PK-004: a paid launch is requested by the flag (CLI or config) or by the environment (AXIOM_PAID_LAUNCH=1/true/yes)."""
    if flag:
        return True
    return os.environ.get("AXIOM_PAID_LAUNCH", "").strip().lower() in ("1", "true", "yes")


def _check_campaign_contract(block: dict) -> None:
    """V6-PK-004: a paid launch uses the ONE versioned campaign contract (registry/campaign_contract_v1.json): its contract id, and a cap that is at most
    the campaign total. V7-PK-004: the cap is only a ceiling for this ledger. The spending authority is the campaign authority (see _check_authority)."""
    import json
    c = json.loads((TEAM.parent / "02-data-b" / "registry" / "campaign_contract_v1.json").read_text(encoding="utf-8"))
    ref = _ledger_module().ExposureRefused
    if block["contract"] != c["contract"]:
        raise ref(f"a paid launch must use the campaign contract {c['contract']!r}, not {block['contract']!r}")
    if block["cap"] > c["total_cap"]:
        raise ref(f"a paid launch cap {block['cap']:,} is above the campaign total {c['total_cap']:,}")
    over = {k: v for k, v in (block.get("stage_caps") or {}).items() if v > c["total_cap"]}
    if over:
        raise ref(f"stage cap(s) above the campaign total: {over}")


def _check_authority(block: dict, ledger) -> None:
    """V7-PK-004: the ledger must hold a grant from the campaign authority (block `authority_path`, or $AXIOM_CAMPAIGN_AUTHORITY) that covers its cap.
    Two ledger files that carry the same contract label then share one 10T: their grants add up to at most the total."""
    ref = _ledger_module().ExposureRefused
    path = block.get("authority_path") or os.environ.get("AXIOM_CAMPAIGN_AUTHORITY")
    if not path:
        raise ref("a paid launch needs the campaign authority (authority_path in the budget block, or $AXIOM_CAMPAIGN_AUTHORITY): a ledger path alone is not the 10T authority")
    spec = importlib.util.spec_from_file_location("campaign_authority", TEAM.parent / "02-data-b" / "registry" / "campaign_authority.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        auth = mod.CampaignAuthority(path)
        auth.require(ledger.ledger_id, block["cap"])
        t = ledger.totals()
        auth.check_resume(ledger.ledger_id, int(t["processed"]))   # V8-PK-001: an older snapshot or older copy is refused
        auth.note(ledger.ledger_id, int(t["processed"]), int(t["reserved"]))
    except mod.AuthorityRefused as e:
        raise ref(str(e)) from e
    return auth, mod


def from_config(block, run_id: str, paid_launch=None):
    """None when the block is absent or empty (the budget is off), EXCEPT for a paid launch: then a missing budget is refused (V5-PK-004), so
    no paid trainer can spend outside the one campaign contract."""
    if not block:
        if paid_launch_requested(paid_launch):
            raise _ledger_module().ExposureRefused("a paid launch needs the campaign exposure budget (--exposure-budget / train.exposure_budget with ledger_path, cap, contract, "
                                  "stage, source, language): without it this run would spend outside the 10T campaign contract")
        return None
    blk = _check(dict(block))
    paid = paid_launch_requested(paid_launch)
    if paid:
        _check_campaign_contract(blk)
    guard = ExposureGuard(blk, run_id)
    if paid:
        try:
            guard._auth, guard._auth_mod = _check_authority(blk, guard.ledger)
            guard._claim_and_recover()      # V9-PK-001: one owner per grant; unresolved dispatch is resolved before anything new is held
        except BaseException:
            guard.ledger.db.close()
            raise
    return guard


class ExposureGuard:
    def __init__(self, block: dict, run_id: str):
        self.block, self.run_id = block, run_id
        self.ledger = _ledger_module().ExposureLedger(block["ledger_path"], block["cap"], block.get("stage_caps"), block["contract"],
                                                                 adopt_legacy_budget=bool(block.get("adopt_legacy_budget", False)))   # V6-PK-006: a deliberate migration only
        self._auth = self._auth_mod = None   # the campaign authority of a paid launch (V8-PK-001): told the committed total after every change
        self._generation = None      # the fencing generation this guard's claim took (V10-PK-001); a newer claim by another process fences this one
        self._open = None            # (reservation id, event id, reserved tokens) of the step in flight
        self._last_ckpt = None       # the last DURABLY committed model's ledger checkpoint (V8-PK-003): failure rolls back to it
        self._prepared: list = []    # ledger checkpoints made for saves that were requested and not yet confirmed (oldest first)
        self._foreign_parent = None  # a parent from another ledger, carried explicitly (a growth or stage initializer)
        row = self.ledger.db.execute("SELECT v FROM meta WHERE k='frontier'").fetchone()
        self._last_ckpt = row[0] if row and row[0] else None
        self._release_stale()

    # -- one step ------------------------------------------------------------------------------------------------
    def _ids(self, table: str, column: str, prefix: str) -> list:
        """Ids of a ledger table that start with `prefix`, compared as text (a run id is never a LIKE pattern). An index range read (V4-PF-002):
        the cost follows the matches, not the length of the event history."""
        return self.ledger.ids_with_prefix(table, column, prefix)

    def _release_stale(self) -> None:
        """A process that died after reserve() left its reservation open. This run's own open reservations are released before anything else is
        reserved. The attempt's work is unknown, so its whole reservation is charged as spent (same event id; the next attempt gets a new id)."""
        for rid in self._ids("reservations", "rid", f"{self.run_id}:step"):
            held = self.ledger.db.execute("SELECT tokens FROM reservations WHERE rid=?", (rid,)).fetchone()[0]
            self.ledger.record(reservation_id=rid, event_id=rid, stage=self.block["stage"], source=self.block["source"], language=self.block["language"],
                               attempt=int(rid.rsplit(":a", 1)[1]), loaded=held, processed=held, padding=0, supervised_targets=0)
            if not self._last_ckpt:   # V5-PK-009: a crash before the first checkpoint: the stale attempt leaves the lineage the retry will start
                self.ledger.rollback(None)

    def _attempt(self, step: int) -> int:
        prefix = f"{self.run_id}:step{step}:a"
        return len(self._ids("events", "event_id", prefix)) + len(self._ids("reservations", "rid", prefix)) + len(self._ids("canceled", "rid", prefix))   # V10-PK-002: a canceled attempt id is retired

    def reserve(self, step: int, tokens: int, repeats: int = 1) -> str:
        """Hold `tokens` x `repeats` before the step is dispatched (`tokens` is one pass; `repeats` the optimizer passes, ppo_epochs in RL);
        raises ExposureRefused when the cap would be passed (nothing is held then)."""
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"repeats must be a whole number >= 1, not {repeats!r}")
        if self._open is not None:
            raise RuntimeError("a step is already in flight: record() or fail() it first")
        rid = f"{self.run_id}:step{step}:a{self._attempt(step)}"
        self._authority_check()     # V8-PK-001: a stale incarnation (older snapshot, older copy) is refused before it can hold anything
        seq = self._authority_hold(rid, tokens * repeats)    # V9-PK-001: the dispatch is a durable hold in the campaign authority BEFORE any local work
        try:
            self.ledger.reserve(rid, self.block["stage"], tokens * repeats, auth_seq=seq)
        except BaseException:
            self._authority_release(rid, seq)
            raise
        self._open = (rid, rid, tokens * repeats)
        self._authority_note()
        return rid

    def _spent_reserved(self):
        """The two maintained counters, through the cheap summary (V10-PF-001). This runs on every paid update, so it must not scan the event history:
        totals() sums every committed event and builds the dimension reports, which belong to reports and recovery, not to this path."""
        t = self.ledger.summary()
        return int(t["processed"]), int(t["reserved"])

    def _authority_check(self) -> None:
        if self._auth is not None:
            try:
                self._auth.check_resume(self.ledger.ledger_id, self._spent_reserved()[0])
            except self._auth_mod.AuthorityRefused as e:
                raise _ledger_module().ExposureRefused(str(e)) from e

    def _authority_hold(self, rid: str, tokens: int):
        """The dispatch's permission (V10-PK-001). Only a NEW hold lets the caller run an update. A request the owner already made, a hold that is open in another
        process and a hold that is already settled are all answers to the same question: this call is not permission to execute. The error says which."""
        if self._auth is None:
            return None
        try:
            d = self._auth.dispatch(self.ledger.ledger_id, self.ledger.incarnation, rid, self.block["stage"], tokens, self.ledger.auth_seq, generation=self._generation)
        except self._auth_mod.AuthorityRefused as e:
            raise _ledger_module().ExposureRefused(str(e)) from e
        if d.outcome != self._auth_mod.NEW:
            what = {self._auth_mod.ACKNOWLEDGED: "was already requested by this owner: that is an acknowledgement, not a new permission to run",
                    self._auth_mod.IN_FLIGHT_ELSEWHERE: "is open in another process: that process runs it",
                    self._auth_mod.SETTLED: "is already settled: there is nothing left to run"}[d.outcome]
            err = _ledger_module().ExposureRefused(f"dispatch {rid} {what}")
            err.outcome = d.outcome
            raise err
        return d.seq

    def _authority_release(self, rid: str, seq=None) -> None:
        """The local reservation was refused after the authority already numbered the dispatch (V10-PK-002): nothing ran. First the ledger records, durably and in
        one transaction, that this attempt was canceled (its id is retired and its dispatch number catches up with the authority's); then the authority closes the
        hold with no spend. A kill between the two leaves an open hold that the next open recognizes by the ledger's cancellation and closes without a charge; a kill
        before the first leaves a hold with no trace, which the next open charges whole like any unresolved dispatch. If either step cannot be made, the open hold is
        left for that recovery and the original refusal is the error the caller sees."""
        if self._auth is None:
            return
        try:
            self.ledger.cancel(rid, self.block["stage"], seq)
            self._auth.cancel(self.ledger.ledger_id, self.ledger.incarnation, rid)
        except Exception as exc:  # noqa: BLE001
            self.release_error = exc      # kept for the caller to look at; it never replaces the refusal that is propagating

    def _authority_settle(self, rid: str, burned: bool = False) -> None:
        """After the local record committed: close the dispatch's hold (idempotent). A crash before this leaves the hold open for the next open to settle."""
        if self._auth is not None:
            try:
                spent, reserved = self._spent_reserved()
                self._auth.settle(self.ledger.ledger_id, self.ledger.incarnation, rid, spent, reserved, burned)
            except self._auth_mod.AuthorityRefused as e:
                raise _ledger_module().ExposureRefused(str(e)) from e

    def _claim_and_recover(self) -> None:
        """Paid launch, at open: take the one ownership of this ledger and resolve every unresolved dispatch. A hold whose work is on the ledger is settled
        from it; a hold the ledger has no trace of (the process died after the authority held it) is charged whole, never refunded."""
        a, lid = self._auth, self.ledger.ledger_id
        try:
            a.claim(lid, self.ledger.incarnation, self.ledger.auth_seq)
        except self._auth_mod.AuthorityRefused as e:
            raise _ledger_module().ExposureRefused(str(e)) from e
        self._generation = a.generations.get(lid)
        for h in a.open_holds(lid):
            try:
                self._auth_mod.recover_hold(a, self.ledger, h, self.block["source"], self.block["language"])
            except self._auth_mod.AuthorityRefused as e:
                raise _ledger_module().ExposureRefused(str(e)) from e
        self.ledger.set_auth_seq(max(a.owner_seq(lid), self.ledger.auth_seq))

    def _authority_note(self) -> None:
        if self._auth is not None:
            try:
                self._auth.note(self.ledger.ledger_id, *self._spent_reserved())
            except self._auth_mod.AuthorityRefused as e:
                raise _ledger_module().ExposureRefused(str(e)) from e

    def record(self, processed: int, padding: int = 0, supervised: int = 0, repeats: int = 1) -> None:
        """`processed` is what ONE pass of the update really trained on (groups dropped by the policy are not counted); `repeats` is the number of passes
        it made (ppo_epochs); `supervised` is the target part of one pass. The ledger gets the product."""
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"repeats must be a whole number >= 1, not {repeats!r}")
        rid, eid, _ = self._open
        processed, supervised = int(processed) * repeats, int(supervised) * repeats
        self.ledger.record(reservation_id=rid, event_id=eid, stage=self.block["stage"], source=self.block["source"], language=self.block["language"],
                           attempt=int(eid.rsplit(":a", 1)[1]), loaded=processed + int(padding), processed=processed, padding=int(padding),
                           supervised_targets=supervised)
        self._open = None
        self._authority_settle(rid)       # V9-PK-001: the hold closes after the local record; a crash before this leaves it open and the next open settles it

    def fail_quietly(self, original: BaseException) -> None:
        """fail() for use while `original` is propagating: if the ledger itself fails here, that error is attached to `original` (attribute
        exposure_fail_error and a note) and never replaces it."""
        try:
            self.fail()
        except Exception as exc:  # noqa: BLE001
            original.exposure_fail_error = exc
            if hasattr(original, "add_note"):
                original.add_note(f"the exposure ledger's fail() also failed: {exc!r}")

    def fail(self, charged: int | None = None) -> None:
        """A step failed: free the in-flight hold and roll the ledger back to the last checkpoint: attempts since then leave the accepted lineage but
        stay spent. The work that ran is unknown, so the whole reservation is charged unless the caller states a smaller `charged` (0 only when no
        optimizer pass ran)."""
        if self._open is not None:
            rid, eid, held = self._open
            n = held if charged is None else min(int(charged), held)
            self.ledger.record(reservation_id=rid, event_id=eid, stage=self.block["stage"], source=self.block["source"], language=self.block["language"],
                               attempt=int(eid.rsplit(":a", 1)[1]), loaded=n, processed=n, padding=0, supervised_targets=0)
            self._open = None
            self._authority_settle(rid)
        self._authority_note()
        self._prepared = []   # a save that was requested but is not confirmed never becomes the parent (V8-PK-003)
        self.ledger.rollback(self._last_ckpt or None)   # V5-PK-009: with no checkpoint yet, the origin: the failed attempt never joins the retry's accepted lineage

    # -- with the trainer's state ----------------------------------------------------------------------------------
    def checkpoint(self, tag: str) -> bool:
        """PREPARE the ledger checkpoint of a save that is being requested. The accepted frontier does not become durable here: the last confirmed
        model's checkpoint stays the parent that a failure rolls back to until confirm() says the model commit happened (V8-PK-003)."""
        ck = f"{self.run_id}:{tag}.a{len(self._ids('checkpoints', 'ckpt', f'{self.run_id}:{tag}.a'))}"   # unique per attempt, counted from the ledger
        made = self.ledger.checkpoint(ck, self._prepared[-1] if self._prepared else self._last_ckpt)       # a second save in flight chains on the first
        self._prepared.append(ck)
        return made

    def confirm(self, ck: str | None = None) -> None:
        """The model commit of the prepared checkpoint `ck` (default: the newest) is confirmed: it, and every earlier prepared one, becomes the durable
        parent and the accepted frontier. Called from the confirmed-commit callback or by reconciliation, never merely because a save was requested."""
        if not self._prepared:
            raise RuntimeError("confirm() without a prepared checkpoint: no save was requested since the last confirmation")
        ck = ck or self._prepared[-1]
        if ck not in self._prepared:
            raise RuntimeError(f"confirm({ck!r}): not a prepared checkpoint of this run {self._prepared}")
        self._prepared = self._prepared[self._prepared.index(ck) + 1:]
        self._last_ckpt = ck               # bookkeeping only (Team 5 review of #1767): work recorded after the save is NOT abandoned here. A reconciliation confirms a save at the START of the
        # next save, when the steps since it are already recorded: rolling back to ck would drop them from the lineage. A failure, not a confirmation, rolls back (abandon, fail).

    def abandon(self) -> None:
        """Every save in flight failed (returned false, threw, or its commit later failed): none becomes the parent, the accepted frontier returns to
        the last confirmed one, and the attempts stay spent."""
        self._prepared = []
        self.ledger.rollback(self._last_ckpt or None)

    def durable_parent(self) -> str | None:
        return self._last_ckpt

    def prepared(self) -> list:
        return list(self._prepared)

    def state(self) -> dict:
        """Goes into the trainer's saved state next to the model: this state's ledger checkpoint, its parent, and the ledger and campaign it belongs to."""
        out = {"checkpoint": self._prepared[-1] if self._prepared else self._last_ckpt, "parent": self._last_ckpt, "ledger_id": self.ledger.ledger_id,
               "identity": self.identity(), "authority": {"ledger_id": self.ledger.ledger_id, "cap": self.block["cap"], "verified": self._auth is not None}}
        if self._foreign_parent:
            out["foreign_parent"] = dict(self._foreign_parent)
        return out

    def restore(self, state: dict | None) -> None:
        """A state was loaded: move the ledger's accepted lineage to the checkpoint that state belongs to. Spent never goes down. A state of another
        ledger or of another campaign identity is refused: a foreign checkpoint id is never restored into this store."""
        state = state or {}
        if state.get("ledger_id") not in (None, self.ledger.ledger_id):
            raise _ledger_module().ExposureRefused(f"the state belongs to ledger {state.get('ledger_id')}, not this one ({self.ledger.ledger_id}): carry it as an explicit "
                                                   "foreign parent (accept_foreign_parent), never restore its checkpoint id here")
        if state.get("identity") not in (None, self.identity()):
            raise _ledger_module().ExposureRefused("the state's campaign identity differs from this run's budget declaration (identity)")
        ck = state.get("checkpoint") or None
        # V6-PK-007: the accepted lineage always follows the model that is actually loaded. With no checkpoint in the state (or no state: a fresh start
        # after a hard stop) that model is the ORIGIN, so work that was completed but never saved leaves the lineage. Spent never goes down.
        self.ledger.rollback(ck)
        self._last_ckpt, self._prepared = ck, []
        if state.get("foreign_parent"):
            self._foreign_parent = dict(state["foreign_parent"])

    def accept_foreign_parent(self, state: dict) -> None:
        """Compose cross-ledger ancestry explicitly: the dense or previous-stage ledger's reference is carried in this run's states as data. Nothing is
        written into this ledger and the foreign checkpoint id is never restored here."""
        self.require_parent(state, foreign_ok=True)
        self._foreign_parent = {"ledger_id": state["ledger_id"], "checkpoint": state["checkpoint"], "identity": state["identity"]}

    def require_parent(self, state: dict | None, foreign_ok: bool = False) -> None:
        """A paid initializer must supply a verifiable exposure parent: the ledger it came from, the checkpoint and the campaign identity. This
        ledger's own state is verifiable; another ledger's only when carried explicitly (`foreign_ok`)."""
        ref = _ledger_module().ExposureRefused
        if not state or not all(state.get(k) for k in ("checkpoint", "ledger_id", "identity")):
            raise ref("the initializer has no verifiable exposure parent (checkpoint, ledger_id and identity are required): refused rather than started from an unknown ancestry")
        if state["ledger_id"] != self.ledger.ledger_id and not foreign_ok:
            raise ref(f"the initializer's parent is on a foreign ledger {state['ledger_id']}: compose it explicitly with accept_foreign_parent")

    def identity(self) -> dict:
        return identity_of(self.block)

    def totals(self) -> dict:
        return self.ledger.totals()

    def summary(self) -> dict:
        """Cheap per step: a few indexed reads, no scan of the event history."""
        t = self.ledger.summary()
        return {"spent": t["processed"], "reserved": t["reserved"], "accepted_lineage": t["accepted_lineage"], "cap": t["cap"], "events": t["events"]}
