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
KEYS = {"ledger_path", "cap", "contract", "stage", "source", "language", "stage_caps", "adopt_legacy_budget"}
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
    """V6-PK-004: a paid launch spends from the ONE versioned campaign contract (registry/campaign_contract_v1.json): its contract id and its total cap. The
    debug profile (no paid flag) keeps its own small caps."""
    import json
    c = json.loads((TEAM.parent / "02-data-b" / "registry" / "campaign_contract_v1.json").read_text(encoding="utf-8"))
    ref = _ledger_module().ExposureRefused
    if block["contract"] != c["contract"]:
        raise ref(f"a paid launch must use the campaign contract {c['contract']!r}, not {block['contract']!r}")
    if block["cap"] != c["total_cap"]:
        raise ref(f"a paid launch must use the campaign total cap {c['total_cap']:,}, not {block['cap']:,}: one budget for every stage")
    over = {k: v for k, v in (block.get("stage_caps") or {}).items() if v > c["total_cap"]}
    if over:
        raise ref(f"stage cap(s) above the campaign total: {over}")


def from_config(block, run_id: str, paid_launch=None):
    """None when the block is absent or empty (the budget is off), EXCEPT for a paid launch: then a missing budget is refused (V5-PK-004), so
    no paid trainer can spend outside the one campaign contract."""
    if not block:
        if paid_launch_requested(paid_launch):
            raise _ledger_module().ExposureRefused("a paid launch needs the campaign exposure budget (--exposure-budget / train.exposure_budget with ledger_path, cap, contract, "
                                  "stage, source, language): without it this run would spend outside the 10T campaign contract")
        return None
    blk = _check(dict(block))
    if paid_launch_requested(paid_launch):
        _check_campaign_contract(blk)
    return ExposureGuard(blk, run_id)


class ExposureGuard:
    def __init__(self, block: dict, run_id: str):
        self.block, self.run_id = block, run_id
        self.ledger = _ledger_module().ExposureLedger(block["ledger_path"], block["cap"], block.get("stage_caps"), block["contract"],
                                                                 adopt_legacy_budget=bool(block.get("adopt_legacy_budget", False)))   # V6-PK-006: a deliberate migration only
        self._open = None            # (reservation id, event id, reserved tokens) of the step in flight
        self._last_ckpt = None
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
        return len(self._ids("events", "event_id", prefix)) + len(self._ids("reservations", "rid", prefix))

    def reserve(self, step: int, tokens: int, repeats: int = 1) -> str:
        """Hold `tokens` x `repeats` before the step is dispatched (`tokens` is one pass; `repeats` the optimizer passes, ppo_epochs in RL);
        raises ExposureRefused when the cap would be passed (nothing is held then)."""
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"repeats must be a whole number >= 1, not {repeats!r}")
        if self._open is not None:
            raise RuntimeError("a step is already in flight: record() or fail() it first")
        rid = f"{self.run_id}:step{step}:a{self._attempt(step)}"
        self.ledger.reserve(rid, self.block["stage"], tokens * repeats)
        self._open = (rid, rid, tokens * repeats)
        return rid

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
        self.ledger.rollback(self._last_ckpt or None)   # V5-PK-009: with no checkpoint yet, the origin: the failed attempt never joins the retry's accepted lineage

    # -- with the trainer's state ----------------------------------------------------------------------------------
    def checkpoint(self, tag: str) -> bool:
        ck = f"{self.run_id}:{tag}.a{len(self._ids('checkpoints', 'ckpt', f'{self.run_id}:{tag}.a'))}"   # unique per attempt, counted from the ledger
        made = self.ledger.checkpoint(ck, self._last_ckpt)
        self._last_ckpt = ck
        return made

    def state(self) -> dict:
        """Goes into the trainer's saved state next to the model: which ledger checkpoint this state belongs to."""
        return {"checkpoint": self._last_ckpt}

    def restore(self, state: dict | None) -> None:
        """A state was loaded: move the ledger's accepted lineage to the checkpoint that state belongs to. Spent never goes down."""
        ck = (state or {}).get("checkpoint") or None
        # V6-PK-007: the accepted lineage always follows the model that is actually loaded. With no checkpoint in the state (or no state: a fresh start
        # after a hard stop) that model is the ORIGIN, so work that was completed but never saved leaves the lineage. Spent never goes down.
        self.ledger.rollback(ck)
        self._last_ckpt = ck

    def identity(self) -> dict:
        return identity_of(self.block)

    def totals(self) -> dict:
        return self.ledger.totals()

    def summary(self) -> dict:
        """Cheap per step: a few indexed reads, no scan of the event history."""
        t = self.ledger.summary()
        return {"spent": t["processed"], "reserved": t["reserved"], "accepted_lineage": t["accepted_lineage"], "cap": t["cap"], "events": t["events"]}
