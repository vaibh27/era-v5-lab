"""Durable pilot ledger (V2-PK-006): one ceiling per PILOT dataset, shared by every queue build and worker.

A JSON file under an exclusive file lock. It holds, per dataset:
  reserved  {file key: bytes}   a file is reserved once, keyed by revision, path and sha256; asking again is a no-op
                                (idempotent), so repeated or concurrent queue builds never double-reserve content
  attempts  {file key: n}       every tried part adds one here; a retry is cost, never new supply
  tokens    {part id: n}        kept native tokens of finished parts, charged once per part, after encoding
  stopped   {part, tokens, ...}  set by the FIRST cap rejection of the dataset (V4-PK-002): no further part of it is downloaded or
                                encoded until `clear_stop` is called on purpose (an explicit smaller remaining slice)
Byte reservations stop at the dataset's byte ceiling; token charges stop at its token ceiling. Promotion of a pilot is an
explicit edit of the registry ceilings, never a side effect.
"""
import contextlib
import fcntl
import json
import os
from pathlib import Path


class PilotExhausted(ValueError):
    pass


class PilotNamespaceMismatch(ValueError):
    """The ledger file is not the one the admission manifest names (V3-PK-004): another file would grant a fresh allowance."""


class PilotChargeConflict(ValueError):
    """A part id is charged again with another identity or another token count (V3-PK-004)."""


@contextlib.contextmanager
def _locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        yield data
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        os.close(fd)


def file_key(row):
    return f"{row['revision']}:{row['path']}:{row['sha256']}"


def ledger_id(path):
    """The ledger's own id, made once with the file and stable after that. The admission manifest records it; a worker bound to another
    file is refused (bind)."""
    with _locked(path) as data:
        if "__ledger_id__" not in data:
            data["__ledger_id__"] = os.urandom(16).hex()
        return data["__ledger_id__"]


def bind(path, expected_id):
    got = ledger_id(path)
    if got != expected_id:
        raise PilotNamespaceMismatch(f"pilot ledger {path} has id {got[:12]}, the admission manifest names {str(expected_id)[:12]}: "
                                     "a second ledger would give a second allowance; point --pilot-ledger at the ledger the queue was built with")
    return got


def _ds(data, dataset):
    return data.setdefault(dataset, {"reserved": {}, "attempts": {}, "tokens": {}})


def reserve(path, dataset, ceiling_bytes, rows):
    """Reserve `rows` (in list order) against the dataset's byte ceiling. Returns the rows that are reserved (new or
    already so). The cut is a prefix: nothing after the first row that does not fit."""
    kept = []
    with _locked(path) as data:
        d = _ds(data, dataset)
        used = sum(d["reserved"].values())
        for r in rows:
            k, n = file_key(r), int(r["bytes"])
            if k in d["reserved"]:
                kept.append(r)
                continue
            if used + n > ceiling_bytes:
                break
            d["reserved"][k] = n
            used += n
            kept.append(r)
    return kept


def attempt(path, dataset, key):
    with _locked(path) as data:
        d = _ds(data, dataset)
        d["attempts"][key] = d["attempts"].get(key, 0) + 1
        return d["attempts"][key]


def _tok(v):
    return int(v["tokens"]) if isinstance(v, dict) else int(v)   # an entry of an older ledger is a bare count


def charged_total(path, dataset):
    with _locked(path) as data:
        return sum(_tok(v) for v in _ds(data, dataset)["tokens"].values())


def exhausted(path, dataset, ceiling_tokens):
    """True when the dataset's kept native tokens already reach its token ceiling, or a part was already refused for the ceiling
    (V4-PK-002: the stop is persisted): no further part may start (V3-PK-004)."""
    if ceiling_tokens is None:
        return False
    with _locked(path) as data:
        d = _ds(data, dataset)
        return bool(d.get("stopped")) or sum(_tok(v) for v in d["tokens"].values()) >= int(ceiling_tokens)


def owns_charge(path, dataset, part):
    """V5-PK-001: True when this exact part id already holds a charge, so it may finish publication at the cap without a second charge.
    A new part, or the same part with another identity or count, is still stopped (charge_tokens raises PilotChargeConflict for it)."""
    with _locked(path) as data:
        return part in _ds(data, dataset)["tokens"]


def stop_reason(path, dataset):
    """The record of the first cap rejection, or None."""
    with _locked(path) as data:
        return _ds(data, dataset).get("stopped")


def clear_stop(path, dataset):
    """Explicitly reopen dispatch after a cap rejection (the caller has chosen a smaller remaining slice). Never called by the worker."""
    with _locked(path) as data:
        _ds(data, dataset).pop("stopped", None)


def charge_tokens(path, dataset, part, tokens, ceiling_tokens, identity=None):
    """Charge a finished part's kept native tokens once, keyed by the part id AND its identity (source files, cleaner, codec pins).
    The same identity with the same count is a no-op; the same part with another identity or count raises PilotChargeConflict (it is never
    silently reused or undercounted). Refuses (PilotExhausted) when the dataset total would pass the token ceiling."""
    with _locked(path) as data:
        d = _ds(data, dataset)
        if part in d["tokens"]:
            old = d["tokens"][part]
            old_tokens, old_id = _tok(old), (old.get("identity") if isinstance(old, dict) else None)
            if old_id is None and old_tokens == int(tokens):    # an entry of an older ledger has a count and no identity: adopt the identity
                d["tokens"][part] = {"tokens": old_tokens, "identity": identity}
                return sum(_tok(v) for v in d["tokens"].values())
            if old_id == identity and old_tokens == int(tokens):
                return sum(_tok(v) for v in d["tokens"].values())
            raise PilotChargeConflict(f"pilot {dataset}: part {part} was charged {old_tokens:,} tokens under identity {str(old_id)[:12]}; "
                                      f"it is now {int(tokens):,} under {str(identity)[:12]}. A changed source, cleaner or codec is a new part id or an explicit promotion")
        total = sum(_tok(v) for v in d["tokens"].values()) + int(tokens)
        if ceiling_tokens is not None and total > ceiling_tokens:
            # V4-PK-002: the rejection is written down BEFORE it is raised (an exception inside the lock would skip the write), so every
            # worker sees the stop and no later part is downloaded or encoded. The rejected tokens are never charged as supply.
            d.setdefault("stopped", {"part": part, "tokens": int(tokens), "charged": total - int(tokens), "ceiling": int(ceiling_tokens)})
            refused = (f"pilot {dataset}: part {part} has {int(tokens):,} tokens; {total - int(tokens):,} are already charged "
                       f"and the token ceiling is {ceiling_tokens:,}; dispatch of this dataset is stopped (clear_stop reopens it)")
        else:
            d["tokens"][part] = {"tokens": int(tokens), "identity": identity}
            return total
    raise PilotExhausted(refused)
