"""One preference pair as one atomic record (PT-008; contract PREF-01, PREF-02, PREF-05, PREF-06).

A branch is the exact sequence of ids the policy emits after the shared prompt, through the stop id (`<|im_end|>`). A transcript sliced after
the prompt also holds the document tail (newline, `<|endoftext|>`): it is kept as `*_suffix`, as context after the stop, with mask 0, so it is
never scored. The prompt ids are stored once and are never scored. Masks are explicit (one entry per id of prompt + actions + suffix).

Record fields: schema, pair_id, prompt, chosen_actions, chosen_suffix, chosen_mask, rejected_actions, rejected_suffix, rejected_mask,
stop_id, provenance (source, revision, config, split, language, transformation). Persistence is one JSON line per record, written to a
temporary file and renamed, with the sha256 of the file returned so a reader can pin it.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Sequence

SCHEMA = "preference-pair-v1"
PROVENANCE_KEYS = ("source", "revision", "config", "split", "language", "transformation")


class PreferenceRecordError(ValueError):
    pass


def _split_branch(ids: Sequence[int], stop_id: int, which: str) -> tuple[list[int], list[int]]:
    ids = [int(x) for x in ids]
    if stop_id not in ids:
        raise PreferenceRecordError(f"{which} branch has no stop id {stop_id}: it is not a complete policy action sequence")
    cut = ids.index(stop_id) + 1
    actions, suffix = ids[:cut], ids[cut:]
    if len(actions) < 2:
        raise PreferenceRecordError(f"{which} branch has no action before the stop id")
    if stop_id in suffix:
        raise PreferenceRecordError(f"{which} branch holds a second stop id after the first: unexpected post-stop material")
    return actions, suffix


def build_pair(pair_id: str, prompt_ids: Sequence[int], chosen_branch: Sequence[int], rejected_branch: Sequence[int], *,
               stop_id: int, provenance: dict) -> dict:
    """chosen_branch / rejected_branch: the ids after the prompt as sliced from a finished transcript (answer, stop id, then any tail)."""
    missing = [k for k in PROVENANCE_KEYS if not provenance.get(k)]
    if missing:
        raise PreferenceRecordError(f"provenance is missing {missing}")
    if not prompt_ids:
        raise PreferenceRecordError("empty prompt")
    ca, cs = _split_branch(chosen_branch, stop_id, "chosen")
    ra, rs = _split_branch(rejected_branch, stop_id, "rejected")
    if ca == ra:
        raise PreferenceRecordError("chosen and rejected actions are identical: not a pair")
    return {"schema": SCHEMA, "pair_id": str(pair_id), "prompt": [int(x) for x in prompt_ids], "stop_id": int(stop_id),
            "chosen_actions": ca, "chosen_suffix": cs, "chosen_mask": [1] * len(ca) + [0] * len(cs),
            "rejected_actions": ra, "rejected_suffix": rs, "rejected_mask": [1] * len(ra) + [0] * len(rs),
            "provenance": {k: provenance[k] for k in PROVENANCE_KEYS}}


def branch_ids_and_mask(record: dict, which: str) -> tuple[list[int], list[int]]:
    """prompt + actions + suffix and the 0/1 score mask over it (0 on the prompt and on the suffix)."""
    ids = record["prompt"] + record[f"{which}_actions"] + record[f"{which}_suffix"]
    mask = [0] * len(record["prompt"]) + record[f"{which}_mask"]
    return ids, mask


def scored_ids(record: dict, which: str) -> list[int]:
    ids, mask = branch_ids_and_mask(record, which)
    return [i for i, m in zip(ids, mask) if m]


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _int_list(x, what: str, allow_empty: bool = True) -> None:
    if not isinstance(x, list) or not all(_is_int(v) for v in x) or (not allow_empty and not x):
        raise PreferenceRecordError(f"{what} must be a list of integers" + ("" if allow_empty else " (not empty)"))


_REQUIRED = ("schema", "pair_id", "prompt", "stop_id", "chosen_actions", "chosen_suffix", "chosen_mask", "rejected_actions",
             "rejected_suffix", "rejected_mask", "provenance")


def validate(record: dict) -> None:
    """Raises PreferenceRecordError for anything wrong: not an object, a missing key, a field of the wrong type, inconsistent masks."""
    if not isinstance(record, dict):
        raise PreferenceRecordError("a record must be a JSON object")
    missing = [k for k in _REQUIRED if k not in record]
    if missing:
        raise PreferenceRecordError(f"record is missing {missing}")
    if record["schema"] != SCHEMA:
        raise PreferenceRecordError(f"schema {record['schema']!r} is not {SCHEMA}")
    if not isinstance(record["pair_id"], str) or not record["pair_id"]:
        raise PreferenceRecordError("pair_id must be a non-empty string")
    _int_list(record["prompt"], "prompt", allow_empty=False)
    if not _is_int(record["stop_id"]):
        raise PreferenceRecordError("stop_id must be an integer")
    stop = record["stop_id"]
    for which in ("chosen", "rejected"):
        a, s, m = record[f"{which}_actions"], record[f"{which}_suffix"], record[f"{which}_mask"]
        _int_list(a, f"{which}_actions", allow_empty=False)
        _int_list(s, f"{which}_suffix")
        _int_list(m, f"{which}_mask")
        if m != [1] * len(a) + [0] * len(s):
            raise PreferenceRecordError(f"{which}: mask must be 1 on every action and 0 on every suffix id")
        if a[-1] != stop or a.count(stop) != 1:
            raise PreferenceRecordError(f"{which}: actions must end at the one stop id")
        if stop in s:
            raise PreferenceRecordError(f"{which}: a stop id after the stop")
    if record["chosen_actions"] == record["rejected_actions"]:
        raise PreferenceRecordError("chosen and rejected actions are identical")
    prov = record["provenance"]
    if not isinstance(prov, dict) or any(not prov.get(k) for k in PROVENANCE_KEYS):
        raise PreferenceRecordError("provenance must be an object with " + ", ".join(PROVENANCE_KEYS))


def write_records(path, records: Sequence[dict]) -> str:
    """Atomically write one JSON line per record; returns the sha256 of the file. Zero records write an empty file, which reads back as []."""
    path = Path(path)
    seen = set()
    lines = []
    for r in records:
        validate(r)
        if r["pair_id"] in seen:
            raise PreferenceRecordError(f"duplicate pair_id {r['pair_id']!r}")
        seen.add(r["pair_id"])
        lines.append(json.dumps(r, sort_keys=True, separators=(",", ":")))
    data = "".join(line + "\n" for line in lines).encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o600)          # private to the owner: records hold training data
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)                          # the rename itself must survive a crash
        finally:
            os.close(dfd)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return hashlib.sha256(data).hexdigest()


def read_records(path, expect_sha256: str | None = None) -> list[dict]:
    """One validated record per line; an empty file is zero records. A blank line is not JSON and is refused."""
    data = Path(path).read_bytes()
    if expect_sha256 is not None and hashlib.sha256(data).hexdigest() != expect_sha256:
        raise PreferenceRecordError("file sha256 differs from the pinned value")
    out, seen = [], set()
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        try:
            r = json.loads(line)
        except ValueError as exc:
            raise PreferenceRecordError(f"line {n} is not JSON") from exc
        validate(r)
        if r["pair_id"] in seen:
            raise PreferenceRecordError(f"duplicate pair_id {r['pair_id']!r} (line {n})")
        seen.add(r["pair_id"])
        out.append(r)
    return out
