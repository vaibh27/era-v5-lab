"""Eligibility gate for trajectories before an update (audit PT-019; used when replayed or asynchronous consumption is enabled
together with its own contract, see capability_gate.py). Identity is the ATTEMPT, never the token content: two independent samples
may legitimately return identical ids and both stay in their group; only a second delivery of the same attempt is refused."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Trajectory:
    attempt_id: str          # unique per sampled attempt; a redelivery carries the same id
    group_id: str
    policy_version: int      # update count of the policy that sampled it
    uses: int = 0            # updates that already consumed it


def gate_trajectories(trajs, current_version: int, max_lag: int = 1, max_uses: int = 1, single_version: bool = False):
    """(kept, rejected); rejected = [(attempt_id, reason)] with reason future, stale, duplicate_attempt, reused or mixed_version.
    Validity (future/stale/duplicate/reused) is decided first; with single_version the newest version among the VALID records is the
    snapshot and valid records of an older version are rejected, so an invalid future record cannot invalidate eligible ones."""
    valid, rejected, seen = [], [], set()
    for t in trajs:
        if t.policy_version > current_version:
            rejected.append((t.attempt_id, "future"))
        elif current_version - t.policy_version > max_lag:
            rejected.append((t.attempt_id, "stale"))
        elif t.attempt_id in seen:
            rejected.append((t.attempt_id, "duplicate_attempt"))
        elif t.uses >= max_uses:
            rejected.append((t.attempt_id, "reused"))
        else:
            seen.add(t.attempt_id)
            valid.append(t)
    if single_version and valid:
        newest = max(t.policy_version for t in valid)
        rejected += [(t.attempt_id, "mixed_version") for t in valid if t.policy_version != newest]
        valid = [t for t in valid if t.policy_version == newest]
    return valid, rejected
