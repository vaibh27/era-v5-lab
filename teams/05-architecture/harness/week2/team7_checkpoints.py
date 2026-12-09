"""Adapt the single-process G5 trainer to Team 7's checkpoint contract."""

import hashlib
import os
from pathlib import Path
import tempfile

import torch


def restored_rollback_events(events, info, *, explicit=False):
    """Keep rollback exclusion when a restore selects pre-rollback history.

    The public restore result must carry the active G7 rollback record on resume
    and fallback. A fallback's step/tokens describe the fallback checkpoint, not
    the rollback decision; never substitute them for the record's source facts.
    """
    events = list(events)
    if explicit:
        events.append({
            "from_path": info["from_path"], "step": info["step"], "tokens": info["tokens"],
            "branch": info["branch"], "replay_guaranteed": False,
        })
        return events
    record = info.get("rollback")
    if record is None:
        # This prefix is a reason to hold, never evidence from which to invent
        # provenance. Existing committed event histories still restore normally.
        branch = info.get("branch", "")
        known = any(
            isinstance(event.get("branch"), str) and event["branch"]
            and (branch == event["branch"] or branch.startswith(event["branch"] + "-resharded-w"))
            for event in events
        )
        if branch.startswith("rollback-") and not known:
            raise ValueError("Rollback recovery requires the active rollback record in G7's public restore result")
        return events
    if (not isinstance(record, dict)
            or not isinstance(record.get("source_path"), str) or not record["source_path"]
            or not isinstance(record.get("branch"), str) or not record["branch"]
            or type(record.get("from_step")) is not int or record["from_step"] < 0):
        raise ValueError("G7 restore returned an invalid active rollback record")
    if not any(event.get("branch") == record["branch"] for event in events):
        events.append({
            "from_path": record["source_path"], "step": record["from_step"],
            "branch": record["branch"], "replay_guaranteed": False,
        })
        # G7's record has no source token count. Leave it absent rather than
        # report the tokens of a different checkpoint selected by fallback.
    return events


class CheckpointProgress:
    def __init__(self, stream, identity, run_id, allow_change=False):
        self.stream = stream
        self.identity = identity
        self.run_id = run_id
        self.history = None
        self.allow_change = allow_change
        self.changed_from = None  # the checkpoint's identity, when a resume crosses a change

    def state_dict(self):
        sampler = self.stream.state_dict()
        if "rng" in sampler:  # BatchStream's generator state; Team 6's mixture loader state is plain JSON
            sampler["rng"] = sampler["rng"].tolist()
        return {
            "identity_sha256": self.identity, "run_id": self.run_id,
            "sampler": sampler, "history": self.history,
        }

    def load_state_dict(self, state):
        if state["identity_sha256"] != self.identity:
            if not self.allow_change:
                raise ValueError("G5 code/config/artifact/data/device/software identity changed")
            self.changed_from = state["identity_sha256"]
        if state.get("run_id") != self.run_id:
            raise ValueError("G5 checkpoint run ID does not match --run-id")
        sampler = dict(state["sampler"])
        if "rng" in sampler:
            sampler["rng"] = torch.tensor(sampler["rng"], dtype=torch.uint8, device="cpu")
        self.stream.load_state_dict(sampler)
        self.history = state["history"]

    def add_skip(self, k):
        """Team 7's Checkpointer calls loader.add_skip(k) on restore when a rollback skips k batches (#1006 review)."""
        if not hasattr(self.stream, "add_skip"):
            # Team 7's CheckpointError, so the trainer's restore catches it and exits 78 rather than with a
            # traceback (Pradeep's note on #1006). The Checkpointer is the only caller, so its module is on the path.
            from ckpt.ckpt import CheckpointError
            raise CheckpointError("skipping batches on restore needs a batch source with add_skip (the mixture loader)")
        self.stream.add_skip(k)

    def next_batch_id(self):
        if hasattr(self.stream, "next_batch_id"):  # Team 6's mixture loader has its own (#1002 contract)
            return self.stream.next_batch_id()
        state = self.stream.state_dict()
        try:
            batch = self.stream.next("cpu")
        finally:
            self.stream.load_state_dict(state)
        digest = hashlib.sha256()
        for tensor in batch:
            digest.update(tensor.numpy().tobytes())
        return {"position": state["offset"], "sha256": digest.hexdigest()}


def write_native_checkpoint(state, path):
    """Publish the compatibility artifact only after its write has finished."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
