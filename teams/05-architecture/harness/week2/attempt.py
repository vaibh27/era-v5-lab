"""Attempt identity for monitoring; restored history keeps its original owners."""
from uuid import uuid4

import torch.distributed as dist


def attempt_record(rows, start_step, reason, saved_attempt=None, *, stage_initializer=False):
    """Describe this invocation without relabeling any restored metrics.

    Prefer the last row's producer, not the checkpoint writer (a restore can
    save without training). With no rows, checkpoint metadata preserves step-zero
    lineage. Legacy rows without IDs deliberately leave the parent unknown.
    """
    distributed = dist.is_available() and dist.is_initialized()
    ids = [uuid4().hex if not distributed or dist.get_rank() == 0 else None]
    if distributed:
        dist.broadcast_object_list(ids, src=0)
    source = rows[-1] if rows else (saved_attempt or {})
    parent = source.get("attempt_id") if rows else source.get("id")
    if not isinstance(parent, str) or not parent:
        parent = None
    record = {"id": ids[0], "parent_id": parent, "start_step": start_step}
    # Initializers start a new stage. Keep attribution, but do not invent its
    # reason or mislabel it as a continuation of the previous stage.
    if not stage_initializer:
        record["reason"] = reason
    return record
