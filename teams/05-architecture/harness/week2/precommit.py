"""G5 initialization through G7's existing public checkpoint interfaces."""


def claim_for_start(checkpointer):
    """Refuse committed runs before claiming; recheck after claiming for races.

    The launcher/caller must first establish that the previous attempt stopped.
    Existing candidates are refused without changing ownership. A checkpoint
    racing with the claim is detected by the second check after ownership changes.
    In a process group, rank 0 classifies both candidate checks and broadcasts
    decisions/errors. Only Gloo groups are supported; other backends fail before
    store access or collectives. Every rank still calls G7's collective claim().
    Committed restore and ordinary startup without --checkpoint-at-start do not
    use this path. No private fields or pointer schema extensions are needed.
    """
    import torch.distributed as dist
    from ckpt.ckpt import CheckpointError

    def refuse_candidates():
        # Only rank 0 reads the store. Broadcast errors as data before any rank
        # enters claim() or returns to the trainer's step-zero collectives.
        distributed = dist.is_available() and dist.is_initialized()
        if not distributed:
            if checkpointer.candidates():
                raise CheckpointError(refuse)
            return
        outcome = [None]
        if dist.get_rank() == 0:
            try:
                if checkpointer.candidates():
                    outcome[0] = refuse
            except CheckpointError as error:
                outcome[0] = str(error)
            except Exception as error:
                outcome[0] = f"Cannot claim or classify initialization state: {error}"
        dist.broadcast_object_list(outcome, src=0)
        if outcome[0] is not None:
            raise CheckpointError(outcome[0])

    refuse = "Committed checkpoints exist; use --resume-committed"
    try:
        if dist.is_available() and dist.is_initialized():
            backend = dist.get_backend()
            if backend != "gloo":
                raise CheckpointError(
                    f"D3 distributed startup supports only Gloo; backend {backend!r} is not supported"
                )
        refuse_candidates()
        epoch = checkpointer.claim()
        refuse_candidates()
    except CheckpointError:
        raise
    except Exception as error:
        raise CheckpointError(f"Cannot claim or classify initialization state: {error}") from error
    return epoch
