"""Two-rank CPU check for the step dropout generator and synchronized masks.

Run with ``torchrun --standalone --nproc_per_node=2`` and set
``T4_REVIEW_REPO`` to the public Team 4 review checkout.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist


def main() -> int:
    """Compare a step mask across two CPU ranks and verify generator-state replay."""
    review_root = os.environ.get("T4_REVIEW_REPO")
    if not review_root:
        raise SystemExit("set T4_REVIEW_REPO to the public Team 4 review checkout")
    sys.path.insert(0, str(Path(review_root).resolve()))
    from v5.model.embedding_head import KASCodec, KASHead

    dist.init_process_group("gloo")
    try:
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if world_size != 2:
            raise RuntimeError(f"expected 2 ranks, got {world_size}")
        rows = torch.tensor([[1], [2], [3], [4]], dtype=torch.uint8)
        lengths = torch.ones(4, dtype=torch.long)
        head = KASHead(rows, lengths, width=4,
                       codec=KASCodec(torch.eye(256)[:, :2], torch.eye(32)),
                       tok_dropout=0.5).train()
        generator = torch.Generator(device="cpu").manual_seed(6404)
        saved_state = generator.get_state()
        head.begin_step(generator)
        local_mask = head._row_mask.clone()

        restored = torch.Generator(device="cpu")
        restored.set_state(saved_state)
        head.end_step()
        head.begin_step(restored)
        if not torch.equal(head._row_mask, local_mask):
            raise AssertionError(f"rank {rank}: restored generator state changed the mask")

        masks = [torch.empty_like(local_mask) for _ in range(world_size)]
        dist.all_gather(masks, local_mask)
        if not torch.equal(masks[0], masks[1]):
            raise AssertionError("the two ranks drew different step masks")
        if rank == 0:
            print("PASS: 2 CPU ranks drew identical step masks; generator-state replay matched")
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
