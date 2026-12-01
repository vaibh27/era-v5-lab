"""One data-parallel rank training a small model on Team 6's loader through the G5 adapter (#1119 tests).

Started once per rank with torchrun's variables (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT), as torchrun would:

  python rank_worker.py --config <loader config.yaml> --rows 4 --seq 64 --steps 3 --out <dir> [--resume <state.pt>]

Each step: `mixture_source.rank_stream(...).next()` gives this rank's rows; the loss is summed over its scored targets
and divided by the GLOBAL scored count (all-reduced), the gradients are summed over ranks (gloo all-reduce), then one
SGD step. So W ranks compute what one process computes on the whole batch, up to summation order. The model is small
on purpose (an embedding and a linear layer onto targets mod 257): this checks the data path, not the G5 model.

Writes <out>/rank<r>.json: per step the global loss, this rank's rows and the loader's next_batch_id; rank 0 also
writes <out>/state.pt (the model, the optimizer and the stream's state_dict(): what a G5 checkpoint keeps).
"""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist

TEAM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM / "harness"))
from week2 import mixture_source  # noqa: E402

CLASSES = 257


class Small(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(131_072, 8)
        self.out = torch.nn.Linear(8, CLASSES)

    def forward(self, ids):
        return self.out(self.emb(ids))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", type=int, required=True, help="global rows per batch (run.batch_size)")
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", type=Path)
    a = ap.parse_args(argv)
    rank, world = mixture_source.data_parallel()
    if world > 1:
        dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = Small()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    stream = mixture_source.rank_stream(a.config, a.rows, a.seq, rank, world)
    if a.resume:
        state = torch.load(a.resume, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        stream.load_state_dict(state["stream"])
    steps = []
    for _ in range(a.steps):
        batch_id = stream.next_batch_id()
        x, y, *_ = stream.next("cpu")
        scored = y != -100
        count = scored.sum().double()
        loss_sum = torch.nn.functional.cross_entropy(model(x)[scored].double(), (y[scored] % CLASSES), reduction="sum")
        if world > 1:
            dist.all_reduce(count)
        opt.zero_grad()
        (loss_sum / count).backward()
        total = loss_sum.detach().clone()
        if world > 1:
            dist.all_reduce(total)
            for p in model.parameters():
                dist.all_reduce(p.grad)
        opt.step()
        steps.append({"loss": float(total / count), "rows": x.tolist(), "batch_id": batch_id})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "world": world, "steps": steps}))
    if rank == 0:
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "stream": stream.state_dict()},
                   a.out / "state.pt")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
