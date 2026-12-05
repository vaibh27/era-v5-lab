"""Standalone multi-GPU NCCL test. Needs only torch (no v5 code).

Run inside the image, one process per GPU:
    torchrun --standalone --nproc_per_node=<num_gpus> nccl_test.py

Checks all_reduce, broadcast, all_gather and reduce_scatter against known answers, then
times a large all_reduce (informational). Exit code 0 = all checks passed on every rank,
1 = at least one check failed (rank 0 prints which).
"""
import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

BENCH_MB = int(os.environ.get("NCCL_TEST_BENCH_MB", "256"))
BENCH_ITERS = int(os.environ.get("NCCL_TEST_BENCH_ITERS", "5"))


def check(name, ok, bad):
    if not ok:
        bad.append(name)


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: no CUDA device visible", flush=True)
        return 1
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=dev)
    bad = []

    if rank == 0:
        print(f"world_size={world} torch={torch.__version__} nccl={'.'.join(map(str, torch.cuda.nccl.version()))} "
              f"gpu={torch.cuda.get_device_name(local)} sm_{'%d%d' % torch.cuda.get_device_capability(local)}", flush=True)
        if world < 2:
            print("WARNING: world_size < 2, this is not a multi-GPU test", flush=True)

    # all_reduce: sum of (rank + 1) over all ranks = world * (world + 1) / 2
    x = torch.full((1024,), float(rank + 1), device=dev)
    dist.all_reduce(x)
    check("all_reduce", bool((x == world * (world + 1) / 2).all()), bad)

    # broadcast: every rank receives rank 0's tensor
    b = torch.arange(1024, device=dev, dtype=torch.float32) if rank == 0 else torch.zeros(1024, device=dev)
    dist.broadcast(b, src=0)
    check("broadcast", bool((b == torch.arange(1024, device=dev, dtype=torch.float32)).all()), bad)

    # all_gather: slot r holds rank r's value
    g = [torch.empty(16, device=dev) for _ in range(world)]
    dist.all_gather(g, torch.full((16,), float(rank), device=dev))
    check("all_gather", all(bool((g[r] == r).all()) for r in range(world)), bad)

    # reduce_scatter: every rank holds 1.0 in each of `world` chunks, so each output chunk is `world`
    rs_in = torch.ones(world * 16, device=dev)
    rs_out = torch.empty(16, device=dev)
    dist.reduce_scatter_tensor(rs_out, rs_in)
    check("reduce_scatter", bool((rs_out == world).all()), bad)

    torch.cuda.synchronize()

    # Informational: all_reduce bus bandwidth. Not a pass/fail check.
    n = BENCH_MB * 1024 * 1024 // 4
    big = torch.ones(n, device=dev)
    for _ in range(2):
        dist.all_reduce(big)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.time()
    for _ in range(BENCH_ITERS):
        dist.all_reduce(big)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / BENCH_ITERS
    busbw = 2 * (world - 1) / world * (n * 4) / dt / 1e9
    del big

    # Every rank exits with the same code: take the max failure count across ranks.
    fails = torch.tensor([len(bad)], device=dev)
    dist.all_reduce(fails, op=dist.ReduceOp.MAX)
    if bad:
        print(f"rank {rank} FAILED: {', '.join(bad)}", flush=True)
    dist.barrier()
    if rank == 0:
        status = "FAIL" if fails.item() else "ok"
        print(f"NCCL TEST {status}: world={world} all_reduce {BENCH_MB} MB {dt * 1000:.1f} ms, bus bandwidth {busbw:.1f} GB/s", flush=True)
    dist.destroy_process_group()
    return 1 if fails.item() else 0


if __name__ == "__main__":
    sys.exit(main())
