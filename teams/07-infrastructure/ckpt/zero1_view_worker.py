"""One training run on the production layout for the first V5 run: ZeRO-1 optimizers (ZeroMuon + ZeroAdamW from
build_optimizers(zero1=True)), DDP, and the checkpoint through LogicalView (zero_save="sharded"). Used by
test_zero1_view.py; runs under torch.distributed.run (gloo, CPU) or alone (world 1).

The checkpoint code under test is the review repository's (v5/ckpt/ckpt.py, v5/dist/ckpt_view.py, v5/optim/*),
found through V5_REVIEW_REPO. Its v5.common.events is not in that repository, so the team's common/events.py
stands in for it (same emit/Timer). Expert parallelism is not tested: v5/dist/ep.py is not in the review repository.
"""
import argparse
import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.join(HERE, "..")
sys.path[:0] = [os.environ["V5_REVIEW_REPO"], os.path.join(TEAM, "support", "simulation")]
spec = importlib.util.spec_from_file_location("v5.common.events", os.path.join(TEAM, "common", "events.py"))
events = importlib.util.module_from_spec(spec)
spec.loader.exec_module(events)
sys.modules["v5.common"] = types.ModuleType("v5.common")
sys.modules["v5.common.events"] = events

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from v5.ckpt.ckpt import Checkpointer, float_bits  # noqa: E402
from v5.dist.ckpt_view import LogicalView  # noqa: E402
from v5.optim.groups import build_groups  # noqa: E402
from v5.optim.optim import build_optimizers  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402

SEED = 1234
OPT = {"muon_lr": 0.02, "adamw_lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1, "muon_wd": 0.0,
       "muon_impl": "eager"}


def main():
    # every flag starts --ckpt-: torch.distributed.run (2.9) rejects a script flag that abbreviates one of its own (--local)
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--ckpt-run-id", required=True)
    ap.add_argument("--ckpt-local", required=True)
    ap.add_argument("--ckpt-remote", required=True)
    ap.add_argument("--ckpt-steps", type=int, required=True)
    ap.add_argument("--ckpt-save-at", type=int, nargs="*", default=[])
    ap.add_argument("--ckpt-resume", action="store_true")
    ap.add_argument("--ckpt-out", required=True, help="JSON: per-step global mean loss bits, restore info")
    a = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    backend = os.environ.get("V5_ZERO1_BACKEND", "gloo")   # "nccl": one GPU per rank (the GPU run)
    dev = torch.device("cpu")
    if backend == "nccl":
        dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(dev)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # bit-equal resume needs deterministic cuBLAS
        torch.use_deterministic_algorithms(True, warn_only=True)
    if world > 1:
        dist.init_process_group(backend)
    r = dist.get_rank() if world > 1 else 0
    torch.manual_seed(SEED)
    model = TinyLM(SEED).to(dev)
    zero = world > 1
    opt = build_optimizers(build_groups(model), dict(OPT, zero1=zero))
    optims = tuple(o for _, o in opt.named)
    if zero:
        assert {type(o).__name__ for o in optims} == {"ZeroMuon", "ZeroAdamW"}, optims
    ddp = (torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None)
           if world > 1 else model)
    loader = SyntheticLoader(SEED, 12, r, world)   # 12: divides by 1, 2, 3 and 4 ranks
    probe = make_probe_fn(SEED)
    ck = Checkpointer(a.ckpt_run_id, a.ckpt_local, a.ckpt_remote, seed=SEED)
    ck.view = LogicalView(model, None, zero=zero) if zero else None   # as v5/dist/setup.py parallelize() does

    info, start = None, 0
    if a.ckpt_resume:
        info = ck.restore(model, optims, loader, probe)
        start = info["step"]
    losses, data_files = {}, None
    for step in range(start + 1, a.ckpt_steps + 1):
        ntp, mtp = lm_loss(ddp, loader.next().to(dev))
        opt.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        opt.step()
        mean = ntp.detach().clone()
        if world > 1:
            dist.all_reduce(mean)
            mean /= world
        losses[step] = float_bits(mean.item())
        if step in a.ckpt_save_at:
            assert ck.save(step, model, optims, loader, probe) and ck.wait(), f"save at {step} failed"
            man = ck.store.get_json(f"{ck.commits()[-1]['path']}/MANIFEST.json") if r == 0 else {"files": {}}
            data_files = sum(n.endswith(".distcp") for n in man["files"])
    if r == 0:
        owned = sum(1 for o in optims for st in o.state.values() for v in st.values() if torch.is_tensor(v))
        with open(a.ckpt_out, "w") as f:
            json.dump({"losses": losses, "world": world, "restore": info and {k: info[k] for k in ("step", "resharded")
                                                                                if k in info},
                       "rank0_state_tensors": owned, "data_files": data_files, "optims": [type(o).__name__ for o in optims]}, f)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
