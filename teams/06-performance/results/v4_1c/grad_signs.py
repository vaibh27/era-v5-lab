"""Step-1 gradients of A1 vs B vs C (seed 4321, batch 2): relative difference and how many elements change sign.
AdamW's first update is lr * g / (|g| + eps) = lr * sign(g) for |g| >> eps (1e-10 here), so a sign flip on a
near-zero gradient is a full-size difference in the update."""
import sys
import torch
import yaml
from pathlib import Path
sys.path.insert(0, ".")
from models.v4_kas import V4KAS  # noqa: E402

cfg = yaml.safe_load(Path("configs/v4_baseline_1b.yaml").read_text())
mc, dc = cfg["model"], cfg["data"]
dev = torch.device("cuda")


def grads(arm, seed=4321):
    torch.manual_seed(seed)
    m = V4KAS(head=mc["head"], shape=mc["shape"], vocab_size=mc["vocab_size"], kas_prior=mc["kas_prior"],
              ce_chunks=mc["ce_chunks"], ce_impl=arm).to(dev).body_to(torch.bfloat16).train()
    g = torch.Generator().manual_seed(seed + 1)
    ids = torch.randint(0, mc["vocab_size"], (int(dc["batch"]), int(dc["seq"]) + 2), generator=g).to(dev)
    _, loss, _ = m(ids)
    loss.backward()
    return {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}


ref = grads("chunked_one_mask")
for arm in ("fold_chunked", "fold_fused"):
    g = grads(arm)
    tot = flips = 0
    worst_rel = 0.0
    for n, r in ref.items():
        x = g[n]
        nz = (r != 0) | (x != 0)
        tot += int(nz.sum())
        flips += int(((torch.sign(r) != torch.sign(x)) & nz).sum())
        worst_rel = max(worst_rel, float((x - r).norm() / r.norm().clamp_min(1e-30)))
    head = [n for n in ref if n.startswith("head.")]
    hf = sum(int(((torch.sign(ref[n]) != torch.sign(g[n])) & ((ref[n] != 0) | (g[n] != 0))).sum()) for n in head)
    print(f"{arm}: worst per-tensor rel diff {worst_rel:.1e}; sign flips {flips:,} of {tot:,} non-zero grad "
          f"elements ({100 * flips / tot:.3f}%), of which in the head {hf:,}")
