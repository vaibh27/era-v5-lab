"""Why do the losses of A1 / B / C drift apart by step 30 (#1123 review)? Per-step losses of the runner's own training
loop, seed 4321, batch 2: A1 twice (does one arm repeat itself?), B, C. Run from teams/06-performance:

    PYTHONPATH=. python results/v4_1c/loss_drift.py --out results/v4_1c/loss_drift_s4321.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, ".")
from jobs.run_v4_baseline_1b import MasterAdamW  # noqa: E402
from models.v4_kas import V4KAS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=4321)
ap.add_argument("--steps", type=int, default=35)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = yaml.safe_load(Path("configs/v4_baseline_1b.yaml").read_text())
mc, dc = cfg["model"], cfg["data"]
dev = torch.device("cuda")


def run(arm):
    torch.manual_seed(a.seed)
    model = V4KAS(head=mc["head"], shape=mc["shape"], vocab_size=mc["vocab_size"], kas_prior=mc["kas_prior"],
                  ce_chunks=mc["ce_chunks"], ce_impl=arm).to(dev).body_to(torch.bfloat16).train()
    opt = MasterAdamW(model.parameters(), cfg["optim"])
    B, T = int(dc["batch"]), int(dc["seq"])
    g = torch.Generator().manual_seed(a.seed + 1)
    ids = torch.randint(0, mc["vocab_size"], (B, T + 2), generator=g).to(dev)
    losses, gnorm0 = [], None
    for i in range(a.steps):
        _, loss, _ = model(ids)
        loss.backward()
        if i == 0:
            gnorm0 = {n: float(p.grad.float().norm()) for n, p in model.head.named_parameters()}
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach()))
    return {"losses": losses, "head_grad_norm_step0": gnorm0}


res = {arm_tag: run(arm) for arm_tag, arm in
       [("A1_run1", "chunked_one_mask"), ("A1_run2", "chunked_one_mask"), ("B", "fold_chunked"), ("C", "fold_fused")]}
ref = res["A1_run1"]["losses"]
for tag, r in res.items():
    d = [abs(x - y) for x, y in zip(r["losses"], ref)]
    first = next((i for i, x in enumerate(d) if x > 1e-3), None)
    print(f"{tag:8} step1 {r['losses'][0]:.6f}  step5 {r['losses'][4]:.4f}  step15 {r['losses'][14]:.4f}  "
          f"last {r['losses'][-1]:.4f}  |diff vs A1_run1| step1 {d[0]:.2e} step5 {d[4]:.2e} step15 {d[14]:.2e} "
          f"last {d[-1]:.2e}  first step >1e-3: {first}")
Path(a.out).write_text(json.dumps(res, indent=1))
