"""Build dry run 2's step-0 model the way train_week2.py does, and print Team 5's model_hash of it.

train_week2.py seeds random, numpy and torch, then builds LanguageModel on the CPU before any step. This script does the
same, so its hash equals the model_hash of a step-0 commit made on the same machine. Run it from a checkout of the run's
commit (85b4f529). Set ATEN_CPU_CAPABILITY to pick torch's CPU kernels (default, avx2, avx512).

    python step0_model_hash.py --repo <checkout> --manifest teams/05-architecture/results/dryrun2-1234/manifest.json \
        --tokenizer <p1536 tokenizer.json> [--save weights.pt]
    python step0_model_hash.py --compare a.pt b.pt      # which tensors differ between two saved builds
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path)
ap.add_argument("--manifest", type=Path)
ap.add_argument("--tokenizer", type=Path)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--save", type=Path, help="also save the tensors, for --compare")
ap.add_argument("--compare", type=Path, nargs=2)
a = ap.parse_args()

import torch

if a.compare:
    x, y = torch.load(a.compare[0]), torch.load(a.compare[1])
    assert x.keys() == y.keys()
    n_el = n_diff_el = 0
    rows = []
    for k in sorted(x):
        d = (x[k].double() - y[k].double()).abs()
        n_el += d.numel()
        nd = int((d > 0).sum())
        if nd:
            n_diff_el += nd
            rows.append((k, tuple(x[k].shape), nd, float(d.max()), float(x[k].double().abs().max())))
    print(f"tensors {len(x)}, differing tensors {len(rows)}")
    print(f"elements {n_el:,}, differing elements {n_diff_el:,} ({n_diff_el / n_el:.2%})")
    print("tensor | shape | differing elements | largest difference | largest value")
    for k, shape, nd, worst, top in rows:
        print(f"{k} | {shape} | {nd:,} | {worst:.3e} | {top:.3f}")
    sys.exit(0)

sys.path.insert(0, str(a.repo / "teams/05-architecture/harness"))
import numpy as np
from week2.artifacts import Artifacts, TOKENIZER_RELEASES
from week2.model import LanguageModel
from train_week2 import model_hash

m = json.loads(a.manifest.read_text(encoding="utf-8"))
table = a.repo / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
torch.use_deterministic_algorithms(True)
art = Artifacts(a.tokenizer, table, expected_tokenizer_sha=TOKENIZER_RELEASES["frozen-p1536"])
model = LanguageModel(m["config"]["model"], art.bytes, art.lengths)
print(f"torch {torch.__version__} | cpu capability {torch.backends.cpu.get_cpu_capability()} | seed {a.seed}")
print(f"parameters {model.parameter_count():,} (run manifest {m['parameters']:,})")
print(f"model_hash {model_hash(model)}")
if a.save:
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, a.save)
