"""T3 (#892): with every new switch off, does this branch train exactly as main does? (TSAI's review, 30 Nov.)

Runs the trainer for a few smoke steps on the small test MoE (4 experts, top-2, 1 shared, Muon) with the switches this
PR adds left at their defaults, and prints the exact losses (as float hex) and a sha256 of every final weight.

    python teams/05-architecture/lab5/router_balance/switches_off_check.py <harness dir> [configs dir]

Run it once with main's harness and once with this branch's: the two outputs must be identical. The values from main
are kept in tests/data/switches_off_main.json and checked by tests/test_router_switches_off.py.

The exact values depend on the PyTorch version, the OS and the CPU. tests/test_router_switches_off.py therefore runs this
script on the harness and configs of main before #892 merged (a checkout of 6bb1e523, from git) and on this tree's, and
compares the two. The data file keeps one stored entry per environment (the "environment" string this script prints)
for a checkout without git history; to add one, run this script on 6bb1e523's harness and configs and add its output.
"""
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[2]
STEPS = 4


def environment():
    """What the exact values depend on besides the code: the OS, the CPU type and the PyTorch version."""
    return f"{platform.system()} {platform.machine()}, PyTorch {torch.__version__}"


def fixture_cfg(load_runtime, load, merge, configs):
    c = merge(load_runtime(configs / "arms/t1.yaml"), load(configs / "small/smoke_resolution.yaml"))
    c["optim"]["lr"] = 1e-3
    c["optim"].update(name="muon", muon_lr=0.01)
    c["model"].update(vocab_size=31, n_embd=16, n_layer=2, n_head=4, n_kv_head=2, block_size=8, mtp=False, mtp_weight=0.0)
    c["model"]["moe"].update(num_experts=4, top_k=2, num_shared=1, ffn_hidden=24, bias_gamma=0.001)
    return c


def run(harness, configs=TEAM / "configs"):
    sys.path.insert(0, str(harness))
    import train_week2
    from week2.config import load, load_runtime, merge
    cfg = fixture_cfg(load_runtime, load, merge, Path(configs))
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 256, (31, 4), dtype=np.uint8)
    cfg["model"]["ke_max_pos"] = rows.shape[1]
    artifacts = SimpleNamespace(
        bytes=rows, lengths=np.ones(len(rows), dtype=np.int16), pos_dim=rows.shape[1], bos_id=0, pad_id=1,
        encode=lambda text: [ord(ch) - ord("a") + 2 for ch in text], identity=lambda: {}, normalize_input=False,
    )
    # Since #1535 the trainer needs an explicit held-out batch budget (TSAI, 6 Dec). The 6bb1e523 trainer has no such
    # option, so only a trainer that has it gets one. The budget changes how the held-out pass is batched, not the
    # training losses or weights printed here.
    trainer_text = Path(train_week2.__file__).read_text(encoding="utf8")
    budget = ["--eval-batch-tokens", "64"] if '"--eval-batch-tokens"' in trainer_text else []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "train.jsonl").write_text('{"text":"abcabca"}\n{"text":"cabba"}\n{"text":"aabbcc"}\n', encoding="utf8")
        (root / "val.jsonl").write_text('{"text":"bbbb"}\n', encoding="utf8")
        argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                "--train-data", str(root / "train.jsonl"), "--heldout-data", str(root / "val.jsonl"), *budget,
                "--smoke", "--smoke-steps", str(STEPS), "--smoke-batch-size", "2", "--seed", "1234", "--out", str(root / "out")]
        with patch.object(sys, "argv", argv), patch.object(train_week2, "load_runtime", return_value=cfg), \
                patch.object(train_week2, "Artifacts", return_value=artifacts):
            train_week2.main()
        losses = (root / "out" / "losses.txt").read_text(encoding="utf8").split()
        state = torch.load(root / "out" / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return {"environment": environment(), "steps": STEPS, "losses_hex": losses, "weights_sha256": h.hexdigest()}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), *(Path(a) for a in sys.argv[2:])), indent=1))
