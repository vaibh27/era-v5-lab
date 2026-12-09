"""Reproducible Muon-only arm definitions, Phase 2 selector, and sft_g5.py command builder."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

CHECKPOINTS = (61, 122, 183, 243)
STEPS = 243
BATCH = 16
MAX_NEW = 1536
GREEDY_PROMPTS = 32
MARKER_LR = 0.01
DT_NLL_TARGET = 5.2705

MUON_ARMS = {
    "Muon_1e3_s1234": {"seed": 1234, "muon_lr": 1e-3, "muon_wd": 0.0, "ns_steps": 5},
    "Muon_2e3_s1234": {"seed": 1234, "muon_lr": 2e-3, "muon_wd": 0.0, "ns_steps": 5},
    "Muon_2e3_s4242": {"seed": 4242, "muon_lr": 2e-3, "muon_wd": 0.0, "ns_steps": 5},
    "Muon_3e3_s1234": {"seed": 1234, "muon_lr": 3e-3, "muon_wd": 0.0, "ns_steps": 5},
    "Muon_winner_s4242": {"seed": 4242, "muon_lr": 3e-3, "muon_wd": 0.0, "ns_steps": 5},
    "Muon_4e3_s1234": {"seed": 1234, "muon_lr": 4e-3, "muon_wd": 0.0, "ns_steps": 5},
    "Muon_4e3_wd01_s1234": {"seed": 1234, "muon_lr": 4e-3, "muon_wd": 0.1, "ns_steps": 5},
    "Muon_6e3_s1234": {"seed": 1234, "muon_lr": 6e-3, "muon_wd": 0.0, "ns_steps": 5},
    "Muon_3e3_ns1_s1234": {"seed": 1234, "muon_lr": 3e-3, "muon_wd": 0.0, "ns_steps": 1},
}

STUDY20_PHASE1_ARMS = (
    "Muon_3e3_s1234",
    "Muon_4e3_s1234",
    "Muon_4e3_wd01_s1234",
    "Muon_3e3_ns1_s1234",
)


def select_phase2_winner(arms: dict[str, dict]) -> dict:
    """Deterministic preregistered selector for seed-4242 confirmation across the four Study 20 Phase 1 arms."""
    qualifying: list[tuple[float, float, float, str]] = []
    fallback_20: list[tuple[float, float, str]] = []
    fallback_any: list[tuple[int, float, str]] = []

    for name in STUDY20_PHASE1_ARMS:
        arm = arms[name]
        if arm.get("status") != "COMPLETE":
            continue
        final = arm["checkpoints"][-1]
        nll = float(final["eval_nll"])
        closed = int(final["closed"])
        max_slice = float(final["max_slice"])
        fro = float(final["weight_fro"])
        if not math.isfinite(nll):
            continue
        fallback_any.append((-closed, nll, name))
        if closed >= 20:
            fallback_20.append((max_slice, nll, name))
        if closed >= 24 and nll <= DT_NLL_TARGET:
            qualifying.append((max_slice, nll, fro, name))

    if qualifying:
        qualifying.sort()
        winner = qualifying[0][3]
        reason = "qualified_min_max_slice_then_eval_nll_then_weight_fro"
    elif fallback_20:
        fallback_20.sort()
        winner = fallback_20[0][2]
        reason = "fallback_closed_ge_20_min_max_slice_then_eval_nll"
    elif fallback_any:
        fallback_any.sort()
        winner = fallback_any[0][2]
        reason = "fallback_max_closed_then_eval_nll"
    else:
        raise RuntimeError("no finite Phase 1 arm available")

    plan = arms[winner]["plan"]
    return {
        "selected_source_arm": winner,
        "selected_config": {
            "muon_lr": float(plan["muon_lr"]),
            "muon_wd": float(plan.get("muon_wd", 0.0)),
            "ns_steps": int(plan.get("ns_steps", 5)),
        },
        "selected_reason": reason,
    }


def build_sft_g5_command(
    arm_name: str,
    cfg: dict,
    *,
    adapter_config: str,
    train_path: str,
    eval_path: str,
    heldout_path: str,
    heldout_sources: str,
    out_dir: str,
    device: str = "cuda",
) -> list[str]:
    """Build the native capstone/sft_g5.py Muon command for standard LR-sweep arms (muon_wd=0.0, ns_steps=5).

    The study ran against pinned sft_g5.py at commit 87666af3 (#1151, SHA-256 70d931fa...).
    On current main (since #1535), --heldout also requires --eval-batch-tokens (included below).
    Arms with muon_wd > 0 or ns_steps != 5 are NOT directly runnable from sft_g5.py CLI alone because
    sft_g5.py exposes no --muon-wd or --muon-ns-steps flags and hybrid_optim.py:273 hardcodes
    weight_decay=0.0 and ns_steps=5; those two ablations require an external wrapper calling
    hybrid_optim.Muon(..., weight_decay=muon_wd, ns_steps=ns_steps, skip_zero_grad=True).
    """
    if cfg["muon_wd"] != 0.0 or cfg["ns_steps"] != 5:
        raise ValueError(
            f"{arm_name} requires Muon(weight_decay={cfg['muon_wd']}, ns_steps={cfg['ns_steps']}) "
            "via an external wrapper and cannot be reproduced from sft_g5.py CLI alone"
        )
    return [
        sys.executable,
        "teams/10-post-training/capstone/sft_g5.py",
        "--adapter-config", adapter_config,
        "--train", train_path,
        "--eval", eval_path,
        "--heldout", heldout_path,
        "--heldout-sources", heldout_sources,
        "--eval-batch-tokens", "16384",
        "--out", str(Path(out_dir) / arm_name),
        "--device", device,
        "--method", "full",
        "--optimizer", "hybrid_muon",
        "--muon-lr", str(cfg["muon_lr"]),
        "--wd", "0.0",
        "--marker-rows",
        "--marker-lr", str(MARKER_LR),
        "--steps", str(STEPS),
        "--batch", str(BATCH),
        "--seed", str(cfg["seed"]),
        "--gen-limit", str(GREEDY_PROMPTS),
        "--gen-max-new", str(MAX_NEW),
        "--save-every", "61",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Muon-only SFT range arm plan, selector, and command builder.")
    parser.add_argument("--print-commands", action="store_true")
    parser.add_argument("--replay-selector", action="store_true")
    parser.add_argument("--arm", choices=tuple(MUON_ARMS.keys()))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--adapter-config", default="<adapter_config.json>")
    parser.add_argument("--train", default="<a4_train.jsonl>")
    parser.add_argument("--eval", default="<dev.jsonl>")
    parser.add_argument("--heldout", default="<heldout_v1.jsonl>")
    parser.add_argument("--heldout-sources", default="<heldout_v1_sources.jsonl>")
    parser.add_argument("--out-dir", default="out_rerun")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    if args.replay_selector:
        summary = json.loads((root / "out" / "summary.json").read_text(encoding="utf-8"))
        print(json.dumps(select_phase2_winner(summary["arms"]), sort_keys=True))
        if not args.print_commands and not args.arm:
            return

    targets = [args.arm] if args.arm else list(MUON_ARMS.keys())
    for name in targets:
        cfg = MUON_ARMS[name]
        print(
            f"# {name} (muon_lr={cfg['muon_lr']}, muon_wd={cfg['muon_wd']}, "
            f"ns_steps={cfg['ns_steps']}, seed={cfg['seed']}, checkpoints={list(CHECKPOINTS)})"
        )
        if cfg["muon_wd"] != 0.0 or cfg["ns_steps"] != 5:
            print(
                f"# NOT directly reproducible from sft_g5.py CLI alone: requires external wrapper calling "
                f"hybrid_optim.Muon(lr={cfg['muon_lr']}, weight_decay={cfg['muon_wd']}, "
                f"ns_steps={cfg['ns_steps']}, skip_zero_grad=True)"
            )
            if args.execute:
                raise SystemExit(f"{name} cannot be executed via sft_g5.py CLI alone")
            continue
        cmd = build_sft_g5_command(
            name,
            cfg,
            adapter_config=args.adapter_config,
            train_path=args.train,
            eval_path=args.eval,
            heldout_path=args.heldout,
            heldout_sources=args.heldout_sources,
            out_dir=args.out_dir,
            device=args.device,
        )
        print(" ".join(shlex.quote(tok) for tok in cmd))
        if args.execute:
            if not args.arm:
                raise SystemExit("--execute requires --arm")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
