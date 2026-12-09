"""Verify all 8 Study 25 Muon-only MoE RLVR JSONs, SHA-256 digests, freeze/ESRL gates, and paired bootstrap replay.

    python teams/10-post-training/results/study25_muon_rlvr_seed2_cliff_esrl/verify_study25.py
"""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import time

import torch

EXPECTED_FILES = 8
SEED = 8888
K = 4
ARMS = (
    "Base_s8888",
    "Muon_3e4_WithShared_s8888",
    "Muon_3e4_FreezeShared_s8888",
    "Muon_1e3_FreezeShared_s8888",
    "Muon_3e4_FreezeShared_ESRL_s8888",
)
EXPECTED_ARM_CFG = {
    "Muon_3e4_WithShared_s8888": (3e-4, False, False, 168, 72),
    "Muon_3e4_FreezeShared_s8888": (3e-4, True, False, 96, 0),
    "Muon_1e3_FreezeShared_s8888": (1e-3, True, False, 96, 0),
    "Muon_3e4_FreezeShared_ESRL_s8888": (3e-4, True, True, 96, 0),
}
EXPECTED_REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
EXPECTED_COHORT_SHA256 = "f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123"


def verify_checksums(root: Path) -> int:
    lines = [line.strip() for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != EXPECTED_FILES:
        raise AssertionError(f"expected {EXPECTED_FILES} checksummed JSONs, got {len(lines)}")
    for line in lines:
        expected, rel = line.split(None, 1)
        actual = hashlib.sha256((root / rel.strip()).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {rel}: {actual} != {expected}")
    return len(lines)


def replay_paired(evals: dict[str, dict]) -> dict:
    gen = random.Random(SEED)
    indices = torch.tensor([gen.choices(range(64), k=64) for _ in range(10_000)])
    output = {}
    for a, b in combinations(ARMS, 2):
        x, y = (torch.tensor(evals[arm]["success_counts"]) for arm in (a, b))
        pair = {}
        for endpoint, diffs in (("pass1", (x - y).double() / K), ("pass4", (x > 0).double() - (y > 0).double())):
            draws = diffs[indices].mean(dim=1)
            low, high = draws.quantile(torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()
            pair[endpoint] = {
                "delta": float(diffs.mean()),
                "ci95": [low, high],
                "gained_problems": int((diffs > 0).sum()),
                "lost_problems": int((diffs < 0).sum()),
            }
        output[f"{a} vs {b}"] = pair
    return output


def verify_study25(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    out = root / "out"
    run_info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if run_info["phase"] != "complete" or run_info["reason"] is not None:
        raise AssertionError(f"unexpected run status: {run_info}")
    if tuple(run_info["completed"]) != ARMS:
        raise AssertionError(f"arm list mismatch: {run_info['completed']}")
    if run_info.get("revision") != EXPECTED_REVISION or int(run_info.get("seed", -1)) != SEED:
        raise AssertionError(f"run metadata mismatch: {run_info}")

    evals = {}
    routed_digests = set()
    shared_before = set()
    batch_orders = set()
    for arm in ARMS:
        data = json.loads((out / f"{arm}.json").read_text(encoding="utf-8"))
        ev = data["evaluation"]
        evals[arm] = ev
        if ev["problems"] != 64 or ev["samples"] != 256 or abs(float(ev["temperature"]) - 0.7) > 1e-12:
            raise AssertionError(f"{arm}: evaluation shape mismatch")
        if ev["ordered_cohort_sha256"] != EXPECTED_COHORT_SHA256:
            raise AssertionError(f"{arm}: held-out cohort hash mismatch")
        if sum(ev["outcomes"].values()) != 256:
            raise AssertionError(f"{arm}: outcome total mismatch")
        df = data["displacement_and_freeze"]
        if df["frozen_routed_sha256"]["pass"] is not True or df["frozen_shared_sha256"]["pass"] is not True:
            raise AssertionError(f"{arm}: frozen weight gate failed")
        routed_digests.add(df["frozen_routed_sha256"]["after"])
        shared_before.add(df["frozen_shared_sha256"]["before"])

        if arm == "Base_s8888":
            if df["frozen_shared_sha256"]["before"] != df["frozen_shared_sha256"]["after"]:
                raise AssertionError("Base_s8888 shared weights changed")
            continue

        lr, freeze_sh, use_esrl, n_mats, sh_train = EXPECTED_ARM_CFG[arm]
        route = data["optimizer_routing"]
        if route["optimizer"] != "muon_only" or int(route["adamw_matrices"]) != 0 or int(route["adamw_params"]) != 0:
            raise AssertionError(f"{arm}: non-Muon optimizer routing {route}")
        if (abs(float(route["muon_lr"]) - lr) > 1e-12 or bool(route["freeze_shared"]) != freeze_sh
                or int(route["muon_matrices"]) != n_mats or int(route["shared_matrices_trainable"]) != sh_train):
            raise AssertionError(f"{arm}: routing config mismatch {route}")
        if bool(data["arm_config"]["esrl"]) != use_esrl:
            raise AssertionError(f"{arm}: ESRL flag mismatch")
        if len(data["steps"]) != 12:
            raise AssertionError(f"{arm}: expected 12 RL steps, got {len(data['steps'])}")
        batch_orders.add(data["batch_order_sha256"])
        if use_esrl:
            for step in data["steps"]:
                jac = float(step["route_jaccard_vs_det"])
                if not (0.0 < jac < 1.0):
                    raise AssertionError(f"{arm} step {step['step']}: unexpected ESRL route Jaccard {jac}")

    if len(routed_digests) != 1 or len(shared_before) != 1 or len(batch_orders) != 1:
        raise AssertionError("frozen digests or batch order diverged across arms")

    paired_recorded = json.loads((out / "paired.json").read_text(encoding="utf-8"))
    paired_replayed = replay_paired(evals)
    if paired_recorded != paired_replayed:
        raise AssertionError("replayed paired bootstrap contrasts differ from paired.json")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "files_verified": checked,
        "arms_verified": len(ARMS),
        "pairs_verified": len(paired_replayed),
        "pass1_pct": {a: round(evals[a]["pass1"] * 100, 2) for a in ARMS},
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main() -> int:
    res = verify_study25(Path(__file__).resolve().parent)
    print(
        f"STUDY_25_VERIFY_PASS files={res['files_verified']} arms={res['arms_verified']} "
        f"pairs={res['pairs_verified']} pass1_pct={res['pass1_pct']} elapsed_ms={res['elapsed_ms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
