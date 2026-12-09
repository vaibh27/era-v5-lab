"""Verify all 8 Study 27 Qwen3-30B-A3B Muon-only RLVR JSONs, SHA-256 digests, freeze/sphere gates, and paired bootstrap replay.

    python teams/10-post-training/results/study27_qwen3_30b_muonh_rlvr/verify_study27.py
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
SEED = 7777
K = 4
ARMS = (
    "Base_30B",
    "Muon_1e5_TIS_30B",
    "Muon_1e4_TIS_30B",
    "MuonH_1e4_TIS_30B",
    "MuonH_1e4_CISPO_30B",
)
EXPECTED_CFG = {
    "Muon_1e5_TIS_30B": (1e-5, False, "tis"),
    "Muon_1e4_TIS_30B": (1e-4, False, "tis"),
    "MuonH_1e4_TIS_30B": (1e-4, True, "tis"),
    "MuonH_1e4_CISPO_30B": (1e-4, True, "cispo"),
}
EXPECTED_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
EXPECTED_COHORT = "f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123"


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


def verify_study27(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    out = root / "out"
    run_info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if run_info["phase"] != "complete" or run_info["reason"] is not None:
        raise AssertionError(f"unexpected run status: {run_info}")
    if tuple(run_info["completed"]) != ARMS or run_info["revision"] != EXPECTED_REVISION or int(run_info["seed"]) != SEED:
        raise AssertionError(f"run metadata mismatch: {run_info}")

    evals = {}
    routed_digests = set()
    for arm in ARMS:
        data = json.loads((out / f"{arm}.json").read_text(encoding="utf-8"))
        ev = data["evaluation"]
        evals[arm] = ev
        if ev["problems"] != 64 or ev["samples"] != 256 or ev["ordered_cohort_sha256"] != EXPECTED_COHORT:
            raise AssertionError(f"{arm}: evaluation shape or cohort mismatch")
        if sum(ev["outcomes"].values()) != 256:
            raise AssertionError(f"{arm}: outcome total mismatch")
        df = data["displacement_and_freeze"]
        if df["frozen_routed_digest"]["pass"] is not True or df["sphere_gate_pass"] is not True:
            raise AssertionError(f"{arm}: frozen routed or sphere gate failed")
        routed_digests.add(df["frozen_routed_digest"]["after"])

        route = data["optimizer_routing"]
        if int(route["adamw_matrices"]) != 0 or int(route["adamw_params"]) != 0 or int(route["muon_matrices"]) != 144:
            raise AssertionError(f"{arm}: optimizer routing mismatch {route}")

        if arm == "Base_30B":
            continue
        lr, use_h, loss_type = EXPECTED_CFG[arm]
        if (abs(float(route["muon_lr"]) - lr) > 1e-12 or bool(route["use_muonh"]) != use_h
                or data["arm_config"]["loss_type"] != loss_type or len(data["steps"]) != 6):
            raise AssertionError(f"{arm}: config or step count mismatch")
        if use_h and float(df["max_rel_matrix_norm_drift"]) > 1e-4:
            raise AssertionError(f"{arm}: sphere drift exceeded 1e-4")

    if len(routed_digests) != 1:
        raise AssertionError("frozen routed digest diverged across arms")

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
    res = verify_study27(Path(__file__).resolve().parent)
    print(
        f"STUDY_27_VERIFY_PASS files={res['files_verified']} arms={res['arms_verified']} "
        f"pairs={res['pairs_verified']} pass1_pct={res['pass1_pct']} elapsed_ms={res['elapsed_ms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
