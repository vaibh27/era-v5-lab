"""Verify all 5 Study 28 Qwen3.6-35B-A3B 3:1 DeltaNet Muon-only RLVR JSONs, SHA-256 digests, freeze/route gates, and paired bootstrap replay.

    python teams/10-post-training/results/study28_qwen36_35b_deltanet_muon_rlvr/verify_study28.py
"""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import time

import torch

EXPECTED_FILES = 5
SEED = 7777
K = 4
COMPLETED_ARMS = (
    "Base_36B",
    "Muon_Unfilt_FreezeShared_TIS_36B",
)
EXPECTED_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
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
    for a, b in combinations(COMPLETED_ARMS, 2):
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


def verify_study28(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    out = root / "out"
    run_info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if run_info["phase"] != "stopped" or run_info["reason"] != "time_reserve":
        raise AssertionError(f"unexpected run status: {run_info}")
    if tuple(run_info["completed"]) != COMPLETED_ARMS or run_info["revision"] != EXPECTED_REVISION or int(run_info["seed"]) != SEED:
        raise AssertionError(f"run metadata mismatch: {run_info}")

    evals = {}
    routed_digests = set()
    shared_digests = set()
    for arm in COMPLETED_ARMS:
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
        if df["frozen_shared_digest"]["enforced"] is not True or df["frozen_shared_digest"]["pass"] is not True:
            raise AssertionError(f"{arm}: frozen shared gate failed")
        routed_digests.add(df["frozen_routed_digest"]["after"])
        shared_digests.add(df["frozen_shared_digest"]["after"])

        route = data["optimizer_routing"]
        if (int(route["adamw_matrices"]) != 0 or int(route["adamw_params"]) != 0
                or int(route["muon_matrices"]) != 120 or int(route["shared_matrices_frozen"]) != 120
                or int(route["routed_tensors_frozen"]) != 80):
            raise AssertionError(f"{arm}: optimizer routing mismatch {route}")

        if arm == "Base_36B":
            continue
        if abs(float(route["muon_lr"]) - 1e-4) > 1e-12 or len(data["steps"]) != 4:
            raise AssertionError(f"{arm}: config or step count mismatch")
        for step in data["steps"]:
            flip = step.get("teacher_route_flip_rate")
            if flip is not None and float(flip) != 0.0:
                raise AssertionError(f"{arm} step {step['step']}: non-zero route flip rate {flip}")

    if len(routed_digests) != 1 or len(shared_digests) != 1:
        raise AssertionError("frozen routed or shared digest diverged across arms")

    paired_recorded = json.loads((out / "paired.json").read_text(encoding="utf-8"))
    paired_replayed = replay_paired(evals)
    if paired_recorded != paired_replayed:
        raise AssertionError("replayed paired bootstrap intervals disagree with out/paired.json")

    elapsed = time.perf_counter() - t0
    delta_p1 = -paired_replayed["Base_36B vs Muon_Unfilt_FreezeShared_TIS_36B"]["pass1"]["delta"]
    return {
        "files_verified": checked,
        "completed_arms": len(COMPLETED_ARMS),
        "paired_contrasts": len(paired_replayed),
        "unfilt_minus_base_pass1_pp": round(delta_p1 * 100.0, 4),
        "elapsed_seconds": round(elapsed, 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    summary = verify_study28(root)
    print("STUDY_28_VERIFY_PASS", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
