"""Standalone independent verifier for Study 31 artifacts, invariants, and paired bootstrap CIs."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

ARMS = (
    "Base_s8888",
    "Muon_3e4_FS_TIS",
    "Muon_3e4_FS_CISPO",
    "Muon_3e4_FS_SC128_FP32Head",
    "MuonH_3e4_FS_TIS",
    "MuonH_1e3_FS_TIS",
)
EXPECTED_COHORT_SHA256 = "f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123"
EXPECTED_MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
EXPECTED_REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
SEED = 8888
K = 4
N_PROBLEMS = 64
N_SAMPLES = 256
STEPS = 12
BOOT_DRAWS = 10_000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> dict:
    manifest = OUT / "SHA256SUMS.txt"
    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_files = {"run.json", "progress.json", "paired.json", *(f"{arm}.json" for arm in ARMS)}
    seen: set[str] = set()
    for line in lines:
        digest, name = line.split("  ", 1)
        p = OUT / name
        assert p.is_file(), f"missing {name}"
        got = sha256(p)
        assert got == digest, f"SHA-256 mismatch for {name}: {got} != {digest}"
        seen.add(name)
    assert len(seen) == 9 and seen == expected_files, f"manifest set mismatch: {seen ^ expected_files}"

    run = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    assert run["phase"] == "complete", f"phase={run['phase']}"
    assert run["reason"] is None, f"reason={run['reason']}"
    assert run["seed"] == SEED, f"seed={run['seed']}"
    assert run["model"] == EXPECTED_MODEL, f"model={run['model']}"
    assert run["revision"] == EXPECTED_REVISION, f"revision={run['revision']}"
    assert run["hardware"] == "one cloud GPU", f"hardware={run['hardware']}"
    assert len(run["completed"]) == 6 and tuple(run["completed"]) == ARMS, f"completed={run['completed']}"

    arms: dict[str, dict] = {}
    routed_befores: set[str] = set()
    shared_befores: set[str] = set()
    batch_order_shas: set[str] = set()

    for arm in ARMS:
        data = json.loads((OUT / f"{arm}.json").read_text(encoding="utf-8"))
        ev = data["evaluation"]
        assert ev["ordered_cohort_sha256"] == EXPECTED_COHORT_SHA256, f"cohort mismatch in {arm}"
        assert ev["problems"] == N_PROBLEMS, f"problems mismatch in {arm}: {ev['problems']}"
        assert ev["samples"] == N_SAMPLES, f"samples mismatch in {arm}: {ev['samples']}"
        counts = ev["success_counts"]
        assert len(counts) == N_PROBLEMS, f"success_counts len mismatch in {arm}"
        assert ev["pass1"] == sum(counts) / N_SAMPLES, f"pass1 mismatch in {arm}"
        assert ev["pass4"] == sum(c > 0 for c in counts) / N_PROBLEMS, f"pass4 mismatch in {arm}"

        disp = data["displacement_and_freeze"]
        fr = disp["frozen_routed_sha256"]
        fs = disp["frozen_shared_sha256"]
        assert fr["pass"] is True and fr["before"] == fr["after"], f"frozen_routed fail in {arm}"
        assert fs["pass"] is True and fs["before"] == fs["after"], f"frozen_shared fail in {arm}"
        routed_befores.add(fr["before"])
        shared_befores.add(fs["before"])

        if arm != "Base_s8888":
            routing = data["optimizer_routing"]
            assert routing["adamw_matrices"] == 0, f"adamw_matrices != 0 in {arm}"
            assert routing["adamw_params"] == 0, f"adamw_params != 0 in {arm}"
            assert routing["muon_matrices"] == 96, f"muon_matrices != 96 in {arm}"
            assert routing["freeze_shared"] is True, f"freeze_shared not True in {arm}"
            steps = data["steps"]
            assert len(steps) == STEPS, f"len(steps) != 12 in {arm}: {len(steps)}"
            batch_order_shas.add(data["batch_order_sha256"])
            for step in steps:
                assert step["teacher_route_flip_rate"] in (None, 0.0), (
                    f"teacher_route_flip_rate={step['teacher_route_flip_rate']} in {arm} step {step['step']}"
                )
            if arm.startswith("MuonH_"):
                assert disp["max_rel_sphere_drift"] <= 1e-6, (
                    f"sphere drift exceeded in {arm}: {disp['max_rel_sphere_drift']}"
                )

        arms[arm] = data

    assert len(routed_befores) == 1, f"routed_before sha mismatch across arms: {routed_befores}"
    assert len(shared_befores) == 1, f"shared_before sha mismatch across arms: {shared_befores}"
    assert len(batch_order_shas) == 1, f"batch_order_sha256 mismatch across trained arms: {batch_order_shas}"

    paired_saved = json.loads((OUT / "paired.json").read_text(encoding="utf-8"))
    generator = random.Random(SEED)
    indices = torch.tensor([generator.choices(range(N_PROBLEMS), k=N_PROBLEMS) for _ in range(BOOT_DRAWS)])
    expected_pairs: set[str] = set()
    for a, b in combinations(ARMS, 2):
        key = f"{a} vs {b}"
        expected_pairs.add(key)
        assert key in paired_saved, f"missing paired contrast: {key}"
        x = torch.tensor(arms[a]["evaluation"]["success_counts"])
        y = torch.tensor(arms[b]["evaluation"]["success_counts"])
        for endpoint, diffs in (
            ("pass1", (x - y).double() / K),
            ("pass4", (x > 0).double() - (y > 0).double()),
        ):
            draws = diffs[indices].mean(dim=1)
            low, high = draws.quantile(torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()
            delta = float(diffs.mean())
            gained = int((diffs > 0).sum())
            lost = int((diffs < 0).sum())
            saved = paired_saved[key][endpoint]
            assert abs(delta - saved["delta"]) <= 1e-12, f"{key} {endpoint} delta: {delta} != {saved['delta']}"
            assert abs(low - saved["ci95"][0]) <= 1e-12, f"{key} {endpoint} ci_low: {low} != {saved['ci95'][0]}"
            assert abs(high - saved["ci95"][1]) <= 1e-12, f"{key} {endpoint} ci_high: {high} != {saved['ci95'][1]}"
            assert gained == saved["gained_problems"], f"{key} {endpoint} gained: {gained} != {saved['gained_problems']}"
            assert lost == saved["lost_problems"], f"{key} {endpoint} lost: {lost} != {saved['lost_problems']}"
    assert set(paired_saved.keys()) == expected_pairs, f"unexpected paired keys: {set(paired_saved.keys()) ^ expected_pairs}"

    summary = {
        "files_verified": len(seen),
        "arms_verified": len(arms),
        "paired_contrasts_verified": len(expected_pairs),
        "pass1": {arm: arms[arm]["evaluation"]["pass1"] for arm in ARMS},
        "pass4": {arm: arms[arm]["evaluation"]["pass4"] for arm in ARMS},
        "muonh_3e4_sphere_drift": arms["MuonH_3e4_FS_TIS"]["displacement_and_freeze"]["max_rel_sphere_drift"],
        "muonh_1e3_sphere_drift": arms["MuonH_1e3_FS_TIS"]["displacement_and_freeze"]["max_rel_sphere_drift"],
    }
    print("STUDY_31_VERIFY_PASS", json.dumps(summary))
    return summary


if __name__ == "__main__":
    verify()
