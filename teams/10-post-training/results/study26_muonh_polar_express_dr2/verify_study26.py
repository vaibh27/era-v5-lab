"""Verify all 7 Study 26 MuonH and Polar Express NS5 real-DR2 JSONs, SHA-256 digests, freeze/sphere gates, and Phase-2 selection.

    python teams/10-post-training/results/study26_muonh_polar_express_dr2/verify_study26.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

EXPECTED_FILES = 7
PHASE1_ARMS = (
    "MuonH_diff_per_mat_3p2e3_s1234",
    "MuonH_diff_all_experts_3p2e3_s1234",
    "MuonH_routed_only_3p2e3_s1234",
    "Muon_PolarExpress_diff_3p47e3_wd01_s1234",
)
EXPECTED_BASE_SHA256 = "3650d9017042103db2e135c1b3aa2fc4609e75eae659cf0151364a39c5276a1c"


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


def verify_study26(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    out = root / "out"
    if hashlib.sha256((out / "Base.json").read_bytes()).hexdigest() != EXPECTED_BASE_SHA256:
        raise AssertionError("Base.json SHA-256 differs from verified Study 20 Base")

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if summary.get("selected_source_arm") != "MuonH_routed_only_3p2e3_s1234":
        raise AssertionError(f"unexpected Phase-2 selection: {summary.get('selected_source_arm')}")

    final_metrics = {}
    for arm in PHASE1_ARMS:
        rep = json.loads((out / f"{arm}.json").read_text(encoding="utf-8"))
        if rep["status"] != "COMPLETE" or rep["optimizer_steps"] != 243:
            raise AssertionError(f"{arm}: incomplete status {rep['status']} steps={rep['optimizer_steps']}")
        for gate in ("frozen_sha256", "router_checksum", "router_bias_checksum"):
            if rep[gate]["pass"] is not True or rep[gate]["before"] != rep[gate]["after"]:
                raise AssertionError(f"{arm}: {gate} failed")
        mode = rep["plan"]["muon_mode"]
        for row in rep["checkpoints"]:
            if mode == "muonh_per_matrix" and row["max_rel_matrix_norm_drift"] > 1e-4:
                raise AssertionError(f"{arm} step {row['step']}: matrix sphere drift {row['max_rel_matrix_norm_drift']}")
            if mode == "muonh_all_experts" and row["max_rel_bank_norm_drift"] > 1e-4:
                raise AssertionError(f"{arm} step {row['step']}: bank sphere drift {row['max_rel_bank_norm_drift']}")
        last = rep["checkpoints"][-1]
        final_metrics[arm] = {
            "nll": round(last["eval_nll"], 4),
            "closed": last["closed"],
            "max_slice": round(last["max_slice"], 4),
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "files_verified": checked,
        "phase1_complete": len(PHASE1_ARMS),
        "selected": summary["selected_source_arm"],
        "metrics": final_metrics,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main() -> int:
    res = verify_study26(Path(__file__).resolve().parent)
    print(
        f"STUDY_26_VERIFY_PASS files={res['files_verified']} phase1_complete={res['phase1_complete']} "
        f"selected={res['selected']} elapsed_ms={res['elapsed_ms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
