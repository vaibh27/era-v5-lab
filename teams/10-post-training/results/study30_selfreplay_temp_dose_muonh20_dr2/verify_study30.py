"""Standalone independent verifier for Study 30 (T=0.8 vs T=1.0, 5% dose, and 2-seed MuonH_routed_only + 20%)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

EXPECTED_ARMS = (
    "Base",
    "Muon_diff_selfreplay5_s1234",
    "Muon_diff_selfreplay20_T08_s1234",
    "MuonH_routed_selfreplay20_s1234",
    "MuonH_routed_selfreplay20_s4242",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> dict:
    manifest = OUT / "SHA256SUMS.txt"
    lines = [l.strip() for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    expected_files = {"summary.json", *(f"{a}.json" for a in EXPECTED_ARMS)}
    seen = set()
    for line in lines:
        digest, name = line.split("  ", 1)
        p = OUT / name
        assert p.is_file(), f"missing {name}"
        got = sha256(p)
        assert got == digest, f"SHA-256 mismatch for {name}: {got} != {digest}"
        seen.add(name)
    assert seen == expected_files, f"manifest set mismatch: {seen ^ expected_files}"

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "DONE", f"status={summary['status']}"
    assert summary["replay_stats"]["T1.0"]["chat_marker_hits"] == 0, "marker leak in T=1.0 buffer"
    assert summary["replay_stats"]["T0.8"]["chat_marker_hits"] == 0, "marker leak in T=0.8 buffer"
    assert summary["staged_rows"]["train"] == 3903, "unexpected train row count"
    assert summary["staged_rows"]["eval"] == 147, "unexpected eval row count"

    arms = {}
    for name in EXPECTED_ARMS:
        arm = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        assert arm == summary["arms"][name], f"summary mismatch for {name}"
        assert arm["status"] == "COMPLETE", f"arm not COMPLETE: {name}"
        if name != "Base":
            assert arm["frozen_sha256"]["pass"] is True, f"frozen fail: {name}"
            assert arm["router_checksum"]["pass"] is True, f"router fail: {name}"
            assert arm["router_bias_checksum"]["pass"] is True, f"router_bias fail: {name}"
            assert arm["optimizer_routing"]["before"] == arm["optimizer_routing"]["after"], f"routing changed: {name}"
            if arm["plan"]["muon_mode"] == "muonh_per_matrix":
                for cp in arm["checkpoints"]:
                    assert cp["max_rel_matrix_norm_drift"] <= 1e-4, f"MuonH drift exceeded: {name}"
        arms[name] = arm

    cp5 = arms["Muon_diff_selfreplay5_s1234"]["checkpoints"][-1]
    cpt08 = arms["Muon_diff_selfreplay20_T08_s1234"]["checkpoints"][-1]
    cph1 = arms["MuonH_routed_selfreplay20_s1234"]["checkpoints"][-1]
    cph2 = arms["MuonH_routed_selfreplay20_s4242"]["checkpoints"][-1]

    result = {
        "files_verified": len(seen),
        "arms_verified": len(arms),
        "t10_unique_ratio": summary["replay_stats"]["T1.0"]["mean_unique_ratio"],
        "t08_unique_ratio": summary["replay_stats"]["T0.8"]["mean_unique_ratio"],
        "nll_5pct_t10": round(cp5["eval_nll"], 4),
        "nll_20pct_t08": round(cpt08["eval_nll"], 4),
        "nll_muonh20_s1234": round(cph1["eval_nll"], 4),
        "nll_muonh20_s4242": round(cph2["eval_nll"], 4),
        "math_5pct_t10": round(cp5["delta_bpb_by_slice"]["math"], 4),
        "math_20pct_t08": round(cpt08["delta_bpb_by_slice"]["math"], 4),
        "math_muonh20_s1234": round(cph1["delta_bpb_by_slice"]["math"], 4),
        "math_muonh20_s4242": round(cph2["delta_bpb_by_slice"]["math"], 4),
        "slices_over_005_5pct_t10": cp5["slices_over_0.05"],
        "slices_over_005_20pct_t08": cpt08["slices_over_0.05"],
        "muonh20_s1234_closed": cph1["closed"],
        "muonh20_s4242_closed": cph2["closed"],
        "muonh20_s1234_sphere_drift": cph1["max_rel_matrix_norm_drift"],
        "muonh20_s4242_sphere_drift": cph2["max_rel_matrix_norm_drift"],
    }
    print("STUDY_30_VERIFY_PASS", json.dumps(result))
    return result


if __name__ == "__main__":
    verify()
