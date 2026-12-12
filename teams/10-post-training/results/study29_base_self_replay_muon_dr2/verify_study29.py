"""Standalone independent verifier for Study 29 (Zero-Memory Base Self-Replay on dryrun2-1234)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

EXPECTED_ARMS = (
    "Base",
    "Muon_diff_0pct_s1234",
    "Muon_diff_selfreplay10_s1234",
    "Muon_diff_selfreplay20_s1234",
    "Muon_diff_selfreplay10_matched270_s1234",
    "MuonH_routed_selfreplay10_s1234",
    "Muon_diff_randtok10_ctrl_s1234",
    "Muon_s29_winner_s4242",
)
PHASE1_CANDIDATES = (
    "Muon_diff_selfreplay10_s1234",
    "Muon_diff_selfreplay20_s1234",
    "Muon_diff_selfreplay10_matched270_s1234",
    "MuonH_routed_selfreplay10_s1234",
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
    assert summary["training_mbpp_rows"] == 0, "MBPP contamination"
    assert summary["base_self_replay_stats"]["chat_marker_hits"] == 0, "marker leak in self-replay"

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

    # Deterministic Phase-1 selector replay
    finite = []
    for name in PHASE1_CANDIDATES:
        row = arms[name]["checkpoints"][-1]
        if all(math.isfinite(row[k]) for k in ("eval_nll", "closed", "max_slice")):
            finite.append((name, row))
    tier1 = [x for x in finite if x[1]["closed"] >= 22 and x[1]["eval_nll"] <= 5.235]
    assert tier1, "expected non-empty Tier 1"
    winner, _ = min(tier1, key=lambda x: (x[1]["max_slice"], x[1]["eval_nll"]))
    assert winner == summary["selected_source_arm"], f"selector mismatch: {winner} != {summary['selected_source_arm']}"

    cp0 = arms["Muon_diff_0pct_s1234"]["checkpoints"][-1]
    cp20 = arms["Muon_diff_selfreplay20_s1234"]["checkpoints"][-1]
    cp42 = arms["Muon_s29_winner_s4242"]["checkpoints"][-1]
    cph = arms["MuonH_routed_selfreplay10_s1234"]["checkpoints"][-1]
    cpr = arms["Muon_diff_randtok10_ctrl_s1234"]["checkpoints"][-1]

    result = {
        "files_verified": len(seen),
        "arms_verified": len(arms),
        "selected_source_arm": winner,
        "nll_0pct_s1234": round(cp0["eval_nll"], 4),
        "nll_selfreplay20_s1234": round(cp20["eval_nll"], 4),
        "nll_selfreplay20_s4242": round(cp42["eval_nll"], 4),
        "math_0pct_s1234": round(cp0["delta_bpb_by_slice"]["math"], 4),
        "math_selfreplay20_s1234": round(cp20["delta_bpb_by_slice"]["math"], 4),
        "math_selfreplay20_s4242": round(cp42["delta_bpb_by_slice"]["math"], 4),
        "math_randtok10_s1234": round(cpr["delta_bpb_by_slice"]["math"], 4),
        "max_slice_0pct_s1234": round(cp0["max_slice"], 4),
        "max_slice_selfreplay20_s1234": round(cp20["max_slice"], 4),
        "max_slice_selfreplay20_s4242": round(cp42["max_slice"], 4),
        "muonh_selfreplay10_closed": cph["closed"],
        "muonh_selfreplay10_sphere_drift": cph["max_rel_matrix_norm_drift"],
    }
    print("STUDY_29_VERIFY_PASS", json.dumps(result))
    return result


if __name__ == "__main__":
    verify()
