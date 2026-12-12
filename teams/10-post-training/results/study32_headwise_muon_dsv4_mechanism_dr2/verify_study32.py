"""Standalone independent verifier for Study 32 (Base Self-Replay mechanism, deepseek_v4 NS, Headwise Attn+MLP Muon)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

EXPECTED_ARMS = (
    "Base",
    "Muon_diff_0pct_s1234",
    "Muon_diff_replay20_s1234",
    "Muon_diff_dsv4_ns_replay20_s1234",
    "Muon_attn_unpart_mlp_replay20_s1234",
    "Muon_attn_headwise_mlp_replay20_s1234",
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
    expected_files = {"summary.json", "mechanism.json", *(f"{a}.json" for a in EXPECTED_ARMS)}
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
    mech = json.loads((OUT / "mechanism.json").read_text(encoding="utf-8"))
    assert summary["status"] == "DONE", f"status={summary['status']}"
    assert summary["replay_stats"]["chat_marker_hits"] == 0, "marker leak in replay"
    assert summary["probe_stats"]["chat_marker_hits"] == 0, "marker leak in probe"
    assert summary["staged_rows"]["train"] == 3903 and summary["staged_rows"]["eval"] == 147
    assert summary["mechanism_summary"] == mech, "mechanism_summary mismatch"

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
        arms[name] = arm

    r_vs_0 = mech["replay20_vs_0pct"]
    cp0 = arms["Muon_diff_0pct_s1234"]["checkpoints"][-1]
    cp20 = arms["Muon_diff_replay20_s1234"]["checkpoints"][-1]
    cpd = arms["Muon_diff_dsv4_ns_replay20_s1234"]["checkpoints"][-1]
    cpu = arms["Muon_attn_unpart_mlp_replay20_s1234"]["checkpoints"][-1]
    cph = arms["Muon_attn_headwise_mlp_replay20_s1234"]["checkpoints"][-1]

    result = {
        "files_verified": len(seen),
        "arms_verified": len(arms),
        "cos_replay20_vs_0pct": r_vs_0["alignment_all"]["cosine_global"],
        "norm_ratio_replay20_vs_0pct": r_vs_0["alignment_all"]["norm_ratio"],
        "fisher_ratio_replay20_vs_0pct": r_vs_0["fisher_energy_ratio_replay_over_0pct"],
        "base_kl_0pct": cp0["base_probe_kl_nats"],
        "base_kl_replay20": cp20["base_probe_kl_nats"],
        "nll_replay20_mlp": round(cp20["eval_nll"], 4),
        "nll_dsv4_mlp": round(cpd["eval_nll"], 4),
        "nll_attn_unpart": round(cpu["eval_nll"], 4),
        "nll_attn_headwise": round(cph["eval_nll"], 4),
        "closed_replay20_mlp": cp20["closed"],
        "closed_dsv4_mlp": cpd["closed"],
        "closed_attn_unpart": cpu["closed"],
        "closed_attn_headwise": cph["closed"],
    }
    print("STUDY_32_VERIFY_PASS", json.dumps(result))
    return result


if __name__ == "__main__":
    verify()
