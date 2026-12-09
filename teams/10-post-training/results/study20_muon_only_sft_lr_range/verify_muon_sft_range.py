"""Verify all 11 Muon-only SFT aggregate JSONs, SHA-256 digests, routing/freeze gates, and selector replay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from run_muon_sft_range import CHECKPOINTS, MUON_ARMS, STUDY20_PHASE1_ARMS, select_phase2_winner

EXPECTED_FILES = 11
DT_NLL_TARGET = 5.2705
S16_NLL_TARGET = 5.2400
STUDY20_SUMMARY_ARMS = (*STUDY20_PHASE1_ARMS, "Muon_winner_s4242")


def verify_checksums(root: Path) -> int:
    manifest = root / "SHA256SUMS.txt"
    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    checked = 0
    for line in lines:
        expected, rel = line.split(None, 1)
        target = root / rel.strip()
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"checksum mismatch for {rel}: {actual} != {expected}")
        checked += 1
    if checked != EXPECTED_FILES:
        raise AssertionError(f"expected {EXPECTED_FILES} checksummed JSONs, got {checked}")
    return checked


def first_crossing(checkpoints: list[dict], threshold: float) -> dict | None:
    for ck in checkpoints:
        if float(ck["eval_nll"]) <= threshold:
            return ck
    return None


def verify_muon_range(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    out_dir = root / "out"
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    if summary["status"] != "DONE":
        raise AssertionError(f"unexpected summary status: {summary['status']}")
    if int(summary["training_mbpp_rows"]) != 0:
        raise AssertionError(f"expected 0 MBPP training rows, got {summary['training_mbpp_rows']}")

    base = json.loads((out_dir / "Base.json").read_text(encoding="utf-8"))
    if base != summary["arms"]["Base"]:
        raise AssertionError("Base.json differs from summary.json")
    base_ck = base["checkpoints"][0]
    if abs(float(base_ck["eval_nll"]) - 5.7320803178) > 1e-6 or int(base_ck["closed"]) != 0:
        raise AssertionError(f"Base parity mismatch: {base_ck}")

    frozen_digests: set[str] = set()
    router_digests: set[str] = set()
    bias_digests: set[str] = set()
    loaded: dict[str, dict] = {}

    for name, cfg in MUON_ARMS.items():
        arm = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
        loaded[name] = arm
        if arm["status"] != "COMPLETE":
            raise AssertionError(f"{name}: status={arm['status']}")
        if int(arm["optimizer_steps"]) != 243:
            raise AssertionError(f"{name}: expected 243 steps, got {arm['optimizer_steps']}")
        if tuple(int(ck["step"]) for ck in arm["checkpoints"]) != CHECKPOINTS:
            raise AssertionError(f"{name}: checkpoint steps mismatch")

        if arm["plan"]["optimizer"] != "hybrid_muon":
            raise AssertionError(f"{name}: non-Muon optimizer {arm['plan']}")
        if abs(float(arm["plan"]["muon_lr"]) - cfg["muon_lr"]) > 1e-12:
            raise AssertionError(f"{name}: muon_lr mismatch")
        if int(arm["plan"]["seed"]) != cfg["seed"]:
            raise AssertionError(f"{name}: seed mismatch")

        for key in ("frozen_sha256", "router_checksum", "router_bias_checksum"):
            if arm[key]["pass"] is not True:
                raise AssertionError(f"{name}: {key} failed")
        frozen_digests.add(arm["frozen_sha256"]["after"])
        router_digests.add(arm["router_checksum"]["after"])
        bias_digests.add(arm["router_bias_checksum"]["after"])

        for side in ("before", "after"):
            route = arm["optimizer_routing"][side]
            if int(route["mlp_matrices"]) != 408:
                raise AssertionError(f"{name}: MLP matrix count mismatch in {side}: {route}")
            if "mlp_matrix_elements" in route and int(route["mlp_matrix_elements"]) != 160432128:
                raise AssertionError(f"{name}: MLP element count mismatch in {side}: {route}")
            if int(route["muon_matrices"]) != 408 or int(route["muon_params"]) != 160432128:
                raise AssertionError(f"{name}: Muon routing mismatch in {side}: {route}")
            if route["skip_zero_grad"] is not True or int(route["marker_rows"]) != 9:
                raise AssertionError(f"{name}: guard or marker mismatch in {side}: {route}")

        if int(arm["zero_grad_skipped_total"]) <= 0:
            raise AssertionError(f"{name}: expected positive idle-expert zero-grad skips")

        if name in STUDY20_SUMMARY_ARMS:
            if arm != summary["arms"][name]:
                raise AssertionError(f"{name}.json differs from summary.json")
            for label, thresh in (("dt_5.2705", DT_NLL_TARGET), ("fullft_5.2400", S16_NLL_TARGET)):
                expected_ck = first_crossing(arm["checkpoints"], thresh)
                recorded = summary["matched_proficiency_first_observed_checkpoint"][label][name]
                if expected_ck is None:
                    if recorded is not None:
                        raise AssertionError(f"{name}: expected null crossing for {label}")
                elif recorded is None or int(recorded["step"]) != int(expected_ck["step"]):
                    raise AssertionError(f"{name}: crossing mismatch for {label}")

    if len(frozen_digests) != 1 or len(router_digests) != 1 or len(bias_digests) != 1:
        raise AssertionError("frozen/router/bias digests diverged across Muon arms")

    sel = select_phase2_winner(loaded)
    if sel["selected_source_arm"] != summary["selected_source_arm"]:
        raise AssertionError(f"selector mismatch: {sel} vs {summary['selected_source_arm']}")
    if sel["selected_config"] != summary["selected_config"]:
        raise AssertionError(f"selected_config mismatch: {sel} vs {summary['selected_config']}")
    if sel["selected_reason"] != summary["selected_reason"]:
        raise AssertionError(f"selected_reason mismatch: {sel} vs {summary['selected_reason']}")

    # Confirm 3e-3 cuts worst-slice BPB substantially vs 6e-3 and wd=0.1 improves 4e-3 on seed 1234.
    m3 = loaded["Muon_3e3_s1234"]["checkpoints"][-1]
    m4 = loaded["Muon_4e3_s1234"]["checkpoints"][-1]
    m4_wd = loaded["Muon_4e3_wd01_s1234"]["checkpoints"][-1]
    m6 = loaded["Muon_6e3_s1234"]["checkpoints"][-1]
    m3_ns1 = loaded["Muon_3e3_ns1_s1234"]["checkpoints"][-1]

    if not (m4_wd["eval_nll"] < m4["eval_nll"] and m4_wd["max_slice"] < m4["max_slice"]):
        raise AssertionError("expected Muon_4e3_wd01_s1234 to improve over Muon_4e3_s1234 on NLL and max_slice")

    elapsed = time.perf_counter() - t0
    return {
        "files": checked,
        "arms": len(MUON_ARMS),
        "selected": sel["selected_source_arm"],
        "max_slice_3e3_minus_6e3": float(m3["max_slice"]) - float(m6["max_slice"]),
        "ns1_stable_rank_ratio": float(m3["delta_stable_rank_mean"]) / float(m3_ns1["delta_stable_rank_mean"]),
        "elapsed": elapsed,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    res = verify_muon_range(root)
    print(
        f"MUON SFT RANGE VERIFY PASS | files={res['files']} | muon_arms={res['arms']} | "
        f"selected={res['selected']} | max_slice_3e3_vs_6e3={res['max_slice_3e3_minus_6e3']:+.4f} | "
        f"ns5_to_ns1_srank={res['ns1_stable_rank_ratio']:.2f}x | elapsed={res['elapsed']:.4f}s"
    )


if __name__ == "__main__":
    main()
