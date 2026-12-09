"""Verify Study 16 checksums, aggregate tables, equal-proficiency interpolation, and FP64 SST projection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

ARMS = ("DT_B1_ref", "FullFT_mlp", "SST_r90", "RandSub_r90", "SST_r95")
PROJECTED_ARMS = ("SST_r90", "RandSub_r90", "SST_r95")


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
    if checked != 6:
        raise AssertionError(f"expected 6 checksummed JSON artifacts, got {checked}")
    return checked


def interpolate_at_nll(checkpoints: list[dict], target_nll: float) -> dict | None:
    for prev, curr in zip(checkpoints, checkpoints[1:], strict=False):
        n0, n1 = float(prev["eval_nll"]), float(curr["eval_nll"])
        if n0 >= target_nll >= n1 and n0 > n1:
            alpha = (n0 - target_nll) / (n0 - n1)
            slices = {
                k: float(prev["delta_bpb_by_slice"][k])
                + alpha * (float(curr["delta_bpb_by_slice"][k]) - float(prev["delta_bpb_by_slice"][k]))
                for k in prev["delta_bpb_by_slice"]
            }
            return {
                "step_interp": prev["step"] + alpha * (curr["step"] - prev["step"]),
                "delta_bpb_all": float(prev["delta_bpb_all"])
                + alpha * (float(curr["delta_bpb_all"]) - float(prev["delta_bpb_all"])),
                "max_slice": max(slices.values()),
                "slices_over_0_05": sum(1 for v in slices.values() if v > 0.05),
            }
    return None


def verify_aggregates(root: Path) -> dict:
    out_dir = root / "out"
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "DONE":
        raise AssertionError(f"unexpected summary status: {summary['status']}")

    dt_final = summary["checkpoints"]["DT_B1_ref"][-1]
    target_nll = float(dt_final["eval_nll"])
    max_projected_leak = 0.0
    max_gram_error = 0.0
    arm_finals: dict[str, dict] = {}

    for arm in ARMS:
        arm_data = json.loads((out_dir / f"{arm}.json").read_text(encoding="utf-8"))
        if arm_data["optimizer_steps"] != 243:
            raise AssertionError(f"{arm}: expected 243 steps, got {arm_data['optimizer_steps']}")
        traj = arm_data["trajectory"]
        if len(traj) != 243:
            raise AssertionError(f"{arm}: expected 243 trajectory rows, got {len(traj)}")
        for idx, row in enumerate(traj, start=1):
            if row["step"] != idx or not math.isfinite(row["loss"]):
                raise AssertionError(f"{arm}: non-consecutive or non-finite loss at step {idx}")
        for name, val in arm_data["frozen_parameter_checks"].items():
            if val is not True:
                raise AssertionError(f"{arm}: frozen check {name} failed ({val})")
        if arm_data["checkpoints"] != summary["checkpoints"][arm]:
            raise AssertionError(f"{arm}: checkpoints differ between {arm}.json and summary.json")
        if arm_data.get("basis_orthogonality_max_abs") is not None:
            gram = float(arm_data["basis_orthogonality_max_abs"])
            if gram > 1e-14:
                raise AssertionError(f"{arm}: Gram error {gram:.3e} > 1e-14")
            max_gram_error = max(max_gram_error, gram)
        if arm in PROJECTED_ARMS:
            for ckpt in arm_data["checkpoints"]:
                leak = float(ckpt["leak"])
                if leak > 1e-5:
                    raise AssertionError(f"{arm} step {ckpt['step']}: leak {leak:.3e} > 1e-5")
                max_projected_leak = max(max_projected_leak, leak)
        arm_finals[arm] = arm_data["checkpoints"][-1]

    # Verify headline comparisons.
    fullft = arm_finals["FullFT_mlp"]
    sst90 = arm_finals["SST_r90"]
    rand90 = arm_finals["RandSub_r90"]
    if not (
        fullft["eval_nll"] < dt_final["eval_nll"]
        and fullft["delta_bpb_all"] < dt_final["delta_bpb_all"]
        and fullft["max_slice"] < dt_final["max_slice"]
        and fullft["slices_over_0.05"] < dt_final["slices_over_0.05"]
        and fullft["weight_fro"] < dt_final["weight_fro"]
        and fullft["closed"] == dt_final["closed"] == 27
    ):
        raise AssertionError("FullFT_mlp dominance assertions failed")
    if not (
        rand90["eval_nll"] < sst90["eval_nll"]
        and rand90["delta_bpb_all"] < sst90["delta_bpb_all"]
        and rand90["max_slice"] < sst90["max_slice"]
        and rand90["spectral_r90_leak"] > 0.95
        and sst90["leak"] < 1e-6
    ):
        raise AssertionError("RandSub_r90 vs SST_r90 causal control assertions failed")

    fullft_matched = interpolate_at_nll(summary["checkpoints"]["FullFT_mlp"], target_nll)
    if fullft_matched is None:
        raise AssertionError("FullFT_mlp did not cross DT_B1_ref target NLL")
    for arm in PROJECTED_ARMS:
        if interpolate_at_nll(summary["checkpoints"][arm], target_nll) is not None:
            raise AssertionError(f"{arm} unexpectedly crossed DT_B1_ref target NLL")

    return {
        "target_nll": target_nll,
        "max_projected_leak": max_projected_leak,
        "max_gram_error": max_gram_error,
        "fullft_matched": fullft_matched,
        "finals": arm_finals,
    }


def verify_projector_cpu() -> dict:
    import torch
    import sst_projector

    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    weights = {
        "w0": torch.randn(64, 32, generator=gen, dtype=torch.float32) * 0.5,
        "w1": torch.randn(32, 64, generator=gen, dtype=torch.float32) * 0.5,
    }
    proj = sst_projector.Projector(
        list(weights.items()), fraction=0.90, random_seed=None, spectral_fraction=0.90
    )
    gram_err = proj.orthogonality_error()
    if gram_err > 1e-14:
        raise AssertionError(f"CPU projector Gram error {gram_err:.3e} > 1e-14")

    for step in range(10):
        snaps = proj.snapshot(weights)
        for name, param in weights.items():
            param.add_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.01)
        proj.writeback(weights, snaps)

    metrics = proj.metrics(weights)
    if metrics["leak"] > 1e-5 or metrics["weight_fro"] <= 0.0:
        raise AssertionError(f"CPU projector leak check failed: {metrics}")
    return {"gram_err": gram_err, "leak": metrics["leak"], "seconds": time.perf_counter() - t0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Study 16 artifacts and FP64 SST projector.")
    parser.add_argument("--skip-torch", action="store_true", help="Skip the synthetic CPU torch projector check.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    n_files = verify_checksums(root)
    agg = verify_aggregates(root)
    fm = agg["fullft_matched"]

    print(f"SHA-256 verified: {n_files}/6 JSON artifacts OK")
    print(f"DT_B1_ref target NLL: {agg['target_nll']:.6f}")
    print(
        f"FullFT_mlp at matched NLL (step ~{fm['step_interp']:.1f}): "
        f"dBPB={fm['delta_bpb_all']:+.6f}, worst_slice={fm['max_slice']:+.6f}, "
        f"slices>0.05={fm['slices_over_0_05']}/15"
    )
    print(
        f"Projected arms max leak: {agg['max_projected_leak']:.3e} "
        f"(max Gram err: {agg['max_gram_error']:.3e})"
    )
    for arm in ARMS:
        f = agg["finals"][arm]
        print(
            f"  {arm:<12} nll={f['eval_nll']:.6f} closed={f['closed']}/32 "
            f"rep={100*f['rep_rate']:5.1f}% dBPB={f['delta_bpb_all']:+.6f} "
            f"max_slice={f['max_slice']:+.6f} over0.05={f['slices_over_0.05']}/15 "
            f"fro={f['weight_fro']:.2f} leak={f['leak']:.3e}"
        )

    if not args.skip_torch:
        cpu = verify_projector_cpu()
        print(
            f"CPU FP64 projector check (10 steps, 64x32 + 32x64): "
            f"gram={cpu['gram_err']:.3e}, leak={cpu['leak']:.3e}, elapsed={cpu['seconds']:.3f}s"
        )
    print("STUDY 16 VERIFY PASS")


if __name__ == "__main__":
    main()
