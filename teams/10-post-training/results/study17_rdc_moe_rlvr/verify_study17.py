"""Verify Study 17 checksums, paired bootstrap contrasts, forensic collapse metrics, and rdc.py."""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time

ARMS = ("Base", "Dyn_TIS", "R3_TIS", "RDC_q20_TIS", "RandDrop_q20_TIS")
SEED = 7777
K = 4


def verify_checksums(root: Path) -> int:
    manifest = root / "SHA256SUMS.txt"
    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    checked = 0
    for line in lines:
        expected, rel = line.split(None, 1)
        actual = hashlib.sha256((root / rel.strip()).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"checksum mismatch for {rel}: {actual} != {expected}")
        checked += 1
    if checked != 8:
        raise AssertionError(f"expected 8 checksummed JSON artifacts, got {checked}")
    return checked


def replay_paired(evals: dict[str, dict]) -> dict:
    import torch

    generator = random.Random(SEED)
    indices = torch.tensor([generator.choices(range(64), k=64) for _ in range(10_000)])
    output = {}
    for a, b in combinations(ARMS, 2):
        x = torch.tensor(evals[a]["success_counts"])
        y = torch.tensor(evals[b]["success_counts"])
        pair = {}
        for endpoint, diffs in (("pass1", (x - y).double() / K),
                                ("pass4", (x > 0).double() - (y > 0).double())):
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


def verify_aggregates(root: Path) -> tuple[dict, dict]:
    out_dir = root / "out"
    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    if run["phase"] != "complete" or run["completed"] != list(ARMS):
        raise AssertionError(f"unexpected run status: {run}")

    arm_data = {a: json.loads((out_dir / f"{a}.json").read_text(encoding="utf-8")) for a in ARMS}
    cohorts = {arm_data[a]["evaluation"]["ordered_cohort_sha256"] for a in ARMS}
    if len(cohorts) != 1:
        raise AssertionError(f"cohort mismatch across arms: {cohorts}")

    for a in ARMS[1:]:
        steps = arm_data[a]["steps"]
        if len(steps) != 12:
            raise AssertionError(f"{a}: expected 12 batches, got {len(steps)}")
        for s in steps:
            for ep in s["epochs"]:
                if not all(math.isfinite(ep[k]) for k in ("loss", "grad_norm", "k3", "d_route_mean")):
                    raise AssertionError(f"{a} step {s['step']} ep {ep['epoch']}: nonfinite telemetry")
                if a == "R3_TIS" and ep["topk_flip"] != 0.0:
                    raise AssertionError(f"R3_TIS had nonzero flip rate: {ep['topk_flip']}")

    # Forensic checks on RDC_q20_TIS collapse mechanism.
    rdc_epochs = [ep for s in arm_data["RDC_q20_TIS"]["steps"] for ep in s["epochs"]]
    rdc_dropped = sum(ep["responses"] - ep["retained_responses"] for ep in rdc_epochs)
    rdc_total = sum(ep["responses"] for ep in rdc_epochs)
    rdc_pos_loss = sum(1 for ep in rdc_epochs if ep["loss"] > 0)
    s7_rdc = arm_data["RDC_q20_TIS"]["steps"][6]["epochs"]
    s9_rdc = arm_data["RDC_q20_TIS"]["steps"][8]
    if not (rdc_dropped == 12 and rdc_total == 24 and rdc_pos_loss == 5):
        raise AssertionError(f"unexpected RDC drop/loss counts: {rdc_dropped}/{rdc_total}, pos={rdc_pos_loss}")
    if not (s7_rdc[0]["loss"] < 0 and s7_rdc[1]["loss"] > 0):
        raise AssertionError(f"expected Step 7 epoch sign flip in RDC_q20_TIS: {s7_rdc}")
    if not (s9_rdc["extractable"] == 0.0 and s9_rdc["mean_tokens"] < 6.0):
        raise AssertionError(f"expected Step 9 collapse in RDC_q20_TIS: {s9_rdc}")

    saved_paired = json.loads((out_dir / "paired.json").read_text(encoding="utf-8"))
    replayed = replay_paired({a: arm_data[a]["evaluation"] for a in ARMS})
    if len(saved_paired) != 10 or set(saved_paired) != set(replayed):
        raise AssertionError("paired contrast keys mismatch")
    for key, val in saved_paired.items():
        for metric in ("pass1", "pass4"):
            a_m, b_m = val[metric], replayed[key][metric]
            if (
                abs(a_m["delta"] - b_m["delta"]) > 1e-12
                or abs(a_m["ci95"][0] - b_m["ci95"][0]) > 1e-12
                or abs(a_m["ci95"][1] - b_m["ci95"][1]) > 1e-12
                or a_m["gained_problems"] != b_m["gained_problems"]
                or a_m["lost_problems"] != b_m["lost_problems"]
            ):
                raise AssertionError(f"paired replay mismatch on {key} {metric}: {a_m} vs {b_m}")

    return arm_data, saved_paired


def verify_rdc_cpu() -> float:
    import torch
    import rdc

    t0 = time.perf_counter()
    rollout = torch.tensor([[[[0, 1], [0, 1]], [[2, 3], [2, 3]]]])
    policy = torch.tensor([[[[0, 1], [0, 1]], [[0, 1], [2, 3]]]])
    mask = torch.tensor([[True, True], [True, True]])
    d = rdc.route_drift(rollout, policy, mask, experts=4)
    if not (abs(float(d[0]) - 0.0) < 1e-7 and abs(float(d[1]) - 0.5) < 1e-7):
        raise AssertionError(f"unexpected route_drift: {d}")
    keep, buckets = rdc.selection(torch.tensor([10, 20, 30, 40]), torch.tensor([0.1, 0.9, 0.2, 0.8]))
    if int(keep.sum()) != 2 or buckets != ((2, 1), (2, 1)):
        raise AssertionError(f"unexpected small-batch bucket rounding: keep={keep}, buckets={buckets}")
    return time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Study 17 artifacts, paired CIs, and rdc.py.")
    parser.add_argument("--skip-rdc-unit", action="store_true", help="Skip CPU rdc.py unit check.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    n_files = verify_checksums(root)
    arm_data, saved_paired = verify_aggregates(root)
    print(f"SHA-256 verified: {n_files}/8 JSON artifacts OK")
    print("Paired bootstrap verified: 10 contrasts, 20 exact 95% CIs OK")
    for a in ARMS:
        ev = arm_data[a]["evaluation"]
        solves = sum(ev["success_counts"])
        probs = sum(1 for c in ev["success_counts"] if c > 0)
        upd = arm_data[a]["optimizer_updates"]
        print(
            f"  {a:<17} pass@1={100*ev['pass1']:6.2f}% ({solves:2d}/256) "
            f"pass@4={100*ev['pass4']:6.2f}% ({probs:2d}/64) "
            f"ext={100*ev['extractable']:6.2f}% trunc={100*ev['truncation']:5.2f}% upd={upd:2d}"
        )
    for k in ("Dyn_TIS vs R3_TIS", "R3_TIS vs RDC_q20_TIS", "R3_TIS vs RandDrop_q20_TIS", "RDC_q20_TIS vs RandDrop_q20_TIS"):
        p1 = saved_paired[k]["pass1"]
        print(
            f"  contrast {k:<32}: pass@1={100*p1['delta']:+6.2f} pp "
            f"[{100*p1['ci95'][0]:+6.2f}, {100*p1['ci95'][1]:+6.2f}] "
            f"(+{p1['gained_problems']}/-{p1['lost_problems']})"
        )
    if not args.skip_rdc_unit:
        dt = verify_rdc_cpu()
        print(f"CPU rdc.py unit check passed in {dt:.4f}s")
    print("STUDY 17 VERIFY PASS")


if __name__ == "__main__":
    main()
