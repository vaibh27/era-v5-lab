"""Verify Study 19 checksums, step invariants, and all 10 paired bootstrap contrasts (10,000 resamples)."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time

import numpy as np

ARMS = ("Base", "R3_TIS", "R3_TIS_HighTemp", "ESRL_TIS", "ESRL_NoAnchor_TIS")
SEED = 7777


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
    if checked != 8:
        raise AssertionError(f"expected 8 checksummed JSON artifacts, got {checked}")
    return checked


def verify_study19(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    out_dir = root / "out"
    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    if run["phase"] != "complete" or tuple(run["completed"]) != ARMS:
        raise AssertionError(f"incomplete run metadata: {run}")

    reports = {name: json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8")) for name in ARMS}
    cohorts = {r["evaluation"]["ordered_cohort_sha256"] for r in reports.values()}
    if len(cohorts) != 1:
        raise AssertionError(f"mismatched held-out cohorts: {cohorts}")

    profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, report in reports.items():
        ev = report["evaluation"]
        counts = np.array(ev["success_counts"], dtype=np.int64)
        if counts.shape != (64,) or not ((0 <= counts) & (counts <= 4)).all():
            raise AssertionError(f"{name}: invalid success_counts")
        if ev["pass1"] != counts.sum() / 256 or ev["pass4"] != (counts > 0).sum() / 64:
            raise AssertionError(f"{name}: pass@k mismatch")
        if sum(ev["outcomes"].values()) != 256 or int(counts.sum()) != int(ev["outcomes"].get("pass", 0)):
            raise AssertionError(f"{name}: outcome count mismatch")
        if ev["extractable"] != (256 - ev["outcomes"].get("no_code", 0)) / 256:
            raise AssertionError(f"{name}: extractable rate mismatch")
        if ev["temperature"] != 0.7:
            raise AssertionError(f"{name}: expected eval temperature 0.7, got {ev['temperature']}")

        steps = report["steps"]
        expected_steps = 0 if name == "Base" else 12
        if len(steps) != expected_steps:
            raise AssertionError(f"{name}: expected {expected_steps} steps, got {len(steps)}")

        cumulative = 0
        for idx, step in enumerate(steps, start=1):
            if step["step"] != idx or step["rollouts"] != 32:
                raise AssertionError(f"{name}: step header mismatch at {idx}")
            if not 0 <= step["mixed_groups"] <= 8:
                raise AssertionError(f"{name}: invalid mixed_groups at {idx}")
            cumulative += 2 * int(step["mixed_groups"] > 0)
            if cumulative != step["optimizer_updates"]:
                raise AssertionError(f"{name}: cumulative optimizer_updates mismatch at {idx}")
            if step["rollout_temperature"] != (1.0 if name == "R3_TIS_HighTemp" else 0.7):
                raise AssertionError(f"{name}: rollout temperature mismatch at {idx}")
            if sum(step["rollout_outcomes"].values()) != 32:
                raise AssertionError(f"{name}: rollout outcome total != 32 at {idx}")
            if name.startswith("ESRL"):
                if not (0.0 <= step["route_jaccard_vs_det"] < 1.0 and 0.0 < step["sigma_mean"] <= 0.4):
                    raise AssertionError(f"{name}: ESRL routing telemetry out of range at {idx}")
            else:
                if step["route_jaccard_vs_det"] != 1.0 or step["sigma_mean"] != 0.0:
                    raise AssertionError(f"{name}: deterministic arm reported perturbation at {idx}")
            if step["epochs"]:
                if step["teacher_route_flip_rate"] != 0.0 or len(step["epochs"]) != 2:
                    raise AssertionError(f"{name}: replay flip or epoch mismatch at {idx}")
                if not all(ep["teacher_route_flip_rate"] == 0.0 and ep["tokens"] > 0 for ep in step["epochs"]):
                    raise AssertionError(f"{name}: epoch invariant failed at {idx}")
            else:
                if any(step[k] is not None for k in ("teacher_route_flip_rate", "tis_clip_frac", "loss_ep1", "loss_ep2")):
                    raise AssertionError(f"{name}: non-null optimizer stats on zero-mixed-group step {idx}")

        if cumulative != report["optimizer_updates"]:
            raise AssertionError(f"{name}: final optimizer_updates mismatch")
        if report["total_mixed_groups"] != sum(s["mixed_groups"] for s in steps):
            raise AssertionError(f"{name}: total_mixed_groups mismatch")
        profiles[name] = (counts / 4.0, (counts > 0).astype(np.float64))

    draws = random.Random(SEED)
    rows = np.array([draws.choices(range(64), k=64) for _ in range(10_000)])
    paired = json.loads((out_dir / "paired.json").read_text(encoding="utf-8"))
    pairs = list(combinations(ARMS, 2))
    if len(paired) != len(pairs):
        raise AssertionError(f"expected {len(pairs)} paired contrasts, got {len(paired)}")

    for a, b in pairs:
        for endpoint, x, y in zip(("pass1", "pass4"), profiles[a], profiles[b], strict=True):
            delta = x - y
            rec = paired[f"{a} vs {b}"][endpoint]
            if not math.isclose(rec["delta"], float(delta.mean()), rel_tol=0.0, abs_tol=1e-15):
                raise AssertionError(f"{a} vs {b} {endpoint}: delta mismatch")
            if rec["gained_problems"] != int((delta > 0).sum()) or rec["lost_problems"] != int((delta < 0).sum()):
                raise AssertionError(f"{a} vs {b} {endpoint}: gained/lost mismatch")
            low, high = np.quantile(delta[rows].mean(1), (0.025, 0.975))
            if not all(math.isclose(u, v, rel_tol=0.0, abs_tol=1e-14)
                       for u, v in zip((low, high), rec["ci95"], strict=True)):
                raise AssertionError(f"{a} vs {b} {endpoint}: ci95 mismatch")

    esrl_vs_r3 = paired["R3_TIS vs ESRL_TIS"]["pass1"]
    esrl_vs_base = paired["Base vs ESRL_TIS"]["pass1"]
    adopted = (-esrl_vs_r3["delta"] >= 0.02) and (-esrl_vs_base["ci95"][1] > 0.0)
    if adopted:
        raise AssertionError("expected preregistered adoption gate to hold ESRL")

    elapsed = time.perf_counter() - t0
    return {
        "files": checked,
        "arms": len(ARMS),
        "pairs": len(pairs),
        "intervals": len(pairs) * 2,
        "esrl_minus_r3_pp": -esrl_vs_r3["delta"] * 100.0,
        "esrl_adopted": adopted,
        "elapsed": elapsed,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    res = verify_study19(root)
    print(
        f"STUDY 19 VERIFY PASS | files={res['files']} | arms={res['arms']} | "
        f"pairs={res['pairs']} | intervals={res['intervals']} | "
        f"esrl_minus_r3=+{res['esrl_minus_r3_pp']:.4f}pp | adopted={res['esrl_adopted']} | "
        f"elapsed={res['elapsed']:.4f}s"
    )


if __name__ == "__main__":
    main()
