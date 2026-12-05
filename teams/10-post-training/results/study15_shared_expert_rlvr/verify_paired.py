"""Recompute the saved problem-paired intervals from public aggregate counts."""
import argparse
import json
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTECTED = "S15B_W8_NoGate_NoShared_Dyn"
DYNAMIC = "S15B_BF16_Dyn_s4242"
REPLAY = "S15B_BF16_R3_s4242"
FOLLOWUP_PAIRS = (
    (PROTECTED, "Base"), (PROTECTED, "S15_BF16_Dyn"),
    (PROTECTED, "S15_W8_All"), (PROTECTED, "S15_W8_NoGate_NoShared_R3"),
    (DYNAMIC, REPLAY), (DYNAMIC, "Base_s4242"), (REPLAY, "Base_s4242"),
)

REPLAY_PROTECTED = "S15_W8_NoGate_NoShared_R3"
FIRST_ARMS = ("S15_BF16_Dyn", "S15_BF16_R3", "S15_W8_All", "S15_W8_NoGate_R3", REPLAY_PROTECTED)
FIRST_PAIRS = tuple((arm, "Base") for arm in FIRST_ARMS) + tuple(
    (REPLAY_PROTECTED, arm) for arm in ("S15_BF16_Dyn", "S15_W8_NoGate_R3", "S15_W8_All")
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Use the independent repeat for the follow-up arms")
    followup = "replication" if parser.parse_args().repeat else "study15b"
    expected = json.loads((ROOT / followup / "paired.json").read_text())
    n, k, draws, seed = 64, 4, 10000, 2911
    if (expected["resamples"], expected["bootstrap_seed"]) != (draws, seed):
        raise ValueError("Bootstrap configuration changed")
    rng = random.Random(seed)
    # Each original contrast restarted the same RNG on the same ordered cohort.
    indices = np.fromiter((rng.randrange(n) for _ in range(n * draws)),
                          dtype=np.intp, count=n * draws).reshape(draws, n)
    pairs = FIRST_PAIRS + FOLLOWUP_PAIRS
    counts = {}
    cohorts = set()
    for arm in sorted({arm for pair in pairs for arm in pair}):
        folder = followup if arm.startswith("S15B_") or arm == "Base_s4242" else "study15"
        record = json.loads((ROOT / folder / (arm + ".json")).read_text())
        ev = record["evaluation"]
        values = ev["success_counts"]
        if (record["arm"] != arm or ev["problems"] != n or ev["samples"] != n*k
                or len(values) != n or any(type(v) is not int or not 0 <= v <= k for v in values)):
            raise ValueError(f"Invalid counts for {arm}")
        cohorts.add(ev["ordered_cohort_sha256"])
        counts[arm] = np.array(values)
    if len(cohorts) != 1:
        raise ValueError("Cohort mismatch")
    actual = {}
    for a, b in pairs:
        ca, cb = counts[a], counts[b]
        results = {}
        for metric, diffs in (("pass1", (ca - cb) / k),
                              ("pass4", (ca > 0).astype(int) - (cb > 0).astype(int))):
            means = np.sort(diffs[indices].mean(axis=1))
            results[metric] = dict(n=n, mean=float(diffs.mean()),
                                   ci95=means[[249, 9749]].tolist())
        actual[f"{a} vs {b}"] = results
    first = json.loads((ROOT / "study15/results.json").read_text())["paired"]
    if len(first) != 8 or len(expected["comparisons"]) != 7:
        raise ValueError("Expected eight original comparisons and seven follow-up comparisons")
    if actual != {**first, **expected["comparisons"]}:
        raise ValueError("Recomputed paired intervals differ from the saved results")
    print("15 contrasts, 30 intervals, 64 paired problems, 10000 resamples: exact match")


if __name__ == "__main__":
    main()
