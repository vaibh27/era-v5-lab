#!/usr/bin/env python3
"""Synthetic replay for the indic_share alarm: false-alarm rate and time to detect, per window and tolerance.

Answers the TSAI review of #925: "give the false-alarm rate you measured on the synthetic replay, so the page severity
can be justified". Every number comes from the real `AlarmMonitor` (alarms.py rule 8) run over synthetic batches.

Batches (dry run 2's shape: 8 sequences x 2,048 = 16,384 token positions). A batch holds pieces of documents; a
document longer than a sequence is split, so a piece is at most 2,048 tokens. Native Indic document lengths are
lognormal (sigma 1.0) with each language's mean = its native tokens (Team 02's `indic_share_v1.csv`) / its documents
(Team 01's 38-pack rehearsal `pipeline_manifest.json`, the same sample-v0 parts), and languages are drawn by Team 02's
split of the 8%. Other documents: lognormal, mean 700 tokens. Two ways of building batches, both averaging 8%:

- `packed`:  the loader holds 8% in every batch (Team 02's rule): it adds Indic pieces while that brings the batch's
             Indic tokens closer to 8% of the batch, and corrects the long-run mean to 8%.
- `team6`:   Team 06's `dataio.mixture.MixtureLoader`, which holds the always-on Indic share in every batch: its proofs
             measured a worst batch 0.057 points off 8% on real shards (0.070 with skewed weights) and 0.156 points on
             synthetic shards (`teams/06-performance/jobs/2026-11-29-loader-proofs.md`, `docs/g6_w5_review_evidence/
             proofs.json`). Modelled conservatively: each batch uniform within +/- 0.16 points of the target.
- `sampled`: the loader does not hold it per batch; each piece is Indic with the probability that gives 8% of tokens
             on average.

For each (window, tolerance): pages per 100,000 batches on a clean stream (false alarms, the rule re-arms after each
excursion), and the batches from a fault to its page for: Indic lost (0%), halved (4%), drifted to 6%, doubled (16%).

    python -I teams/08-monitoring/alarms/indic_share_false_alarm.py               # the full table (about 20 seconds)
    python -I teams/08-monitoring/alarms/indic_share_false_alarm.py --batches 20000 --windows 50 --tolerances 0.01
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarms import AlarmMonitor  # noqa: E402

BATCH_TOKENS, SEQ = 16_384, 2_048
TARGET = 0.08
LENGTH_SIGMA = 1.0
OTHER_MEAN = 700
# language: (mean native document tokens, share of the 8% in points). Means: Team 02 native tokens / rehearsal documents.
INDIC = {"hi": (244, 1.97), "bn": (727, 1.01), "te": (707, 0.77), "kn": (590, 0.75), "ta": (662, 0.51),
         "mr": (615, 0.98), "gu": (708, 1.05), "sa": (2465, 0.95)}
TEAM6_WORST_POINTS = 0.16  # worst per-batch error in Team 06's proofs (0.156 points, synthetic shards), rounded up
FAULTS = {"lost (0%)": 0.0, "halved (4%)": 0.04, "drift (6%)": 0.06, "doubled (16%)": 0.16}


class Batches:
    """Synthetic per-batch native Indic shares for one way of building batches, at a given Indic target."""

    def __init__(self, mode: str, seed: int):
        self.mode, self.rng = mode, random.Random(seed)
        self.langs, self.weights = zip(*[(k, v[1]) for k, v in INDIC.items()])
        self.mean_indic, self.mean_other = self._mean_piece(True), self._mean_piece(False)
        self.offset = 0.0

    def _piece(self, mean: float) -> int:
        n = self.rng.lognormvariate(math.log(mean) - LENGTH_SIGMA ** 2 / 2, LENGTH_SIGMA)
        return max(1, min(int(n), SEQ))

    def _indic_piece(self) -> int:
        return self._piece(INDIC[self.rng.choices(self.langs, self.weights)[0]][0])

    def _mean_piece(self, indic: bool, n: int = 20_000) -> float:
        rng, self.rng = self.rng, random.Random(12345)
        mean = sum(self._indic_piece() if indic else self._piece(OTHER_MEAN) for _ in range(n)) / n
        self.rng = rng
        return mean

    def calibrate(self, target: float, n: int = 4_000) -> None:
        """For `packed`, shift the fill point so the long-run mean is the target (a loader would correct its drift)."""
        self.offset = 0.0
        if self.mode == "packed" and target > 0:
            self.offset = target - sum(self.share(target) for _ in range(n)) / n

    def share(self, target: float) -> float:
        if self.mode == "team6":
            if target <= 0:
                return 0.0
            return max(0.0, target + self.rng.uniform(-TEAM6_WORST_POINTS, TEAM6_WORST_POINTS) / 100)
        if self.mode == "packed":
            want, got = (target + self.offset) * BATCH_TOKENS, 0
            if target <= 0:
                return 0.0
            while True:
                p = self._indic_piece()
                if abs(got + p - want) < abs(got - want):
                    got += p
                else:
                    return got / BATCH_TOKENS
        # sampled: probability q that a piece is Indic, so that Indic tokens / all tokens = target on average
        if target <= 0:
            return 0.0
        q = target * self.mean_other / (self.mean_indic * (1 - target) + target * self.mean_other)
        got = total = 0
        while total < BATCH_TOKENS:
            indic = self.rng.random() < q
            p = min(self._indic_piece() if indic else self._piece(OTHER_MEAN), BATCH_TOKENS - total)
            got += p if indic else 0
            total += p
        return got / BATCH_TOKENS


def false_pages(shares, window: int, tolerance: float) -> int:
    mon = AlarmMonitor(indic_window=window, indic_tolerance=tolerance)
    return sum(1 for i, s in enumerate(shares) for a in mon.step(i, indic_share=s) if a["rule"] == "indic_share")


def time_to_page(gen: Batches, window: int, tolerance: float, fault: float, trials: int, horizon: int = 3_000):
    """Batches from the start of a fault to its page (median over trials), after a clean warm-up of one window."""
    delays = []
    for _ in range(trials):
        mon = AlarmMonitor(indic_window=window, indic_tolerance=tolerance)
        step, fired = 0, False
        for _ in range(window):  # warm-up; a page here is a false alarm, not a detection
            mon.step(step, indic_share=gen.share(TARGET))
            step += 1
        gen.calibrate(fault, n=300)
        for k in range(1, horizon + 1):
            if any(a["rule"] == "indic_share" for a in mon.step(step, indic_share=gen.share(fault))):
                delays.append(k)
                fired = True
                break
            step += 1
        gen.calibrate(TARGET, n=300)
        if not fired:
            delays.append(None)
    found = sorted(d for d in delays if d is not None)
    return (found[len(found) // 2] if found else None), len(found), len(delays)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batches", type=int, default=200_000, help="clean batches per mode for the false-alarm count")
    ap.add_argument("--windows", type=int, nargs="+", default=[50, 100, 200, 500])
    ap.add_argument("--tolerances", type=float, nargs="+", default=[0.01, 0.015, 0.02, 0.03])
    ap.add_argument("--trials", type=int, default=15, help="fault trials per cell for the time to page")
    ap.add_argument("--seed", type=int, default=925)
    a = ap.parse_args(argv)

    print(f"# indic_share synthetic replay: {a.batches:,} clean batches per mode, seed {a.seed}, target 8%, "
          f"batch {BATCH_TOKENS:,} tokens")
    for mode in ("team6", "packed", "sampled"):
        gen = Batches(mode, a.seed)
        gen.calibrate(TARGET)
        shares = [gen.share(TARGET) for _ in range(a.batches)]
        mean = sum(shares) / len(shares)
        sd = math.sqrt(sum((s - mean) ** 2 for s in shares) / len(shares))
        print(f"\n## {mode}: mean {mean * 100:.2f}%, per-batch sd {sd * 100:.2f} points")
        print("| window | tolerance | false pages per 100k batches | " + " | ".join(FAULTS) + " |")
        print("|---:|---:|---:|" + "---:|" * len(FAULTS))
        for w in a.windows:
            for tol in a.tolerances:
                rate = false_pages(shares, w, tol) * 100_000 / len(shares)
                cells = []
                for fault in FAULTS.values():
                    med, found, n = time_to_page(gen, w, tol, fault, a.trials)
                    cells.append(f"{med} ({found}/{n})" if med is not None else f"never ({found}/{n})")
                print(f"| {w} | {tol * 100:g} pt | {rate:.1f} | " + " | ".join(cells) + " |", flush=True)
    print("\nTime to page: median batches from the fault to the page (trials that paged / trials).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
