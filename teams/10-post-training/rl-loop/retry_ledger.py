"""RL-14: scoring with an attempt cap and an audit ledger.

Only an INFRASTRUCTURE failure (an exception that carries `infrastructure = True`: the scorer broke, not the model) is retried, by
re-scoring the same completion, up to `attempt_cap` attempts in all. A model failure (a wrong answer, a timeout of the candidate) is a
final result of attempt 0 and is never retried or replaced, so failures stay in the group statistics. Every attempt is recorded; the
group statistics of a task come from its ORIGINAL attempt (`original_group`), and `audit()` reports attempts, retries, failures and
capped tasks per (source, language). A sample still failing at the cap raises RetryExhausted: it is never scored 0 and never silently dropped.
"""
from __future__ import annotations


class RetryExhausted(RuntimeError):
    pass


class RetryLedger:
    def __init__(self, attempt_cap: int = 2):
        if not isinstance(attempt_cap, int) or isinstance(attempt_cap, bool) or attempt_cap < 1:
            raise ValueError(f"attempt_cap must be an integer >= 1, got {attempt_cap!r}")
        self.cap, self.rows = attempt_cap, []

    def record(self, task: str, source: str, language: str, attempt: int, sample: int, outcome: str, reward):
        self.rows.append({"task": task, "source": source, "language": language, "attempt": attempt, "sample": sample,
                          "outcome": outcome, "reward": reward})

    def should_retry(self, task: str) -> bool:
        attempts = {r["attempt"] for r in self.rows if r["task"] == task}
        return bool(attempts) and max(attempts) + 1 < self.cap

    def original_group(self, task: str) -> list:
        """Rewards of attempt 0, failures included (None for an unscored infrastructure row), in sample order."""
        return [r["reward"] for r in sorted((r for r in self.rows if r["task"] == task and r["attempt"] == 0), key=lambda r: r["sample"])]

    def audit(self, by=("source", "language")) -> dict:
        out = {}
        for r in self.rows:
            key = tuple(r[b] for b in by)
            d = out.setdefault(key, {"attempts": 0, "retries": 0, "failed": 0, "tasks": set(), "capped_tasks": set()})
            d["attempts"] += 1
            d["retries"] += r["attempt"] > 0
            d["failed"] += r["outcome"] != "correct"
            d["tasks"].add(r["task"])
        for t in {r["task"] for r in self.rows}:
            if not self.should_retry(t):
                first = next(r for r in self.rows if r["task"] == t)
                out[tuple(first[b] for b in by)]["capped_tasks"].add(t)
        return {k: {**v, "tasks": len(v["tasks"]), "capped_tasks": len(v["capped_tasks"])} for k, v in out.items()}


def score_group(ledger: RetryLedger, task: str, source: str, language: str, samples, score_one) -> list[float]:
    """Score every sample of one group with score_one(sample) -> reward. An infrastructure failure is retried up to ledger.cap attempts;
    each attempt is recorded. Returns the group's rewards in sample order, each the first successful attempt of that sample."""
    out = []
    for i, sample in enumerate(samples):
        for attempt in range(ledger.cap):
            try:
                reward = float(score_one(sample))
            except Exception as exc:  # noqa: BLE001
                if not getattr(exc, "infrastructure", False):
                    raise
                ledger.record(task, source, language, attempt, i, "infrastructure", None)
                continue
            ledger.record(task, source, language, attempt, i, "correct" if reward == 1.0 else "incorrect", reward)
            out.append(reward)
            break
        else:
            raise RetryExhausted(f"{task}: sample {i} failed in the scorer for {ledger.cap} attempts; it is not scored 0 and not dropped silently")
    return out
