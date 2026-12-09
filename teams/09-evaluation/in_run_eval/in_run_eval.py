"""R1 (production readiness): in-run evaluation. The trainer calls `maybe_run(step, N, score_fn, stream)` after every step.

Every N steps it scores the checkpoint with the review repo's `metric_v1()` (v5/eval/metric_v1.py, #971: pooled bits per byte on the corpus-v1
validation split, per lane), under a time budget (default 540 s, so the call stays under 10 minutes), and appends ONE line to the run's
metrics stream (`metrics.jsonl`). `score_fn` is `eval_hooks.model_score_fn(model, device, autocast)` from the same repo; the trainer owns the
model, so this file loads nothing and never touches the weights.

Time budget. A fixed subset is scored at every evaluation: the first `docs_per_shard_cap` documents of every validation shard, so the numbers of
two steps compare. The cap is set once: a probe of PROBE_DOCS documents per shard is timed, then the cap is sized to fill FILL of the budget
left. It is kept in `in_run_eval_state.json` next to the stream (a restart keeps it). If a pass still runs out of time, it stops between two
score batches, writes a failed row (`inrun/timeout` 1) and halves the cap for the next evaluation. `max_docs_per_shard=` fixes the cap instead.

The trainer never stops for the evaluation: an error, a timeout or a non-finite number writes a row with `inrun/ok` 0 (the reason goes to
stderr, never NaN into the stream: Team 8's alarms stop the run on a non-finite metric) and returns. A step already in the stream with
`inrun/ok` 1 is not scored again (a restart replays the step). Row keys: `step`, `wall_time`, `validation_bpb` (the pooled number, the key
Team 8's val_regression alarm reads), `inrun/bpb/<lane>`, `inrun/{ok,seconds,docs,tokens,bytes,docs_per_shard_cap,timeout}`, and the
stage values used: `inrun/window` (tokens per scored window, the run's sequence length) and `inrun/batch` (windows per score_fn call).

Stage values (TSAI, 6 Dec): `window` and `batch` have no default here. The trainer passes its own; a call without them stops at once
(`maybe_run` checks them before its step test, so even a step that is not scored stops), never silently scoring another window.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

PREFIX = "inrun"
BUDGET_S = 540.0
PROBE_DOCS = 4
FILL = 0.7
STATE = "in_run_eval_state.json"
TAIL = 4 << 20


class OutOfTime(Exception):
    """The deadline passed between two score batches."""


def default_metric() -> Callable:
    from v5.eval.metric_v1 import metric_v1   # the review repo's production code; it is not in this repo
    return metric_v1


def guarded(score_fn: Callable, deadline: float, clock: Callable[[], float]) -> Callable:
    def score(inp, tgt, valid):
        if clock() >= deadline:
            raise OutOfTime()
        return score_fn(inp, tgt, valid)
    return score


def load_cap(path: Path) -> Optional[int]:
    try:
        return int(json.loads(path.read_text(encoding="utf-8"))["docs_per_shard_cap"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_cap(path: Path, cap: int) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"docs_per_shard_cap": cap}), encoding="utf-8")
    os.replace(tmp, path)


def done(stream: Path, step: int) -> bool:
    """True when the last TAIL bytes of the stream hold a scored row (inrun/ok 1) of this step."""
    if not stream.is_file():
        return False
    with stream.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - TAIL))
        data = f.read()
    for line in data.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue   # half a line (a crash during a write), or the cut start of the tail
        if isinstance(row, dict) and row.get("step") == step and row.get(f"{PREFIX}/ok") == 1.0:
            return True
    return False


def append(stream: Path, row: dict) -> None:
    """One write of one line; a line left half-written by a crash gets a newline first, so the new row stays a line of its own."""
    stream.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if stream.is_file() and stream.stat().st_size > 0:
        with stream.open("rb") as f:
            f.seek(-1, 2)
            torn = f.read(1) != b"\n"
    with stream.open("a", encoding="utf-8") as f:
        f.write(("\n" if torn else "") + json.dumps(row, sort_keys=True) + "\n")


def check_sizes(window, batch) -> None:
    """The stage values must be given and be positive whole numbers: no default stands in for the run's own."""
    for name, value in (("window", window), ("batch", batch)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"in_run_eval: {name} must be a positive integer given by the trainer (the run's own value), got {value!r}")


def sizes(window: int, batch: int) -> dict:
    return {f"{PREFIX}/window": window, f"{PREFIX}/batch": batch}


def ok_row(step: int, res: dict, seconds: float, cap: Optional[int], window: int, batch: int) -> dict:
    row = {"step": step, "wall_time": round(time.time(), 3), "validation_bpb": float(res["bpb"]), f"{PREFIX}/ok": 1.0,
           f"{PREFIX}/seconds": round(seconds, 3), f"{PREFIX}/docs": sum(res["docs"].values()),
           f"{PREFIX}/tokens": sum(res["tokens"].values()), f"{PREFIX}/bytes": sum(res["bytes"].values()), **sizes(window, batch)}
    if cap is not None:
        row[f"{PREFIX}/docs_per_shard_cap"] = cap
    for lane, value in sorted(res["per_lane"].items()):
        row[f"{PREFIX}/bpb/{lane}"] = float(value)
    return row


def failed_row(step: int, seconds: float, cap: Optional[int], timeout: bool, window: int, batch: int) -> dict:
    row = {"step": step, "wall_time": round(time.time(), 3), f"{PREFIX}/ok": 0.0, f"{PREFIX}/seconds": round(seconds, 3),
           f"{PREFIX}/timeout": 1.0 if timeout else 0.0, **sizes(window, batch)}
    if cap is not None:
        row[f"{PREFIX}/docs_per_shard_cap"] = cap
    return row


def in_run_eval(step: int, score_fn: Callable, stream, *, window: int, batch: int, budget_s: float = BUDGET_S,
                metric_fn: Optional[Callable] = None, max_docs_per_shard: Optional[int] = None, lanes=None, manifests=None,
                clock: Callable[[], float] = time.monotonic) -> dict:
    """Score the checkpoint behind `score_fn` and append one row for `step` to `stream`. Returns the row; never raises for an evaluation error.

    `window` (the run's sequence length) and `batch` (windows per score_fn call) are the run's own values and have no default; a
    missing or invalid one raises at once (a wiring error, not an evaluation error)."""
    check_sizes(window, batch)
    stream = Path(stream)
    if done(stream, step):
        return {"step": step, "skipped": True}
    metric_fn = metric_fn or default_metric()
    t0 = clock()
    deadline = t0 + budget_s
    state = stream.with_name(STATE)
    cap = max_docs_per_shard if max_docs_per_shard is not None else load_cap(state)
    kw = dict(manifests=manifests, window=window, batch=batch, lanes=lanes)
    try:
        if cap is None:
            metric_fn(guarded(score_fn, deadline, clock), max_docs_per_shard=PROBE_DOCS, **kw)
            used = clock() - t0
            cap = max(PROBE_DOCS, int(FILL * max(budget_s - used, 0.0) / max(used / PROBE_DOCS, 1e-9)))
            save_cap(state, cap)
        res = metric_fn(guarded(score_fn, deadline, clock), max_docs_per_shard=cap, **kw)
        if not math.isfinite(float(res["bpb"])):
            raise ArithmeticError("bits per byte is not finite")
        row = ok_row(step, res, clock() - t0, cap, window, batch)
    except OutOfTime:
        if cap is not None and max_docs_per_shard is None:
            save_cap(state, max(PROBE_DOCS, cap // 2))
        row = failed_row(step, clock() - t0, cap, True, window, batch)
        print(f"in_run_eval step {step}: out of time after {row[f'{PREFIX}/seconds']} s (budget {budget_s} s)", file=sys.stderr)
    except Exception as exc:   # the trainer must not stop for its evaluation
        row = failed_row(step, clock() - t0, cap, False, window, batch)
        print(f"in_run_eval step {step}: {type(exc).__name__}: {exc}", file=sys.stderr)
    append(stream, row)
    return row


def maybe_run(step: int, every_n: int, score_fn: Callable, stream, *, window: int, batch: int, **kw) -> Optional[dict]:
    """The trainer's call after each step: scores when step is a multiple of every_n (step 0 too: the near-random baseline).

    `window` and `batch` are checked on every call, before the step test, so a trainer that does not pass the run's own values
    stops at its first call instead of at the first scored step."""
    check_sizes(window, batch)
    if every_n <= 0 or step % every_n:
        return None
    return in_run_eval(step, score_fn, stream, window=window, batch=batch, **kw)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score one checkpoint and append the row to the metrics stream.")
    p.add_argument("--stream", required=True, help="the run's metrics.jsonl")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--factory", required=True, help="module:function, called as function(checkpoint, device), returns score_fn")
    p.add_argument("--device", default="cuda")
    p.add_argument("--budget-s", type=float, default=BUDGET_S)
    p.add_argument("--window", type=int, required=True, help="tokens per scored window: the run's sequence length (no default)")
    p.add_argument("--batch", type=int, required=True, help="windows per score_fn call (no default)")
    p.add_argument("--max-docs-per-shard", type=int, default=None)
    p.add_argument("--lanes", default=None, help="comma-separated lanes (default: all)")
    return p


def main(argv=None, metric_fn: Optional[Callable] = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    try:
        check_sizes(a.window, a.batch)
    except ValueError as e:
        ap.error(str(e))
    module, _, name = a.factory.partition(":")
    score_fn = getattr(importlib.import_module(module), name)(a.checkpoint, a.device)
    row = in_run_eval(a.step, score_fn, a.stream, budget_s=a.budget_s, metric_fn=metric_fn, window=a.window, batch=a.batch,
                      max_docs_per_shard=a.max_docs_per_shard, lanes=a.lanes.split(",") if a.lanes else None)
    print(json.dumps(row, sort_keys=True))
    return 1 if row.get(f"{PREFIX}/ok") == 0.0 else 0


if __name__ == "__main__":
    sys.exit(main())
