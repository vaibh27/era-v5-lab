#!/usr/bin/env python3
"""Does a job request for the next stage pass its run's gates? (TSAI's reviews of #893 and #1118, 30 Nov.)

A request for the next stage must name the run it follows, on a line of its text block:

    Follows:         teams/05-architecture/results/<run folder>

This check refuses the request when:
  - it has no 'Follows:' line (a request cannot skip the gate by leaving it out),
  - the run has no gates.json (run_report.py was not run on it),
  - the checker, run again now on that run with the inputs gates.json names, does not give the record's result
    (gates.json was edited or hand-written, or the metrics, the gate sheet, the checker or an input changed since), or
  - any gate of that fresh run is FAIL or PENDING (the sheet: "PENDING is a no-go"),
unless, for the last case only, the request has an override line that names both approvers:

    Gate override:   lead <name or handle>; TSAI <where TSAI approved it>

The verdict always comes from the fresh run, never from the file: gates.json only says which inputs to use.

    python3 teams/05-architecture/lab5/go_no_go/check_request.py <job request .md> [--root <repository root>]

Exit code: 0 the request may go ahead (all gates pass, or an override names both), 1 refused. Prints one line saying why.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_record  # noqa: E402

GATES_FILE = gate_record.GATES_FILE
FOLLOWS = re.compile(r"^\s*Follows:\s*(\S.*?)\s*$", re.M)
OVERRIDE = re.compile(r"^\s*Gate override:\s*(.*?)\s*$", re.M)
sha256 = gate_record.sha256
BOUND = ("verdict", "worst", "metrics_sha256", "gates_sheet_sha256", "checker_sha256", "inputs", "budgets")


def override_ok(text):
    """An override counts only when it names the lead and TSAI, each with something after the word."""
    m = OVERRIDE.search(text)
    if not m:
        return False
    parts = {p.strip().split(None, 1)[0].lower(): p.strip() for p in m.group(1).split(";") if p.strip()}
    return all(k in parts and len(parts[k].split(None, 1)) == 2 for k in ("lead", "tsai"))


def rerun(record, run, root):
    """The checker run again on `run` with the inputs and budgets the record names (paths relative to `root`)."""
    def resolve(path):
        p = Path(path)
        return p if p.is_absolute() else Path(root) / p
    inputs = {k: resolve(v["path"]) for k, v in (record.get("inputs") or {}).items() if isinstance(v, dict)}
    budgets = record.get("budgets") or {}
    sheet = record.get("gates_sheet")
    sheet = None if not sheet else HERE / sheet if Path(sheet).name == sheet else resolve(sheet)
    fresh = gate_record.evaluate(run, gates=sheet, **inputs,
                                 eval_model=budgets.get("eval_model"), token_budget=budgets.get("token_budget"),
                                 wall_hours=budgets.get("wall_hours"))
    # the input paths as the record wrote them, so only their hashes can differ
    for k, v in fresh["inputs"].items():
        v["path"] = record["inputs"][k]["path"]
    return fresh


def check(request_text, root):
    """(code, message) for a request's text, its run resolved under `root`."""
    m = FOLLOWS.search(request_text)
    if not m:
        return 1, ("refused: the request names no run (no 'Follows: <run folder>' line); a request for the next stage "
                   "must name the run whose gates it passes")
    run = Path(root) / m.group(1)
    record_path = run / GATES_FILE
    if not record_path.exists():
        return 1, f"refused: {run} has no {GATES_FILE}; run run_report.py on it first"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        fresh = rerun(record, run, root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return 1, f"refused: cannot run the gates again from {GATES_FILE} ({type(error).__name__}: {error})"
    gates = lambda r: [(g.get("gate"), g.get("status"), g.get("detail")) for g in r.get("gates") or []]
    differs = [k for k in BOUND if record.get(k) != fresh.get(k)] + (["gates"] if gates(record) != gates(fresh) else [])
    if differs:
        return 1, (f"refused: {GATES_FILE} does not match the checker run again now ({', '.join(differs)} differ): "
                   "it was edited, or the run or an input changed after the gates ran; run run_report.py again")
    blocking = [g for g in fresh["gates"] if g["status"] != "PASS"]
    if not blocking:
        return 0, f"ok: every gate passes for {run.name} (checker run again now)"
    names = "; ".join(f"{g['gate']}: {g['status']}" for g in blocking)
    if override_ok(request_text):
        return 0, f"ok by override (lead and TSAI named): {names}"
    return 1, f"refused: {names}. A FAIL or PENDING gate blocks the next stage unless the request has a " \
              "'Gate override: lead <who>; TSAI <where>' line"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("request", type=Path)
    ap.add_argument("--root", type=Path, default=Path("."), help="repository root the Follows: path is relative to")
    a = ap.parse_args(argv)
    code, message = check(a.request.read_text(encoding="utf-8"), a.root)
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
