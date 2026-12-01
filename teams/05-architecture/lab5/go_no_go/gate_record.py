"""The gates as a record next to the run (TSAI's review of #893, 30 Nov: run the gate checker on every run report, and
make a failed gate block the next stage's job request).

`write_gates(run, ...)` runs @asraj's checker (check_gates.py, #951) unchanged on a run folder and writes
`<run>/gates.json`: each gate's status and detail, the verdict, and the sha256 of the metrics, the gate sheet and
every input it read. run_report.py calls it on every report. Before a job request for the next stage goes ahead,
check_request.py does not trust the file: it runs the checker again with the inputs the record names (`evaluate`) and
decides from that fresh result, so a hand-written or edited gates.json cannot pass (TSAI's review of #1118, 30 Nov).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
GATES_FILE = "gates.json"
INPUTS = ("restart", "eval", "fit", "team9")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(run, gates=None, restart=None, eval=None, eval_model=None, fit=None, team9=None,
             token_budget=None, wall_hours=None):
    """Run the checker on `run` (a folder with metrics.jsonl) and return the record, without writing it."""
    import check_gates as G  # same folder; unchanged (#951)
    run = Path(run)
    gates = Path(gates or HERE / "gates_v1.yaml")
    args = argparse.Namespace(run=str(run), gates=str(gates), restart=restart, eval=eval, eval_model=eval_model,
                              fit=fit, team9=team9, token_budget=token_budget, wall_hours=wall_hours)
    results = G.run_gates(args, yaml.safe_load(gates.read_text(encoding="utf-8")))
    states = {s for _, s, _ in results}
    record = {
        "run": run.name,
        "verdict": "GO" if states == {G.PASS} else "NO-GO",
        "worst": G.FAIL if G.FAIL in states else G.PENDING if G.PENDING in states else G.PASS,
        "gates": [{"gate": g, "status": s, "detail": d} for g, s, d in results],
        "metrics_sha256": sha256(run / "metrics.jsonl"),
        "gates_sheet": gates.name if gates.resolve().parent == HERE else str(gates),   # a bare name: in this folder
        "gates_sheet_sha256": sha256(gates),
        "inputs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in
                   (("restart", restart), ("eval", eval), ("fit", fit), ("team9", team9)) if v},
        "budgets": {"token_budget": token_budget, "wall_hours": wall_hours, "eval_model": eval_model},
        "checker_sha256": sha256(HERE / "check_gates.py"),
    }
    return record


def write_gates(run, gates=None, restart=None, eval=None, eval_model=None, fit=None, team9=None,
                token_budget=None, wall_hours=None):
    """Run the checker on `run` and write `<run>/gates.json`. Returns the record."""
    record = evaluate(run, gates, restart, eval, eval_model, fit, team9, token_budget, wall_hours)
    (Path(run) / GATES_FILE).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def render(record):
    """The gates section of a run report."""
    lines = [f"## Gates ({GATES_FILE}): **{record['verdict']}**", "",
             "| Gate | Result | Detail |", "|---|---|---|"]
    lines += [f"| {g['gate']} | {g['status']} | {g['detail']} |" for g in record["gates"]]
    if record["verdict"] != "GO":
        lines += ["", "A FAIL or PENDING gate blocks the next stage's job request (`check_request.py`)."]
    return "\n".join(lines) + "\n"
