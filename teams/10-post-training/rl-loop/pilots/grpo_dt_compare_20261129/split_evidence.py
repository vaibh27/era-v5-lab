"""Write the per-arm evidence files from what `launch.py collect` saved (numbers only, no problem or completion text).

    python split_evidence.py local/results/rerun1.json NEW_EVIDENCE --ledger local/SPEND.jsonl

For each arm it writes <run>_<arm>_summary.json, _metrics.jsonl, _evals.jsonl and _call.json (return code, seconds, USD),
and copies the spend ledger to spend.jsonl. The configs (<run>_<arm>.yaml) are read from the Modal volume, not from the
collected result: `modal volume get <volume> /runs/<run>/<arm>.yaml NEW_EVIDENCE/<run>_<arm>.yaml`.
"""
import argparse
import json
import shutil
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path, help="the collected result of launch.py collect (rerun1.json)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--ledger", type=Path, help="the spend ledger (SPEND.jsonl)")
    a = ap.parse_args(argv)
    res = json.loads(a.result.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    for arm, v in res["arms"].items():
        if v["returncode"] != 0:
            raise ValueError(f"{arm} did not finish (returncode {v['returncode']})")
        run = v["run_id"]
        (a.out / f"{run}_{arm}_summary.json").write_text(v["summary"])
        (a.out / f"{run}_{arm}_metrics.jsonl").write_text(v["metrics"])
        (a.out / f"{run}_{arm}_evals.jsonl").write_text(v["evals"])
        call = {k: v[k] for k in ("run_id", "arm", "returncode", "seconds", "usd")}
        (a.out / f"{run}_{arm}_call.json").write_text(json.dumps(call, indent=1) + "\n")
    if a.ledger:
        shutil.copy(a.ledger, a.out / "spend.jsonl")
    print("wrote", sorted(p.name for p in a.out.iterdir()))


if __name__ == "__main__":
    main()
