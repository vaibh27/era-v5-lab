"""Time clean() of a baseline and a candidate cleaner on the same documents, one process, alternating order.

Reads every document of the 500-document pack files once (the reading is not timed), then, for each round, runs both
cleaners over all documents (the first one alternates between rounds). Also times the shared F1 alone (f1() on the
documents of the packs it runs on). Counts differences and errors. Writes seconds and counts only, never text.
Run it on a quiet machine: other jobs change the seconds.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(fn, docs):
    errors, started = 0, time.perf_counter()
    for doc in docs:
        try:
            fn(doc)
        except Exception:
            errors += 1
    return time.perf_counter() - started, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--packs", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cleaners = {"baseline": load(args.baseline, "baseline"), "candidate": load(args.candidate, "candidate")}
    by_pack = {}
    for path in sorted(args.packs.glob("*.parquet")):
        by_pack[path.stem] = [dict(d, pack_id=path.stem) for d in pq.read_table(path, columns=["doc_id", "text", "lang_label"]).to_pylist()]
    every = [d for docs in by_pack.values() for d in docs]
    prose = [d for p, docs in by_pack.items() if p.startswith(("math-", "sci-")) for d in docs]
    sets = {"all": every, "math_sci_prose_path": prose}
    for p in ("math-finemath", "math-megamath", "sci-finepdfs"):
        sets[p] = by_pack[p]
    same = sum(cleaners["baseline"].clean(d) == cleaners["candidate"].clean(d) for d in every)
    report = dict(python=sys.version.split()[0], machine=platform.machine(), platform=platform.platform(),
                  baseline_sha256=sha(args.baseline), candidate_sha256=sha(args.candidate), rounds=args.rounds,
                  documents=len(every), identical_results=same, results={})
    for what, fn_name in (("clean", "clean"), ("shared_f1_f1", "f1")):
        for label, docs in sets.items():
            if what == "shared_f1_f1" and label != "math_sci_prose_path":
                continue
            times = {"baseline": [], "candidate": []}
            errors = {"baseline": 0, "candidate": 0}
            for r in range(args.rounds):
                order = ("baseline", "candidate") if r % 2 == 0 else ("candidate", "baseline")
                for name in order:
                    t, e = run(getattr(cleaners[name], fn_name), docs)
                    times[name].append(t)
                    errors[name] += e
            row = {name: dict(best=round(min(v), 3), median=round(statistics.median(v), 3), runs=[round(x, 3) for x in v],
                              docs_per_s_best=round(len(docs) / min(v)), errors=errors[name]) for name, v in times.items()}
            row["documents"] = len(docs)
            row["candidate_over_baseline_best"] = round(min(times["candidate"]) / min(times["baseline"]), 3)
            report["results"][f"{what}:{label}"] = row
            print(f"{what:12} {label:22} docs {len(docs):6}  baseline {row['baseline']['best']:7.2f}s  candidate {row['candidate']['best']:7.2f}s  ratio {row['candidate_over_baseline_best']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
