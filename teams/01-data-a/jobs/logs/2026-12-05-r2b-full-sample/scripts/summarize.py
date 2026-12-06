r"""Table of the R2b full-sample runs: time, memory, candidates, documents in pairs, drops, drop list sha256.

    python -I summarize.py --repo <era-v5-lab> --base out/r2b-full --logs <log dir>

Per run, from <base>/runs/<run>/global_dedup_summary.json, <base>/runs/<run>/overlap/overlap_matches.csv and the
/usr/bin/time -v record <log dir>/<run>.time. "Documents in pairs" is the number of distinct documents in a qualifying
pair (H1 or H2), the documents dedup.py's step works on. Candidates are word + code candidate pairs after LSH (the
expanded count: every member of an exact group), summed over lanes for R2b.
"""
import argparse
import csv
import json
import re
from pathlib import Path


def time_record(path):
    out = {}
    if path.is_file():
        t = path.read_text(encoding="utf-8")
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", t)
        out["max_rss_mb"] = round(int(m.group(1)) / 1024, 1) if m else None
        m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", t)
        if m:
            parts = [float(x) for x in m.group(1).split(":")]
            out["wall_s"] = round(sum(p * 60 ** i for i, p in enumerate(reversed(parts))), 1)
    return out


def candidates(s):
    if "per_lane" in s:
        return sum(v["verify"][k]["candidate_pairs"] for v in s["per_lane"].values() for k in ("word", "code"))
    return s["lsh"]["word_candidate_pairs"] + s["lsh"]["code"]["candidate_pairs"]


def docs_in_pairs(run):
    rows = set()
    p = run / "overlap" / "overlap_matches.csv"
    with p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.add(r["row_a"]); rows.add(r["row_b"])
    return len(rows)


def anon_peak(s):
    now = s.get("rss_now_mb_after_stage") or {}
    vals = [v.get("anon") for v in now.values() if isinstance(v, dict) and v.get("anon") is not None]
    return max(vals) if vals else None


def max_job_mb(s):
    """R2b: the largest peak memory of any one job (step 1 over all lanes, steps 2 and 3 per lane)."""
    recs = list((s.get("jobs") or {}).values())
    recs += [r for v in (s.get("per_lane") or {}).values() for r in (v.get("jobs") or {}).values()]
    vals = [r.get("max_peak_rss_mb") for r in recs if r.get("max_peak_rss_mb") is not None]
    return max(vals) if vals else None


ORDER = ["gd_32x4", "r2b_one_lane_32x4", "gd_21x6", "r2b_one_lane_21x6", "r2b_lanes_32x4", "r2b_lanes_21x6"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--logs", required=True)
    a = ap.parse_args()
    runs_dir = Path(a.repo).resolve() / a.base / "runs"
    rows = []
    rank = lambda p: (ORDER.index(p.name) if p.name in ORDER else len(ORDER), p.name)
    for run in sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=rank):
        sp = run / "global_dedup_summary.json"
        if not sp.is_file():
            rows.append({"run": run.name, "status": "no summary"})
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        t = time_record(Path(a.logs) / f"{run.name}.time")
        lsh = s["lsh"]
        rows.append({"run": run.name, "status": s["status"], "bands": f"{lsh['bands']}x{lsh['rows_per_band']}",
                     "lanes": len(s.get("per_lane") or {}) or "-", "docs": s["documents_in"],
                     "wall_s": t.get("wall_s"), "job_wall_s": s.get("wall_seconds"),
                     "max_rss_mb": t.get("max_rss_mb"), "peak_rss_main_mb": s["peak_rss_mb"]["main"],
                     "largest_worker_mb": s["peak_rss_mb"].get("largest_worker"), "anon_peak_mb": anon_peak(s),
                     "max_job_mb": max_job_mb(s),
                     "candidates": candidates(s), "qualifying": sum(s["qualifying_pairs_by_rule"].values()),
                     "docs_in_pairs": docs_in_pairs(run), "dropped": s["documents_dropped"],
                     "by_reason": s["dropped_by_reason"], "unresolved": s["mixed_code_text_pairs_unresolved"],
                     "same_as_single_machine": s["same_as_single_machine_path"] is True,
                     "invariants": all(s["invariants"].values()),
                     "drop_sha": s["outputs"]["drop_list.csv"]["sha256"][:12]})
    cols = ["run", "status", "bands", "lanes", "docs", "wall_s", "job_wall_s", "max_rss_mb", "peak_rss_main_mb",
            "largest_worker_mb", "anon_peak_mb", "max_job_mb", "candidates", "qualifying", "docs_in_pairs", "dropped", "unresolved",
            "same_as_single_machine", "invariants", "drop_sha"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    print()
    for r in rows:
        if "by_reason" in r:
            print(f"{r['run']}: dropped by reason {r['by_reason']}")
    (runs_dir.parent / "results.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
