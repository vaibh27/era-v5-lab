"""R4: check that runs of F2 on the same inputs wrote the same parts, from their f2_summary.json files.

  python -I -B teams/01-data-a/jobs/logs/2026-12-04-r4-f2-review-followup/compare_summaries.py <f2_summary.json> ...

Each file is an f2_summary.json as f2_pool.py and run_f2.py write it (the copies in summaries/ have their input paths
made relative). For each file this prints the set_sha256, the code's sha256 and the totals. It also counts how many of
the first file's parts have the same output_sha256 in this file, for the same input. It exits 1 if a part differs or is
missing, or if the files do not cover the same parts.
"""
import json
import sys
from pathlib import Path


def main(paths):
    runs = [(Path(p), json.loads(Path(p).read_text(encoding="utf-8"))) for p in paths]
    first = {f["input"]: f["output_sha256"] for f in runs[0][1]["per_file"]}
    bad = 0
    for path, s in runs:
        parts = {f["input"]: f["output_sha256"] for f in s["per_file"]}
        same = sum(parts.get(k) == v for k, v in first.items())
        bad += same != len(first) or set(parts) != set(first)
        print(f"{path.name}: set {s['set_sha256'][:8]}, code {s['run_f2_py_sha256'][:8]}, {s['files']} parts, "
              f"{s['rows']} rows, kept {s['kept']}, dropped {s['dropped_by_f2']}, errors {s['errors']}; "
              f"same output_sha256 as {runs[0][0].name}: {same} of {len(first)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
