"""Compare two pipeline runs file by file: which outputs are byte-identical, and the per-stage counts, checks and seconds.

  python3 -I teams/01-data-a/jobs/2026-12-02-f1-1pct-rerun/compare_runs.py out/pipeline/f1-1pct-baseline \
      out/pipeline/f1-1pct-candidate --out <compare.json>

For each output folder (clean, deduped, final, shards), every file under it in both runs is hashed (sha256) and paired by
its path relative to the run folder: identical, different, or only in one run. The JSON files in shards/ (manifests and
quality reports) record the run itself (run_id, cleaning_pipeline_sha256, which follows the cleaner pin, and
quality_report_sha256, which follows run_id), so they are compared with exactly those fields set aside. For every file
that differs it records why: in a JSON file, the last key of each differing field; in a dump.md, the first table cell of
each differing line; and each folder's union of them (differing_fields_all_files). From each
run's pipeline_manifest.json: the checks (counted once each: the file lists every check under its stage and again in a
top-level list), the stages' seconds and the totals. Writes counts and hashes only.
"""
import argparse
import hashlib
import json
from pathlib import Path

FOLDERS = ("clean", "deduped", "final", "shards")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(run, folder):
    root = run / folder
    return {p.relative_to(run).as_posix(): p for p in root.rglob("*") if p.is_file()} if root.is_dir() else {}


RUN_FIELDS = ("run_id", "cleaning_pipeline_sha256", "quality_report_sha256")


def strip(value):
    """value without RUN_FIELDS at any depth: the run's name, the cleaner pin's record and the hash that follows it."""
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in RUN_FIELDS}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


def manifest_view(path):
    """A shard manifest or quality report without the fields that name the run and its cleaner."""
    return strip(json.loads(path.read_text()))


def flat(value, prefix=""):
    """(key path, leaf value) pairs of a JSON value, with list positions dropped from the path."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from flat(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(value, list):
        for v in value:
            yield from flat(v, prefix)
    else:
        yield prefix, value


def why(pa, pb):
    """Why two files with the same path differ. JSON: the last key of every path whose leaves differ. Text (dump.md):
    the first table cell of every differing table row, and one marker for any other differing line. Anything else:
    None (bytes only)."""
    if pa.suffix == ".json":
        a, b = {}, {}
        for k, v in flat(json.loads(pa.read_text())):
            a.setdefault(k, []).append(v)
        for k, v in flat(json.loads(pb.read_text())):
            b.setdefault(k, []).append(v)
        return sorted({k.rsplit(".", 1)[-1] for k in set(a) | set(b) if a.get(k) != b.get(k)})
    if pa.suffix == ".md":
        la, lb = pa.read_text().splitlines(), pb.read_text().splitlines()
        lines = set(la) ^ set(lb)
        # Only a table row's first cell (a file name) is recorded, never other text, which may be document text.
        return sorted({(line.split("|")[1].strip() if line.startswith("|") else "(a line that is not a table row)")
                       for line in lines})
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = {"a": args.a.name, "b": args.b.name, "folders": {}}
    for folder in FOLDERS:
        fa, fb = files(args.a, folder), files(args.b, folder)
        same, differ, manifests_same, manifests_differ = [], [], [], []
        for rel in sorted(set(fa) & set(fb)):
            if folder == "shards" and rel.endswith(".json"):
                (manifests_same if manifest_view(fa[rel]) == manifest_view(fb[rel]) else manifests_differ).append(rel)
            elif digest(fa[rel]) == digest(fb[rel]):
                same.append(rel)
            else:
                differ.append(rel)
        entry = {"identical": len(same), "different": {rel: why(fa[rel], fb[rel]) for rel in differ},
                 "only_in_a": sorted(set(fa) - set(fb)), "only_in_b": sorted(set(fb) - set(fa))}
        if folder == "shards":
            entry.update(manifests_identical_apart_from_run_fields=len(manifests_same),
                         manifests_different={rel: why(fa[rel], fb[rel]) for rel in manifests_differ})
        reasons = set()
        for value in list(entry["different"].values()) + list(entry.get("manifests_different", {}).values()):
            reasons.update(value if value is not None else ["(binary bytes)"])
        entry["differing_fields_all_files"] = sorted(reasons)
        report["folders"][folder] = entry
    for side, run in (("a", args.a), ("b", args.b)):
        m = json.loads((run / "pipeline_manifest.json").read_text())
        checks = m.get("checks", [])
        report[side + "_run"] = {"git_commit": m.get("git_commit"), "checks": len(checks),
                                 "checks_ok": sum(1 for c in checks if c.get("ok")),
                                 "stage_seconds": {s.get("stage"): s.get("seconds") for s in m.get("stages", [])
                                                   if isinstance(s, dict)},
                                 "totals": m.get("totals")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({f: {k: (v if isinstance(v, int) or k == "differing_fields_all_files" else len(v))
                          for k, v in e.items()} for f, e in report["folders"].items()}))
    print(json.dumps({s: {"checks": report[s + "_run"]["checks"], "ok": report[s + "_run"]["checks_ok"]}
                      for s in ("a", "b")}))


if __name__ == "__main__":
    main()
