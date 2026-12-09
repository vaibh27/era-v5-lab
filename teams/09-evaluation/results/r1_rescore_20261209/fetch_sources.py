"""Download the pinned source files the R1 records need (public, no token) and check each sha256 against the pin.

usage: fetch_sources.py RECORDS_DIR DEST TREE [TREE ...]
  RECORDS_DIR = teams/10-post-training/results/r1_benchmark_20261203; DEST = an empty folder outside the repo;
  TREE = a checkout holding teams/10-post-training at one manifest version's commit.
Only files of slots that ran are fetched. Exit status 1 if any file is missing or differs from its pin.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

MANIFEST = "teams/10-post-training/eval/effort_manifest_v3_proposed.json"
HF = "https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}"
GITHUB_RAW = "https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/{revision}/api-bank/{file}"
HF_PREFIX = {"code_contests": "data/"}  # the manifest names these parquet files without their folder


def url(source: str, pin: dict, file: str) -> str:
    if source == "api_bank":
        return GITHUB_RAW.format(revision=pin["revision"], file=file)
    return HF.format(dataset=pin["dataset"], revision=pin["revision"], file=HF_PREFIX.get(source, "") + file)


def needed(records_dir: Path, trees: list[Path]) -> dict[tuple[str, str], tuple[str, str]]:
    """{(source, file): (sha256, url)} over every slot that ran, by each record's own manifest version."""
    by_sha = {}
    for tree in trees:
        m = json.loads((tree / MANIFEST).read_text(encoding="utf-8"))
        by_sha[m["manifest_sha256"]] = (m["sources"], {s["slot"]: s for s in m["slots"]})
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for path in sorted(records_dir.rglob("effort_stage*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            if not r.get("ran") or r["category"] == "indic":   # Indic templates are in the tree itself
                continue
            if r["manifest_sha256"] not in by_sha:
                raise SystemExit(f"{path}: no TREE given for manifest {r['manifest_sha256'][:8]}")
            sources, slots = by_sha[r["manifest_sha256"]]
            s = slots[r["slot"]]
            files = {s["file"]: s["file_sha256"], **s.get("doc_files", {})}
            for file, sha in files.items():
                out[(s["source"], file)] = (sha, url(s["source"], sources[s["source"]], file))
    return out


def main() -> int:
    records_dir, dest, trees = Path(sys.argv[1]), Path(sys.argv[2]), [Path(t) for t in sys.argv[3:]]
    bad = 0
    for (source, file), (want, link) in sorted(needed(records_dir, trees).items()):
        out = dest / source / file
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.is_file() or hashlib.sha256(out.read_bytes()).hexdigest() != want:
            subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(out), link], check=False)
        ok = out.is_file() and hashlib.sha256(out.read_bytes()).hexdigest() == want
        bad += not ok
        print("ok " if ok else "BAD", source, file, out.stat().st_size if out.is_file() else 0, flush=True)
    print("bad", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
