"""Stage the mini-benchmark's sha256-pinned source files in an eval cache, or check that they are staged.

Covers every dataset in minibench_v1.yaml that lists `files` with their SHA-256 (MMLU-Pro, IndicGenBench). The
other datasets are pinned by revision and staged as before (minibench_v1 card, "Running and reading the suite").
A file is kept only if its SHA-256 matches the pin. Nothing is written with --dry-run. The cache and its benchmark
text stay inside the evaluation firewall: never commit it.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

from minibench_items import snapshot_dir

SUITE = Path(__file__).resolve().with_name("minibench_v1.yaml")
URLS = {
    "hf": "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}",
    "github": "https://raw.githubusercontent.com/{repo}/{revision}/{path}",
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan(cfg: dict, cache: Path, only=None) -> list[tuple[str, str, Path, str, str]]:
    """(dataset, file, destination, expected sha256, url) for every pinned file, in suite order."""
    rows = []
    for dataset, pin in cfg["datasets"].items():
        if "files" not in pin or (only and dataset not in only):
            continue
        layout = pin.get("layout", "hf")
        for name, expected in pin["files"].items():
            url = URLS[layout].format(repo=pin["repo"], revision=pin["revision"], path=name)
            rows.append((dataset, name, cache / snapshot_dir(pin) / name, expected, url))
    if only and set(only) - {row[0] for row in rows}:
        raise SystemExit(f"No sha256-pinned files for: {', '.join(sorted(set(only) - {row[0] for row in rows}))}")
    return rows


def fetch(url: str, dest: Path, expected: str, opener=urllib.request.urlopen) -> None:
    """Download to a temporary file in the destination folder; keep it only if the SHA-256 matches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with opener(url) as response:
                for block in iter(lambda: response.read(1 << 20), b""):
                    digest.update(block)
                    out.write(block)
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if digest.hexdigest() != expected:
            raise ValueError(f"{url}: sha256 {digest.hexdigest()}, pinned {expected}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def stage(cfg: dict, cache: Path, dry_run: bool = False, only=None, opener=urllib.request.urlopen) -> int:
    """Print one line per file (ok / fetch / fetched / MISMATCH); return the number of mismatched staged files."""
    bad = 0
    for dataset, name, dest, expected, url in plan(cfg, cache, only):
        if dest.is_file():
            if file_sha256(dest) == expected:
                print(f"ok        {dataset} {name}")
            else:
                # A wrong copy is never replaced silently: delete it by hand after checking where it came from.
                print(f"MISMATCH  {dataset} {name}: {dest} does not match the pinned sha256", file=sys.stderr)
                bad += 1
        elif dry_run:
            print(f"fetch     {dataset} {name} <- {url}")
        else:
            fetch(url, dest, expected, opener)
            print(f"fetched   {dataset} {name}")
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True, help="eval cache root (the scorer's --cache)")
    parser.add_argument("--dataset", action="append", help="stage only this suite dataset, repeatable")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched, write nothing")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(SUITE.read_bytes())
    return 1 if stage(cfg, args.cache, args.dry_run, args.dataset) else 0


if __name__ == "__main__":
    sys.exit(main())
