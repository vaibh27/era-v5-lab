#!/usr/bin/env python3
"""Stage the datasets of Team 9's minibench_v1 into a Hugging Face cache, at the exact revisions it pins (G12, T12 R1).

    HF_TOKEN=<read token of an account that accepted the MILU terms> python stage_minibench_cache.py \\
        --yaml <era-v5-lab main>/teams/09-evaluation/harness_lab/minibench_v1.yaml --cache <hf hub cache folder>

minibench_gguf.py does not download: it reads <cache>/datasets--<org>--<name>/snapshots/<revision>/<files> (minibench_items.snapshot_paths) and
fails with "Stage <repo> at <revision> in the eval cache" otherwise. Every profile, smoke included, needs all six datasets. Only the files the
loader reads are downloaded (the patterns of minibench_items.load_items). ai4bharat/MILU is gated: accept its terms on huggingface.co with the
account of the token. The token is read from the environment, never printed, never written anywhere.
"""
from __future__ import annotations

import argparse, os, sys
from pathlib import Path

LANGS = ("Hindi", "Telugu", "Tamil", "Bengali")
PATTERNS = {                      # the files minibench_items.load_items reads from each dataset
    "arc": ["ARC-Easy/test-*.parquet", "ARC-Challenge/test-*.parquet"],
    "hellaswag": ["data/validation-*.parquet"],
    "mmlu": ["*/test-*.parquet"],
    "milu": [f"{lang}/test-*.parquet" for lang in LANGS],
    "humaneval": ["openai_humaneval/test-*.parquet"],
    "mbpp": ["full/test-*.parquet"],
}
GATED = ("milu",)


def snapshot_dir(cache: Path, pin: dict) -> Path:
    return Path(cache) / ("datasets--" + pin["repo"].replace("/", "--")) / "snapshots" / pin["revision"]


def stage(cache: Path, pins: dict, token: str | None, download=None) -> dict:
    """Download every pinned dataset's files into `cache`; returns {name: snapshot folder}. Checks that each pattern matches a file."""
    if download is None:
        from huggingface_hub import snapshot_download as download
    missing = [k for k in PATTERNS if k not in pins]
    if missing:
        sys.exit(f"the yaml pins no revision for: {', '.join(missing)}")
    if any(k in GATED for k in PATTERNS) and not token:
        sys.exit("HF_TOKEN is not set: ai4bharat/MILU is gated (accept its terms on huggingface.co, then use a read token of that account)")
    out = {}
    for name, patterns in PATTERNS.items():
        pin = pins[name]
        download(repo_id=pin["repo"], repo_type="dataset", revision=pin["revision"], allow_patterns=patterns, cache_dir=str(cache), token=token)
        snap = snapshot_dir(cache, pin)
        for pattern in patterns:
            if not sorted(snap.glob(pattern)):
                sys.exit(f"staged {pin['repo']} at {pin['revision']}, but {snap} has no file matching {pattern}")
        out[name] = snap
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--yaml", type=Path, required=True, help="Team 9's minibench_v1.yaml (its datasets: pins)")
    ap.add_argument("--cache", type=Path, required=True, help="the folder given to minibench_gguf.py as --cache")
    a = ap.parse_args(argv)
    import yaml
    pins = yaml.safe_load(a.yaml.read_text(encoding="utf-8"))["datasets"]
    a.cache.mkdir(parents=True, exist_ok=True)
    for name, snap in stage(a.cache, pins, os.environ.get("HF_TOKEN")).items():
        print(f"{name}: {pins[name]['repo']} at {pins[name]['revision'][:12]} -> {len(list(snap.rglob('*.parquet')))} parquet file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
