#!/usr/bin/env python3
"""readback_check.py - after a download from S3: every file equals its sha256 in RESULT.json, then the lab loader (dataio.mixture.shards,
with the dictionary_sha256 pin of #1547) reads every train shard with a full payload check.

    python3 -I readback_check.py --root <folder with RESULT.json> --lab-repo <lab checkout> --dictionary-sha256 H --tokenizer-sha256 H --eos-id N
Exit 0: all fine. Exit 1: a file differs or the loader refuses a shard. Exit 3: the loader cannot run here (its imports are missing);
the sha256 part still ran and is printed."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--lab-repo", type=Path, required=True)
    ap.add_argument("--dictionary-sha256", required=True)
    ap.add_argument("--tokenizer-sha256", required=True)
    ap.add_argument("--eos-id", type=int, required=True)
    a = ap.parse_args()
    res = json.loads((a.root / "RESULT.json").read_text())
    bad = [f["path"] for f in res["files"] if sha(a.root / f["path"]) != f["sha256"]]
    print(f"sha256: {len(res['files'])} files, {len(bad)} differ")
    if bad:
        print("DIFFER:", bad)
        return 1
    sys.path.insert(0, str(a.lab_repo / "teams" / "06-performance"))
    try:
        from dataio.mixture import shards as sh  # imports numpy; the package imports torch
    except ImportError as e:
        print(f"loader NOT RUN here: {e}")
        return 3
    try:
        loader_root = a.root / res["store"] if res.get("store") else a.root   # V8-LD-002: the committed store recorded by the verifier, not the outer run folder
        got = sh.read_shards([loader_root], a.tokenizer_sha256, a.eos_id, "train", "full", dictionary_sha256=a.dictionary_sha256)
    except (ValueError, FileNotFoundError) as e:
        print("loader REFUSED:", e)
        return 1
    print(f"loader: {len(got)} train shard(s), {sum(s.doc_count for s in got)} docs, {sum(s.token_count for s in got)} tokens, "
          f"dictionary {a.dictionary_sha256[:8]}, encoder {got[0].encoder_sha256[:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
