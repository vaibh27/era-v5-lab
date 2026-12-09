#!/usr/bin/env python3
"""check_shard_v1.py - the rehearsal stage of stream_v1.py: check one shard-v1 shard, copy it to --out with a report.

    python3 -I check_shard_v1.py --in <folder with <id>.json, <id>.bin, <id>.idx.npy> --out <folder>

Checks, against the shard's own manifest (<id>.json; teams/01-data-a/shards/shard_format_v1.md):
  - the .bin's sha256 is payload_sha256, and the .idx.npy's is index_sha256;
  - the .bin header (256 little-endian int32) holds magic 20261025, version 2 and token_count, and the file is
    1,024 + 4 x token_count bytes;
  - the index is int64, has doc_count + 1 entries, starts at 0, ends at token_count and strictly increases;
  - every document ends with eos_token_id, and no other token is eos_token_id.
Writes <out>/<id>.check.json (the counts and the problems) and copies the three files to --out, so the stage's output
is the checked shard. Exits 1 when a check fails. Needs numpy.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

MAGIC, VERSION, HEADER_BYTES = 20261025, 2, 1024


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(folder):
    """(manifest, report) for the one shard in folder; report["problems"] is empty when all checks pass."""
    mans = [p for p in Path(folder).glob("*.json")]
    if len(mans) != 1:
        raise SystemExit(f"{folder}: expected one shard manifest, found {len(mans)}")
    return check_manifest(mans[0])


def check_manifest(manifest_path):
    """V6-LD-003: (manifest, report) for the shard whose manifest is `manifest_path`, read IN PLACE: the payload and the index are the files the manifest names,
    next to it. Nothing is copied or discovered by listing the folder, so a sibling that no manifest names is never looked at."""
    manifest_path = Path(manifest_path)
    folder = manifest_path.parent
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    binp, idxp = folder / m["payload_uri"], folder / m["index_uri"]
    n, docs, eos = int(m["token_count"]), int(m["doc_count"]), int(m["eos_token_id"])
    problems = []
    if sha256(binp) != m["payload_sha256"]:
        problems.append("payload sha256")
    if sha256(idxp) != m["index_sha256"]:
        problems.append("index sha256")
    hdr = np.fromfile(binp, dtype="<i4", count=3)
    if hdr.tolist() != [MAGIC, VERSION, n]:
        problems.append(f"header {hdr.tolist()}")
    if binp.stat().st_size != HEADER_BYTES + 4 * n:
        problems.append(f"payload size {binp.stat().st_size}")
    idx = np.load(idxp)
    if idx.dtype != np.int64 or len(idx) != docs + 1 or idx[0] != 0 or idx[-1] != n or not np.all(np.diff(idx) > 0):
        problems.append("index")
    elif not problems:
        tok = np.memmap(binp, dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(n,))
        ends = idx[1:] - 1
        if not np.all(tok[ends] == eos):
            problems.append("a document does not end with EOS")
        if int(np.count_nonzero(tok == eos)) != docs:
            problems.append("EOS inside a document")
    report = {"shard_id": m["shard_id"], "pack_id": m["pack_id"], "split": m["split"], "tokens": n, "docs": docs,
              "problems": problems}
    return m, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m, report = check(a.inp)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (f"{m['shard_id']}.json", m["payload_uri"], m["index_uri"]):
        shutil.copyfile(Path(a.inp) / name, out / name)
    (out / f"{m['shard_id']}.check.json").write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
