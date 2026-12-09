#!/usr/bin/env python3
"""transfer_tools.py - the small, tested parts of mac_upload_and_readback.sh `readback` (V2-PK-003, V2-PK-009). Standard library only.

    catalog  --root DIR --out catalog.tsv      every file under DIR except .writable: "relpath<TAB>bytes<TAB>sha256", sorted, hashed in 16 MiB chunks.
                                               Refuses (exit 1) an empty store, a missing RESULT.json and a name with a tab or newline.
    receipt  --root DIR --catalog catalog.tsv --run ID --dictionary-sha256 H --out FILE
                                               UPLOAD_COMPLETE.json bound to the catalog digest and the total bytes; refuses when a listed file is
                                               missing or its size differs from the catalog. The same inputs give the same bytes (idempotent).
    metrics  --log metrics.tsv --out FILE      requests, bytes and the p50/p95 object latency from the per-operation log "op<TAB>bytes<TAB>seconds".
"""
import argparse
import hashlib
import json
import os
import sys

CHUNK = 1 << 24


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(CHUNK), b""):
            h.update(c)
    return h.hexdigest()


def catalog(root, out):
    if not os.path.isfile(os.path.join(root, "RESULT.json")):
        sys.exit("catalog: no RESULT.json in " + root)
    # V6-LD-003: the transfer input is the COMMITTED object set RESULT.json recorded (what the verifier checked) plus a small explicit metadata set. An orphan
    # attempt or any file that no done marker lists is never catalogued, so it is never transferred.
    try:
        committed = {f["path"] for f in json.load(open(os.path.join(root, "RESULT.json"), encoding="utf-8"))["files"]}
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit("catalog: RESULT.json has no committed file list")
    meta_prefixes = ("RESULT.json", "queue_build.log", "logs_keep/", "corpus/shared/done/", "corpus/shared/allocation/", "corpus/shared/state/",
                     "queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json", "STATE")
    rows = []
    for d, _, names in os.walk(root):
        for n in names:
            rel = os.path.relpath(os.path.join(d, n), root)
            if rel == ".writable":
                continue
            if rel not in committed and not rel.startswith(meta_prefixes):
                continue
            if "\t" in rel or "\n" in rel:
                sys.exit(f"catalog: a tab or newline in the name {rel!r}")
            p = os.path.join(root, rel)
            if os.path.islink(p) or not os.path.isfile(p):
                sys.exit(f"catalog: {rel} is not a regular file")
            rows.append((rel, os.path.getsize(p), sha_file(p)))
    rows.sort()
    if len(rows) < 2:
        sys.exit("catalog: the store holds no data file besides RESULT.json")
    with open(out, "w") as f:
        for rel, size, sha in rows:
            f.write(f"{rel}\t{size}\t{sha}\n")
    print(f"catalog: {len(rows)} files, {sum(r[1] for r in rows)} bytes")


def read_catalog(path):
    rows = []
    for line in open(path).read().splitlines():
        parts = line.split("\t")
        if len(parts) != 3 or not parts[1].isdigit() or len(parts[2]) != 64:
            sys.exit(f"receipt: bad catalog line {line!r}")
        rows.append((parts[0], int(parts[1]), parts[2]))
    if not rows:
        sys.exit("receipt: the catalog is empty")
    return rows


def receipt(root, cat, run, dict_sha, out):
    rows = read_catalog(cat)
    for rel, size, _ in rows:
        p = os.path.join(root, rel)
        if not os.path.isfile(p) or os.path.getsize(p) != size:
            sys.exit(f"receipt: {rel} is missing or its size differs from the catalog")
    result_sha = next((s for r, _, s in rows if r == "RESULT.json"), None)
    if result_sha is None:
        sys.exit("receipt: RESULT.json is not in the catalog")
    rec = {"run_id": run, "files": len(rows), "bytes": sum(r[1] for r in rows), "catalog_sha256": sha_file(cat),
           "dictionary_sha256": dict_sha, "verified_by": "readback_check.py", "result_json_sha256": result_sha}
    with open(out, "w") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def metrics(log, out):
    ops = {}
    for line in open(log).read().splitlines():
        op, b, s = line.split("\t")
        ops.setdefault(op, []).append((int(b), float(s)))
    lat = [s for v in ops.values() for _, s in v]
    m = {"objects": len(ops.get("put", [])) + len(ops.get("skip", [])),
         "put_requests": len(ops.get("put", [])),
         "get_requests": len(ops.get("get", [])), "get_skipped_by_receipt": len(ops.get("get_skipped", [])),
         "uploaded_bytes": sum(b for b, _ in ops.get("put", [])), "downloaded_bytes": sum(b for b, _ in ops.get("get", [])),
         "p50_s": round(pct(lat, 0.5), 3), "p95_s": round(pct(lat, 0.95), 3), "total_object_seconds": round(sum(lat), 3)}
    json.dump(m, open(out, "w"), indent=1, sort_keys=True)
    print(json.dumps(m, sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("catalog"); c.add_argument("--root", required=True); c.add_argument("--out", required=True)
    r = sub.add_parser("receipt")
    for k in ("root", "catalog", "run", "dictionary-sha256", "out"):
        r.add_argument("--" + k, required=True)
    m = sub.add_parser("metrics"); m.add_argument("--log", required=True); m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "catalog":
        catalog(a.root, a.out)
    elif a.cmd == "receipt":
        receipt(a.root, a.catalog, a.run, a.dictionary_sha256, a.out)
    else:
        metrics(a.log, a.out)


if __name__ == "__main__":
    main()
