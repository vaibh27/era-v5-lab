"""Queue of the two-part stream rehearsal: one stream_v1.py part per raw part, each with its part-claim-v1 file.

    python3 -I make_queue.py --raw <raw root> --claims <folder> --out <queue.jsonl> --worker-class <shared|tsai-only> \
        <split>/<pack>/<file>.parquet ...

For each raw part (a path under --raw, in the run of record's layout) it writes <claims>/<part id>/claim.json, the
{"schema": "part-claim-v1", "part", "sha256", "bytes", "rows"} object clean_job.py --claim reads, and one queue line:
{"part": "<pack>--<split>--<file stem>", "worker": <class>, "files": [the raw part, claim.json]}, each file with its
local path as url, its bytes and its sha256. stream_v1.py downloads both files into the part's folder, so the clean stage
finds the claim at {in}/claim.json and the raw part alone in {in}. stream_v1.py (T02 R9) checks that every line's class
is the worker's and the store's, and the pack's in the source list. Queue entries also carry the first shard number assigned by stream_v1.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "02-data-b/pipeline"))
from stream_v1 import assign_first_shards


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def entry(name, path):
    return {"name": name, "url": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--claims", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker-class", required=True, choices=("shared", "tsai-only"))
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args(argv)
    if a.out.exists() or a.claims.exists():
        raise SystemExit(f"make_queue: {a.out} or {a.claims} exists; use new paths")
    lines = []
    for rel in a.parts:
        split, pack, name = Path(rel).parts
        if split not in ("train", "heldout") or not name.endswith(".parquet"):
            raise SystemExit(f"make_queue: {rel} is not <train|heldout>/<pack>/<file>.parquet")
        raw = a.raw / rel
        part_id = f"{pack}--{split}--{name[: -len('.parquet')]}"
        claim = {"schema": "part-claim-v1", "part": rel, "sha256": sha256_file(raw), "bytes": raw.stat().st_size,
                 "rows": pq.ParquetFile(raw).metadata.num_rows}
        claim_path = a.claims / part_id / "claim.json"
        claim_path.parent.mkdir(parents=True)
        claim_path.write_text(json.dumps(claim, sort_keys=True) + "\n", encoding="utf-8")
        lines.append({"part": part_id, "worker": a.worker_class, "files": [entry(name, raw), entry("claim.json", claim_path)]})
    assign_first_shards(lines)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in lines), encoding="utf-8")
    print(f"make_queue: {len(lines)} parts -> {a.out}")


if __name__ == "__main__":
    main()
