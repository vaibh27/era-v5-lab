r"""Compare a freshly downloaded cleaned sample v0 with the copies already on this machine, part by part.

    python -I compare_copies.py <new folder> [<other folder> ...]

Each folder holds train/<pack>/*.parquet and heldout/<pack>/*.parquet. Prints, per folder: parts, packs with a train part,
documents, and any two parts in it that are byte-identical (a duplicated file); then, for every other folder, how many
parts are byte-identical to the new folder's and which differ (rows on each side). Counts and hashes only, no text.
"""
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def scan(root):
    root = Path(root)
    parts = {}
    for p in sorted(root.glob("*/*/*.parquet")):
        if p.parts[-3] not in ("train", "heldout"):
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        parts[p.relative_to(root).as_posix()] = (pq.read_metadata(p).num_rows, h.hexdigest())
    return parts


def describe(name, parts):
    train_packs = {k.split("/")[1] for k in parts if k.startswith("train/")}
    all_packs = {k.split("/")[1] for k in parts}
    print(f"{name}: {len(parts)} parts, {len(all_packs)} packs ({len(train_packs)} with a train part), "
          f"{sum(r for r, _ in parts.values()):,} documents")
    by_sha = defaultdict(list)
    for k, (_, sha) in parts.items():
        by_sha[sha].append(k)
    for ks in by_sha.values():
        if len(ks) > 1:
            print(f"  byte-identical parts: {', '.join(sorted(ks))} ({parts[ks[0]][0]:,} rows each)")
    missing = sorted(all_packs - train_packs)
    if missing:
        print(f"  packs with no train part: {', '.join(missing)}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    new = scan(sys.argv[1])
    describe(sys.argv[1], new)
    for other in sys.argv[2:]:
        old = scan(other)
        print()
        describe(other, old)
        same = sorted(k for k in new if k in old and new[k][1] == old[k][1])
        print(f"  vs the new folder: {len(same)} parts byte-identical; differing or one-sided:")
        for k in sorted(set(new) | set(old)):
            if k not in same:
                print(f"    {k}: new {new[k][0] if k in new else '-'} rows, here {old[k][0] if k in old else '-'} rows")


if __name__ == "__main__":
    main()
