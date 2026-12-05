"""Test-scale raw input for the R7 run of record (corpus-v1-stream-v13): one train and one heldout part per approved pack.

  python -I teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13/make_raw.py <week-1 packs dir> <approved_inputs.json> <out> N

<week-1 packs dir> holds one <pack_id>.parquet per approved pack (the week-1 sample packs). Rows [0, N) of each go to
<out>/train/<pack>/part-00000.parquet and rows [N, 2N) to <out>/heldout/<pack>/part-00000.parquet, every column unchanged:
the layout build_inventory.py reads. The staged corpus-v1 raw parts are not on this machine, so the run of record is made
from these; the cleaner pin, its config and the streaming path are the production ones.
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq


def main(argv):
    if len(argv) != 4:
        sys.exit(__doc__)
    packs_dir, scope, out, n = Path(argv[0]), Path(argv[1]), Path(argv[2]), int(argv[3])
    ids = [p["pack_id"] for p in json.loads(scope.read_text(encoding="utf-8"))["packs"]]
    missing = [i for i in ids if not (packs_dir / f"{i}.parquet").is_file()]
    if missing:
        sys.exit(f"make_raw: no pack file in {packs_dir} for {missing}")
    if out.exists():
        sys.exit(f"make_raw: {out} exists; use a new folder")
    for i in ids:
        table = pq.read_table(packs_dir / f"{i}.parquet")
        if table.num_rows < 2 * n:
            sys.exit(f"make_raw: {i} has {table.num_rows} rows, {2 * n} needed")
        for split, part in (("train", table.slice(0, n)), ("heldout", table.slice(n, n))):
            dst = out / split / i / "part-00000.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(part, dst)
    print(f"make_raw: {len(ids)} packs x 2 splits x {n} rows -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
