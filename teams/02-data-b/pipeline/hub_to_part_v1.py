#!/usr/bin/env python3
"""hub_to_part_v1.py - stream_v1's first stage for a raw Hub file (FineWeb-2 shape: text, id, url and other columns):
turn the downloaded file into one part with the week-1 pack columns, which Team 1's clean_job.py --claim cleans.

    python -I teams/02-data-b/pipeline/hub_to_part_v1.py --part {part} --hub-id HuggingFaceFW/fineweb-2 --in {in} --out {out}

{part} is stream_v1's part id, <pack>--<Hub path with / as __> (make-queue --source-list), for example
ind-sa-fw2--data__san_Deva__train__000_00000.parquet; the raw file is {in}/<file name of the Hub path>. The Hub path must be
data/<config>/<train|test>/<file>.parquet. Written:

  {out}/<train|heldout>/<pack>/part-<file stem>.parquet, one row per Hub row, in the same order, with the columns
    doc_id      the first 16 hex of the sha256 of the text (as in the week-1 packs)
    pack_id     <pack>
    source      "<hub id> | <config>"
    lang_label  <config> (for example san_Deva)
    url         the row's url
    text        the row's text, byte for byte (no normalisation: ZWJ and ZWNJ stay)
    meta        JSON of the row's other columns, and "_part": the Hub path
  {out}/claim.json, the part-claim-v1 that clean_job.py --claim checks the part against: part, sha256, bytes, rows.

Nothing is dropped or changed here (cleaning is clean_job's); a row without text stops the stage. Hub folder "test" becomes
"heldout", the pipeline's name for it.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow is imported (its default pool crashed here)
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SPLITS = {"train": "train", "test": "heldout"}
COLUMNS = ["doc_id", "pack_id", "source", "lang_label", "url", "text", "meta"]


def convert(part_id, hub_id, src_dir, out_dir):
    """Write the part and its claim; returns the claim."""
    pack, sep, name = part_id.partition("--")
    hub_path = name.replace("__", "/")
    bits = hub_path.split("/")
    if not sep or len(bits) != 4 or bits[0] != "data" or bits[2] not in SPLITS or not bits[3].endswith(".parquet"):
        raise ValueError(f"part {part_id!r}: expected <pack>--data__<config>__<train|test>__<file>.parquet")
    config, split, file_name = bits[1], SPLITS[bits[2]], bits[3]
    table = pq.read_table(Path(src_dir) / file_name)
    rows = table.to_pylist()
    for i, r in enumerate(rows):
        if not isinstance(r.get("text"), str):
            raise ValueError(f"{file_name}: row {i} has no text")
    cols = {c: [] for c in COLUMNS}
    for r in rows:
        cols["doc_id"].append(hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16])
        cols["pack_id"].append(pack)
        cols["source"].append(f"{hub_id} | {config}")
        cols["lang_label"].append(config)
        cols["url"].append(r.get("url"))
        cols["text"].append(r["text"])
        meta = {k: v for k, v in r.items() if k != "text"}
        cols["meta"].append(json.dumps(dict(meta, _part=hub_path), ensure_ascii=False, default=str))
    rel = f"{split}/{pack}/part-{Path(file_name).stem}.parquet"
    dest = Path(out_dir) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({c: pa.array(cols[c], pa.string()) for c in COLUMNS}), dest)
    claim = {"schema": "part-claim-v1", "part": rel, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
             "bytes": dest.stat().st_size, "rows": len(rows)}
    (Path(out_dir) / "claim.json").write_text(json.dumps(claim, indent=1) + "\n", encoding="utf-8")
    return claim


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, help="stream_v1's part id: <pack>--data__<config>__<split>__<file>.parquet")
    ap.add_argument("--hub-id", required=True, help="the Hub dataset, for the source column (HuggingFaceFW/fineweb-2)")
    ap.add_argument("--in", dest="src", required=True, help="the folder with the downloaded file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        claim = convert(a.part, a.hub_id, a.src, a.out)
    except (ValueError, OSError) as e:
        print(f"hub_to_part_v1: {e}", file=sys.stderr)
        return 1
    print(json.dumps(claim, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
