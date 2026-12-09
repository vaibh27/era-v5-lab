#!/usr/bin/env python3
"""hub_to_part_v1.py - stream_v1's first stage for a raw Hub file (FineWeb-2 shape: text, id, url and other columns):
turn the downloaded file into one part with the week-1 pack columns, which Team 1's clean_job.py --claim cleans.

    python -I teams/02-data-b/pipeline/hub_to_part_v1.py --part {part} --hub-id HuggingFaceFW/fineweb-2 --in {in} --out {out}

{part} is stream_v1's part id (a sub-part of a big file has --rg<first>-<last> after it, and its raw file is <stem>__rg<first>-<last>.parquet), <pack>--<Hub path with / as __> (make-queue --source-list), for example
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

Nothing is dropped or changed here (cleaning is clean_job's); a row without text stops the stage and leaves no part
file. Hub folder "test" becomes "heldout", the pipeline's name for it.

The Hub file is read and the part written in batches of BATCH_ROWS rows, and the claim's sha256 is read in 1 MiB
chunks, so memory stays flat whatever the file's size or row-group size (reading a whole 1.46 GB file peaked at 13 GB;
a lead's measurement, TSAI 5 Dec; mem_check_hub_to_part.py measures it). The part has a row group per batch; its rows
are the same as a whole-file read's.

A batch is also capped by bytes: a file whose rows are long (its row groups hold more than BATCH_BYTES / BATCH_ROWS
bytes per row, uncompressed) is read in fewer rows per batch, so a language with long documents does not raise the
peak (46 KB documents: 2.3 GB at 9,000 rows per batch, 0.7 GB with the cap; a lead measured 4.7 GB at 10,000 rows;
mem_check_long_docs.py measures it). The cap uses the
file's row-group sizes, read from its footer, before any row is read; files with short rows are unchanged.

The part is written to <part>.tmp and renamed (os.replace) when it is complete, so a part under its own name always has
its footer; a stage killed mid-write leaves only the .tmp, which the next run overwrites.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow is imported (its default pool crashed here)
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SPLITS = {"train": "train", "test": "heldout"}
COLUMNS = ["doc_id", "pack_id", "source", "lang_label", "url", "text", "meta"]
SCHEMA = pa.schema([(c, pa.string()) for c in COLUMNS])
BATCH_ROWS = 10_000  # rows read and written at a time, at most
BATCH_BYTES = 64 << 20  # uncompressed bytes read at a time, at most (10,000 rows of 3.1 KB are 31 MB: not reached)


def batch_rows_for(meta):
    """Rows per batch for a file with this footer: BATCH_ROWS, or fewer when the file's longest row group has more
    than BATCH_BYTES / BATCH_ROWS uncompressed bytes per row (at least 1 row)."""
    per_row = max((meta.row_group(g).total_byte_size / meta.row_group(g).num_rows
                   for g in range(meta.num_row_groups) if meta.row_group(g).num_rows), default=0)
    if per_row <= 0:
        return BATCH_ROWS
    return max(1, min(BATCH_ROWS, int(BATCH_BYTES // per_row)))


def sha256_of(path):
    """The file's sha256, read 1 MiB at a time."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(part_id, hub_id, src_dir, out_dir, revision=None):
    """Write the part and its claim; returns the claim."""
    pack, sep, name = part_id.partition("--")
    rg = re.search(r"--rg(\d{4})-(\d{4})$", name)   # a sub-part of a big file (stream_v1 make-queue --split-bytes): the rows of those row groups, in a file named <stem>__rg<first>-<last>.parquet
    if rg:
        name = name[:rg.start()]
    hub_path = name.replace("__", "/")
    bits = hub_path.split("/")
    if not sep or len(bits) != 4 or bits[0] != "data" or bits[2] not in SPLITS or not bits[3].endswith(".parquet"):
        raise ValueError(f"part {part_id!r}: expected <pack>--data__<config>__<train|test>__<file>.parquet")
    config, split, file_name = bits[1], SPLITS[bits[2]], bits[3]
    if rg:
        file_name = f"{file_name[:-len('.parquet')]}__rg{rg.group(1)}-{rg.group(2)}.parquet"   # stream_v1.subpart_name: no dot before rg (the signature files are named by the file name up to its first dot)
    rel = f"{split}/{pack}/part-{Path(file_name).stem}.parquet"
    dest = Path(out_dir) / rel
    n_rows = 0
    # pre_buffer=False and a buffer_size read a column chunk 1 MiB at a time, not whole: a big row group (400k rows)
    # would otherwise raise the peak
    tmp = dest.with_name(dest.name + ".tmp")  # the part is written here and renamed when complete
    with pq.ParquetFile(Path(src_dir) / file_name, pre_buffer=False, buffer_size=1 << 20) as src:
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with pq.ParquetWriter(tmp, SCHEMA) as writer:
                for batch in src.iter_batches(batch_size=batch_rows_for(src.metadata)):  # every column: meta keeps the others
                    rows = batch.to_pylist()
                    for i, r in enumerate(rows, start=n_rows):
                        if not isinstance(r.get("text"), str):
                            raise ValueError(f"{file_name}: row {i} has no text")
                    cols = {c: [] for c in COLUMNS}
                    for j, r in enumerate(rows, start=n_rows):
                        cols["doc_id"].append(hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16])
                        cols["pack_id"].append(pack)
                        cols["source"].append(f"{hub_id} | {config}")
                        cols["lang_label"].append(config)
                        cols["url"].append(r.get("url"))
                        cols["text"].append(r["text"])
                        meta = {k: v for k, v in r.items() if k != "text"}
                        cols["meta"].append(json.dumps(dict(meta, _row=j, _part=hub_path, **({"_row_groups": [int(rg.group(1)), int(rg.group(2))]} if rg else {})), ensure_ascii=False, default=str))
                    writer.write_table(pa.table({c: pa.array(cols[c], pa.string()) for c in COLUMNS}))
                    n_rows += len(rows)
            os.replace(tmp, dest)  # atomic: dest is whole or absent
        except BaseException:
            tmp.unlink(missing_ok=True)  # no half-written part
            raise
    claim = {"schema": "part-claim-v1", "part": rel, "sha256": sha256_of(dest),
             "bytes": dest.stat().st_size, "rows": n_rows,
             "hub_id": hub_id, "revision": revision or os.environ.get("AXIOM_SOURCE_REVISION") or None,
             "source_rows": n_rows, "filtered_rows": 0, "repeated_rows": 0,
             "settings": {"converter": "hub_to_part_v1", "hub_path": hub_path, "row_groups": [int(rg.group(1)), int(rg.group(2))] if rg else None}}
    (Path(out_dir) / "claim.json").write_text(json.dumps(claim, indent=1) + "\n", encoding="utf-8")
    return claim


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, help="stream_v1's part id: <pack>--data__<config>__<split>__<file>.parquet")
    ap.add_argument("--hub-id", required=True, help="the Hub dataset, for the source column (HuggingFaceFW/fineweb-2)")
    ap.add_argument("--in", dest="src", required=True, help="the folder with the downloaded file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", help="the Hub revision of the file (default: $AXIOM_SOURCE_REVISION, which stream_v1 sets), kept in the claim")
    a = ap.parse_args(argv)
    try:
        claim = convert(a.part, a.hub_id, a.src, a.out, revision=a.revision)
    except (ValueError, OSError) as e:
        print(f"hub_to_part_v1: {e}", file=sys.stderr)
        return 1
    print(json.dumps(claim, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
