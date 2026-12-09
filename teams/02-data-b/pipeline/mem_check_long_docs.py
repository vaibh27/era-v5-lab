#!/usr/bin/env python3
"""mem_check_long_docs.py - peak memory of hub_to_part_v1.py with and without the byte cap on a batch, on synthetic
parquet with long documents (no network). Run from this folder:

    python3 -I mem_check_long_docs.py --tmp <folder with about 2 GB free>

It writes one FineWeb-2-like file (the columns of mem_check_hub_to_part.py; zstd) whose texts are about --kb KB of UTF-8
each, in row groups of --group-rows rows. It converts the file twice, each in its own child process: with the byte cap
switched off (BATCH_BYTES set past any file) and with it on (this folder's hub_to_part_v1.py as it is). It prints
the rows per batch of each, the child's peak RSS and wall time, and whether the two parts have the same columns, rows
and doc_id (in order). The temporary folder is deleted at the end.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow is imported; the children inherit it
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pyarrow as pa  # noqa: E402
from mem_check_hub_to_part import corpus, rows_digest  # noqa: E402

RUNNER = ("import os, resource, subprocess, sys; "
          "subprocess.run(sys.argv[1:], check=True, stdout=subprocess.DEVNULL); "
          "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)")
CHILD = ("import sys; sys.path.insert(0, {here!r}); import hub_to_part_v1 as hp; hp.BATCH_BYTES = {cap}; "
         "sys.exit(hp.main(sys.argv[1:]))")


def run(cap, src_dir, part, out_dir):
    """Peak RSS (bytes) and seconds of one run, with hp.BATCH_BYTES = cap, in a fresh child process."""
    child = CHILD.format(here=str(HERE), cap=cap)
    cmd = [sys.executable, "-I", "-c", child, "--part", part, "--hub-id", "HuggingFaceFW/fineweb-2",
           "--in", str(src_dir), "--out", str(out_dir)]
    t = time.time()
    out = subprocess.run([sys.executable, "-I", "-c", RUNNER, *cmd], check=True, capture_output=True, text=True).stdout
    maxrss = int(out.split()[-1])
    return maxrss * (1 if sys.platform == "darwin" else 1024), time.time() - t  # macOS: bytes; Linux: KB


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tmp", default=None, help="where to make the temporary folder (default: the system's)")
    ap.add_argument("--kb", type=float, default=46.0, help="UTF-8 KB of text per row (default 46, 15 times 3.1)")
    ap.add_argument("--rows", type=int, default=6000, help="rows in the file")
    ap.add_argument("--group-rows", type=int, default=6000, help="rows per row group")
    a = ap.parse_args(argv)
    rnd = random.Random(0)
    text = corpus(rnd, n_words=1_000_000)
    import hub_to_part_v1 as hp
    print("| file | GB | rows | row group rows | KB per row | rows per batch: cap off, cap on "
          "| cap off: peak RSS GB, s | cap on: peak RSS GB, s | columns, rows, doc_id | part sha256 |\n"
          "|---|---|---|---|---|---|---|---|---|---|", flush=True)
    with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
        tmp = Path(tmp)
        (tmp / "raw").mkdir()
        name = "000_00000.parquet"
        n_chars = round(a.kb * 1000 * len(text) / len(text.encode("utf-8")))  # about --kb KB of UTF-8 per row

        def group(first, n):
            starts = [rnd.randrange(len(text) - n_chars) for _ in range(n)]
            return pa.table({
                "text": [text[s:s + n_chars] for s in starts],
                "id": [f"<urn:uuid:{rnd.getrandbits(128):032x}>" for _ in range(n)],
                "url": [f"https://site{i % 997}.example/page/{i}" for i in range(first, first + n)],
                "language": ["san"] * n, "language_score": [rnd.random() for _ in range(n)]})

        path = tmp / "raw" / name
        first = group(0, min(a.group_rows, a.rows))
        with pq.ParquetWriter(path, first.schema, compression="zstd") as w:
            w.write_table(first, row_group_size=a.group_rows)
            done = first.num_rows
            del first
            while done < a.rows:
                g = group(done, min(a.group_rows, a.rows - done))
                w.write_table(g, row_group_size=a.group_rows)
                done += g.num_rows
        meta = pq.ParquetFile(path).metadata
        part = f"ind-sa-fw2--data__san_Deva__train__{name}"
        batch_on = hp.batch_rows_for(meta)
        res = {}
        for label, cap in (("off", 1 << 60), ("on", hp.BATCH_BYTES)):
            peak, secs = run(cap, tmp / "raw", part, tmp / label)
            claim = json.loads((tmp / label / "claim.json").read_text())
            res[label] = (peak, secs, claim, rows_digest(tmp / label / claim["part"]))
        same = res["off"][3] == res["on"][3] and res["off"][2]["rows"] == res["on"][2]["rows"] == a.rows
        print(f"| {name} | {path.stat().st_size / 1e9:.2f} | {a.rows:,} | {a.group_rows:,} | {a.kb:.0f} "
              f"| {min(hp.BATCH_ROWS, a.rows):,}, {batch_on:,} "
              f"| {res['off'][0] / 1e9:.1f}, {res['off'][1]:.0f} | {res['on'][0] / 1e9:.1f}, {res['on'][1]:.0f} "
              f"| {'identical' if same else 'DIFFERENT'} "
              f"| {'same' if res['off'][2]['sha256'] == res['on'][2]['sha256'] else 'differs'} |", flush=True)
        return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
