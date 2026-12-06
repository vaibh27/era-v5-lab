#!/usr/bin/env python3
"""mem_check_hub_to_part.py - peak memory of hub_to_part_v1.py before and after the row-group streaming (TSAI, 5 Dec),
on synthetic parquet (no network). Run from this folder, in a git checkout:

    python3 -I mem_check_hub_to_part.py --tmp <folder with about 5 GB free>

It writes FineWeb-2-like files (text plus id, dump, url, date, file_path, language, language_score, language_script,
minhash_cluster_size, top_langs; zstd; about 3.1 KB of text per row; 100k-row row groups) of about each --sizes GB, and
one of the largest size with 400k-row row groups. On each file it runs the whole-file read (hub_to_part_v1.py at
--old-commit, taken with git show) and this folder's hub_to_part_v1.py, each in its own child process, and prints the
child's peak RSS and wall time, and whether the two parts have the same columns, rows and doc_id (in order). The
temporary folder is deleted at the end.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow is imported; the children inherit it
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
OLD_COMMIT = "fda30d6a4796ee1c201a2c104e0b4a6df77170bd"  # the last hub_to_part_v1.py with read_table().to_pylist()
ZWJ, ZWNJ = chr(0x200D), chr(0x200C)


def corpus(rnd, n_words=3_000_000):
    """A long text of random words from a small vocabulary in Devanagari, Telugu and Latin letters, some with ZWJ or
    ZWNJ; rows are slices of it."""
    letters = ["कखगघचजटडतदनपबमयरलवशसह", "కగచజటడతదనపబమయరలవశసహ", "abcdefghijklmnopqrstuvwxyz"]
    words = ["".join(rnd.choices(rnd.choice(letters), k=rnd.randint(2, 8))) for _ in range(4000)]
    words += [f"क्{ZWJ}ष", f"క్{ZWNJ}ష"]
    return " ".join(rnd.choices(words, k=n_words))


def write_hub_file(path, gb, group_rows, text, rnd):
    """Row groups of group_rows rows, as many as bring the file closest to gb GB; returns the row count."""
    n_chars = round(3100 * len(text) / len(text.encode("utf-8")))  # about 3.1 KB of UTF-8 per row on average

    def group(first):
        ids = range(first, first + group_rows)
        starts = [rnd.randrange(len(text) - 2 * n_chars) for _ in ids]
        return pa.table({
            "text": [text[s:s + rnd.randint(n_chars // 2, 3 * n_chars // 2)] for s in starts],
            "id": [f"<urn:uuid:{rnd.getrandbits(128):032x}>" for _ in ids],
            "dump": ["CC-MAIN-2024-10"] * group_rows,
            "url": [f"https://site{i % 997}.example/page/{i}" for i in ids],
            "date": ["2024-02-21T10:00:00Z"] * group_rows,
            "file_path": [f"s3://commoncrawl/crawl-data/CC-MAIN-2024-10/segments/{i % 89}.warc.gz" for i in ids],
            "language": ["san"] * group_rows,
            "language_score": [rnd.random() for _ in ids],
            "language_script": ["Deva"] * group_rows,
            "minhash_cluster_size": [rnd.randint(1, 50) for _ in ids],
            "top_langs": ['{"san_Deva_score": 0.97}'] * group_rows})

    first = group(0)
    with pq.ParquetWriter(path, first.schema, compression="zstd") as w:
        w.write_table(first, row_group_size=group_rows)
        del first
        groups = max(1, round(gb * 1e9 / path.stat().st_size))  # the first group's size sets the count
        for g in range(1, groups):
            w.write_table(group(g * group_rows), row_group_size=group_rows)
    return groups * group_rows


def run(script, src_dir, part, out_dir):
    """Peak RSS (bytes) and seconds of one hub_to_part run. RUSAGE_CHILDREN gives the largest child a process has
    waited for, so each run gets a fresh Python parent whose only child is the run."""
    code = ("import resource, subprocess, sys; subprocess.run(sys.argv[1:], check=True, stdout=subprocess.DEVNULL); "
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)")
    cmd = [sys.executable, "-I", str(script), "--part", part, "--hub-id", "HuggingFaceFW/fineweb-2",
           "--in", str(src_dir), "--out", str(out_dir)]
    t = time.time()
    out = subprocess.run([sys.executable, "-I", "-c", code, *cmd], check=True, capture_output=True, text=True).stdout
    maxrss = int(out.split()[-1])
    return maxrss * (1 if sys.platform == "darwin" else 1024), time.time() - t  # macOS: bytes; Linux: KB


def rows_digest(path):
    """Column names and types, row count, and a sha256 over every row in order (JSON): equal for equal rows whatever
    the row groups."""
    f = pq.ParquetFile(path)
    h, n = hashlib.sha256(), 0
    for batch in f.iter_batches(batch_size=10_000):
        for r in batch.to_pylist():
            h.update(json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n")
        n += batch.num_rows
    return [(x.name, str(x.type)) for x in f.schema_arrow], n, h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tmp", default=None, help="where to make the temporary folder (default: the system's)")
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.1, 0.25, 0.5], help="file sizes in GB")
    ap.add_argument("--old-commit", default=OLD_COMMIT, help="the commit of the whole-file read version")
    a = ap.parse_args(argv)
    rnd = random.Random(0)
    text = corpus(rnd)
    print("| file | GB | rows | row group rows | whole-file read: peak RSS GB, s | streaming: peak RSS GB, s "
          "| columns, rows, doc_id | part sha256 |\n|---|---|---|---|---|---|---|---|", flush=True)
    with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
        tmp = Path(tmp)
        old = tmp / "hub_to_part_v1_old.py"
        old.write_bytes(subprocess.run(["git", "show", f"{a.old_commit}:./hub_to_part_v1.py"], cwd=HERE,
                                       check=True, capture_output=True).stdout)
        for k, (gb, group) in enumerate([(gb, 100_000) for gb in a.sizes] + [(max(a.sizes), 400_000)]):
            name = f"{k:03d}_00000.parquet"
            (tmp / "raw").mkdir(exist_ok=True)
            rows = write_hub_file(tmp / "raw" / name, gb, group, text, rnd)
            part = f"ind-sa-fw2--data__san_Deva__train__{name}"
            res = {}
            for label, script in (("old", old), ("new", HERE / "hub_to_part_v1.py")):
                peak, secs = run(script, tmp / "raw", part, tmp / label)
                claim = json.loads((tmp / label / "claim.json").read_text())
                res[label] = (peak, secs, claim, rows_digest(tmp / label / claim["part"]))
            same = res["old"][3] == res["new"][3] and res["old"][2]["rows"] == res["new"][2]["rows"] == rows
            print(f"| {name} | {(tmp / 'raw' / name).stat().st_size / 1e9:.2f} | {rows:,} | {group:,} "
                  f"| {res['old'][0] / 1e9:.1f}, {res['old'][1]:.0f} | {res['new'][0] / 1e9:.1f}, {res['new'][1]:.0f} "
                  f"| {'identical' if same else 'DIFFERENT'} "
                  f"| {'same' if res['old'][2]['sha256'] == res['new'][2]['sha256'] else 'differs'} |", flush=True)
            for p in [tmp / "raw" / name, *(tmp / label / res[label][2]["part"] for label in res)]:
                p.unlink()
            if not same:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
