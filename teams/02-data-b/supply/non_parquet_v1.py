"""TSAI closure list for 02 Data B, item 3 (Fri 4 Dec 19:20 IST): "List every source row that is not parquet (jsonl,
zst, tar) with its largest file size."

Reads the merged source list (`source_list_v1.csv`) and its file lists (`source_list_v1_files*.csv`) and writes
`non_parquet_v1.csv`: one row per source whose files are not all parquet, with the format(s), the file count, the
total bytes and the largest file (path and bytes). Nothing is downloaded.

- The format is the file name's ending (`.jsonl.zst`, `.json.gz`, `.txt`, ...), counted per source.
- A source without file rows (Nemotron-CC on Common Crawl: its sizes were not read, see `source_list_v1.md`) takes
  its format from the file names in its index, given with `--index <pack_id>=<file>` (the index as published, for
  example `data-jsonl.paths.gz`), and its largest file is "not read".
- `--check-hub` also lists every file under each Hub source's paths at its pinned revision (one request per second)
  and reports the files the source list leaves out because their ending is not a data ending (`.tar`, `.zip`, ...).
  A source with such files is a row here too, even if its listed files are parquet.
"""
import argparse
import collections
import csv
import gzip
import re
import sys
import urllib.parse
from pathlib import Path

import source_list_v1 as sl

ENDINGS = (".jsonl.zst", ".jsonl.zstd", ".json.zst", ".jsonl.gz", ".json.gz", ".txt.gz", ".tar.gz", ".parquet",
           ".jsonl", ".json", ".txt", ".zst", ".zstd", ".arrow", ".tar", ".zip", ".gz", ".csv")
OUT_FIELDS = ["lane", "pack_id", "status", "hub_id", "worker", "formats", "files", "bytes", "largest_bytes",
              "largest_gb", "largest_path", "note"]
NOT_DATA = {".gitattributes", "README.md", "LICENSE.md", "LICENSE", ".gitignore"}


def ending(path):
    name = path.rsplit("/", 1)[-1]
    for e in ENDINGS:
        if name.endswith(e):
            return e
    return "." + name.rsplit(".", 1)[-1] if "." in name else "(none)"


def read_file_rows(supply):
    rows = []
    for p in sorted(Path(supply).glob("source_list_v1_files*.csv")):
        with open(p, encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def index_formats(index_bytes, select=""):
    """{ending: count} of the keys in an index file (gzipped or not), keeping those that contain `select`."""
    body = gzip.decompress(index_bytes) if index_bytes[:2] == b"\x1f\x8b" else index_bytes
    keys = [k.strip() for k in body.decode("utf-8").splitlines() if k.strip() and select in k]
    return collections.Counter(ending(k) for k in keys)


def skipped_files(hub_id, revision, path, get=None):
    """Files under `path` at `revision` that the source list leaves out (not a data ending), without the repo's own
    files (README, .gitattributes, ...): [(path, bytes)]."""
    get = get or sl.get
    one_file = sl.is_data(path)
    if one_file:
        return []
    url = f"{sl.HUB}/{hub_id}/tree/{revision}/{urllib.parse.quote(path)}?recursive=true"
    out = []
    while url:
        items, link = get(url)
        for it in items:
            if it["type"] == "file" and not sl.is_data(it["path"]) \
                    and it["path"].rsplit("/", 1)[-1] not in NOT_DATA:
                out.append((it["path"], int(it["size"])))
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def build(sources, file_rows, index=None, skipped=None):
    """Rows of non_parquet_v1.csv. index: {pack_id: index bytes}; skipped: {pack_id: [(path, bytes)]}."""
    index, skipped = index or {}, skipped or {}
    by_pack = collections.defaultdict(list)
    for r in file_rows:
        by_pack[r["pack_id"]].append((r["path"], int(r["bytes"])))
    out = []
    for s in sources:
        files = by_pack.get(s["pack_id"], [])
        extra = skipped.get(s["pack_id"], [])
        base = {k: s.get(k, "") for k in ("lane", "pack_id", "status", "hub_id", "worker")}
        if files or extra:
            fmts = collections.Counter(ending(p) for p, _ in files)
            fmts_extra = collections.Counter(ending(p) for p, _ in extra)
            if set(fmts) <= {".parquet"} and not extra:
                continue
            big_b, big_p = max((b, p) for p, b in files) if files else (0, "")
            note = ""
            if extra:
                eb, ep = max((b, p) for p, b in extra)
                note = (f"{len(extra)} files the source list leaves out (not a data ending: "
                        f"{', '.join(f'{e} {n}' for e, n in sorted(fmts_extra.items()))}); largest {ep} ({eb} bytes)")
            out.append(dict(base, formats="; ".join(f"{e} {n}" for e, n in sorted(fmts.items())), files=len(files),
                            bytes=sum(b for _, b in files), largest_bytes=big_b,
                            largest_gb=f"{big_b / 1e9:.3f}" if files else "", largest_path=big_p, note=note))
        elif s["pack_id"] in index:
            fmts = index_formats(index[s["pack_id"]], s.get("select", "") or "")
            if set(fmts) <= {".parquet"}:
                continue
            out.append(dict(base, formats="; ".join(f"{e} {n}" for e, n in sorted(fmts.items())),
                            files=sum(fmts.values()), bytes="", largest_bytes="", largest_gb="", largest_path="",
                            note="largest file not read: the source list has no sizes for this source "
                                 "(source_list_v1.md, Notes)"))
        else:
            out.append(dict(base, formats="unknown", files=s.get("files", ""), bytes="", largest_bytes="",
                            largest_gb="", largest_path="", note="no file rows and no index given"))
    return out


def main(argv=None, get=None, fetch_bytes=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supply", default=".", help="folder with source_list_v1.csv and its file lists")
    ap.add_argument("--index", action="append", default=[], help="pack_id=file: a local copy of a source's index")
    ap.add_argument("--fetch-index", action="store_true",
                    help="download the index of each source that has no file rows (one small file each)")
    ap.add_argument("--check-hub", action="store_true", help="list each Hub source's files to find left-out ones")
    ap.add_argument("--out", default="non_parquet_v1.csv")
    a = ap.parse_args(argv)
    with open(Path(a.supply) / "source_list_v1.csv", encoding="utf-8") as f:
        sources = list(csv.DictReader(f))
    file_rows = read_file_rows(a.supply)
    with_files = {r["pack_id"] for r in file_rows}
    index = {}
    for item in a.index:
        pack, path = item.split("=", 1)
        index[pack] = Path(path).read_bytes()
    if a.fetch_index:
        fetch_bytes = fetch_bytes or sl.get_bytes
        cache = {}
        for s in sources:
            if s["pack_id"] not in with_files and s["pack_id"] not in index and s["paths"].endswith(sl.INDEX_EXT):
                url = f"https://{s['hub_id']}/{s['paths']}"
                if url not in cache:
                    cache[url] = fetch_bytes(url)
                index[s["pack_id"]] = cache[url]
    skipped = {}
    if a.check_hub:
        for s in sources:
            if s["hub_id"].count("/") != 1:
                continue
            found = []
            for p in s["paths"].split(";"):
                found += skipped_files(s["hub_id"], s["revision"], p, get)
            if found:
                skipped[s["pack_id"]] = found
            print(f"checked {s['pack_id']}: {len(found)} left-out files", file=sys.stderr)
    rows = build(sources, file_rows, index, skipped)
    sl.write_csv(a.out, rows, OUT_FIELDS)
    for r in rows:
        print(f"{r['pack_id']}: {r['formats']}, {r['files']} files, largest "
              f"{r['largest_gb'] + ' GB' if r['largest_gb'] else 'not read'}" + (f" ({r['note']})" if r["note"] else ""))
    print(f"wrote {a.out}: {len(rows)} of {len(sources)} source rows are not all parquet"
          + (f"; Hub folders checked for left-out files: {sum(1 for s in sources if s['hub_id'].count('/') == 1)}"
             if a.check_hub else ""))


if __name__ == "__main__":
    main()
