#!/usr/bin/env python3
"""source_list_v1.py - T02 R2: the source list per lane (Indic, code-adjacent, code, English, math, science), one row
per source.

TSAI's production-readiness task 2 for Team 2 (3 Dec): "Source list per lane: dataset, pinned revision, files, size in
GB, licence, gated or not. One table." TSAI's follow-up (G2, 3 Dec): add the code, math, English and science lanes, a
`worker` column (shared, or tsai-only for anything gated or under special terms), and HPLT's pin and size. TSAI's
review on #1310: add the two NVIDIA rows of #959 (Nemotron-CC, real and synthetic) as tsai-only; HPLT stays shared.

Input: `source_list_v1_sources.csv`, one row per source: lane, pack_id, status, hub_id, revision (the pin), paths
(';'-separated folders or files on the Hub), licence, licence_source, special_terms (empty, or the term and where it is
written), select (empty, or a text every listed file's path must contain: how two sources share one index), sizes
(empty: read each file's size; otherwise why the sizes of an index source are not read), note (empty, or what the
source's files hold when that is not plain text, such as metadata only; it starts the row's note).
- The corpus-v1 packs and the other lanes take their pins from Team 1's dataset list
  (`teams/01-data-a/supply/dataset_list.csv`, #959). FineWeb-2 packs and FinePDFs pin the `train` split only.
- The new Indic languages take theirs from #1223.
- Sources that are not on the Hub publish an index of their files at `https://<hub_id>/<paths>`: HPLT 3.0 a map file
  (`.map`, one file URL per line), Nemotron-CC on Common Crawl a gzipped paths file (`.paths.gz`, one object key per
  line, under the host's root). The pin is the sha256 of the index as published; the sizes come from an HTTP HEAD of
  each file (HEAD_WORKERS at a time). Neither publishes a per-file checksum, so their files have no sha256.
  Nemotron-CC's sizes are not read (`sizes` says why): data.commoncrawl.org refused bulk HEAD requests (HTTP 403), and
  the S3 listing needs an AWS account. Its rows give the file count and the pin; bytes and the file list are empty,
  for TSAI to fill from an S3 listing.

For every Hub source, the script reads from the Hugging Face Hub API, without downloading any data file:
- the dataset's `gated` flag, its card licence, and the sha of its main branch today (`/api/datasets/<id>`);
- every file under the paths **at the pinned revision**, with its size and LFS sha256 (`/tree/<revision>/<path>`). For
  a gated dataset the Hub lists the files but hides the sha256 ('****...') without a token; it is left empty.

`worker` = `tsai-only` if the Hub says the dataset is gated or `special_terms` is not empty, else `shared`.

It writes:
- `source_list_v1.csv`: one row per source: files, bytes, GB, gated, worker, whether the pin is still the dataset's
  main, and the sha256 of the source's file list (`path size sha256` lines, sorted), which pins the file set itself;
- the file lists, one row per file: lane, pack_id, hub_id, revision, path, bytes, sha256, url. These are the part lists
  for a downloader (T02 R1); a downloaded file can be checked against its bytes and sha256.
  - `source_list_v1_files.csv`: the files of the indic and code-adjacent lanes (the file R1's make-queue reads);
  - `source_list_v1_files_<lane>.csv`: the files of each other lane, in parts `_1`, `_2`, ... when one file would
    pass MAX_FILE_BYTES (pr-guard allows 5 MB per file).
  R1's make-queue downloads each file from its `url`.

Usage:
    python3 -I source_list_v1.py --sources source_list_v1_sources.csv --out-dir .
Standard library only; needs network access to huggingface.co, data.hplt-project.org and data.commoncrawl.org.
"""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co/api/datasets"
DATA_EXT = (".parquet", ".jsonl", ".json", ".jsonl.gz", ".json.gz", ".txt", ".txt.gz", ".zst", ".arrow")
UA = {"User-Agent": "era-v5-data-b-source-list"}
MAIN_FILES_LANES = ("indic", "code-adjacent")
MAX_FILE_BYTES = 4_500_000
HEAD_WORKERS = 8
INDEX_EXT = (".map", ".paths.gz")


def get(url, tries=6):
    """JSON from url and the Link header (long listings come in pages). One request per second at most; on HTTP 429
    and 5xx it waits 20, 40, 60 ... s and tries again."""
    for attempt in range(tries):
        time.sleep(1)
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8")), r.headers.get("Link", "")
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))


def retry(fn, tries=6):
    """fn(), tried again after 20, 40, 60 ... s on HTTP 429 and 5xx, like get()."""
    for attempt in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))


def get_bytes(url):
    """The body of url (a small file: HPLT's map)."""
    def once():
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
            return r.read()
    return retry(once)


def head_size(url):
    """Content-Length of url from an HTTP HEAD request; nothing is downloaded."""
    def once():
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=90) as r:
            return int(r.headers["Content-Length"])
    return retry(once)


def is_data(path):
    return path.endswith(DATA_EXT)


def lfs_sha256(item):
    """The LFS object id of a tree item, or '' when there is none or the Hub hides it (gated dataset, no token)."""
    oid = (item.get("lfs") or {}).get("oid", "")
    return "" if set(oid) <= {"*"} else oid


def list_files(hub_id, revision, path):
    """Data files under the folder `path`, or the one file `path`, at revision: [(path, bytes, sha256)]. The sha256 is
    the LFS object id; a file stored outside LFS, or in a gated dataset, has none ('')."""
    one_file = is_data(path)
    folder = path.rsplit("/", 1)[0] if one_file and "/" in path else ("" if one_file else path)
    url = f"{HUB}/{hub_id}/tree/{revision}/{urllib.parse.quote(folder)}?recursive=true"
    out = []
    while url:
        items, link = get(url)
        for it in items:
            if it["type"] != "file" or not is_data(it["path"]) or (one_file and it["path"] != path):
                continue
            out.append((it["path"], int(it["size"]), lfs_sha256(it)))
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def file_list_sha256(files):
    """sha256 of the sorted 'path size sha256' lines: two sources have the same value only if they name the same
    files with the same bytes."""
    lines = "".join(f"{p} {n} {s}\n" for p, n, s in sorted(files))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def card_licence(info):
    """The licence on the dataset card: a string, or several joined by '; ' (the Hub gives a list for some)."""
    lic = (info.get("cardData") or {}).get("license")
    if isinstance(lic, list):
        lic = "; ".join(str(x) for x in lic)
    return lic or "none on the card"


def gated_text(flag):
    """The Hub's `gated` field: False, 'auto' (access granted on request at once) or 'manual' (an owner approves)."""
    return "no" if flag in (False, None) else f"yes ({flag})"


def worker(gated, special_terms):
    """TSAI's rule: tsai-only for anything gated or under special terms, else shared."""
    return "tsai-only" if gated.startswith("yes") or special_terms.strip() else "shared"


def hub_url(hub_id, revision, path):
    return f"https://huggingface.co/datasets/{hub_id}/resolve/{revision}/{path}"


def index_source(s, fetch_bytes, fetch_size):
    """A source that is not on the Hub but publishes an index of its files (HPLT 3.0's map, Common Crawl's paths.gz):
    the row's fields and its files [(path, bytes, '', url)]. The pin is the sha256 of the index as published."""
    index_url = f"https://{s['hub_id']}/{s['paths']}"
    raw = fetch_bytes(index_url)
    sha = hashlib.sha256(raw).hexdigest()
    body = gzip.decompress(raw) if s["paths"].endswith(".gz") else raw
    host = s["hub_id"].split("/", 1)[0]
    urls = []
    for line in body.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            urls.append(line if line.startswith(("http://", "https://")) else f"https://{host}/{line.lstrip('/')}")
    select = (s.get("select") or "").strip()
    if select:
        urls = [u for u in urls if select in u]
    prefix = f"https://{s['hub_id']}/"
    gated = "no (not on the Hub)"
    picked = f", files whose path contains '{select}'" if select else ""
    why = (s.get("sizes") or "").strip()
    if why:  # the files are counted and pinned, but not sized: no file rows (a downloader needs the bytes)
        return dict(files=len(urls), bytes="", size_gb="", gated=gated,
                    worker=worker(gated, s.get("special_terms", "") or ""),
                    pin_is_main="yes" if sha == s["revision"] else f"no (index is now {sha[:8]})",
                    file_list_sha256="", card_licence="",
                    note=f"not on the Hugging Face Hub: pin = sha256 of {index_url}{picked}; sizes not read: {why}"), []
    with concurrent.futures.ThreadPoolExecutor(HEAD_WORKERS) as pool:
        sizes = list(pool.map(fetch_size, urls))
    files = [(u[len(prefix):] if u.startswith(prefix) else u, n, "", u) for u, n in zip(urls, sizes)]
    total = sum(f[1] for f in files)
    row = dict(files=len(files), bytes=total, size_gb=f"{total / 1e9:.3f}", gated=gated,
               worker=worker(gated, s.get("special_terms", "") or ""),
               pin_is_main="yes" if sha == s["revision"] else f"no (index is now {sha[:8]})",
               file_list_sha256=file_list_sha256([f[:3] for f in files]) if files else "", card_licence="",
               note=f"not on the Hugging Face Hub: pin = sha256 of {index_url}{picked}; sizes from HTTP HEAD; "
                    f"no per-file sha256")
    return row, files


def build(sources, fetch_info=None, fetch_files=None, fetch_bytes=None, fetch_size=None):
    """Rows for source_list_v1.csv and the file lists. fetch_info(hub_id) -> the dataset's API info;
    fetch_files(hub_id, revision, path) -> [(path, bytes, sha256)]; fetch_bytes(url) -> bytes; fetch_size(url) -> int
    (all replaceable in tests)."""
    fetch_info = fetch_info or (lambda h: get(f"{HUB}/{h}")[0])
    fetch_files = fetch_files or list_files
    fetch_bytes = fetch_bytes or get_bytes
    fetch_size = fetch_size or head_size
    info, rows, file_rows = {}, [], []
    for s in sources:
        r = dict(s)
        sp = s.get("special_terms", "") or ""
        if s["hub_id"].count("/") != 1:  # a Hub dataset id is owner/name; HPLT's is a web path
            if s["paths"].endswith(INDEX_EXT):
                fields, files = index_source(s, fetch_bytes, fetch_size)
                r.update(fields)
                file_rows += [dict(lane=s["lane"], pack_id=s["pack_id"], hub_id=s["hub_id"], revision=s["revision"],
                                   path=p, bytes=n, sha256=h, url=u) for p, n, h, u in sorted(files)]
            else:
                gated = "no (not on the Hub)"
                r.update(files=0, bytes=0, size_gb="", gated=gated, worker=worker(gated, sp), pin_is_main="",
                         file_list_sha256="", card_licence="", note="not on the Hugging Face Hub: files not listed")
            rows.append(r)
            continue
        if s["hub_id"] not in info:
            info[s["hub_id"]] = fetch_info(s["hub_id"])
        i = info[s["hub_id"]]
        files = []
        for p in s["paths"].split(";"):
            files += fetch_files(s["hub_id"], s["revision"], p)
        total = sum(n for _, n, _ in files)
        gated = gated_text(i.get("gated"))
        hidden = sum(1 for _, _, h in files if not h)
        note = "" if files else "no data files at this revision and path"
        if files and hidden:
            note = f"{hidden} of {len(files)} files without sha256" + (" (gated: the Hub hides it without a token)"
                                                                       if gated.startswith("yes") else "")
        note = "; ".join(x for x in ((s.get("note") or "").strip(), note) if x)
        r.update(files=len(files), bytes=total, size_gb=f"{total / 1e9:.3f}", gated=gated, worker=worker(gated, sp),
                 pin_is_main="yes" if i.get("sha") == s["revision"] else f"no (main is {str(i.get('sha'))[:8]})",
                 file_list_sha256=file_list_sha256(files) if files else "",
                 card_licence=card_licence(i), note=note)
        rows.append(r)
        file_rows += [dict(lane=s["lane"], pack_id=s["pack_id"], hub_id=s["hub_id"], revision=s["revision"], path=p,
                           bytes=n, sha256=h, url=hub_url(s["hub_id"], s["revision"], p)) for p, n, h in sorted(files)]
    return rows, file_rows


FIELDS = ["lane", "pack_id", "status", "hub_id", "revision", "paths", "select", "files", "bytes", "size_gb", "licence",
          "licence_source", "card_licence", "gated", "special_terms", "worker", "pin_is_main", "file_list_sha256",
          "note"]
FILE_FIELDS = ["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"]


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def csv_text(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def split_rows(rows, fields, max_bytes=MAX_FILE_BYTES):
    """rows cut into consecutive parts whose CSV (with header) stays at most max_bytes."""
    header = len(csv_text([], fields).encode("utf-8"))
    parts, cur, size = [], [], header
    for r in rows:
        n = len(csv_text([r], fields).encode("utf-8")) - header
        if cur and size + n > max_bytes:
            parts.append(cur)
            cur, size = [], header
        cur.append(r)
        size += n
    if cur:
        parts.append(cur)
    return parts


def file_outputs(file_rows, max_bytes=MAX_FILE_BYTES):
    """{file name: rows}: the indic and code-adjacent files in source_list_v1_files.csv, each other lane in its own
    file (in parts when too big)."""
    out = {"source_list_v1_files.csv": []}
    by_lane = {}
    for r in file_rows:
        if r["lane"] in MAIN_FILES_LANES:
            out["source_list_v1_files.csv"].append(r)
        else:
            by_lane.setdefault(r["lane"], []).append(r)
    for lane, rows in sorted(by_lane.items()):
        parts = split_rows(rows, FILE_FIELDS, max_bytes)
        if len(parts) == 1:
            out[f"source_list_v1_files_{lane}.csv"] = parts[0]
        else:
            for k, part in enumerate(parts, 1):
                out[f"source_list_v1_files_{lane}_{k}.csv"] = part
    return out


def main(argv=None, fetch_info=None, fetch_files=None, fetch_bytes=None, fetch_size=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="source_list_v1_sources.csv")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args(argv)
    with open(a.sources, encoding="utf-8") as f:
        sources = list(csv.DictReader(f))
    rows, file_rows = build(sources, fetch_info, fetch_files, fetch_bytes, fetch_size)
    write_csv(f"{a.out_dir}/source_list_v1.csv", rows, FIELDS)
    outputs = file_outputs(file_rows)
    for old in sorted(Path(a.out_dir).glob("source_list_v1_files_*.csv")):  # parts of an earlier run that this
        if old.name not in outputs:                                        # run does not write again
            old.unlink()
            print(f"removed {old.name} (not written by this run)")
    for name, part in outputs.items():
        write_csv(f"{a.out_dir}/{name}", part, FILE_FIELDS)
    for lane in sorted({r["lane"] for r in rows}):
        lr = [r for r in rows if r["lane"] == lane]
        print(f"{lane}: {len(lr)} sources, {sum(r['files'] for r in lr)} files, "
              f"{sum(r['bytes'] or 0 for r in lr) / 1e9:.1f} GB, tsai-only {sum(r['worker'] == 'tsai-only' for r in lr)}"
              + (f", {sum(1 for r in lr if r['bytes'] == '')} without sizes" if any(r['bytes'] == '' for r in lr) else ""))
    print(f"wrote source_list_v1.csv ({len(rows)} rows) and "
          + ", ".join(f"{n} ({len(p)} rows)" for n, p in outputs.items()))


if __name__ == "__main__":
    main()
