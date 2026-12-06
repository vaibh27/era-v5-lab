"""Every piece boundary of IndicCorpV2's .txt files, checked against the rules in txt_pieces.py, by HTTP range requests.

    python -B teams/04-ke2/txt_pieces/real_boundaries.py --json teams/04-ke2/txt_pieces/results/real_boundaries_indiccorpv2.json

The files and their sizes, revision and sha256 come from teams/02-data-b/supply/source_list_v1_files.csv (every row whose
path ends in .txt: the eight IndicCorpV2 packs). Each file is cut into pieces of txt_pieces.PIECE_BYTES. At every boundary
between two pieces, and at the two joints of hi-1/hi-2/hi-3, the script reads only the bytes around the boundary and records:

  - whether the boundary falls inside a line, and inside a character;
  - the line that runs over it (owned by the piece before): it must decode as UTF-8 when read whole;
  - the first line the piece after owns: it must start right after that line (so no line is lost or read twice).

At the joints it also reads each file on its own (join=False), as a converter that converts one file at a time would.
Counts, offsets and lengths only: no text is kept or written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import txt_pieces as tp  # noqa: E402

tp.CHUNK = 1 << 12  # read lines 4 KiB at a time (most lines are under 1 KB), so a boundary needs one or two requests
LAB = HERE.parents[2]
SOURCE_FILES = LAB / "teams/02-data-b/supply/source_list_v1_files.csv"
BLOCK = 1 << 14  # bytes per range request
UA = {"User-Agent": "ke2-txt-pieces-check"}


class Remote:
    """One file at its pinned URL, read in aligned blocks that are fetched once."""

    def __init__(self, url: str, size: int, stats: dict):
        self.url, self.size, self.stats = url, size, stats
        self.blocks: dict[int, bytes] = {}
        self.lock = threading.Lock()

    def block(self, k: int) -> bytes:
        with self.lock:
            if k in self.blocks:
                return self.blocks[k]
        start, n = k * BLOCK, min(BLOCK, self.size - k * BLOCK)
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={start}-{start + n - 1}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise SystemExit(f"{self.url}: expected HTTP 206 for a range request, got {r.status}")
                    data = r.read()
                break
            except (TimeoutError, ConnectionError, urllib.error.URLError):
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        if len(data) != n:
            raise SystemExit(f"{self.url}: asked for {n} bytes at {start}, got {len(data)}")
        with self.lock:
            self.blocks[k] = data
            self.stats["requests"] += 1
            self.stats["bytes"] += n
        return data

    def read(self, offset: int, n: int) -> bytes:
        first, last = offset // BLOCK, (offset + n - 1) // BLOCK
        data = b"".join(self.block(k) for k in range(first, last + 1))
        skip = offset - first * BLOCK
        return data[skip:skip + n]


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("x-linked-size") or r.headers["Content-Length"])


def txt_packs(path: Path) -> dict[str, list[dict]]:
    packs: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["path"].endswith(".txt"):
                packs[row["pack_id"]].append(row)
    return dict(packs)


def utf8_ok(raw: bytes) -> str | None:
    """None if raw is valid UTF-8, else the decoder's reason and where."""
    try:
        raw.decode("utf-8")
        return None
    except UnicodeDecodeError as err:
        return f"{err.reason} at byte {err.start} of {len(raw)}"


def check_boundary(stream: tp.Stream, b: int) -> dict:
    """The rules at stream offset b, where one piece ends and the next begins (joined stream)."""
    lo, hi = 0, stream.starts[-1]
    before, at = stream.read(b - 1, 1, hi)[0], stream.read(b, 1, hi)[0]
    name, off = stream.locate(b)
    out = {"file": name, "offset": off, "in_line": before != 0x0A, "in_char": 0x80 <= at <= 0xBF}
    nxt = tp.first_line_start(stream, b, lo, hi)
    if out["in_line"]:
        start, nl = tp.line_around(stream, b - 1, lo, hi)
        out["line_bytes"] = nl - start
        out["line_utf8_error"] = utf8_ok(stream.read(start, nl - start, hi))
        out["next_starts_after_it"] = nxt == min(nl + 1, hi)
    else:
        out["next_starts_after_it"] = nxt == b
    return out


def check_joint(stream: tp.Stream, i: int) -> dict:
    """The joint between file i - 1 and file i, read joined and read apart."""
    b = stream.starts[i]
    tail = stream.read(b - 3, 3, b)
    head = stream.read(b, 3, stream.starts[i + 1])
    out = {"joint": f"{stream.names[i - 1]} | {stream.names[i]}", "last_bytes_before": tail.hex(" "),
           "first_bytes_after": head.hex(" "), **{f"joined_{k}": v for k, v in check_boundary(stream, b).items()
                                                  if k not in ("file", "offset")}}
    lo_a, lo_b, hi_b = stream.starts[i - 1], b, stream.starts[i + 1]
    if out["joined_in_line"]:
        start, _ = tp.line_around(stream, b - 1, lo_a, b)  # file i - 1 alone: its last line ends at the file's end
        raw_a = stream.read(start, b - start, b)
        raw_b, _ = tp.read_line(stream, lo_b, hi_b)  # file i alone: its first line starts at byte 0
        out["apart"] = {"documents": 2, "end_of_first_file_bytes": len(raw_a), "end_utf8_error": utf8_ok(raw_a),
                        "start_of_second_file_bytes": len(raw_b), "start_utf8_error": utf8_ok(raw_b)}
    return out


def check_pack(pack: str, rows: list[dict], workers: int, stats: dict) -> dict:
    files = []
    for r in rows:
        size = head_size(r["url"])
        if size != int(r["bytes"]):
            raise SystemExit(f"{r['path']}: the Hub says {size:,} bytes, the source list {int(r['bytes']):,}")
        files.append((r["path"], size, Remote(r["url"], size, stats).read))
    stream = tp.Stream(files, join=True)
    pieces = tp.plan(stream)
    inner = [stream.starts[stream.index(p.file)] + p.start for p in pieces if p.start > 0]
    with ThreadPoolExecutor(workers) as ex:
        bounds = list(ex.map(lambda b: check_boundary(stream, b), inner))
    edges = []
    for k, (name, size) in enumerate(zip(stream.names, stream.sizes)):
        first = stream.read(stream.starts[k], 1, stream.starts[-1])[0]
        last = stream.read(stream.starts[k + 1] - 1, 1, stream.starts[-1])[0]
        edges.append({"file": name, "bytes": size, "pieces": sum(p.file == name for p in pieces),
                      "starts_on_a_character": not 0x80 <= first <= 0xBF, "ends_with_newline": last == 0x0A})
    joints = [check_joint(stream, i) for i in range(1, len(stream.names))]
    in_line = [x for x in bounds if x["in_line"]]
    return {
        "pack": pack,
        "files": edges,
        "piece_boundaries": len(bounds),
        "inside_a_line": len(in_line),
        "inside_a_character": sum(x["in_char"] for x in bounds),
        "longest_line_over_a_boundary": max((x["line_bytes"] for x in in_line), default=0),
        "lines_over_a_boundary_not_utf8": sum(x["line_utf8_error"] is not None for x in in_line),
        "next_piece_starts_right_after": sum(x["next_starts_after_it"] for x in bounds),
        "joints": joints,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True, help="where to write the results")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--packs", nargs="*", help="only these packs (default: every .txt pack in the source list)")
    a = ap.parse_args(argv)
    t0, stats = time.perf_counter(), {"requests": 0, "bytes": 0}
    packs = txt_packs(SOURCE_FILES)
    revisions = {r["revision"] for rows in packs.values() for r in rows}
    results = []
    for pack, rows in packs.items():
        if a.packs and pack not in a.packs:
            continue
        res = check_pack(pack, rows, a.workers, stats)
        results.append(res)
        print(f"{pack:20s} files {len(rows)}  boundaries {res['piece_boundaries']:4d}  inside a line {res['inside_a_line']:4d}"
              f"  inside a character {res['inside_a_character']:4d}  next piece right after {res['next_piece_starts_right_after']:4d}"
              f"  not UTF-8 {res['lines_over_a_boundary_not_utf8']}  longest {res['longest_line_over_a_boundary']:,} B", flush=True)
        for j in res["joints"]:
            print(f"  joint {j['joint']}: ...{j['last_bytes_before']} | {j['first_bytes_after']}...  inside a line "
                  f"{j['joined_in_line']}, inside a character {j['joined_in_char']}; joined: one line of "
                  f"{j.get('joined_line_bytes', 0):,} B, UTF-8 error {j.get('joined_line_utf8_error')}; apart: {j.get('apart')}")
        for e in res["files"]:
            print(f"  {e['file']}: {e['bytes']:,} B, {e['pieces']} pieces, starts on a character {e['starts_on_a_character']},"
                  f" ends with a newline {e['ends_with_newline']}")
    total = {k: sum(r[k] for r in results) for k in ("piece_boundaries", "inside_a_line", "inside_a_character",
                                                     "lines_over_a_boundary_not_utf8", "next_piece_starts_right_after")}
    ok = (total["lines_over_a_boundary_not_utf8"] == 0 and total["next_piece_starts_right_after"] == total["piece_boundaries"]
          and all(j["joined_line_utf8_error"] is None for r in results for j in r["joints"] if j["joined_in_line"]))
    out = {
        "check": "every piece boundary of the IndicCorpV2 .txt files under txt_pieces.py's rules",
        "verdict": "PASS" if ok else "FAIL",
        "piece_bytes": tp.PIECE_BYTES,
        "source_list": {"path": SOURCE_FILES.relative_to(LAB).as_posix(), "sha256": sha256_file(SOURCE_FILES),
                        "revisions": sorted(revisions)},
        "code_sha256": {name: sha256_file(HERE / name) for name in ("txt_pieces.py", "real_boundaries.py")},
        "total": total,
        "packs": results,
        "range_requests": stats["requests"],
        "bytes_read": stats["bytes"],
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"total: {total}; verdict {out['verdict']}; {stats['requests']:,} range requests, {stats['bytes']:,} bytes read, "
          f"{out['seconds']} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
