#!/usr/bin/env python3
"""txt_to_part.py - the .txt converter (T04, 6 Dec 2026): one byte-range piece of an IndicCorpV2 .txt pack to one part with
the week-1 pack columns, which Team 1's clean_job.py --claim cleans. It is stream_v1's first stage for a .txt piece, as
teams/02-data-b/pipeline/hub_to_part_v1.py is for a parquet Hub file.

    python -I teams/04-ke2/txt_pieces/txt_to_part.py --part {part} --out {out} [--in {in}]
    python -I teams/04-ke2/txt_pieces/txt_to_part.py --list-parts ind-hi-indiccorp      (the part ids of a pack)

{part} names the piece: <pack>--<Hub path with / as __>--p<5 digits>. ind-hi-indiccorp--data__hi-1.txt--p00208 is piece 208
of data/hi-1.txt: bytes [208 x 128,000,000, 209 x 128,000,000) of that file (the last piece of a file ends at its end). The
pack's files, in stream order, with their bytes, sha256 and URL at the pinned revision, come from
teams/02-data-b/supply/source_list_v1_files.csv.

The rules are txt_pieces.py's, with TSAI's rulings on #1462 (5 Dec):
  - a document is one non-empty line; blank lines are dropped; a line of spaces only is kept;
  - the files of a pack are read as one stream (hi-1, hi-2, hi-3): the last piece of hi-1 reads into hi-2 to finish its
    last line, and the first piece of hi-2 skips that line;
  - the line key is stream_offset, the byte offset where the line starts in the pack's whole stream;
  - the piece's own bytes are hashed after download (piece.sha256 in the claim).

Bytes. A file of the pack that is whole in --in (stream_v1 downloaded it and checked its sha256) is read from there.
Otherwise the piece's own bytes [s, e) are fetched with an HTTP range request at the pinned URL (continued with a new range
request after an error), and the few bytes around them (the byte before s; the rest of the last line past e, which can be in
the next file) with small range requests. Every answer must be 206 with the asked Content-Range and the file's size.

Written:
  {out}/train/<pack>/part-<file stem>-p<5 digits>.parquet, one row per distinct line of the piece, in stream order, with
  the columns of hub_to_part_v1.py (all strings). A line that the piece holds more than once (IndicCorpV2 repeats some
  short lines word for word) has one doc_id under the week-1 rule, and Team 1's clean_job.py refuses a part with a doc_id
  twice: its first copy is the row, and the later copies' stream offsets are its meta's "repeats".
    doc_id      the first 16 hex of the sha256 of the text (the week-1 rule)
    pack_id     <pack>
    source      "<hub id> | <lang_label>"
    lang_label  IndicCorpV2's own name for the file's language and script (hin_Deva for hi-1/2/3, doi_Deva for dg, ...)
    url         null: a line of a .txt file has no url
    text        the line, byte for byte (no normalisation: ZWJ and ZWNJ stay)
    meta        JSON: stream_offset (the line key), piece (<path>:<5 digits>), file (<path>), offset (in that file),
                repeats (the stream offsets of the same line later in the piece; usually [])
  {out}/claim.json, the part-claim-v1 that clean_job.py --claim checks the part against (part, sha256, bytes, rows), with
    "piece_sha256", the sha256 of the piece's own bytes as downloaded, which clean_job.py keeps in the claim it records,
    so it reaches the part manifest (clean.claim) and stream_v1's done marker (TSAI on #1511), and "piece": the piece's
    record: its range, the same sha256, the stream bytes its documents come from ("owned") and their sha256, and the
    code's sha256.

Round trip. Before the claim is written, the part is read back and the owned bytes are rebuilt from it (each text at its
stream_offset and its repeats, newline bytes everywhere else); they must equal the bytes read, byte for byte. A piece owns the lines that
start in it, so its owned bytes run from the first line start at or after s to the first line start at or after e: the
owned bytes of a file's pieces, in order, are the file (the pack's stream) with nothing missing or read twice.

A line that is not valid UTF-8, or longer than 16 MiB, a failed download or a failed round trip stops the stage with the
file and byte in the message, and leaves no part file and no claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # as hub_to_part_v1.py: set before pyarrow is imported
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import txt_pieces as tp  # noqa: E402

LAB = HERE.parents[2]
SOURCE_FILES = LAB / "teams/02-data-b/supply/source_list_v1_files.csv"
SPLIT = "train"  # IndicCorpV2's .txt files have no held-out split
COLUMNS = ["doc_id", "pack_id", "source", "lang_label", "url", "text", "meta"]  # hub_to_part_v1.py's columns, in its order
SCHEMA = pa.schema([(c, pa.string()) for c in COLUMNS])
BATCH_ROWS = 10_000  # rows written, and read back, at a time
# IndicCorpV2's own split names (language_Script, the FineWeb-2 folder names; teams/02-data-b/supply/new_langs_v1.py), by
# the language part of the file name: data/hi-1.txt -> hi, data/dg.txt -> dg
LANG_LABEL = {"hi": "hin_Deva", "pa": "pan_Guru", "as": "asm_Beng", "ne": "npi_Deva", "mai": "mai_Deva", "gom": "gom_Deva",
              "dg": "doi_Deva", "bd": "brx_Deva"}
USER_AGENT = "ke2-txt-to-part"
BLOCK = 1 << 16  # bytes per range request for the bytes around a piece
ATTEMPTS = 8  # range requests in a row that bring no new byte before a download gives up
PART_INDEX = re.compile(r"[0-9]{5,}")


class FetchError(RuntimeError):
    """A download that cannot finish: an answer that is not the asked range of the pinned file, or no progress."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_part(part: str) -> tuple[str, str, int]:
    """(pack, Hub path, piece index) of a part id <pack>--<Hub path with / as __>--p<5 digits>."""
    pack, sep, rest = part.partition("--")
    name, sep2, index = rest.rpartition("--p")
    if not (sep and sep2 and pack and name.endswith(".txt") and PART_INDEX.fullmatch(index)) or any(c in part for c in "/\\\0"):
        raise ValueError(f"part {part!r}: expected <pack>--<Hub path with / as __>--p<5 digits>, for example "
                         "ind-hi-indiccorp--data__hi-1.txt--p00208")
    return pack, name.replace("__", "/"), int(index)


def part_id(pack: str, path: str, index: int) -> str:
    return f"{pack}--{path.replace('/', '__')}--p{index:05d}"


def pack_files(pack: str, source_list: Path = SOURCE_FILES) -> list[dict]:
    """The pack's .txt files in source-list order, which is the stream order (hi-1, hi-2, hi-3): path, bytes (int),
    sha256, url, hub_id, revision."""
    with open(source_list, encoding="utf-8", newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f) if r["pack_id"] == pack]
    if not rows:
        raise ValueError(f"pack {pack}: not in {source_list}")
    if not all(r["path"].endswith(".txt") for r in rows):
        raise ValueError(f"pack {pack}: not every file is a .txt file, so it is not a pack for this converter")
    if len({(r["hub_id"], r["revision"]) for r in rows}) != 1:
        raise ValueError(f"pack {pack}: its files are not all of one Hub dataset at one revision")
    for r in rows:
        r["bytes"] = int(r["bytes"])
        r["url"] = r.get("url") or f"https://huggingface.co/datasets/{r['hub_id']}/resolve/{r['revision']}/{r['path']}"
    return rows


def part_ids(pack: str, source_list: Path = SOURCE_FILES, piece_bytes: int = tp.PIECE_BYTES) -> list[str]:
    """Every part id of a pack, in stream order."""
    rows = pack_files(pack, source_list)
    stream = tp.Stream([(r["path"], r["bytes"], None) for r in rows])
    return [part_id(pack, p.file, p.index) for p in tp.plan(stream, piece_bytes)]


def lang_label(path: str) -> str:
    lang = Path(path).stem.split("-")[0]
    if lang not in LANG_LABEL:
        raise ValueError(f"{path}: no language label for {lang!r} (LANG_LABEL)")
    return LANG_LABEL[lang]


def fetch_range(url: str, start: int, end: int, size: int, *, attempts: int = ATTEMPTS, sleep=time.sleep, log=None) -> bytes:
    """Bytes [start, end) of the file at url, which has `size` bytes, by HTTP range requests. A request that ends early, with
    a network error, a 429 or a 5xx, is continued from the bytes already read, after a wait that doubles from 1 s up to 30 s;
    `attempts` requests in a row that bring no new byte give up. Every answer must be 206 with Content-Range
    "bytes <first>-<last>/<size>" as asked: a server that sends the whole file (200), or a file of another size, stops it."""
    if not 0 <= start < end <= size:
        raise ValueError(f"{url}: bytes [{start}, {end}) are not inside the file's {size:,} bytes")
    buf, idle = bytearray(), 0
    while len(buf) < end - start:
        at, before = start + len(buf), len(buf)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={at}-{end - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise FetchError(f"{url}: asked for bytes {at}-{end - 1}, got HTTP {r.status}, not 206")
                want = f"bytes {at}-{end - 1}/{size}"
                if r.headers.get("Content-Range") != want:
                    raise FetchError(f"{url}: Content-Range {r.headers.get('Content-Range')!r}, expected {want!r}")
                while len(buf) < end - start:
                    chunk = r.read(min(1 << 20, end - start - len(buf)))
                    if not chunk:
                        break
                    buf += chunk
            why = "the answer ended early"
        except urllib.error.HTTPError as err:
            if err.code != 429 and err.code < 500:
                raise FetchError(f"{url}: HTTP {err.code} for bytes {at}-{end - 1}") from None
            why = f"HTTP {err.code}"
        except (OSError, http.client.HTTPException) as err:  # URLError, a timeout, a reset, a short body
            why = f"{type(err).__name__}: {err}"
        if len(buf) == end - start:
            break
        idle = 0 if len(buf) > before else idle + 1
        if idle >= attempts:
            raise FetchError(f"{url}: bytes {start + len(buf)}-{end - 1}: {attempts} requests in a row brought no byte "
                             f"(last: {why})")
        if log:
            log(f"range request for bytes {at}-{end - 1} stopped at {start + len(buf)} ({why}); continuing")
        sleep(min(30, 2 ** max(idle - 1, 0)))
    return bytes(buf)


class FileReader:
    """read(offset, n) of one file of the pack (a txt_pieces Reader): from a whole local copy, or from the piece's own bytes
    held in memory and small range requests at the pinned URL for anything outside them."""

    def __init__(self, row: dict, local: Path | None, fetch=fetch_range, log=None):
        self.row, self.local, self.fetch, self.log = row, local, fetch, log
        self.handle = None
        self.own: tuple[int, bytes] | None = None
        self.blocks: dict[int, bytes] = {}
        self.fetched = 0  # bytes fetched around the piece's own bytes

    def __enter__(self):
        if self.local is not None:
            self.handle = open(self.local, "rb")
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.close()

    def hold(self, start: int, end: int) -> bytes:
        """The piece's own bytes [start, end), downloaded (or read) once and kept."""
        if self.handle is not None:
            data = self(start, end - start)
        else:
            data = self.fetch(self.row["url"], start, end, self.row["bytes"], log=self.log)
            if len(data) != end - start:
                raise FetchError(f"{self.row['path']}: asked for {end - start:,} bytes at {start:,}, got {len(data):,}")
        self.own = (start, data)
        return data

    def _block(self, k: int) -> bytes:
        if k not in self.blocks:
            a, b = k * BLOCK, min((k + 1) * BLOCK, self.row["bytes"])
            self.blocks[k] = self.fetch(self.row["url"], a, b, self.row["bytes"], log=self.log)
            self.fetched += b - a
        return self.blocks[k]

    def __call__(self, offset: int, n: int) -> bytes:
        if self.handle is not None:
            self.handle.seek(offset)
            return self.handle.read(n)
        end, pos, out = min(offset + n, self.row["bytes"]), offset, []
        own_a, own = self.own if self.own else (0, b"")
        own_b = own_a + len(own)
        while pos < end:
            if own_a <= pos < own_b:
                k = min(end, own_b) - pos
                out.append(own[pos - own_a:pos - own_a + k])
            else:
                blk, base = self._block(pos // BLOCK), pos // BLOCK * BLOCK
                k = min(end, base + len(blk), own_a if pos < own_a else end) - pos
                out.append(blk[pos - base:pos - base + k])
            pos += k
        return b"".join(out)


def rebuild(docs, start: int, end: int, stream_end: int) -> bytes:
    """Stream bytes [start, end) rebuilt from (stream_offset, text) pairs in order: each text's UTF-8 bytes at its offset,
    newline bytes everywhere else. Every document must be non-empty, hold no newline, start after the one before it ends
    (with at least one byte between them: the newline that ends a line), and end before `end`, or at it when `end` is the
    end of the stream (a last line without a newline)."""
    buf, free = bytearray(b"\n" * (end - start)), start
    for off, text in docs:
        raw = text.encode("utf-8")
        stop = off + len(raw)
        if not raw or b"\n" in raw:
            raise ValueError(f"the document at stream offset {off:,} is empty or holds a newline")
        if off < free or not (stop < end or stop == end == stream_end):
            raise ValueError(f"the document at stream offset {off:,} overlaps the one before it or runs past byte {end:,}")
        buf[off - start:stop - start] = raw
        free = stop + 1
    return bytes(buf)


def one_row_per_line(docs: list[dict]) -> list[dict]:
    """One row per distinct line of a piece. IndicCorpV2 repeats some lines word for word; under the week-1 rule they have
    the same doc_id, and Team 1's clean_job.py refuses a part with a doc_id twice. The first copy is the row; the stream
    offsets of the later copies go in its "repeats", so every line keeps its place and the round trip stays exact."""
    first: dict[str, dict] = {}
    out = []
    for d in docs:
        k = d["doc_id"]
        if k not in first:
            first[k] = dict(d, repeats=[])
            out.append(first[k])
        elif first[k]["text"] != d["text"]:
            raise ValueError(f"{d['file']}: the lines at bytes {first[k]['offset']:,} and {d['offset']:,} differ but have "
                             f"the same doc_id {k}")
        else:
            first[k]["repeats"].append(d["stream_offset"])
    return out


def read_back(dest: Path, pack: str, lang: str) -> list[tuple[int, str]]:
    """(stream_offset, text) of every line a written part holds (each row's own place and its repeats), in stream order,
    after checking each row's doc_id (and that none is there twice), pack, language, source and url."""
    source, seen, places = None, set(), []
    with pq.ParquetFile(dest) as f:
        if f.schema_arrow.names != COLUMNS:
            raise ValueError(f"{dest.name}: columns {f.schema_arrow.names}, expected {COLUMNS}")
        for batch in f.iter_batches(batch_size=BATCH_ROWS):
            for r in batch.to_pylist():
                source = source or r["source"]
                if (r["doc_id"] != tp.doc_id(r["text"]) or r["doc_id"] in seen or r["pack_id"] != pack
                        or r["lang_label"] != lang or r["source"] != source or r["url"] is not None):
                    raise ValueError(f"{dest.name}: a row does not read back as written ({r['doc_id']})")
                seen.add(r["doc_id"])
                meta = json.loads(r["meta"])
                places += [(off, r["text"]) for off in (meta["stream_offset"], *meta["repeats"])]
    return sorted(places)


def convert(part: str, out_dir, in_dir=None, source_list: Path = SOURCE_FILES, piece_bytes: int = tp.PIECE_BYTES,
            fetch=fetch_range, log=None) -> dict:
    """Write the part and its claim for one piece; returns the claim."""
    pack, path, index = parse_part(part)
    files = pack_files(pack, Path(source_list))
    names = [r["path"] for r in files]
    if path not in names:
        raise ValueError(f"part {part}: {path} is not a file of pack {pack} in {source_list}")
    i, lang = names.index(path), lang_label(path)
    row = files[i]
    s = index * piece_bytes
    if piece_bytes <= 0 or s >= row["bytes"]:
        raise ValueError(f"part {part}: {path} has {row['bytes']:,} bytes, so no piece {index} of {piece_bytes:,} bytes")
    e = min(s + piece_bytes, row["bytes"])
    piece = tp.Piece(path, index, s, e)
    rel = f"{SPLIT}/{pack}/part-{Path(path).stem}-p{index:05d}.parquet"
    out_dir = Path(out_dir)
    dest = out_dir / rel
    with ExitStack() as stack:
        readers = []
        for r in files:
            local = Path(in_dir) / Path(r["path"]).name if in_dir else None
            if local is not None and not (local.is_file() and local.stat().st_size == r["bytes"]):
                local = None
            readers.append(stack.enter_context(FileReader(r, local, fetch, log)))
        own = readers[i].hold(s, e)
        piece_sha256 = hashlib.sha256(own).hexdigest()  # TSAI ruling on #1462: a hash per piece after download
        stream = tp.Stream([(r["path"], r["bytes"], rd) for r, rd in zip(files, readers, strict=True)], join=True)
        lo, hi = stream.region(i)
        a = tp.first_line_start(stream, stream.starts[i] + s, lo, hi)
        b = tp.first_line_start(stream, stream.starts[i] + e, lo, hi)
        owned = stream.read(a, b - a, hi)
        docs = tp.documents(stream, piece)
        non_empty = len(docs)
        docs = one_row_per_line(docs)
        lines = owned.count(b"\n") + (1 if b == hi and owned and not owned.endswith(b"\n") else 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with pq.ParquetWriter(dest, SCHEMA) as writer:
                for k in range(0, len(docs), BATCH_ROWS):
                    batch = docs[k:k + BATCH_ROWS]
                    cols = {
                        "doc_id": [d["doc_id"] for d in batch],
                        "pack_id": [pack] * len(batch),
                        "source": [f"{row['hub_id']} | {lang}"] * len(batch),
                        "lang_label": [lang] * len(batch),
                        "url": [None] * len(batch),
                        "text": [d["text"] for d in batch],
                        "meta": [json.dumps({"stream_offset": d["stream_offset"], "piece": d["piece"], "file": d["file"],
                                             "offset": d["offset"], "repeats": d["repeats"]}, ensure_ascii=False)
                                 for d in batch],
                    }
                    writer.write_table(pa.table({c: pa.array(cols[c], pa.string()) for c in COLUMNS}, schema=SCHEMA))
            n_rows = len(docs)
            del docs
            again = rebuild(read_back(dest, pack, lang), a, b, hi)
            if again != owned:
                k = next(j for j, (x, y) in enumerate(zip(again, owned, strict=True)) if x != y)
                name, off = stream.locate(a + k)
                raise ValueError(f"{part}: the part read back does not rebuild the piece's bytes ({name}, byte {off:,})")
        except BaseException:
            dest.unlink(missing_ok=True)  # no half-written or unchecked part
            raise
        fetched = sum(rd.fetched for rd in readers)
        read_from = "local copy" if readers[i].handle is not None else "HTTP range requests at the pinned URL"
    claim = {"schema": "part-claim-v1", "part": rel, "sha256": sha256_file(dest), "bytes": dest.stat().st_size,
             "rows": n_rows, "piece_sha256": piece_sha256,
             "piece": {
                 "id": piece.id, "part": part, "pack": pack, "hub_id": row["hub_id"], "revision": row["revision"],
                 "file": path, "file_bytes": row["bytes"], "file_sha256": row["sha256"], "piece_bytes": piece_bytes,
                 "start": s, "end": e, "sha256": piece_sha256, "read_from": read_from,
                 "bytes_fetched_around": fetched,
                 "stream_start": stream.starts[i] + s, "stream_end": stream.starts[i] + e, "join": True,
                 "owned": [a, b], "owned_sha256": hashlib.sha256(owned).hexdigest(), "lines": lines,
                 "blank_lines": lines - non_empty, "non_empty_lines": non_empty, "documents": n_rows,
                 "repeated_lines": non_empty - n_rows, "round_trip": "the part read back rebuilds the owned bytes",
                 "code_sha256": {name: sha256_file(HERE / name) for name in ("txt_pieces.py", "txt_to_part.py")},
             }}
    (out_dir / "claim.json").write_text(json.dumps(claim, indent=1) + "\n", encoding="utf-8", newline="\n")
    return claim


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--part", help="the part id: <pack>--<Hub path with / as __>--p<5 digits>")
    what.add_argument("--list-parts", metavar="PACK", help="print the part ids of a pack, one per line, and exit")
    ap.add_argument("--out", help="the folder for the part and claim.json")
    ap.add_argument("--in", dest="src", help="a folder that may hold the pack's files whole (stream_v1's download folder)")
    ap.add_argument("--source-list", type=Path, default=SOURCE_FILES)
    ap.add_argument("--piece-bytes", type=int, default=tp.PIECE_BYTES,
                    help=f"bytes per piece (default {tp.PIECE_BYTES:,}; smaller only for tests and samples)")
    a = ap.parse_args(argv)
    try:
        if a.list_parts:
            print("\n".join(part_ids(a.list_parts, a.source_list, a.piece_bytes)))
            return 0
        if not a.out:
            ap.error("--part needs --out")
        claim = convert(a.part, a.out, a.src, a.source_list, a.piece_bytes,
                        log=lambda msg: print(f"txt_to_part: {msg}", file=sys.stderr))
    except (ValueError, OSError, FetchError) as err:
        print(f"txt_to_part: {err}", file=sys.stderr)
        return 1
    print(json.dumps(claim, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
