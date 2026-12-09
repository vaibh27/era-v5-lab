"""HTTP range reads for the range samples of #1463 (nepali_sample.py, nepali_nnbsp_context.py, zwsp_contexts.py),
hardened as #1491 hardened sample_special.py:

  * size check: every answer must give the file's size (the total in its Content-Range) as the source list's bytes
    (teams/02-data-b/supply/source_list_v1_files.csv, by hub id, revision and path), or the run stops;
  * range check: every answer must be a 206 whose Content-Range starts at the byte asked and ends inside the range asked
    (a 200 only when the whole file was asked). A Content-Range that ends past the last byte asked, or before the first,
    stops the run; one that ends early is a short read (below), and the bytes after it are asked again. The answer is
    read in blocks of at most the bytes its Content-Range still gives plus one, so a body longer than its Content-Range
    stops the run as soon as it shows;
  * download cap: every byte received counts, including those of a request that breaks; a range is not asked when the
    bytes received so far plus the range would pass the cap, so a run receives at most its cap (plus the one byte that
    shows an answer is too long);
  * short read: a range that comes back short, or a network error, is asked again for the bytes still missing (the bytes
    received before it are kept), up to TRIES requests a range;
  * a window with no whole line (it lies inside a line longer than itself) is read on, a window's bytes at a time, until
    it holds one, up to MOST bytes; each such window is listed (Ranges.read_on). The windows before this check took such
    a window, cut at no line, as one document;
  * loud failure: a range still short after its retries, a window with no whole line in MOST bytes, or text that is not
    UTF-8 stops the run with the file and the byte offset (ReadError). The scripts then print FAILED, write no result
    and exit 1. Nothing is skipped or replaced.

Bytes are kept in memory only, under a download cap per run. No document text is printed or written.
"""
import http.client
import io
import re
import time
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

SOURCE_LIST = Path(__file__).resolve().parents[5] / "teams" / "02-data-b" / "supply" / "source_list_v1_files.csv"
TRIES = 3
MOST = 16 * 2**20      # the most bytes one window is read on to
BLOCK = 2**20          # the most bytes one read of an answer takes
AGENT = "era-v5-lab-count/1"
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")


class ReadError(RuntimeError):
    """A file the counts cannot use as read. The message names the file and the byte offset."""


class NoWholeLine(ReadError):
    """A window that holds no whole line."""


class HubFile:
    """A file of a Hub dataset at a pinned revision. Its size is the source list's bytes for it."""

    def __init__(self, hub, rev, path):
        self.name = f"{hub}@{rev[:8]}/{path}"
        self.url = f"https://huggingface.co/datasets/{hub}/resolve/{rev}/{path}"
        cols = ["hub_id", "revision", "path", "bytes"]
        t = pacsv.read_csv(SOURCE_LIST, convert_options=pacsv.ConvertOptions(
            include_columns=cols, column_types=dict(zip(cols, [pa.string()] * 3 + [pa.int64()]))))
        t = t.filter((pc.field("hub_id") == hub) & (pc.field("revision") == rev) & (pc.field("path") == path))
        sizes = pc.unique(t.column("bytes")).to_pylist()
        if len(sizes) != 1 or not sizes[0] or sizes[0] <= 0:
            raise ReadError(f"{self.name}: the source list gives {sizes} as its bytes, not one size")
        self.size = sizes[0]


class Ranges:
    """Byte ranges of HubFiles: each answer checked, a short one asked again, every byte received counted against a
    download cap."""

    def __init__(self, cap, open_url=urllib.request.urlopen, sleep=time.sleep):
        self.cap, self.open_url, self.sleep = cap, open_url, sleep
        self.fetched = self.requests = self.retries = 0
        self.read_on = []      # {"file", "start", "bytes"} of each window read on past its size

    def get(self, f, start, end):
        """Bytes start to end of f (inclusive, cut at the end of the file): all of them, or ReadError."""
        end = min(end, f.size - 1)
        want = end - start + 1
        if start < 0 or want <= 0:
            raise ReadError(f"{f.name}: no bytes at {start}-{end} (the file has {f.size})")
        if self.fetched + want > self.cap:
            raise ReadError(f"{f.name}: reading byte {start} on would pass the download cap of {self.cap} bytes")
        got, note = bytearray(), ""
        for attempt in range(TRIES):
            if attempt:
                self.retries += 1
                self.sleep(2 * attempt)
            try:
                self._one(f, start + len(got), end, got)
            except (OSError, http.client.HTTPException) as e:      # network: asked again for what is missing
                note = f" (last error {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''})"
            if len(got) == want:
                break
        if len(got) != want:
            raise ReadError(f"{f.name}: short read at byte {start + len(got)}: {len(got)} of the {want} bytes of "
                            f"{start}-{end} after {TRIES} requests{note}")
        return bytes(got)

    def _one(self, f, start, end, got):
        """One request for bytes start to end of f, added to got as they come, so a request that breaks keeps what
        it received. The answer must be bytes of a file of f.size bytes, from start to at most end, and no more than its
        Content-Range gives. An answer that ends before end is a short read: get() asks again for the rest."""
        self.requests += 1
        req = urllib.request.Request(f.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": AGENT})
        with self.open_url(req, timeout=120) as r:
            cr = CONTENT_RANGE.fullmatch((r.headers.get("Content-Range") or "").strip())
            if r.status == 206 and cr:
                first, last, total = int(cr.group(1)), int(cr.group(2)), cr.group(3)
            elif r.status == 200 and start == 0 and end == f.size - 1:   # the whole file asked, and sent whole
                first, last, total = 0, end, (r.headers.get("Content-Length") or "").strip()
            else:
                raise ReadError(f"{f.name}: the server answered {r.status} without the byte range {start}-{end}")
            if total != str(f.size):
                raise ReadError(f"{f.name}: the server has {total} bytes for this file, the source list {f.size}")
            if first != start:
                raise ReadError(f"{f.name}: the server sent bytes from {first}, not from {start}")
            if not start <= last <= end:
                raise ReadError(f"{f.name}: the server sent bytes {first}-{last}, not inside the {start}-{end} asked")
            left = last - start + 1                                # the bytes this answer says it holds
            while True:
                try:
                    block = r.read(min(BLOCK, left + 1))           # one byte more than it holds shows a longer body
                except http.client.IncompleteRead as e:            # the connection closed early: keep what came
                    self._keep(f, got, e.partial, left, start, last)
                    raise
                if not block:
                    return
                left = self._keep(f, got, block, left, start, last)

    def _keep(self, f, got, block, left, start, end):
        """Counts block against the cap and adds it to got; the bytes still asked, or ReadError if it is too long."""
        self.fetched += len(block)
        if len(block) > left:
            raise ReadError(f"{f.name}: the server sent more than the {end - start + 1} bytes of {start}-{end}")
        got += block
        return left - len(block)


class HTTPFile(io.RawIOBase):
    """A seekable read-only file over Ranges, for pyarrow to read a Parquet footer and chosen column chunks."""

    def __init__(self, f, ranges):
        self.f, self.ranges, self.pos = f, ranges, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.f.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.f.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = self.ranges.get(self.f, self.pos, self.pos + n - 1)
        self.pos += n
        return n


def window_lines(f, start, raw):
    """The documents (non-blank lines) wholly inside raw, the bytes of f from byte start, as a large_string array.
    The window's first line is left out unless the window starts the file, and its last unless the window ends the
    file: either may run on outside the window. The bytes are decoded as strict UTF-8."""
    lo = 0 if start == 0 else raw.find(b"\n") + 1
    hi = len(raw) if start + len(raw) >= f.size else raw.rfind(b"\n")
    if (start and not lo) or hi < lo:
        raise NoWholeLine(f"{f.name}: no whole line in the {len(raw)} bytes from byte {start}")
    try:
        text = raw[lo:hi].decode("utf-8")
    except UnicodeDecodeError as e:
        raise ReadError(f"{f.name}: not UTF-8 at byte {start + lo + e.start}") from None
    lines = pa.array(text.split("\n"), pa.large_string())
    return lines.filter(pc.not_equal(pc.utf8_trim_whitespace(lines), ""))


def window(ranges, f, start, nbytes):
    """(documents, bytes read) of the window of nbytes bytes of f at byte start (window_lines). A window with no whole
    line is read on, nbytes at a time, until it holds one; past MOST bytes, or at the end of the file, it stops the run."""
    raw = ranges.get(f, start, start + nbytes - 1)
    while True:
        try:
            lines = window_lines(f, start, raw)
        except NoWholeLine:
            if start + len(raw) >= f.size or len(raw) + nbytes > MOST:
                raise
            raw += ranges.get(f, start + len(raw), start + len(raw) + nbytes - 1)
            continue
        if len(raw) > nbytes:
            ranges.read_on.append({"file": f.name, "start": start, "bytes": len(raw)})
        return lines, raw


def valid_utf8(f, where, arr):
    """arr, a string array read from f, once its UTF-8 is checked in full. `where` names the part (a row group)."""
    try:
        arr.validate(full=True)
    except pa.ArrowInvalid as e:
        raise ReadError(f"{f.name}: {where}: {e}") from None
    return arr
