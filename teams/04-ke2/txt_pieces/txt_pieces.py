"""Byte-range pieces of a .txt pack: the rules the .txt converter keeps, as code its checks run against (T04, 5 Dec 2026).

TSAI's ruling of 5 Dec for IndicCorpV2's .txt files: a document is one non-empty line; blank lines are dropped; doc_id is the
first 16 hex of the sha256 of the text (the week-1 rule, as teams/02-data-b/pipeline/hub_to_part_v1.py computes it); the
stable place of a document (its piece and where its line is in the file) goes in the part manifest as meta. TSAI's rulings on
#1462 (5 Dec): the files of a pack are read as one stream, and the line key is the byte offset where the line starts in that
whole stream (stream_offset below); a line of spaces only is kept.

A worker converts one piece: at most 128 MB of one file (briefing of 5 Dec, section 4). The rule that gives every line to
exactly one piece, whatever the piece size:

    A piece [s, e) owns every line whose first byte is in [s, e).
    - It skips the line that runs into it from before s: the piece before owns that line.
    - It reads past e to finish its own last line.
    - A line starts at the start of the stream or right after a newline byte (0x0a). 0x0a is never inside a multibyte
      UTF-8 character, so a line found this way is never cut inside a character, wherever the piece was cut.

IndicCorpV2's hi-1.txt, hi-2.txt and hi-3.txt are one file cut by byte count (T04 task 3, #1444): the hi-1/hi-2 joint cuts
a line inside a word, and the hi-2/hi-3 joint cuts the character ह (e0 a4 | b9). With join=True the files of a pack are read
as one stream: the last piece of hi-1 reads into hi-2 to finish its line, and the first piece of hi-2 skips it. With
join=False each file stands alone, as a converter that reads one file at a time would; the tests show what that loses.

Standard library only. Writing the parquet part and its claim.json is the converter's job and is not here.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from dataclasses import dataclass
from typing import Callable

PIECE_BYTES = 128_000_000  # "at most 128 MB" (briefing, section 4): within the limit whether MB means 10**6 or 2**20 bytes
MAX_LINE_BYTES = 16 * 2**20  # a longer line stops the piece, so a file without newlines is never read without end
CHUNK = 1 << 16

Reader = Callable[[int, int], bytes]  # read(offset, n) -> the n bytes of the file at offset


class PieceError(ValueError):
    """A piece that cannot be converted under the rules. The message names the file and the byte offset."""


def doc_id(text: str) -> str:
    """The week-1 rule: the first 16 hex of the sha256 of the text's UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Piece:
    file: str  # the file the piece cuts, as the source list names it
    index: int  # the piece's number within its file, from 0
    start: int  # its first byte, as an offset in the file
    end: int  # one past its last byte

    @property
    def id(self) -> str:
        return f"{self.file}:{self.index:05d}"


class Stream:
    """The files of one pack in source-list order. join=True reads them as one byte stream; join=False keeps each apart."""

    def __init__(self, files: list[tuple[str, int, Reader]], join: bool = True):
        if not files:
            raise ValueError("a pack needs at least one file")
        if any(size <= 0 for _, size, _ in files):
            raise ValueError("every file of a pack needs at least one byte")
        self.names = [name for name, _, _ in files]
        self.sizes = [size for _, size, _ in files]
        self.readers = [read for _, _, read in files]
        self.join = join
        self.starts = [0]
        for size in self.sizes:
            self.starts.append(self.starts[-1] + size)

    @classmethod
    def from_bytes(cls, files: dict[str, bytes], join: bool = True) -> Stream:
        return cls([(name, len(data), lambda o, n, d=data: d[o:o + n]) for name, data in files.items()], join)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def region(self, i: int) -> tuple[int, int]:
        """The stream offsets a line of file i may run over: the whole stream when joined, else the file alone."""
        return (0, self.starts[-1]) if self.join else (self.starts[i], self.starts[i + 1])

    def locate(self, pos: int) -> tuple[str, int]:
        """(file, offset in that file) of a stream offset."""
        i = bisect_right(self.starts, pos) - 1
        return self.names[i], pos - self.starts[i]

    def read(self, pos: int, n: int, end: int) -> bytes:
        """Stream bytes [pos, min(pos + n, end)), across file joints."""
        stop, out = min(pos + n, end), []
        while pos < stop:
            i = bisect_right(self.starts, pos) - 1
            k = min(stop, self.starts[i + 1]) - pos
            data = self.readers[i](pos - self.starts[i], k)
            if len(data) != k:
                raise PieceError(f"{self.names[i]}: asked for {k:,} bytes at {pos - self.starts[i]:,}, got {len(data):,}")
            out.append(data)
            pos += k
        return b"".join(out)


def read_line(stream: Stream, pos: int, end: int, max_line: int = MAX_LINE_BYTES) -> tuple[bytes, int]:
    """The bytes from pos up to the next newline (not included) and that newline's offset; end if the stream ends first."""
    parts, at = [], pos
    while at < end:
        data = stream.read(at, CHUNK, end)
        k = data.find(b"\n")
        parts.append(data if k < 0 else data[:k])
        if at + (len(data) if k < 0 else k) - pos > max_line:
            name, off = stream.locate(pos)
            raise PieceError(f"{name}: the line at byte {off:,} is longer than {max_line:,} bytes")
        if k >= 0:
            return b"".join(parts), at + k
        at += len(data)
    return b"".join(parts), end


def first_line_start(stream: Stream, s: int, lo: int, hi: int, max_line: int = MAX_LINE_BYTES) -> int:
    """The stream offset of the first line that starts at or after s, within [lo, hi]; hi if none does."""
    if s <= lo:
        return lo
    if stream.read(s - 1, 1, hi) == b"\n":
        return s
    _, nl = read_line(stream, s, hi, max_line)
    return min(nl + 1, hi)


def documents(stream: Stream, piece: Piece, max_line: int = MAX_LINE_BYTES) -> list[dict]:
    """The documents a piece owns, in order: doc_id, text, and the place meta.

    stream_offset is the line key (TSAI ruling on #1462): the byte offset where the line starts in the pack's whole stream,
    the files laid end to end in source-list order. piece, file and offset (in that file) say the same place for reading.
    """
    i = stream.index(piece.file)
    if not 0 <= piece.start < piece.end <= stream.sizes[i]:
        raise ValueError(f"{piece.id}: [{piece.start}, {piece.end}) is not inside the file's {stream.sizes[i]:,} bytes")
    lo, hi = stream.region(i)
    s, e = stream.starts[i] + piece.start, stream.starts[i] + piece.end
    pos, docs = first_line_start(stream, s, lo, hi, max_line), []
    while pos < e:
        raw, nl = read_line(stream, pos, hi, max_line)
        if raw:  # a blank line is dropped
            name, off = stream.locate(pos)
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as err:
                bad_name, bad = stream.locate(pos + err.start)
                raise PieceError(f"{name}: the line at byte {off:,} is not valid UTF-8 ({err.reason} at byte {bad:,} of "
                                 f"{bad_name})") from None
            docs.append({"doc_id": doc_id(text), "text": text, "stream_offset": pos, "piece": piece.id, "file": name,
                         "offset": off})
        pos = nl + 1
    return docs


def plan(stream: Stream, piece_bytes: int = PIECE_BYTES) -> list[Piece]:
    """Each file cut into pieces of piece_bytes (the last one shorter), in stream order."""
    if piece_bytes <= 0:
        raise ValueError("piece_bytes must be positive")
    return [Piece(name, k, k * piece_bytes, min((k + 1) * piece_bytes, size))
            for name, size in zip(stream.names, stream.sizes) for k in range(-(-size // piece_bytes))]


def expected_documents(files: dict[str, bytes], piece_bytes: int = PIECE_BYTES, join: bool = True) -> list[dict]:
    """Every document of a pack given as bytes, piece by piece: what a converter's parts must hold, row for row."""
    stream = Stream.from_bytes(files, join)
    return [d for piece in plan(stream, piece_bytes) for d in documents(stream, piece)]


def line_around(stream: Stream, pos: int, lo: int, hi: int, max_line: int = MAX_LINE_BYTES) -> tuple[int, int]:
    """(start, newline offset) of the line that holds stream byte pos, within [lo, hi]. Used by the checks on real files."""
    start = pos
    while start > lo:
        k = max(lo, start - CHUNK)
        data = stream.read(k, start - k, hi)
        j = data.rfind(b"\n")
        if j >= 0:
            start = k + j + 1
            break
        start = k
        if pos - start > max_line:
            name, off = stream.locate(pos)
            raise PieceError(f"{name}: no line start within {max_line:,} bytes before byte {off:,}")
    _, nl = read_line(stream, pos, hi, max_line)
    return start, nl
