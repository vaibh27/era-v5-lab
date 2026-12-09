"""The plain byte table of a dictionary: the bytes of every id, read from three plain files and pinned by one sha256. Never a pickle.

  table = ByteTable.load(folder, pin_sha256, rows)       rows: the dictionary's vocabulary size
  table.decode(ids)                                      the bytes of the rows `ids`, back to back (numpy)
  roundtrip_problem(table, ids, text_bytes, n, flag)     why the ids are not the text, or None

Why a file of its own: 85,488 ids of the final dictionary repeat the bytes of a lower id, and the encoder writes the higher one, so a
tokenizer.json (one id per string) cannot decode what the encoder writes, and the encoder's own round-trip flag is the encoder's word about
itself. The shard writer and the verifier decode through this table, a different file from the encoder's tables, and so can catch an
encoder that is wrong about itself (G1's review of #1536; TSAI and Vijay, 7 Dec).

Nothing here is a stage value: the pin and the number of rows are the caller's. The format is KE2's (#1510 export_byte_table.py):
  byte_table_lengths.u8   V bytes, the length of each row (1 to 32)
  byte_table_bytes.bin    the rows back to back
  byte_table_offsets.u32  V + 1 little-endian uint32, the running sum of the lengths
  byte_table.sha256       "rows V", then "<sha256>  <name>" for each of the three files
The pin is the sha256 of byte_table.sha256 (the one value to publish): it names the three files by their hashes, and the files are hashed
against it.
"""
import hashlib
import re
from pathlib import Path

import numpy as np

TABLE_FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")
TABLE_RECORD = "byte_table.sha256"
SHA = re.compile(r"[0-9a-f]{64}")
ARGUMENTS = {"byte_table": "--byte-table", "byte_table_sha256": "--byte-table-sha256"}


class ByteTableError(Exception):
    """The byte table is not the pinned one, or is not consistent, or an id is not one of its rows."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_sha(value, what):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ByteTableError(f"{what} {value!r} is not 64 lowercase hex digits")
    return value


class ByteTable:
    """The bytes of every id. lengths, offsets and data are numpy arrays: row i is data[offsets[i]:offsets[i + 1]]."""

    def __init__(self, lengths, offsets, data, pin=None):
        self.lengths, self.offsets, self.data, self.rows, self.pin = lengths, offsets, data, len(lengths), pin

    @classmethod
    def load(cls, folder, pin_sha256, rows):
        """folder's byte_table.sha256 must have the sha256 pin_sha256, name `rows` rows, and give the three files' sha256; the files must
        agree with each other."""
        folder = Path(folder)
        check_sha(pin_sha256, "the byte table's pin")
        record = folder / TABLE_RECORD
        if not record.is_file():
            raise ByteTableError(f"{folder}: no {TABLE_RECORD}")
        if sha256_file(record) != pin_sha256:
            raise ByteTableError(f"{record}: its sha256 {sha256_file(record)[:12]}… is not the pin {pin_sha256[:12]}…")
        listed, n = {}, None
        for line in record.read_text(encoding="utf-8").splitlines():
            words = line.split()
            if len(words) == 2 and words[0] == "rows" and words[1].isdigit():
                n = int(words[1])
            elif len(words) == 2 and SHA.fullmatch(words[0]):
                listed[words[1]] = words[0]
            elif words:
                raise ByteTableError(f"{record}: the line {line!r} is not 'rows N' or '<sha256>  <name>'")
        missing = [name for name in TABLE_FILES if name not in listed]
        if missing:  # a "*name" line (sha256sum -b) names no file of ours
            raise ByteTableError(f"{record} does not list {', '.join(missing)}")
        if n != rows:
            raise ByteTableError(f"{record} names {n} rows, the dictionary has {rows}")
        raw = {}
        for name in TABLE_FILES:
            if not (folder / name).is_file():
                raise ByteTableError(f"{name}: not in {folder}")
            raw[name] = (folder / name).read_bytes()
            if hashlib.sha256(raw[name]).hexdigest() != listed.get(name):
                raise ByteTableError(f"{name}: its sha256 is not the one in {TABLE_RECORD}")
        lengths = np.frombuffer(raw["byte_table_lengths.u8"], dtype=np.uint8)
        offsets = np.frombuffer(raw["byte_table_offsets.u32"], dtype="<u4").astype(np.int64)
        data = np.frombuffer(raw["byte_table_bytes.bin"], dtype=np.uint8)
        if len(lengths) != rows or len(offsets) != rows + 1 or offsets[0] != 0 or offsets[-1] != len(data) or not np.array_equal(np.diff(offsets), lengths):
            raise ByteTableError("the three byte table files do not agree with each other and with the dictionary's rows")
        if rows and int(lengths.min()) < 1:
            raise ByteTableError("a row of the byte table is empty")
        return cls(lengths, offsets, data, pin_sha256)

    def row(self, i):
        return self.data[self.offsets[i]:self.offsets[i + 1]].tobytes()

    def decode(self, ids, chunk_bytes=1 << 20):
        """The bytes of the rows `ids`, back to back (numpy, no per-id loop). An id that is no row is an error, never skipped."""
        ids = np.asarray(ids)
        if ids.size == 0:
            return b""
        if ids.min() < 0 or ids.max() >= self.rows:
            raise ByteTableError(f"id {int(ids.max()) if ids.max() >= self.rows else int(ids.min())} is not a row of the byte table ({self.rows} rows)")
        lens = self.lengths[ids].astype(np.int64)
        ends = np.cumsum(lens)
        out = np.empty(int(ends[-1]), dtype=np.uint8)
        for a, b in self._chunks(ends, chunk_bytes):
            self._fill(out[(ends[a - 1] if a else 0):ends[b - 1]], ids[a:b], lens[a:b])
        return out.tobytes()

    @staticmethod
    def _chunks(ends, chunk_bytes):
        """[(a, b)) id ranges whose output is about chunk_bytes each (a single id is at most 255 bytes): the index arrays of a range, not of the whole document, are what decode allocates (V2-PA-005)."""
        a, n = 0, len(ends)
        while a < n:
            base = int(ends[a - 1]) if a else 0
            b = max(int(np.searchsorted(ends, base + chunk_bytes, side="right")), a + 1)
            yield a, min(b, n)
            a = min(b, n)

    def _fill(self, out, ids, lens):
        e = np.cumsum(lens)
        at = np.arange(len(out), dtype=np.int64) + np.repeat(self.offsets[ids] - (e - lens), lens)
        out[:] = self.data[at]

    def matches(self, ids, text_bytes, chunk_bytes=1 << 20):
        """True when the rows of `ids` back to back are exactly text_bytes. The byte count is compared first (no decode when it differs),
        then slice by slice. The ids are taken in slices of chunk_bytes // 256 ids (at most chunk_bytes output bytes), and every auxiliary array
        (lengths, running sums, the byte index) belongs to one slice, with a running byte offset between slices. The extra memory is therefore
        bounded by chunk_bytes however long the document is: it does not grow with the number of ids (V3-PA-003; V2-PA-005 left int64
        lengths and sums of the whole document)."""
        ids = np.asarray(ids)
        if ids.size == 0:
            return len(text_bytes) == 0
        if ids.min() < 0 or ids.max() >= self.rows:
            raise ByteTableError(f"id {int(ids.max()) if ids.max() >= self.rows else int(ids.min())} is not a row of the byte table ({self.rows} rows)")
        step = max(int(chunk_bytes) // 256, 1)
        if sum(int(self.lengths[ids[s:s + step]].sum(dtype=np.int64)) for s in range(0, len(ids), step)) != len(text_bytes):
            return False
        view = memoryview(text_bytes)
        pos = 0
        for s in range(0, len(ids), step):
            part_ids = ids[s:s + step]
            lens = self.lengths[part_ids].astype(np.int64)
            n = int(lens.sum())
            part = np.empty(n, dtype=np.uint8)
            self._fill(part, part_ids, lens)
            if part.tobytes() != view[pos:pos + n]:
                return False
            pos += n
        return True


def roundtrip_problem(table, ids, text_bytes, n_bytes_nfc=None, flag=None):
    """Why `ids` are not the normalized text, or None. text_bytes: the normalized text as UTF-8, as the caller made it. The ids stand for the
    text only when every opinion that is given agrees: the encoder's round-trip flag (flag, None when it was not asked), the encoder's
    count of the normalized text's bytes against ours (n_bytes_nfc, None when not given), and the bytes of the ids in this table."""
    if flag is not None and not flag:
        return "the encoder's own round-trip check failed"
    if n_bytes_nfc is not None and n_bytes_nfc != len(text_bytes):
        return f"the encoder counts {n_bytes_nfc} bytes of the normalized text, it has {len(text_bytes)}"
    if not table.matches(ids, text_bytes):
        return "the bytes of its ids in the byte table are not the normalized text"
    return None


def add_arguments(ap):
    """The byte table's two arguments (the writer, run_shards.py and the verifier read the same). Required with --dictionary, no default."""
    ap.add_argument("--byte-table", type=Path, default=None, help="dictionary mode: the folder of the plain byte table (its three files and byte_table.sha256)")
    ap.add_argument("--byte-table-sha256", default=None, help="dictionary mode: the sha256 of that folder's byte_table.sha256 (the one value that pins the table)")


def arguments_problem(a):
    """Why the byte table's arguments do not go with the mode (--dictionary needs both, --tokenizer takes neither), or None."""
    given = [ARGUMENTS[k] for k in ARGUMENTS if getattr(a, k) is not None]
    if getattr(a, "dictionary", None) is None:
        return f"{', '.join(given)} belong to --dictionary" if given else None
    missing = [ARGUMENTS[k] for k in ARGUMENTS if getattr(a, k) is None]
    return f"--dictionary needs {', '.join(missing)} too (no argument has a default)" if missing else None


def argv(a):
    """The command-line words of the two arguments, for a script that starts the writer."""
    return ["--byte-table", str(a.byte_table), "--byte-table-sha256", a.byte_table_sha256]
