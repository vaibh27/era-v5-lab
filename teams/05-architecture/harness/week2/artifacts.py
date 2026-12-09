"""Strict tokenizer-release and raw-table integrity checks.

The table is either Team 4's format-v2 RAW .npz, or a folder holding a dictionary's plain
byte table (#1510's package/export_byte_table.py) read with its duplicate_rows.tsv.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
from tokenizers import Tokenizer
from .raw_vocab import VocabHoleError, raw_token_bytes

import os
V0_SHA256 = os.environ.get("TOKBPB_SHA", "2de039f20d17afd17615095c406c43087359673b767ed0fe2c480b995f2af8e5")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


C3_SHA256 = "15468e66457b43af79f695cbe585c0d03e3cfe7a4a5d04d189dd3c6b9f02ddc3"
# Gate 3 frozen tokenizer (Team 3 #414, released in teams/03-tokenizer/release/, #504).
P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
# --tokenizer-release name -> pinned tokenizer.json sha256.
TOKENIZER_RELEASES = {"v0": V0_SHA256, "frozen-c3": C3_SHA256, "frozen-p1536": P1536_SHA256}
# C3 and p1536 normalize text inside the tokenizer (NFC plus Indic composition rules), so the
# table bytes reconstruct the normalized text; BPB still divides by the original UTF-8 bytes.
NORMALIZING_TOKENIZER_SHAS = frozenset({C3_SHA256, P1536_SHA256})

# A dictionary's plain byte table (#1510's package/export_byte_table.py): V lengths (uint8), the rows'
# bytes one after another, and V + 1 little-endian uint32 offsets; row i is bytes[offsets[i]:offsets[i + 1]].
PLAIN_TABLE_FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")
# #1510's docs/byte_table.sha256: "rows V", then one "<sha256>  <name>" line per table file.
TABLE_LISTING = "byte_table.sha256"
# #1510's package/export_tokenizer_json.py: a header, then one "id<TAB>first id with the same bytes" per line.
DUPLICATE_ROWS_HEADER = "id\tfirst_id_with_same_bytes"


def read_plain_byte_table(folder):
    """Return (lengths, bytes, offsets) of a plain byte table, read with numpy only (no pickle)."""
    folder = Path(folder)
    missing = [name for name in PLAIN_TABLE_FILES if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"Plain byte table {folder.name} is missing {', '.join(missing)}")
    lengths = np.fromfile(folder / PLAIN_TABLE_FILES[0], dtype=np.uint8)
    data = (folder / PLAIN_TABLE_FILES[1]).read_bytes()
    offsets = np.fromfile(folder / PLAIN_TABLE_FILES[2], dtype="<u4").astype(np.int64)
    if len(offsets) != len(lengths) + 1 or offsets[0] != 0 or offsets[-1] != len(data):
        raise ValueError(
            "Plain byte table offsets do not agree with its lengths and bytes"
        )
    diffs = np.diff(offsets)
    bad = np.flatnonzero(diffs != lengths)
    if len(bad):
        row = int(bad[0])
        raise ValueError(
            f"Plain byte table offsets do not agree with its lengths and bytes at row {row}"
        )
    return lengths, data, offsets


def format_table_listing(rows, file_sha256):
    """The text of a byte_table.sha256 (#1510's docs/byte_table.sha256): the row count, then each file's sha256."""
    return f"rows {rows}\n" + "".join(f"{file_sha256[name]}  {name}\n" for name in PLAIN_TABLE_FILES)


def plain_table_listing(folder, rows):
    """The byte_table.sha256 text of these files; its sha256 names the table in identity()."""
    return format_table_listing(rows, {name: sha256(Path(folder) / name) for name in PLAIN_TABLE_FILES})


def read_table_listing(text, where):
    """(rows, {name: sha256}) from a byte_table.sha256 listing."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if (
        not lines
        or len(lines[0].split()) != 2
        or lines[0].split()[0] != "rows"
        or not lines[0].split()[1].isdigit()
    ):
        raise ValueError(f"{where}: the first line must be 'rows <V>'")
    shas = {}
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) != 2 or len(parts[0]) != 64 or parts[1] not in PLAIN_TABLE_FILES or parts[1] in shas:
            raise ValueError(
                f"{where}: {ln.strip()!r} is not '<sha256>  <file>' for one of {list(PLAIN_TABLE_FILES)}, once each"
            )
        shas[parts[1]] = parts[0]
    if set(shas) != set(PLAIN_TABLE_FILES):
        raise ValueError(f"{where}: no sha256 for {sorted(set(PLAIN_TABLE_FILES) - set(shas))}")
    return int(lines[0].split()[1]), shas


def check_plain_table_listing(folder, rows):
    """When byte_table.sha256 is present, check its row count and file hashes; return its sha256, or None if absent."""
    path = Path(folder) / TABLE_LISTING
    if not path.is_file():
        return None
    raw = path.read_bytes()
    listed_rows, shas = read_table_listing(raw.decode("ascii"), str(path))
    if listed_rows != rows:
        raise ValueError(f"{path.name}: rows {listed_rows}, the table has {rows}")
    for name in PLAIN_TABLE_FILES:
        got = sha256(Path(folder) / name)
        if got != shas[name]:
            raise ValueError(f"{Path(folder) / name}: sha256 {got}, {path.name} says {shas[name]}")
    return hashlib.sha256(raw).hexdigest()


def read_duplicate_rows(path):
    """The (id, first id with the same bytes) pairs of a duplicate_rows.tsv, in file order."""
    path = Path(path)
    try:
        text = path.read_text(encoding="ascii")
    except FileNotFoundError as e:
        raise ValueError(f"duplicate_rows.tsv is missing at {path}") from e
    lines = text.splitlines()
    if not lines or lines[0] != DUPLICATE_ROWS_HEADER:
        raise ValueError(f"{path.name} is not a duplicate_rows.tsv (header {DUPLICATE_ROWS_HEADER!r})")
    pairs = []
    for number, line in enumerate(lines[1:], start=2):
        parts = line.split("\t")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise ValueError(f"{path.name} line {number}: expected two ids separated by a tab")
        pairs.append((int(parts[0]), int(parts[1])))
    return pairs


def repeated_rows(data, offsets):
    """The (id, first id) pairs of the rows whose bytes repeat an earlier row's, in id order."""
    bounds = offsets.tolist()
    first = {}
    pairs = []
    for i in range(len(bounds) - 1):
        j = first.setdefault(data[bounds[i] : bounds[i + 1]], i)
        if j != i:
            pairs.append((i, j))
    return pairs


class Artifacts:
    def __init__(
        self,
        tokenizer_path,
        table_path,
        expected_tokenizer_sha=V0_SHA256,
        expected_vocab=131072,
        *,
        duplicate_rows=None,
        pos_dim=None,
    ):
        # Check the tokenizer identity before using its token IDs to index the table.
        self.tokenizer_sha = sha256(tokenizer_path)
        if self.tokenizer_sha != expected_tokenizer_sha:
            raise ValueError(
                "Tokenizer identity mismatch: the file is not the selected tokenizer release"
            )
        self.normalize_input = expected_tokenizer_sha in NORMALIZING_TOKENIZER_SHAS
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.duplicate_rows_sha = None
        duplicates = {}
        if Path(table_path).is_dir():
            duplicates = self._load_plain_table(table_path, duplicate_rows, pos_dim, expected_vocab)
        elif duplicate_rows is not None or pos_dim is not None:
            raise ValueError(
                "duplicate_rows and pos_dim are inputs of a plain byte table folder; a .npz table records its own"
            )
        else:
            self._load_npz_table(table_path, expected_vocab)
        # Independently check all rows against the tokenizer JSON, not just sample text.
        spec = json.loads(Path(tokenizer_path).read_text(encoding="utf8"))
        raw_rows = raw_token_bytes(spec, expected_vocab, max_bytes=self.pos_dim, duplicates=duplicates)
        # A tokenizer.json has one id per distinct string: the repeated rows are not in it.
        tok_n = self.tokenizer.get_vocab_size(with_added_tokens=True)
        need = expected_vocab - len(duplicates)
        if tok_n != need:
            raise ValueError(
                f"Vocabulary mismatch: tokenizer.json has {tok_n} ids, the table needs {need} "
                f"({expected_vocab} rows minus {len(duplicates)} duplicates)"
            )
        for i, expected in enumerate(raw_rows):
            actual = self.bytes[i, : int(self.lengths[i])].tobytes()
            if expected != actual:
                raise ValueError(f"Raw table/tokenizer row mismatch at ID {i}")
        if Path(table_path).is_dir():
            # byte_table.sha256 is checked after the rows, so a changed byte stops above with its row id.
            listing_sha = check_plain_table_listing(table_path, len(self.lengths))
            self.table_file_sha = listing_sha or hashlib.sha256(
                plain_table_listing(table_path, len(self.lengths)).encode("ascii")
            ).hexdigest()
        self.bos_id = self.tokenizer.token_to_id("<|begin_of_text|>")
        self.pad_id = self.tokenizer.token_to_id("<|pad|>")
        # End of document, as the G1 shards store it (130822 in p1536); used only by packed rows.
        self.eos_id = self.tokenizer.token_to_id("<|endoftext|>")
        if self.bos_id is None or self.pad_id is None:
            raise ValueError("Missing actual BOS/PAD IDs")

    def _load_plain_table(self, folder, duplicate_rows, pos_dim, expected_vocab):
        """Rows from a plain byte table; returns {id: first id} of its repeated rows."""
        if duplicate_rows is None or pos_dim is None:
            raise ValueError(
                "A plain byte table needs duplicate_rows (its duplicate_rows.tsv) and pos_dim (the head's bytes per row)"
            )
        if not isinstance(pos_dim, int) or isinstance(pos_dim, bool) or pos_dim < 1:
            raise ValueError("pos_dim must be a positive integer")
        lengths, data, offsets = read_plain_byte_table(folder)
        if len(lengths) != expected_vocab:
            raise ValueError("Invalid table shape")
        if np.any(lengths == 0):
            tid = int(np.flatnonzero(lengths == 0)[0])
            raise VocabHoleError(f"token id {tid} yields an empty byte string in the plain byte table")
        if np.any(lengths > pos_dim):
            tid = int(np.flatnonzero(lengths > pos_dim)[0])
            raise ValueError(f"Token ID {tid} has {int(lengths[tid])} bytes, exceeding pos_dim {pos_dim}")
        listed = read_duplicate_rows(duplicate_rows)
        repeats = repeated_rows(data, offsets)
        if listed != repeats:
            # Every message starts with the two counts: Team 9's val_bpb test matches that phrase.
            counts = f"{Path(duplicate_rows).name} lists {len(listed):,} repeated rows, the table has {len(repeats):,}"
            for (lid, lf), (rid, rf) in zip(listed, repeats):
                if (lid, lf) != (rid, rf):
                    if lid == rid:
                        raise ValueError(
                            f"{counts}; it disagrees with the table at id {lid} "
                            f"(listed first_id {lf}, table first_id {rf})"
                        )
                    raise ValueError(f"{counts}; it lists id {lid} where the table's next repeated row is id {rid}")
            if len(listed) < len(repeats):
                raise ValueError(f"{counts}; missing id {repeats[len(listed)][0]}")
            raise ValueError(f"{counts}; extra id {listed[len(repeats)][0]}")
        # The same (V, pos_dim) uint8 rows and int16 lengths as Team 4's raw .npz of this table.
        self.pos_dim = pos_dim
        self.lengths = lengths.astype(np.int16)
        self.bytes = np.zeros((len(lengths), pos_dim), dtype=np.uint8)
        flat = np.frombuffer(data, dtype=np.uint8)
        starts = offsets[:-1]
        for j in range(int(lengths.max())):
            rows = np.flatnonzero(lengths > j)
            self.bytes[rows, j] = flat[starts[rows] + j]
        h = hashlib.sha256(f"ke2-table-v2|raw|{pos_dim}|".encode())
        h.update(self.bytes.tobytes())
        h.update(self.lengths.tobytes())
        self.table_content_sha = h.hexdigest()
        self.duplicate_rows_sha = sha256(duplicate_rows)
        return dict(listed)

    def _load_npz_table(self, table_path, expected_vocab):
        with np.load(table_path, allow_pickle=False) as z:
            if int(z["format_version"]) != 2 or str(z["kind"]) != "raw":
                raise ValueError(
                    "Expected Team 4 format-v2 RAW table, not decoded-token bytes"
                )
            if str(z["tokenizer_sha256"]) != self.tokenizer_sha:
                raise ValueError(
                    "G4 table belongs to a different tokenizer: rebuild with G4 tool"
                )
            self.bytes = z["bytes"].copy()
            self.lengths = z["lengths"].copy()
            self.pos_dim = int(z["pos_dim"])
            recorded = str(z["table_sha256"])
            if int(z["n_truncated"]) != 0:
                raise ValueError("Truncated table cannot give exact heldout bytes")
        if self.bytes.dtype != np.uint8 or self.lengths.dtype != np.int16:
            raise ValueError("Invalid table dtype")
        if self.bytes.shape != (expected_vocab, self.pos_dim) or self.lengths.shape != (
            expected_vocab,
        ):
            raise ValueError("Invalid table shape")
        if np.any(self.lengths == 0):
            tid = int(np.flatnonzero(self.lengths == 0)[0])
            raise VocabHoleError(f"token id {tid} yields an empty byte string in the raw table")
        if np.any(self.lengths < 0) or np.any(self.lengths > self.pos_dim):
            raise ValueError("Invalid byte lengths")
        h = hashlib.sha256(f"ke2-table-v2|raw|{self.pos_dim}|".encode())
        h.update(np.ascontiguousarray(self.bytes).tobytes())
        h.update(np.ascontiguousarray(self.lengths).tobytes())
        if h.hexdigest() != recorded:
            raise ValueError("Table content hash mismatch")
        self.table_content_sha = recorded
        self.table_file_sha = sha256(table_path)

    def encode(self, text):
        if not isinstance(text, str):
            raise ValueError("Expected a text string")
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        raw = b"".join(self.bytes[i, : int(self.lengths[i])].tobytes() for i in ids)
        expected = self.tokenizer.normalizer.normalize_str(text) if self.normalize_input else text
        if raw != expected.encode("utf8"):
            raise ValueError(
                "Tokenizer/table does not reconstruct the expected UTF-8 input"
            )
        return ids

    def identity(self):
        identity = dict(
            tokenizer_sha256=self.tokenizer_sha,
            table_file_sha256=self.table_file_sha,
            table_content_sha256=self.table_content_sha,
            vocab_size=len(self.lengths),
            pos_dim=self.pos_dim,
            bos_id=self.bos_id,
            pad_id=self.pad_id,
        )
        if self.duplicate_rows_sha is not None:
            identity["duplicate_rows_sha256"] = self.duplicate_rows_sha
        return identity
