"""Artifacts on a dictionary's plain byte table and its duplicate_rows.tsv (#1510's format).

The final dictionary (indic3, 1,287,967 rows) has 85,488 rows that repeat an earlier row's bytes, so its
tokenizer.json holds 1,202,479 strings and cannot give every id its bytes. These tests read the rows from the plain
byte table instead, as Team 4's builder (#1515) and Team 3's checks (#1509) do. The real files wait for the licence
check, so the larger tests use Team 4's stand-in (teams/04-ke2/dictionary_table/make_stand_in_dictionary.py) at two
sizes, the full size included, and compare the table with the one Team 4's builder writes from the same files.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np
from tokenizers import Tokenizer, models

TEAM = Path(__file__).resolve().parents[1]
G4 = TEAM.parent / "04-ke2"
sys.path.insert(0, str(TEAM / "harness"))
from week2.artifacts import (  # noqa: E402
    Artifacts,
    VocabHoleError,
    format_table_listing,
    read_plain_byte_table,
    sha256,
)

P1536_TOKENIZER = Path(
    os.environ.get("ERA_P1536_TOKENIZER", TEAM.parent / "03-tokenizer/release/tokenizer.json")
)
P1536_ROWS = 131_072
EOS_ID = 130_822  # <|endoftext|> in p1536, the final dictionary's EOS (#1510)
# #1510's docs/byte_table.sha256, as Team 4 keeps it (teams/04-ke2/tests/data/, #1515).
TABLE_LISTING_1510 = G4 / "tests/data/byte_table_1510_indic3.sha256"


def write_plain_table(folder, rows):
    """The three files of #1510's package/export_byte_table.py."""
    folder.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.zeros(len(rows) + 1, dtype="<u4")
    offsets[1:] = np.cumsum(lengths, dtype=np.uint64)
    lengths.tofile(folder / "byte_table_lengths.u8")
    (folder / "byte_table_bytes.bin").write_bytes(b"".join(rows))
    offsets.tofile(folder / "byte_table_offsets.u32")


def write_duplicate_rows(path, pairs, header="id\tfirst_id_with_same_bytes"):
    path.write_text(header + "\n" + "".join(f"{i}\t{j}\n" for i, j in pairs), encoding="ascii")


def byte_level_alphabet():
    """byte -> character of the byte-level alphabet (the space byte is U+0120), as #1510's export writes it."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs.copy()
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def write_form_a_tokenizer(folder, base, out):
    """A tokenizer.json in #1510's form A (package/export_tokenizer_json.py, draft #1510): ids 0..131,071 as in the
    base p1536 file, then every row whose bytes are new as a vocabulary piece at its own id; a row that repeats an
    earlier row's bytes has no entry."""
    _, data, offsets = read_plain_byte_table(folder)
    spec = json.loads(Path(base).read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    alphabet = byte_level_alphabet()
    bounds = offsets.tolist()
    first = {}
    for i in range(len(bounds) - 1):
        row = data[bounds[i] : bounds[i + 1]]
        if first.setdefault(row, i) == i and i >= P1536_ROWS:
            vocab["".join(alphabet[b] for b in row)] = i
    out.write_text(json.dumps(spec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out


# Ten rows: two repeat an earlier row (5 -> 0, 9 -> 1) and so have no tokenizer entry; 7 starts with a space and
# 8 is two UTF-8 bytes, both written in the byte-level alphabet in the tokenizer.
ROWS = [b"a", b"b", b"c", b"<|begin_of_text|>", b"<|pad|>", b"a", b"ab", b" a", "é".encode(), b"b"]
REPEATS = [(5, 0), (9, 1)]
PIECES = {"a": 0, "b": 1, "c": 2, "<|begin_of_text|>": 3, "<|pad|>": 4, "ab": 6, "Ġa": 7, "Ã©": 8}


class PlainByteTableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.folder = self.root / "byte_table"
        self.tsv = self.root / "duplicate_rows.tsv"
        self.tokpath = self.root / "tokenizer.json"
        self.rows = list(ROWS)
        self.pieces = dict(PIECES)
        self.write()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, pairs=REPEATS):
        write_plain_table(self.folder, self.rows)
        write_duplicate_rows(self.tsv, pairs)
        tok = Tokenizer(models.WordLevel(self.pieces, unk_token="c"))
        tok.add_special_tokens(["<|begin_of_text|>", "<|pad|>"])
        tok.save(str(self.tokpath))

    def load(self, **kwargs):
        kwargs = {"duplicate_rows": self.tsv, "pos_dim": 32, **kwargs}
        return Artifacts(
            self.tokpath,
            self.folder,
            expected_tokenizer_sha=sha256(self.tokpath),
            expected_vocab=len(self.rows),
            **kwargs,
        )

    def test_rows_come_from_the_byte_table_and_repeated_ids_need_no_tokenizer_entry(self):
        a = self.load()
        self.assertEqual([a.bytes[i, : a.lengths[i]].tobytes() for i in range(len(ROWS))], ROWS)
        self.assertEqual(a.encode("ab"), [6])
        self.assertEqual(a.encode("a"), [0])
        self.assertEqual((a.bos_id, a.pad_id), (3, 4))
        identity = a.identity()
        self.assertEqual(identity["vocab_size"], 10)
        self.assertEqual(identity["duplicate_rows_sha256"], sha256(self.tsv))
        names = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")
        listing = format_table_listing(10, {n: sha256(self.folder / n) for n in names})
        self.assertEqual(identity["table_file_sha256"], hashlib.sha256(listing.encode()).hexdigest())

    def test_any_pos_dim_that_holds_the_longest_row_gives_the_same_rows(self):
        for pos_dim in (17, 32):  # 17 is the longest row here
            with self.subTest(pos_dim=pos_dim):
                a = self.load(pos_dim=pos_dim)
                expected = np.zeros((len(ROWS), pos_dim), dtype=np.uint8)
                for i, row in enumerate(ROWS):
                    expected[i, : len(row)] = list(row)
                self.assertEqual(a.bytes.shape, (10, pos_dim))
                self.assertEqual(a.bytes.dtype, np.uint8)
                self.assertEqual(a.lengths.dtype, np.int16)
                np.testing.assert_array_equal(a.bytes, expected)
                h = hashlib.sha256(f"ke2-table-v2|raw|{pos_dim}|".encode())
                h.update(expected.tobytes())
                h.update(np.array([len(r) for r in ROWS], dtype=np.int16).tobytes())
                self.assertEqual(a.table_content_sha, h.hexdigest())
                self.assertEqual(a.identity()["pos_dim"], pos_dim)

    def test_duplicate_rows_and_pos_dim_are_required_inputs(self):
        for missing in ("duplicate_rows", "pos_dim"):
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(ValueError, "needs duplicate_rows .* and pos_dim"):
                    self.load(**{missing: None})
        for bad in (0, -1, 32.0, "32", True):
            with self.subTest(pos_dim=bad):
                with self.assertRaisesRegex(ValueError, "pos_dim must be a positive integer"):
                    self.load(pos_dim=bad)

    def test_npz_path_refuses_the_plain_table_inputs(self):
        with self.assertRaisesRegex(ValueError, "inputs of a plain byte table folder"):
            Artifacts(self.tokpath, self.tsv, expected_tokenizer_sha=sha256(self.tokpath), expected_vocab=10,
                      duplicate_rows=self.tsv)

    def test_row_longer_than_pos_dim_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "Token ID 3 has 17 bytes, exceeding pos_dim 16"):
            self.load(pos_dim=16)

    def test_empty_row_is_refused_by_id(self):
        self.rows[2] = b""
        self.write()
        with self.assertRaisesRegex(VocabHoleError, "token id 2 .*empty"):
            self.load()

    def test_offsets_that_disagree_with_the_lengths_are_refused(self):
        offsets = np.fromfile(self.folder / "byte_table_offsets.u32", dtype="<u4")
        offsets[3] += 1
        offsets.tofile(self.folder / "byte_table_offsets.u32")
        with self.assertRaisesRegex(ValueError, r"offsets do not agree .* at row 2"):
            self.load()

    def test_missing_table_file_is_refused(self):
        (self.folder / "byte_table_bytes.bin").unlink()
        with self.assertRaisesRegex(ValueError, "missing byte_table_bytes.bin"):
            self.load()

    def test_wrong_row_count_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Invalid table shape"):
            Artifacts(self.tokpath, self.folder, expected_tokenizer_sha=sha256(self.tokpath), expected_vocab=11,
                      duplicate_rows=self.tsv, pos_dim=32)

    def test_duplicate_rows_must_list_exactly_the_repeated_rows(self):
        cases = {
            "one missing": ([(5, 0)], r"lists 1 repeated rows, the table has 2; missing id 9"),
            "one extra": (REPEATS + [(8, 0)], r"lists 3 repeated rows, the table has 2; extra id 8"),
            "wrong first id": ([(5, 0), (9, 0)], r"disagrees with the table at id 9 \(listed first_id 0, table first_id 1\)"),
            "first repeat missing": (
                [(9, 1)],
                r"lists 1 repeated rows, the table has 2; it lists id 9 where the table's next repeated row is id 5",
            ),
        }
        for name, (pairs, message) in cases.items():
            with self.subTest(name):
                write_duplicate_rows(self.tsv, pairs)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_missing_duplicate_rows_tsv_is_a_value_error(self):
        self.tsv.unlink()
        with self.assertRaisesRegex(ValueError, r"duplicate_rows\.tsv is missing"):
            self.load()

    def test_byte_table_sha256_listing_is_checked_when_present(self):
        from week2.artifacts import PLAIN_TABLE_FILES, format_table_listing, sha256 as file_sha

        listing = self.folder / "byte_table.sha256"
        good = format_table_listing(10, {n: file_sha(self.folder / n) for n in PLAIN_TABLE_FILES})
        listing.write_text(good, encoding="ascii")
        art = self.load()
        self.assertEqual(art.identity()["table_file_sha256"], file_sha(listing))

        listing.write_text(format_table_listing(11, {n: file_sha(self.folder / n) for n in PLAIN_TABLE_FILES}))
        with self.assertRaisesRegex(ValueError, r"byte_table\.sha256: rows 11, the table has 10"):
            self.load()

        listing.write_text(good.replace("byte_table_bytes.bin", "bytes.bin"))
        with self.assertRaisesRegex(ValueError, r"byte_table\.sha256"):
            self.load()

        stale = good.replace(file_sha(self.folder / "byte_table_bytes.bin"), "0" * 64)
        listing.write_text(stale, encoding="ascii")
        stale_message = r"byte_table_bytes\.bin: sha256 [0-9a-f]{64}, byte_table\.sha256 says 0{64}"
        with self.assertRaisesRegex(ValueError, stale_message):
            self.load()

        # A changed byte is named by its row: the rows are checked before the listing's hashes.
        listing.write_text(good, encoding="ascii")
        data = self.folder / "byte_table_bytes.bin"
        raw = bytearray(data.read_bytes())
        raw[sum(map(len, ROWS[:6])) + 1] = ord("x")  # row 6: "ab" becomes "ax"
        data.write_bytes(bytes(raw))
        with self.assertRaisesRegex(ValueError, "row mismatch at ID 6"):
            self.load()

    def test_duplicate_rows_file_format_is_checked(self):
        write_duplicate_rows(self.tsv, REPEATS, header="id\tfirst")
        with self.assertRaisesRegex(ValueError, "is not a duplicate_rows.tsv"):
            self.load()
        self.tsv.write_text("id\tfirst_id_with_same_bytes\n5 0\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "line 2: expected two ids"):
            self.load()

    def test_a_repeated_id_with_its_own_tokenizer_entry_is_refused(self):
        self.pieces["zz"] = 5
        self.write()
        with self.assertRaisesRegex(ValueError, "token id 5 is listed as a duplicate row but has its own"):
            self.load()

    def test_a_row_that_differs_from_the_tokenizer_is_refused_by_id(self):
        self.rows[6] = b"ba"
        self.write()
        with self.assertRaisesRegex(ValueError, "row mismatch at ID 6"):
            self.load()

    def test_an_id_missing_from_the_tokenizer_and_not_listed_is_a_hole(self):
        del self.pieces["ab"]
        self.write()
        with self.assertRaisesRegex(VocabHoleError, "token id 6 has no vocabulary entry"):
            self.load()

    def test_the_listing_is_1510s_byte_table_sha256_byte_for_byte(self):
        text = TABLE_LISTING_1510.read_text(encoding="ascii")
        lines = text.splitlines()
        rows = int(lines[0].split()[1])
        shas = {name: sha for sha, name in (line.split("  ") for line in lines[1:])}
        self.assertEqual(rows, 1_287_967)
        self.assertEqual(format_table_listing(rows, shas), text)


@unittest.skipUnless(P1536_TOKENIZER.is_file(), f"{P1536_TOKENIZER} is absent (see teams/03-tokenizer/release/)")
class Team4StandInTests(unittest.TestCase):
    """Team 4's stand-in of the final layout: p1536's 131,072 rows, units, the 12 forced rows, extra Indic rows."""

    def check(self, units, extra, shared):
        sys.path.insert(0, str(G4 / "dictionary_table"))
        import build_dictionary_table as bdt
        import make_stand_in_dictionary as stand_in

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = stand_in.make(root / "package", units=units, extra=extra, shared=shared)
            folder = root / "package/byte_table"
            tsv = root / "package/duplicate_rows.tsv"
            tokpath = write_form_a_tokenizer(folder, P1536_TOKENIZER, root / "tokenizer.json")
            rows = manifest["vocab_size"]
            t0 = time.perf_counter()
            a = Artifacts(tokpath, folder, expected_tokenizer_sha=sha256(tokpath), expected_vocab=rows,
                          duplicate_rows=tsv, pos_dim=32)
            seconds = time.perf_counter() - t0
            repeats = len(tsv.read_text(encoding="ascii").splitlines()) - 1
            print(f"\nArtifacts on Team 4's stand-in: {rows:,} rows, {repeats:,} repeated, pos_dim 32, "
                  f"tokenizer {a.tokenizer.get_vocab_size(with_added_tokens=True):,} strings, {seconds:.1f} s")

            self.assertEqual(rows, P1536_ROWS + units + 12 + extra)
            self.assertEqual(repeats, shared)
            self.assertEqual(a.bytes.shape, (rows, 32))
            self.assertEqual(a.tokenizer.get_vocab_size(with_added_tokens=True), rows - repeats)
            self.assertEqual(a.eos_id, EOS_ID)
            self.assertEqual(a.bytes[EOS_ID, : a.lengths[EOS_ID]].tobytes(), b"<|endoftext|>")
            self.assertIsNotNone(a.bos_id)
            self.assertIsNotNone(a.pad_id)
            identity = a.identity()
            self.assertEqual(identity["table_file_sha256"], sha256(folder / "byte_table.sha256"))
            self.assertEqual(identity["duplicate_rows_sha256"], sha256(tsv))
            # tokenizer.json encodes with p1536's merges only: the encoder, not this file, gives a text its ids (#1510).
            ids = a.encode("Team 5 reads the plain byte table.")
            self.assertTrue(ids and all(i < P1536_ROWS for i in ids))

            record = bdt.build(root / "team4", byte_table=folder, expect_sha256=None, expect_table=None,
                               duplicate_rows=tsv, dictionary_sha256=manifest["dictionary_sha256"], units=units,
                               pos_dim=32)
            self.assertEqual(record["vocab_size"], rows)
            self.assertEqual(record["duplicate_rows_file"]["rows"], repeats)
            self.assertEqual(a.table_content_sha, record["table"]["content_sha256"])
            return a

    def test_small_layout(self):
        self.check(units=2_000, extra=500, shared=25)

    def test_full_size_layout_with_the_final_dictionarys_counts(self):
        # 1,287,967 rows with 85,488 repeats, so the tokenizer holds 1,202,479 strings, as the final dictionary's does
        # (TSAI, 6 Dec). Here every repeat is of a p1536 row; the real ones also repeat earlier dictionary rows.
        a = self.check(units=1_000_000, extra=156_883, shared=85_488)
        self.assertEqual(len(a.lengths), 1_287_967)
        self.assertEqual(a.tokenizer.get_vocab_size(with_added_tokens=True), 1_202_479)


if __name__ == "__main__":
    unittest.main()
