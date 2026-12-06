"""T04: KE2's byte table for a dictionary package (teams/04-ke2/dictionary_table/). CPU, no network.

The packages here are small stand-ins with the final dictionary's layout (make_stand_in_dictionary.py): KE2's frozen p1536
rows, then units, the 12 forced rows of #1510, then extra rows. tests/data/manifest_1510_indic3.json is #1510's
docs/MANIFEST.json of the real final dictionary (its sha256 is the one in #1510's SHA256SUMS).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "dictionary_table"))

import build_dictionary_table as bdt  # noqa: E402
import make_stand_in_dictionary as stand_in  # noqa: E402
from ke2.tables import ByteTable, TableContractError  # noqa: E402

pytestmark = pytest.mark.no_kronecker

UNITS, EXTRA = 300, 100


def small(tmp_path, name="pkg", **kw):
    root = tmp_path / name
    m = stand_in.make(root, units=kw.pop("units", UNITS), extra=kw.pop("extra", EXTRA), **kw)
    return root, m


def remanifest(root: Path) -> dict:
    """The package's MANIFEST.json written again after a deliberate change, so that only the change is wrong."""
    m = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    for rel in m["files"]:
        m["files"][rel] = {"sha256": bdt.sha256_file(root / rel), "bytes": (root / rel).stat().st_size}
    m["dictionary_sha256"] = bdt.manifest_digest(m)
    (root / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return m


def build(root, out, **kw):
    """The table from the package alone (P1 to P5), as a stand-in: no dictionary_sha256 pin."""
    return bdt.build(out, dictionary=root, expect_sha256=None, **kw)


def build_plain(root, out, **kw):
    """The table from the plain byte table alone (B1, B2), checked against the stand-in's own byte_table.sha256."""
    m = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    return bdt.build(out, byte_table=root / "byte_table", expect_table=None, dictionary_sha256=m["dictionary_sha256"],
                     units=UNITS, **kw)


def rewrite_table_sha256(root: Path) -> None:
    """The stand-in's byte_table.sha256 written again after a deliberate change, so that only the change is wrong."""
    bt = root / "byte_table"
    V = len(np.fromfile(bt / "byte_table_lengths.u8", np.uint8))
    (bt / "byte_table.sha256").write_text(f"rows {V}\n" + "".join(f"{bdt.sha256_file(bt / n)}  {n}\n" for n in bdt.TABLE_FILES),
                                          encoding="utf-8")


def test_the_dictionary_sha256_rule_gives_1510s_value():
    path = TEAM / "tests/data/manifest_1510_indic3.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n")  # a CRLF checkout must not change what is checked
    assert hashlib.sha256(raw).hexdigest() == "04d13221be104b5aa9f96743081d819bc84529ff811c5b501443c9a885aa8e2c"
    m = json.loads(raw)
    assert m["dictionary_sha256"] == bdt.FINAL_DICTIONARY_SHA256 == bdt.manifest_digest(m)
    assert (m["vocab_size"], m["eos_token_id"], m["dictionary_version"]) == (1_287_967, 130_822, bdt.FINAL_VERSION)
    assert -(-m["vocab_size"] // bdt.HEAD_ROW_MULTIPLE) * bdt.HEAD_ROW_MULTIPLE == 1_288_064  # the head's rows, #1510
    m["vocab_size"] += 1
    assert bdt.manifest_digest(m) != bdt.FINAL_DICTIONARY_SHA256


def test_a_package_gives_a_table_with_its_rows_one_per_id(tmp_path):
    root, m = small(tmp_path)
    rec = build(root, tmp_path / "out")
    rows = pickle.loads((root / "tables/units_bytes.pkl").read_bytes())
    V = bdt.NG + UNITS + 12 + EXTRA
    assert rec["vocab_size"] == len(rows) == V and rec["head_rows"] == -(-V // 128) * 128
    t = ByteTable.load(tmp_path / "out/raw_table_P32.npz", tokenizer_sha256=m["dictionary_sha256"])
    assert t.bytes.shape == (V, 32) and t.bytes.dtype == np.uint8 and t.lengths.dtype == np.int16
    assert all(t.row(i) == rows[i] for i in range(V))  # byte for byte the package's rows, no padding
    assert rec["layout"] == {"p1536_rows": [0, 131_071], "unit_rows": [131_072, 131_072 + UNITS - 1],
                             "forced_rows": [131_072 + UNITS, 131_072 + UNITS + 11],
                             "extra_rows": [131_072 + UNITS + 12, V - 1], "extra_row_count": EXTRA}
    assert [t.row(i).decode() for i in range(*rec["layout"]["forced_rows"])] + [
        t.row(rec["layout"]["forced_rows"][1]).decode()] == stand_in.FORCED
    f = rec["p1536_rows_against_the_frozen_table"]
    assert (f["equal"], f["differ"]) == (131_072, 0)
    assert rec["shared_rows"]["repeats"] == rec["shared_rows"]["repeats_of_a_p1536_row"] == 25  # the stand-in's --shared
    assert rec["shared_rows"]["eos_row"] == {"id": 130_822, "bytes": b"<|endoftext|>".hex(" "), "is_endoftext": True,
                                             "other_ids_with_the_same_row": 0}
    assert rec["table"]["content_sha256"] == t.sha256()
    assert rec["table"]["file_sha256"] == bdt.sha256_file(tmp_path / "out/raw_table_P32.npz")
    with pytest.raises(TableContractError, match="built for tokenizer"):  # bound to the dictionary, not to p1536
        ByteTable.load(tmp_path / "out/raw_table_P32.npz", tokenizer_sha256=bdt.FROZEN_TOKENIZER_SHA256)


def test_the_same_package_gives_the_same_table(tmp_path):
    root, _ = small(tmp_path)
    a, b = build(root, tmp_path / "a"), build(root, tmp_path / "b")
    assert a["table"]["content_sha256"] == b["table"]["content_sha256"]


def test_the_final_pin_refuses_any_other_dictionary(tmp_path):
    root, _ = small(tmp_path)
    with pytest.raises(bdt.PackageError, match="expected 12940ddad79d"):
        bdt.build(tmp_path / "out", dictionary=root)  # the default: the final dictionary's dictionary_sha256
    with pytest.raises(bdt.PackageError, match=r"byte_table_lengths\.u8: sha256 .*, expected 41559201fd0e"):
        bdt.build(tmp_path / "out", byte_table=root / "byte_table")  # the default: #1510's sha256 of the final byte table
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change, message", [
    ("file", r"tables/atoms\.bin: bytes or sha256 differ"),
    ("missing", r"tables/uni\.txt: listed in MANIFEST\.json, not in the package"),
    ("manifest", r"is not the sha256 of its body"),
])
def test_a_changed_package_is_refused_before_anything_is_written(tmp_path, change, message):
    root, _ = small(tmp_path)
    if change == "file":
        p = root / "tables/atoms.bin"
        p.write_bytes(b"\xff" + p.read_bytes()[1:])
    elif change == "missing":
        (root / "tables/uni.txt").unlink()
    else:
        m = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
        m["vocab_size"] += 1
        (root / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(bdt.PackageError, match=message):
        build(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_meta_inv_and_tokenizer_must_match_the_manifest(tmp_path):
    root, _ = small(tmp_path)
    meta = json.loads((root / "tables/meta.json").read_text(encoding="utf-8"))
    (root / "tables/meta.json").write_text(json.dumps(dict(meta, V=meta["V"] - 1)), encoding="utf-8")
    remanifest(root)
    with pytest.raises(bdt.PackageError, match="tables/meta.json: V"):
        build(root, tmp_path / "out")
    (root / "tables/meta.json").write_text(json.dumps(meta), encoding="utf-8")
    inv = np.arange(meta["V"], dtype="<u4")
    inv[[5, 6]] = inv[[6, 5]]
    inv.tofile(root / "tables/inv.u32")
    remanifest(root)
    with pytest.raises(bdt.PackageError, match="inv.u32: not the identity"):
        build(root, tmp_path / "out")
    np.arange(meta["V"], dtype="<u4").tofile(root / "tables/inv.u32")
    (root / "tokenizer_p1536.json").write_bytes(b"{}")
    remanifest(root)
    with pytest.raises(bdt.PackageError, match="not the frozen p1536"):
        build(root, tmp_path / "out")


class _Runs:
    """A pickle that would call eval if it were loaded with pickle.load."""

    def __reduce__(self):
        return (eval, ("1 + 1",))


def test_a_pickle_that_names_a_function_is_refused(tmp_path):
    root, _ = small(tmp_path)
    rows = pickle.loads((root / "tables/units_bytes.pkl").read_bytes())
    (root / "tables/units_bytes.pkl").write_bytes(pickle.dumps(rows[:-1] + [_Runs()], protocol=4))
    remanifest(root)
    with pytest.raises(bdt.PackageError, match=r"names builtins\.eval"):
        build(root, tmp_path / "out")
    (root / "tables/units_bytes.pkl").write_bytes(pickle.dumps({"rows": rows}, protocol=4))
    remanifest(root)
    with pytest.raises(bdt.PackageError, match="not a list of byte strings"):
        build(root, tmp_path / "out")


def test_an_old_protocol_pickle_gives_the_same_table(tmp_path):
    root, _ = small(tmp_path)
    one = build(root, tmp_path / "a")
    rows = pickle.loads((root / "tables/units_bytes.pkl").read_bytes())
    (root / "tables/units_bytes.pkl").write_bytes(pickle.dumps(rows, protocol=2))  # bytes through _codecs.encode
    remanifest(root)
    assert build(root, tmp_path / "b")["table"]["content_sha256"] == one["table"]["content_sha256"]


@pytest.mark.parametrize("where, value, message", [
    (131_072 + 7, b"x" * 33, r"row 131,079 has 33 bytes"),
    (131_072 + 8, b"", r"row 131,080 has 0 bytes"),
    (131_072 + UNITS + 3, b"<NAMES>", r"forced row 131,375 is b'<NAMES>', expected b'<NAME>'"),
])
def test_a_bad_row_is_refused_and_named(tmp_path, where, value, message):
    def hook(rows):
        rows[where] = value
    root, _ = small(tmp_path, rows_hook=hook)
    with pytest.raises(bdt.PackageError, match=message):
        build(root, tmp_path / "out")


def test_special_tokens_written_as_a_zero_byte_are_reported_not_refused(tmp_path):
    """If the package writes the 356 special tokens as one zero byte, the table follows the package (the production head
    reads it), and the report names the difference from KE2's frozen p1536 table and the EOS row it shares."""
    root, _ = small(tmp_path, zero_specials=True)
    rec = build(root, tmp_path / "out")
    f = rec["p1536_rows_against_the_frozen_table"]
    assert (f["differ"], f["differ_special"], f["equal"]) == (356, 356, 131_072 - 356)
    assert f["first_differences"][0]["row"] == "00"
    eos = rec["shared_rows"]["eos_row"]
    assert eos["is_endoftext"] is False and eos["bytes"] == "00"
    assert eos["other_ids_with_the_same_row"] == rec["shared_rows"]["zero_byte_rows"] - 1 >= 355


def test_the_pins_of_the_final_byte_table_are_1510s():
    """FINAL_BYTE_TABLE is #1510's docs/byte_table.sha256 (tests/data/byte_table_1510_indic3.sha256), line for line."""
    assert bdt.read_table_sha256(TEAM / "tests/data/byte_table_1510_indic3.sha256") == bdt.FINAL_BYTE_TABLE
    assert bdt.FINAL_BYTE_TABLE["rows"] == 1_287_967 and len(bdt.FINAL_DUPLICATE_ROWS_SHA256) == 64


def test_the_plain_byte_table_gives_the_same_table_as_the_package(tmp_path):
    """#1510: Team 4's table builder reads the plain byte table (no pickle). Alone, with the package, or the package alone:
    one table."""
    root, m = small(tmp_path)
    plain = build_plain(root, tmp_path / "plain")
    pkg = build(root, tmp_path / "pkg")
    both = bdt.build(tmp_path / "both", dictionary=root, byte_table=root / "byte_table", expect_sha256=None,
                     expect_table=None)
    assert plain["table"]["content_sha256"] == pkg["table"]["content_sha256"] == both["table"]["content_sha256"]
    assert "B3 the byte table and the package give the same rows" in both["checks"]
    assert plain["dictionary_sha256"] == m["dictionary_sha256"] and plain["inputs"]["byte_table"]["rows"] == plain["vocab_size"]
    assert plain["inputs"]["byte_table"]["is_the_final_dictionarys"] is False
    with pytest.raises(bdt.PackageError, match="needs --dictionary or --dictionary-sha256"):  # which dictionary is it for?
        bdt.build(tmp_path / "o", byte_table=root / "byte_table", expect_table=None)
    with pytest.raises(bdt.PackageError, match="give --byte-table"):
        bdt.build(tmp_path / "o")


def test_a_changed_byte_table_is_refused(tmp_path):
    root, _ = small(tmp_path)
    bt = root / "byte_table"
    data = bytearray((bt / "byte_table_bytes.bin").read_bytes())
    data[1000] ^= 1
    (bt / "byte_table_bytes.bin").write_bytes(bytes(data))
    with pytest.raises(bdt.PackageError, match=r"byte_table_bytes\.bin: sha256"):  # B1
        build_plain(root, tmp_path / "out")
    rewrite_table_sha256(root)  # the same changed byte, now with matching sha256: the two inputs disagree
    with pytest.raises(bdt.PackageError, match="the byte table and units_bytes.pkl differ at row"):  # B3
        bdt.build(tmp_path / "out", dictionary=root, byte_table=bt, expect_sha256=None, expect_table=None)
    off = np.fromfile(bt / "byte_table_offsets.u32", "<u4")
    off[5] += 1
    off.tofile(bt / "byte_table_offsets.u32")
    rewrite_table_sha256(root)
    with pytest.raises(bdt.PackageError, match="offsets.u32 does not agree"):  # B2
        build_plain(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_repeated_rows_are_checked_against_duplicate_rows_tsv(tmp_path):
    """D1: the rows that repeat an earlier row's bytes must be exactly the duplicate_rows.tsv's (#1510 lists 85,488)."""
    root, _ = small(tmp_path)
    rec = build_plain(root, tmp_path / "a", duplicate_rows=root / "duplicate_rows.tsv")
    assert rec["duplicate_rows_file"]["rows"] == rec["shared_rows"]["repeats"] == 25
    assert rec["duplicate_rows_file"]["is_1510s"] is False and "D1 the repeated rows are the duplicate_rows.tsv's" in rec["checks"]
    lines = (root / "duplicate_rows.tsv").read_text(encoding="utf-8").splitlines()
    (root / "duplicate_rows.tsv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # one repeat left out
    with pytest.raises(bdt.PackageError, match="24 repeated rows listed, 25 in the rows"):
        build_plain(root, tmp_path / "b", duplicate_rows=root / "duplicate_rows.tsv")
    (root / "duplicate_rows.tsv").write_text("a\tb\n", encoding="utf-8")
    with pytest.raises(bdt.PackageError, match="not a duplicate_rows.tsv"):
        build_plain(root, tmp_path / "c", duplicate_rows=root / "duplicate_rows.tsv")


def test_main_builds_or_stops_with_a_message(tmp_path, capsys):
    root, _ = small(tmp_path)
    assert bdt.main(["--dictionary", str(root), "--out", str(tmp_path / "out"), "--expect-dictionary-sha256", "any"]) == 0
    assert "rows (head" in capsys.readouterr().out
    assert bdt.main(["--dictionary", str(root), "--out", str(tmp_path / "o2")]) == 1
    assert "expected 12940ddad79d" in capsys.readouterr().err
