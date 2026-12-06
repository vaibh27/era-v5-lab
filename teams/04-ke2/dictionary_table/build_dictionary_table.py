#!/usr/bin/env python3
"""KE2's byte table for the final dictionary, built after its source is checked (T04, 6 Dec 2026).

    python teams/04-ke2/dictionary_table/build_dictionary_table.py --byte-table <dir> --duplicate-rows <tsv> --out <folder>
        [--dictionary <unpacked package>]

The final dictionary is v5p-top1m-indic3-forced6-2026-12-06 (TSAI's draft #1510; dictionary_sha256 12940dda…, 1,287,967
rows, EOS 130,822). #1510's README says Team 4's table builder reads the plain byte table that #1510's
package/export_byte_table.py writes from the package (no pickle), and publishes its sha256 in docs/byte_table.sha256:
  byte_table_lengths.u8   V bytes, the length of every row (1 to 32)
  byte_table_bytes.bin    the row bytes back to back in id order
  byte_table_offsets.u32  V + 1 little-endian uint32: row i is bytes[offsets[i]:offsets[i + 1]]
The archive and these files wait for the licence check; this builder is ready for the day they are public, and is tested
on stand-ins of the same layout and files (make_stand_in_dictionary.py).

Checks of the plain byte table (--byte-table), before anything is written; a failure stops the build and names the file:
  B1  the three files have the sha256 #1510 publishes for the final dictionary, and V is 1,287,967 (--expect-byte-table
      final, the default); with --expect-byte-table own, the sha256 in the folder's own byte_table.sha256 (stand-ins);
  B2  the offsets agree with the lengths and the bytes (offsets[0] = 0, offsets[i + 1] - offsets[i] = lengths[i],
      offsets[V] = the size of the bytes file). Read with numpy only.
Checks of the package (--dictionary, optional; when both are given, every row must be the same in both):
  P1  MANIFEST.json's dictionary_sha256 is the sha256 of its body (the manifest without dictionary_sha256 and
      built_with_encoder_sha256, as JSON with sorted keys and no spaces: this gives #1510's 12940dda… from #1510's own
      docs/MANIFEST.json), and the one asked for (--expect-dictionary-sha256, default the final dictionary's);
  P2  every file the manifest lists has its bytes and sha256; P3 tokenizer_p1536.json is the frozen p1536 (e6b93a93…);
  P4  meta.json's V, NG and forced rows match the manifest, and inv.u32 is the identity;
  P5  units_bytes.pkl is a list of byte strings, read with an unpickler that refuses every class and function.
Row checks: R1 every row is 1 to 32 bytes (the KAS head's MAX_POS); R2 the 12 forced rows (1,131,072 to 1,131,083) are
the placeholders' UTF-8, in order. With --duplicate-rows (#1510's docs/duplicate_rows.tsv, sha256 adf36a81…), D1: the
rows that repeat an earlier row's bytes are exactly the file's (85,488 on the final dictionary).
A plain byte table that is not the final dictionary's (a stand-in) needs --expect-byte-table own, and --dictionary, or
--dictionary-sha256 and --units, to know which dictionary it is and where its forced rows are.
Reported, not refused (the production head reads these bytes, so the table follows them byte for byte):
  N1  rows 0 to 131,071 against KE2's frozen p1536 table (results/tables/p1536-s0/raw_table_P32.npz, the table of the bf16
      codes and of dry run 2): equal, or each difference counted, special tokens apart;
  N2  ids whose row is another id's (they get one KAS code): how many repeat a p1536 row and how many a dictionary row,
      and the forced rows among them;
  N3  the EOS row (130,822): whether it is <|endoftext|>, and how many other ids share it.

Written:
  <out>/raw_table_P32.npz        ke2.tables.ByteTable, kind "raw": bytes uint8 (V, P), lengths int16 (V,), one row per id
                                 (no padding: the head pads V to 1,288,064). Its tokenizer_sha256 field holds the
                                 dictionary_sha256, so ByteTable.load(path, tokenizer_sha256=<dictionary_sha256>) accepts it
                                 only for that dictionary. It is loaded back and compared row by row after it is written.
  <out>/dictionary_table.json    the inputs and their sha256, the checks, N1 to N3, the row-length counts, and the table's
                                 content sha256 and file sha256.
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import io
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "src"))
from ke2.config import EOS_ID, EOS_TOKEN, FROZEN_TABLES_DIR, FROZEN_TOKENIZER_SHA256  # noqa: E402
from ke2.tables import ByteTable, _fill  # noqa: E402
from ke2.truncation import byte_truncate  # noqa: E402

FINAL_DICTIONARY_SHA256 = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"  # #1510
FINAL_VERSION = "v5p-top1m-indic3-forced6-2026-12-06"
TABLE_FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")
FINAL_BYTE_TABLE = {  # #1510's docs/byte_table.sha256 (tests/data/byte_table_1510_indic3.sha256)
    "rows": 1_287_967,
    "byte_table_lengths.u8": "41559201fd0e91da9af44db4d5db00f737c4a5cc7e70eecbf099a2f0f2817fbd",
    "byte_table_bytes.bin": "fec73056a9c9f24f6d32f2d68570772af90bc113dffea8092b929eb95b7c5670",
    "byte_table_offsets.u32": "b3c8fc191bf43b953654e89b0789f3db1b1bfa0fff9c598a27eccaee5ff18b6a",
}
FINAL_DUPLICATE_ROWS_SHA256 = "adf36a81e97edbc4fb9f19b8b68ba56eb6d3aee6f8f07ae40af43f7b9c678640"  # #1510's docs/duplicate_rows.tsv
FINAL_FORCED = [f"<{n}>" for n in ("EMAIL", "PHONE", "ADDRESS", "NAME", "ID", "SECRET")]
FINAL_FORCED += [" " + t for t in FINAL_FORCED]  # #1510's spec.json forced_placeholders, in order
NG = 131_072  # p1536 rows, ids 0..131,071, unchanged in the dictionary
UNITS = 1_000_000  # learned units, ids 131,072..1,131,071; the forced rows follow
POS_DIM = 32  # the KAS head's MAX_POS
HEAD_ROW_MULTIPLE = 128  # the head pads V to a multiple of 128 (1,287,967 -> 1,288,064)
UNHASHED = ("dictionary_sha256", "built_with_encoder_sha256")  # outside the canonical body (make_dictionary_manifest.py)


class PackageError(ValueError):
    """An input fails a check: nothing is written."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_digest(manifest: dict) -> str:
    """The dictionary_sha256 of a MANIFEST.json: the sha256 of the manifest without its unhashed keys, as JSON with sorted
    keys and no spaces. Reproduces 12940dda… from #1510's docs/MANIFEST.json."""
    body = {k: v for k, v in manifest.items() if k not in UNHASHED}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_table_sha256(path: Path) -> dict:
    """{"rows": V, file: sha256} from a byte_table.sha256 file (export_byte_table.py's format)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("rows "):
            out["rows"] = int(line.split()[1])
        elif line.strip():
            sha, name = line.split()
            out[name] = sha
    return out


def load_plain_table(folder: Path, expect: dict | None) -> tuple[list[bytes], dict]:
    """B1 and B2: the rows of a plain byte table, and its record. `expect` None: the folder's own byte_table.sha256."""
    folder = Path(folder)
    if expect is None:
        if not (folder / "byte_table.sha256").is_file():
            raise PackageError(f"{folder}: no byte_table.sha256 to check the byte table against")
        expect = read_table_sha256(folder / "byte_table.sha256")
    got = {}
    for name in TABLE_FILES:
        if not (folder / name).is_file():
            raise PackageError(f"{name}: not in {folder}")
        got[name] = sha256_file(folder / name)
        if got[name] != expect.get(name):
            raise PackageError(f"{name}: sha256 {got[name][:12]}…, expected {str(expect.get(name))[:12]}…")
    lengths = np.fromfile(folder / "byte_table_lengths.u8", np.uint8)
    offsets = np.fromfile(folder / "byte_table_offsets.u32", "<u4").astype(np.int64)
    data = (folder / "byte_table_bytes.bin").read_bytes()
    V = len(lengths)
    if V != expect.get("rows"):
        raise PackageError(f"byte_table_lengths.u8 has {V:,} rows, expected {expect.get('rows')}")
    if len(offsets) != V + 1 or offsets[0] != 0 or offsets[-1] != len(data) or not np.array_equal(np.diff(offsets), lengths):
        raise PackageError("byte_table_offsets.u32 does not agree with byte_table_lengths.u8 and byte_table_bytes.bin")
    rows = [data[offsets[i]:offsets[i + 1]] for i in range(V)]
    return rows, {"rows": V, "bytes": len(data), "sha256": got,
                  "is_the_final_dictionarys": all(got[n] == FINAL_BYTE_TABLE[n] for n in TABLE_FILES)
                  and V == FINAL_BYTE_TABLE["rows"]}


class _RowsOnly(pickle.Unpickler):
    """Lists and bytes only: every class or function a pickle names is refused, except the codec call that an old pickle
    protocol (2) uses to write bytes."""

    def find_class(self, module, name):
        if (module, name) == ("_codecs", "encode"):
            return codecs.encode
        raise PackageError(f"tables/units_bytes.pkl names {module}.{name}: only a list of byte strings is allowed")


def load_rows(path: Path) -> list[bytes]:
    rows = _RowsOnly(io.BytesIO(path.read_bytes())).load()
    if not isinstance(rows, list) or not all(type(r) is bytes for r in rows):
        raise PackageError("tables/units_bytes.pkl is not a list of byte strings")
    return rows


def check_package(root: Path, expect_sha256: str | None) -> dict:
    """P1 to P4; returns the manifest, meta.json and V."""
    try:
        manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise PackageError(f"MANIFEST.json: {err}") from None
    digest = manifest_digest(manifest)
    if manifest.get("dictionary_sha256") != digest:
        raise PackageError(f"MANIFEST.json: dictionary_sha256 {str(manifest.get('dictionary_sha256'))[:12]}… is not the "
                           f"sha256 of its body ({digest[:12]}…)")
    if expect_sha256 and digest != expect_sha256:
        raise PackageError(f"dictionary_sha256 {digest[:12]}…, expected {expect_sha256[:12]}…")
    for rel, want in sorted(manifest.get("files", {}).items()):
        p = root / rel
        if not p.is_file():
            raise PackageError(f"{rel}: listed in MANIFEST.json, not in the package")
        if p.stat().st_size != want["bytes"] or sha256_file(p) != want["sha256"]:
            raise PackageError(f"{rel}: bytes or sha256 differ from MANIFEST.json")
    for rel in ("tokenizer_p1536.json", "tables/meta.json", "tables/inv.u32", "tables/units_bytes.pkl"):
        if rel not in manifest.get("files", {}):
            raise PackageError(f"{rel}: not listed in MANIFEST.json")
    if manifest["files"]["tokenizer_p1536.json"]["sha256"] != FROZEN_TOKENIZER_SHA256:
        raise PackageError("tokenizer_p1536.json is not the frozen p1536 tokenizer")
    meta = json.loads((root / "tables/meta.json").read_text(encoding="utf-8"))
    V = int(manifest["vocab_size"])
    if int(meta.get("V", -1)) != V or int(meta.get("NG", -1)) != NG:
        raise PackageError(f"tables/meta.json: V {meta.get('V')} and NG {meta.get('NG')}, expected {V:,} and {NG:,}")
    if list(meta.get("forced", [])) != list(manifest.get("forced_placeholders", [])):
        raise PackageError("tables/meta.json: the forced rows differ from MANIFEST.json's forced_placeholders")
    if int(manifest.get("eos_token_id", -1)) != EOS_ID:
        raise PackageError(f"MANIFEST.json: eos_token_id {manifest.get('eos_token_id')}, expected {EOS_ID:,}")
    inv = np.fromfile(root / "tables/inv.u32", dtype="<u4")
    if len(inv) != V or not np.array_equal(inv, np.arange(V, dtype=np.uint32)):
        raise PackageError(f"tables/inv.u32: not the identity of {V:,} ids (the id space must be dictionary order)")
    return {"manifest": manifest, "meta": meta, "V": V}


def check_rows(rows: list[bytes], units: int, forced: list[str], pos_dim: int) -> dict:
    """R1 and R2; returns where the forced rows are."""
    bad = next((i for i, r in enumerate(rows) if not 1 <= len(r) <= pos_dim), None)
    if bad is not None:
        raise PackageError(f"row {bad:,} has {len(rows[bad])} bytes; every row must have 1 to {pos_dim}")
    first_forced = NG + units
    want = [t.encode("utf-8") for t in forced]
    got = rows[first_forced:first_forced + len(want)]
    if got != want:
        j = next((j for j, (x, y) in enumerate(zip(got, want, strict=False)) if x != y), len(got))
        raise PackageError(f"forced row {first_forced + j:,} is {got[j] if j < len(got) else None!r}, expected {want[j]!r}")
    return {"units": units, "forced_ids": [first_forced, first_forced + len(want) - 1],
            "extra_rows": len(rows) - first_forced - len(want)}


def repeats_of(rows: list[bytes]) -> list[tuple[int, int]]:
    """(id, first id with the same bytes) of every row that repeats an earlier row, in id order."""
    first: dict[bytes, int] = {}
    out = []
    for i, b in enumerate(rows):
        if b in first:
            out.append((i, first[b]))
        else:
            first[b] = i
    return out


def read_duplicate_rows(path: Path) -> list[tuple[int, int]]:
    """The (id, first id) pairs of a duplicate_rows.tsv (#1510's export_tokenizer_json.py: a header line, then two ids)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].split("\t") != ["id", "first_id_with_same_bytes"]:
        raise PackageError(f"{Path(path).name}: not a duplicate_rows.tsv (header id, first_id_with_same_bytes)")
    return [tuple(int(x) for x in line.split("\t")) for line in lines[1:] if line]


def compare_with_frozen(rows: list[bytes], frozen_path: Path) -> dict:
    """N1: rows 0..131,071 against KE2's frozen p1536 table, special tokens apart."""
    frozen = ByteTable.load(frozen_path, tokenizer_sha256=FROZEN_TOKENIZER_SHA256)
    tok = json.loads((TEAM.parents[1] / "teams/03-tokenizer/release/tokenizer.json").read_text(encoding="utf-8"))
    special = {a["id"] for a in tok.get("added_tokens", []) if a.get("special")}
    differ = [i for i in range(NG) if rows[i] != frozen.row(i)]
    return {"frozen_table": frozen_path.name, "frozen_table_sha256": frozen.sha256(), "equal": NG - len(differ),
            "differ": len(differ), "differ_special": sum(i in special for i in differ),
            "first_differences": [{"id": i, "row": rows[i].hex(" "), "frozen": frozen.row(i).hex(" "),
                                   "special": i in special} for i in differ[:10]]}


def shared_rows(rows: list[bytes], repeats: list[tuple[int, int]], forced_ids: list[int]) -> dict:
    """N2 and N3: ids whose bytes are another id's, and the EOS row."""
    count = Counter(rows)
    eos = rows[EOS_ID]
    a, b = forced_ids
    return {"repeats": len(repeats), "repeats_of_a_p1536_row": sum(j < NG for _, j in repeats),
            "repeats_of_a_dictionary_row": sum(j >= NG for _, j in repeats),
            "forced_rows_repeating_an_earlier_row": [[i, j] for i, j in repeats if a <= i <= b],
            "unique_rows": len(count), "zero_byte_rows": count.get(b"\x00", 0),
            "eos_row": {"id": EOS_ID, "bytes": eos.hex(" "), "is_endoftext": eos == EOS_TOKEN.encode(),
                        "other_ids_with_the_same_row": count[eos] - 1}}


def build(out, dictionary=None, byte_table=None, expect_sha256: str | None = FINAL_DICTIONARY_SHA256,
          expect_table: dict | None = FINAL_BYTE_TABLE, duplicate_rows=None, dictionary_sha256: str | None = None,
          units: int = UNITS, pos_dim: int = POS_DIM, frozen_path: Path | None = None) -> dict:
    """Check the inputs, build and write the table and its record; returns the record."""
    t0 = time.perf_counter()
    if dictionary is None and byte_table is None:
        raise PackageError("give --byte-table (the plain byte table of #1510), --dictionary (the package), or both")
    out = Path(out)
    checks, inputs = {}, {}
    rows_t = rows_p = pkg = None
    if byte_table is not None:
        rows_t, inputs["byte_table"] = load_plain_table(Path(byte_table), expect_table)
        checks["B1 the byte table's files have " + ("#1510's sha256 for the final dictionary" if expect_table is FINAL_BYTE_TABLE
                                                    else "the sha256 asked for")] = True
        checks["B2 offsets, lengths and bytes agree"] = True
    if dictionary is not None:
        root = Path(dictionary)
        pkg = check_package(root, expect_sha256)
        rows_p = load_rows(root / "tables/units_bytes.pkl")
        if len(rows_p) != pkg["V"]:
            raise PackageError(f"tables/units_bytes.pkl has {len(rows_p):,} rows, meta.json V is {pkg['V']:,}")
        inputs["dictionary"] = {"dictionary_version": pkg["manifest"].get("dictionary_version"),
                                "dictionary_sha256": pkg["manifest"]["dictionary_sha256"], "vocab_size": pkg["V"]}
        checks.update({"P1 dictionary_sha256 is the sha256 of the manifest body" + (", and the one asked for"
                                                                                   if expect_sha256 else ""): True,
                       "P2 every listed file has its bytes and sha256": len(pkg["manifest"]["files"]),
                       "P3 tokenizer_p1536.json is the frozen p1536": True,
                       "P4 meta.json V, NG and forced rows; inv.u32 is the identity": True,
                       "P5 units_bytes.pkl is a list of byte strings (no class or function)": True})
    if rows_t is not None and rows_p is not None:
        if rows_t != rows_p:
            k = next((k for k, (x, y) in enumerate(zip(rows_t, rows_p, strict=False)) if x != y), min(len(rows_t), len(rows_p)))
            raise PackageError(f"the byte table and units_bytes.pkl differ at row {k:,}")
        checks["B3 the byte table and the package give the same rows"] = True
    rows = rows_t if rows_t is not None else rows_p
    if pkg is not None:
        dsha, units, forced = pkg["manifest"]["dictionary_sha256"], int(pkg["meta"].get("K", UNITS)), \
            list(pkg["manifest"]["forced_placeholders"])
    elif inputs["byte_table"]["is_the_final_dictionarys"]:
        dsha, units, forced = FINAL_DICTIONARY_SHA256, UNITS, FINAL_FORCED  # #1510 publishes its sha256 for this dictionary
    elif dictionary_sha256:  # a stand-in's plain table: its dictionary and number of units given
        dsha, forced = dictionary_sha256, FINAL_FORCED
    else:
        raise PackageError("a byte table that is not the final dictionary's needs --dictionary or --dictionary-sha256, "
                           "to know which dictionary the table is for")
    layout = check_rows(rows, units, forced, pos_dim)
    checks[f"R1 every row is 1 to {pos_dim} bytes"] = True
    checks["R2 the forced rows are the placeholders' UTF-8"] = True
    repeats = repeats_of(rows)
    dup = None
    if duplicate_rows is not None:
        listed = read_duplicate_rows(Path(duplicate_rows))
        if listed != repeats:
            k = next((k for k, (x, y) in enumerate(zip(listed, repeats, strict=False)) if x != y), min(len(listed), len(repeats)))
            raise PackageError(f"{Path(duplicate_rows).name}: {len(listed):,} repeated rows listed, {len(repeats):,} in the "
                               f"rows; first difference at entry {k:,}")
        dup = {"file_sha256": sha256_file(Path(duplicate_rows)), "rows": len(listed)}
        dup["is_1510s"] = dup["file_sha256"] == FINAL_DUPLICATE_ROWS_SHA256
        checks["D1 the repeated rows are the duplicate_rows.tsv's"] = True
    frozen = compare_with_frozen(rows, frozen_path or FROZEN_TABLES_DIR / f"raw_table_P{pos_dim}.npz")
    shared = shared_rows(rows, repeats, layout["forced_ids"])
    V = len(rows)
    table = _fill(rows, V, pos_dim, "raw", byte_truncate, strict=True, tokenizer_sha256=dsha)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"raw_table_P{pos_dim}.npz"
    digest = table.save(path)
    again = ByteTable.load(path, tokenizer_sha256=dsha)  # the content hash and the binding, as a reader checks them
    if again.vocab_size != V or any(again.row(i) != rows[i] for i in range(V)):
        raise PackageError(f"{path.name}: the table read back is not the rows it was built from")
    lengths = np.bincount(table.lengths, minlength=pos_dim + 1)
    record = {
        "dictionary_sha256": dsha,
        "dictionary_sha256_is_the_final_dictionarys": dsha == FINAL_DICTIONARY_SHA256,
        "inputs": inputs,
        "vocab_size": V,
        "head_rows": -(-V // HEAD_ROW_MULTIPLE) * HEAD_ROW_MULTIPLE,
        "layout": {"p1536_rows": [0, NG - 1], "unit_rows": [NG, NG + layout["units"] - 1], "forced_rows": layout["forced_ids"],
                   "extra_rows": [layout["forced_ids"][1] + 1, V - 1] if layout["extra_rows"] else None,
                   "extra_row_count": layout["extra_rows"]},
        "checks": checks,
        "duplicate_rows_file": dup,
        "p1536_rows_against_the_frozen_table": frozen,
        "shared_rows": shared,
        "row_lengths": {str(n): int(c) for n, c in enumerate(lengths) if c},
        "table": {"file": path.name, "kind": table.kind, "pos_dim": pos_dim, "shape": list(table.bytes.shape),
                  "content_sha256": digest, "file_sha256": sha256_file(path), "bound_to": "dictionary_sha256"},
        "code_sha256": {n: sha256_file(HERE / n) for n in ("build_dictionary_table.py",)},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "dictionary_table.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--byte-table", type=Path, help="the plain byte table of #1510's export_byte_table.py (a folder)")
    ap.add_argument("--dictionary", type=Path, help="the unpacked dictionary package (MANIFEST.json, tables/), optional")
    ap.add_argument("--duplicate-rows", type=Path, help="#1510's docs/duplicate_rows.tsv, to check the repeated rows against")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-byte-table", choices=("final", "own"), default="final",
                    help="final: #1510's sha256 for the final dictionary (default); own: the folder's byte_table.sha256")
    ap.add_argument("--expect-dictionary-sha256", default=FINAL_DICTIONARY_SHA256,
                    help="the package's dictionary_sha256 (default: the final dictionary's); 'any': only consistent")
    ap.add_argument("--dictionary-sha256", help="what to bind a byte table that is not the final one to, without --dictionary")
    ap.add_argument("--units", type=int, default=UNITS, help="learned units before the forced rows, without --dictionary "
                    "(default 1,000,000, the final dictionary's)")
    ap.add_argument("--pos-dim", type=int, default=POS_DIM)
    a = ap.parse_args(argv)
    try:
        rec = build(a.out, a.dictionary, a.byte_table,
                    None if a.expect_dictionary_sha256 == "any" else a.expect_dictionary_sha256,
                    FINAL_BYTE_TABLE if a.expect_byte_table == "final" else None, a.duplicate_rows, a.dictionary_sha256,
                    a.units, a.pos_dim)
    except (PackageError, OSError, ValueError, pickle.UnpicklingError) as err:
        print(f"build_dictionary_table: {err}", file=sys.stderr)
        return 1
    f, s = rec["p1536_rows_against_the_frozen_table"], rec["shared_rows"]
    print(f"{rec['dictionary_sha256'][:12]}…: {rec['vocab_size']:,} rows (head {rec['head_rows']:,}); table "
          f"{rec['table']['content_sha256'][:12]}…; p1536 rows equal to the frozen table {f['equal']:,}, differ {f['differ']:,} "
          f"({f['differ_special']} special); repeated rows {s['repeats']:,}; EOS row shared with "
          f"{s['eos_row']['other_ids_with_the_same_row']} other ids; {rec['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
