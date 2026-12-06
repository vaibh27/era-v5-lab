#!/usr/bin/env python3
"""A stand-in dictionary package with the final dictionary's layout (#1510), for build_dictionary_table.py until the real
archive is public (T04, 6 Dec 2026). It is not the real dictionary, and its dictionary_sha256 is not #1510's.

    python teams/04-ke2/dictionary_table/make_stand_in_dictionary.py --out <folder>     (full size: 1,287,967 rows)

Rows, in #1510's order:
  0 .. 131,071       KE2's frozen p1536 table rows (results/tables/p1536-s0/raw_table_P32.npz; special tokens as their
                     text), or with --zero-specials the 356 special tokens as one zero byte (as a package would write a
                     special token whose bytes are empty);
  then --units       stand-in units: two p1536 tokens joined, at most 32 bytes, each different (default 1,000,000);
                     --shared of them are p1536 rows again (the real dictionary has such rows too, #1510's dump script);
  then 12            the forced placeholders of #1510, in order;
  then --extra       stand-in Indic rows: 2 to 10 letters of one of the nine scripts, each different (default 156,883).
Files, as #1510's package_dictionary.sh writes them: MANIFEST.json (make_dictionary_manifest.py's keys, dictionary_sha256
by the same rule as build_dictionary_table.manifest_digest), tokenizer_p1536.json (Team 3's release), spec.json,
golden/{golden_in.jsonl, golden_ids.sha256}, tables/{meta.json, inv.u32, units_bytes.pkl} and small stand-ins for the
encoder's tables (atoms.bin, left.u32, right.u32, rowpos.u32, rules.u32, uni.txt), which the builder hashes but does not read.
And, as #1510's export scripts write them next to the package: byte_table/{byte_table_lengths.u8, byte_table_bytes.bin,
byte_table_offsets.u32, byte_table.sha256} (export_byte_table.py's format) and duplicate_rows.tsv (export_tokenizer_json.py's).
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_dictionary_table as bdt  # noqa: E402

LAB = HERE.parents[2]
TOKENIZER = LAB / "teams/03-tokenizer/release/tokenizer.json"
FORCED = [f"<{n}>" for n in ("EMAIL", "PHONE", "ADDRESS", "NAME", "ID", "SECRET")]
FORCED += [" " + t for t in FORCED]
SCRIPTS = [(0x0905, 0x0939), (0x0985, 0x09B9), (0x0A05, 0x0A39), (0x0A85, 0x0AB9), (0x0B05, 0x0B39), (0x0B85, 0x0BB9),
           (0x0C05, 0x0C39), (0x0C85, 0x0CB9), (0x0D05, 0x0D39)]  # letters of the nine scripts of #1510's extra rows


def make(out, units: int = 1_000_000, extra: int = 156_883, shared: int = 25, zero_specials: bool = False,
         seed: int = 1234, rows_hook=None) -> dict:
    """Write the package to `out`; returns its MANIFEST.json. `rows_hook(rows)` may change the rows before they are
    written (the tests break a row this way)."""
    out = Path(out)
    rnd = random.Random(seed)
    frozen = bdt.ByteTable.load(bdt.FROZEN_TABLES_DIR / "raw_table_P32.npz", tokenizer_sha256=bdt.FROZEN_TOKENIZER_SHA256)
    tok = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    special = {a["id"] for a in tok["added_tokens"] if a.get("special")}
    base = [frozen.row(i) for i in range(bdt.NG)]
    plain = [b for i, b in enumerate(base) if i not in special and len(b) <= 16]
    seen = set(base)
    unit_rows = []
    while len(unit_rows) < units - shared:
        r = rnd.choice(plain) + rnd.choice(plain)
        if len(r) <= bdt.POS_DIM and r not in seen:
            seen.add(r)
            unit_rows.append(r)
    for k in rnd.sample(range(len(plain)), shared):  # rows of the dictionary that are p1536 rows again
        unit_rows.insert(rnd.randrange(len(unit_rows) + 1), plain[k])
    extra_rows = []
    while len(extra_rows) < extra:
        a, b = rnd.choice(SCRIPTS)
        r = "".join(chr(rnd.randint(a, b)) for _ in range(rnd.randint(2, 10))).encode("utf-8")
        if r not in seen:
            seen.add(r)
            extra_rows.append(r)
    if zero_specials:
        base = [b"\x00" if i in special else b for i, b in enumerate(base)]
    rows = base + unit_rows + [t.encode("utf-8") for t in FORCED] + extra_rows
    if rows_hook:
        rows_hook(rows)
    V = len(rows)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "golden").mkdir(exist_ok=True)
    with open(out / "tables/units_bytes.pkl", "wb") as f:
        pickle.dump(rows, f, protocol=4)
    bt = out / "byte_table"  # the plain byte table, in #1510's export_byte_table.py format
    bt.mkdir(exist_ok=True)
    ln = np.array([len(b) for b in rows], np.uint8)
    off = np.zeros(V + 1, "<u4")
    off[1:] = np.cumsum(ln.astype(np.uint64)).astype("<u4")
    ln.tofile(bt / "byte_table_lengths.u8")
    off.tofile(bt / "byte_table_offsets.u32")
    (bt / "byte_table_bytes.bin").write_bytes(b"".join(rows))
    with open(bt / "byte_table.sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"rows {V}\n")
        for n in bdt.TABLE_FILES:
            f.write(f"{bdt.sha256_file(bt / n)}  {n}\n")
    with open(out / "duplicate_rows.tsv", "w", encoding="utf-8", newline="\n") as f:  # export_tokenizer_json.py's format
        f.write("id\tfirst_id_with_same_bytes\n")
        for i, j in bdt.repeats_of(rows):
            f.write(f"{i}\t{j}\n")
    np.arange(V, dtype="<u4").tofile(out / "tables/inv.u32")
    meta = {"NG": bdt.NG, "maxid": V - 1, "V": V, "rounds": 300, "K": units, "cap": bdt.POS_DIM, "forced": FORCED,
            "stand_in": "T04 make_stand_in_dictionary.py, not the real dictionary"}
    (out / "tables/meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    for name, size in (("atoms.bin", 4096), ("left.u32", 1024), ("right.u32", 1024), ("rowpos.u32", 1024),
                       ("rules.u32", 1024), ("uni.txt", 256)):
        (out / "tables" / name).write_bytes(rnd.randbytes(size))
    shutil.copyfile(TOKENIZER, out / "tokenizer_p1536.json")
    (out / "spec.json").write_text(json.dumps({"cap_bytes": bdt.POS_DIM, "dictionary_version": "stand-in",
                                               "forced_placeholders": FORCED}, indent=1), encoding="utf-8", newline="\n")
    (out / "golden/golden_in.jsonl").write_text('{"text": "stand-in"}\n', encoding="utf-8", newline="\n")
    (out / "golden/golden_ids.sha256").write_text("0" * 64 + "\n", encoding="utf-8", newline="\n")
    files = ["tokenizer_p1536.json", "spec.json", "golden/golden_in.jsonl", "golden/golden_ids.sha256"]
    files += [f"tables/{n}" for n in ("atoms.bin", "left.u32", "right.u32", "rowpos.u32", "rules.u32", "inv.u32",
                                      "meta.json", "uni.txt", "units_bytes.pkl")]
    m = {"dictionary_version": f"stand-in-u{units}-x{extra}", "vocab_size": V, "eos_token_id": bdt.EOS_ID,
         "forced_placeholders": FORCED,
         "id_space": "dictionary order: 0..131071 p1536 ids unchanged, then units, then forced rows",
         "files": {rel: {"sha256": bdt.sha256_file(out / rel), "bytes": (out / rel).stat().st_size} for rel in files}}
    m["dictionary_sha256"] = bdt.manifest_digest(m)
    (out / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--units", type=int, default=1_000_000)
    ap.add_argument("--extra", type=int, default=156_883)
    ap.add_argument("--shared", type=int, default=25)
    ap.add_argument("--zero-specials", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(argv)
    m = make(a.out, a.units, a.extra, a.shared, a.zero_specials, a.seed)
    print(f"stand-in {m['dictionary_version']}: {m['vocab_size']:,} rows, dictionary_sha256 {m['dictionary_sha256'][:12]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
