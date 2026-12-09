"""Derive duplicate_rows.tsv and a tokenizer.json for the final plain byte table, by #1510 form A (the rule of plain_table_fixture.export)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "gpu_native/teams/05-architecture/harness"))
from week2.artifacts import read_plain_byte_table  # noqa: E402

W = Path.home() / "gpu_work"
T = Path.home() / "e2e/work/out/bt"
t0 = time.time()
lengths, data, offsets = read_plain_byte_table(T)
n = len(lengths)
print("rows", n, "max len", int(lengths.max()), flush=True)
raw = bytes(data)
rows = [raw[int(offsets[i]):int(offsets[i + 1])] for i in range(n)]
alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
chars = alphabet.copy()
extra = 0
for b in range(256):
    if b not in alphabet:
        alphabet.append(b)
        chars.append(256 + extra)
        extra += 1
to_char = {b: chr(c) for b, c in zip(alphabet, chars)}
spec = json.loads((Path.home() / "gpu_native/teams/03-tokenizer/release/tokenizer.json").read_text(encoding="utf-8"))
base = len(spec["model"]["vocab"])
first, dups = {}, []
for i, r in enumerate(rows):
    if r in first:
        dups.append((i, first[r]))
    else:
        first[r] = i
(W / "duplicate_rows.tsv").write_text("id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in dups), encoding="utf-8", newline="\n")
for i in range(base, n):
    if first[rows[i]] != i:
        continue
    spec["model"]["vocab"]["".join(to_char[b] for b in rows[i])] = i
(W / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
print("base", base, "duplicates", len(dups), "vocab", len(spec["model"]["vocab"]), "secs", round(time.time() - t0, 1))
