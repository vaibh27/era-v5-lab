"""A stand-in for KE2's `supertok_enc serve` (#1510, encoder v2) in the shard scripts' tests: the same command line and replies, on a
dictionary the test builds (dictionary_stand_in.py). The real binary and tables are not public yet, and the tests must run without them.

    fake_supertok_enc.py serve unit <tokenizer_p1536.json> <tables dir> <threads> <eos id or -1> <text field> [check]

It reads <tables dir>/units_bytes.pkl (a pickle of the rows' bytes, written by the test: the real encoder reads the same file) and
<tables dir>/meta.json (V, forced, and the test's own forced_start). Encoding: NFC, the forced strings first (leftmost, the longer of "<A>" and " <A>", never merged), then
words (" w1"), each the id of the LAST row with its bytes (the real encoder writes the higher id of a repeated row, #1519), and any
word that is no row as one id per byte. The round-trip flag is 1 when the bytes of the ids are the normalized text.

FAKE_ENC (a JSON object in the environment) makes it misbehave, for the tests of the client:
  {"flag0": "text"}   round-trip flag 0 for a document that holds `text`
  {"lie": "text"}     for a document that holds `text`: its first id is another row's, flag still 1 (an encoder that lies about itself)
  {"die": N}          exit N at the first batch, before any output (N: 2, 3 or 4, as the real one)
  {"short": true}     send half of the reply and exit 0
  {"v1": true}        reply without `check`'s trailing flag (magic 0x53544b31)
  {"noeos": true}     leave the EOS off
  {"flag": 2}         a flag that is neither 0 nor 1
  {"nfc": N}          report n_bytes_nfc N bytes too many
  {"big": "text"}     for a document that holds `text`: its first id is outside the dictionary (V + 5)
  {"hang_at_end": true}  do not exit when the input ends (a worker that will not stop)
  {"exit_at_end": N}  answer every batch, then exit N instead of 0 at the end of the input
  {"noise": N}        write N bytes to stderr after every batch (a pipe nobody reads fills, and the worker stops)
"""
import json
import os
import pickle
import re
import struct
import sys
import unicodedata
from pathlib import Path

args = sys.argv[1:]
assert args[:2] == ["serve", "unit"] and len(args) in (7, 8) and args[7:] in ([], ["check"]), args
tables, threads, eos, field, check = Path(args[3]), int(args[4]), int(args[5]), args[6], len(args) == 8
rows = pickle.loads((tables / "units_bytes.pkl").read_bytes())
meta = json.loads((tables / "meta.json").read_text(encoding="utf-8"))
mode = json.loads(os.environ.get("FAKE_ENC", "{}"))
assert meta["V"] == len(rows) and threads >= 1

by_bytes = {}
for i, r in enumerate(rows):
    if i != eos:  # the text of the EOS is no EOS: the real encoder never writes a reserved id for text
        by_bytes[r] = i  # the last row with these bytes wins
forced = {s: meta["forced_start"] + k for k, s in enumerate(meta["forced"])}  # forced_start: the test's own key in meta.json
forced_re = re.compile("|".join(re.escape(s) for s in sorted(meta["forced"], key=len, reverse=True))) if meta["forced"] else None  # " <A>" before "<A>"
word_re = re.compile(r" ?[^ ]+| +")


def encode(text):
    norm = unicodedata.normalize("NFC", text)
    ids, at = [], 0
    spans = [(m.start(), m.end(), True) for m in forced_re.finditer(norm)] if forced_re else []
    for start, end, is_forced in spans + [(len(norm), len(norm), False)]:
        for m in word_re.finditer(norm[at:start]):
            piece = m.group().encode("utf-8")
            ids += [by_bytes[piece]] if piece in by_bytes else [by_bytes[bytes([b])] for b in piece]
        if is_forced:
            ids.append(forced[norm[start:end]])
        at = end
    return norm, ids


def reply(batch):
    if "die" in mode:
        sys.exit(mode["die"])
    docs = []
    for line in batch:
        text = json.loads(line)[field]  # a line that is not JSON or lacks the field raises: exit 1 (the real one exits 2)
        norm, ids = encode(text)
        ok = b"".join(rows[i] for i in ids) == norm.encode("utf-8")
        if "lie" in mode and mode["lie"] in text and ids:
            ids[0] = (ids[0] + 1) % len(rows)
        if "flag0" in mode and mode["flag0"] in text:
            ok = False
        if "big" in mode and mode["big"] in text and ids:
            ids[0] = len(rows) + 5
        if "noeos" not in mode and eos >= 0:  # -1: no EOS
            ids = ids + [eos]
        docs.append((ids, len(norm.encode("utf-8")) + mode.get("nfc", 0), len(text.encode("utf-8")), mode.get("flag", int(ok))))
    plain = "v1" in mode or not check  # without `check`: the plain reply, no flag
    out = struct.pack("<II", 0x53544B31 if plain else 0x53544B32, len(docs))
    for ids, nfc, raw, flag in docs:
        out += struct.pack("<IQQ", len(ids), nfc, raw) + (b"" if plain else struct.pack("<I", flag))
    out += b"".join(struct.pack(f"<{len(ids)}I", *ids) for ids, *_ in docs)
    if mode.get("short"):
        sys.stdout.buffer.write(out[:len(out) // 2])
        sys.stdout.buffer.flush()
        sys.exit(0)
    sys.stdout.buffer.write(out)
    sys.stdout.buffer.flush()
    sys.stderr.write(f"fake serve batch docs {len(docs)}\n" + "x" * mode.get("noise", 0))
    sys.stderr.flush()


batch = []
for line in sys.stdin.buffer:
    if line.strip():
        batch.append(line)
    else:
        if batch:
            reply(batch)
        batch = []
if mode.get("hang_at_end"):
    import time
    time.sleep(3600)
sys.exit(mode.get("exit_at_end", 0))
