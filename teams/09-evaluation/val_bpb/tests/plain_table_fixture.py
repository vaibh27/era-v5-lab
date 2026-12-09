"""A small dictionary in the final dictionary's form, for the plain byte table tests (#1510's form A, read by #1528).

p1536's 131,072 rows, then learned units, TSAI's 12 forced rows and extra rows, written by the rule of #1510's export
scripts: the plain byte table (byte_table_lengths.u8, byte_table_bytes.bin, byte_table_offsets.u32, byte_table.sha256),
duplicate_rows.tsv (rows that repeat an earlier row's bytes; four forced rows among them, as in indic3), and a
tokenizer.json with p1536's entries plus one byte-level vocab piece at its own id for every new distinct row above them,
forced rows included ("Ġ<PHONE>"), no added token (TSAI, G3 6 Dec 19:22). Everything is written under a test's tmp folder:
nothing here is committed data.
"""
import hashlib
import json
import re
from pathlib import Path

from test_val_bpb import EOS, REPO, TEXTS, TINY

import val_bpb

TOKENIZER = REPO / "teams/03-tokenizer/release/tokenizer.json"
POS = TINY["ke_max_pos"]
PLACEHOLDERS = ("<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>")
FORCED_ROWS = [p.encode() for p in PLACEHOLDERS] + [b" " + p.encode() for p in PLACEHOLDERS]
REPEATED_FORCED = (b"<EMAIL>", b"<NAME>", b" <EMAIL>", b" <NAME>")
# Learned units: words of the test texts (so the encoder uses them), the four forced strings as learned units (indic3:
# <EMAIL> is learned id 915243), and units that repeat an earlier row.
LEARNED = [b" monsoon", b" Kerala", b"<EMAIL>", b" farmers", b"<NAME>", b" <EMAIL>", b" <NAME>", b" return", b"the",
           " ನಗರ".encode(), b" monsoon", b"e"]
EXTRA = ["ಬೆಂಗಳೂರು".encode(), " ರಾಜಧಾನಿ".encode(), b" Kerala", "ಬೆಂಗಳೂರು".encode()]
TEXTS_PLAIN = {pack: list(texts) for pack, texts in TEXTS.items()}
TEXTS_PLAIN["en-dclm"].append("<EMAIL> wrote to <NAME> at <EMAIL>, id:<ID>. Reply to  <SECRET>; <email> stays.")
TEXTS_PLAIN["code-python"].append('send("<EMAIL>", to=<PHONE>, cc=(<NAME>), bcc= <NAME>)\n')
PLAIN_FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def byte_level():
    """byte -> character of the byte-level alphabet (the space byte is U+0120), as #1510's export writes it."""
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = alphabet.copy(), 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(alphabet, chars)}


def p1536_rows():
    import numpy as np

    with np.load(REPO / val_bpb.BYTE_TABLE, allow_pickle=False) as z:
        b, n = z["bytes"], z["lengths"]
        return [b[i, : int(n[i])].tobytes() for i in range(len(n))]


def dictionary_rows():
    """p1536, learned units, the 12 forced rows, extra rows; and the forced rows' ids."""
    rows = p1536_rows()
    forced_start = len(rows) + len(LEARNED)
    forced = {r: forced_start + k for k, r in enumerate(FORCED_ROWS)}
    return rows + LEARNED + FORCED_ROWS + EXTRA, forced


def export(folder: Path, rows):
    """TSAI's export rule (#1510, form A): the plain table with its byte_table.sha256 and duplicate_rows.tsv in folder,
    and a tokenizer.json beside the folder. Returns (tokenizer path, {repeated id: first id})."""
    import numpy as np

    folder.mkdir(parents=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.zeros(len(rows) + 1, dtype="<u4")
    offsets[1:] = np.cumsum(lengths.astype(np.uint64))
    files = {"byte_table_lengths.u8": lengths.tobytes(), "byte_table_bytes.bin": b"".join(rows),
             "byte_table_offsets.u32": offsets.tobytes()}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / "byte_table.sha256").write_text(
        f"rows {len(rows)}\n" + "".join(f"{sha256_bytes(d)}  {n}\n" for n, d in files.items()), encoding="utf-8",
        newline="\n")
    spec = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    base = len(spec["model"]["vocab"])
    to_char = byte_level()
    first, dups = {}, []
    for i, r in enumerate(rows):
        if r in first:
            dups.append((i, first[r]))
        else:
            first[r] = i
    tok = folder.parent / f"{folder.name}_tokenizer.json"
    (folder / "duplicate_rows.tsv").write_text(
        "id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in dups), encoding="utf-8", newline="\n")
    if len(rows) == base:  # nothing above p1536: the release file itself, byte for byte (its sha256 is p1536's)
        tok.write_bytes(TOKENIZER.read_bytes())
        return tok, dict(dups)
    for i in range(base, len(rows)):
        if first[rows[i]] != i:
            continue
        spec["model"]["vocab"]["".join(to_char[b] for b in rows[i])] = i
    tok.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    return tok, dict(dups)


def listing_sha256(folder: Path) -> str:
    """The table's name in Team 5's identity() (#1528): the sha256 of its byte_table.sha256 text."""
    return sha256_bytes((folder / "byte_table.sha256").read_bytes())


class ForcedFirst:
    """Stands in for the production encoder (TSAI's rule): the forced strings first, leftmost and longest (so " <EMAIL>"
    wins over "<EMAIL>" at a space), never merged; between them a greedy longest match over the first id of every other
    row. So the repeated forced ids are what it gives for placeholder text, as the production encoder does."""

    def __init__(self, rows, forced: dict, tokenizer_sha: str):
        self.tokenizer_sha, self.forced = tokenizer_sha, forced
        alternatives = sorted(forced, key=len, reverse=True)
        self.pattern = re.compile(b"|".join(map(re.escape, alternatives))) if alternatives else None
        reserved = set(forced.values())
        self.lookup = {}
        for i, r in enumerate(rows):
            if i not in reserved:
                self.lookup.setdefault(r, i)

    def greedy(self, raw):
        ids, i = [], 0
        while i < len(raw):
            n = next(n for n in range(min(POS, len(raw) - i), 0, -1) if raw[i:i + n] in self.lookup)
            ids.append(self.lookup[raw[i:i + n]])
            i += n
        return ids

    def encode(self, text):
        raw, ids, start = text.encode("utf-8"), [], 0
        for m in self.pattern.finditer(raw) if self.pattern else ():
            ids += self.greedy(raw[start:m.start()]) + [self.forced[m.group()]]
            start = m.end()
        return ids + self.greedy(raw[start:])


def counts_prior(root: Path, vocab: int, tok_sha: str) -> dict:
    """A unigram counts file of the vocabulary's size (Team 5's KAS reads p1536's 131,072-id file unless told)."""
    spec = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    specials = sorted(t["id"] for t in spec["added_tokens"])
    counts = {"tokenizer_sha256": tok_sha, "vocab_size": vocab, "total": [1] * vocab, "eos_id": EOS,
              "special_ids": specials,
              "summary": {"tokens": vocab, "ids_seen": vocab, "ids_zero": 0, "special_ids_seen": len(specials), "docs": 1},
              "sources": {"synthetic": {"sha256": "0" * 64, "bytes": 0, "docs": 1, "tokens": vocab}}}
    path = root / "counts.json"
    path.write_text(json.dumps(counts), encoding="utf-8", newline="\n")
    return {"path": str(path), "sha256": sha256_bytes(path.read_bytes()), "tokenizer_sha256": tok_sha}


def write_npz(path: Path, rows, tok_sha: str):
    """Team 4's format-v2 raw table of the same rows (the .npz form Team 5's Artifacts reads)."""
    import numpy as np

    b = np.zeros((len(rows), POS), dtype=np.uint8)
    n = np.array([len(r) for r in rows], dtype=np.int16)
    for i, r in enumerate(rows):
        b[i, : len(r)] = np.frombuffer(r, dtype=np.uint8)
    h = hashlib.sha256(f"ke2-table-v2|raw|{POS}|".encode())
    h.update(b.tobytes())
    h.update(n.tobytes())
    np.savez(path, bytes=b, lengths=n, pos_dim=np.int64(POS), kind=np.str_("raw"), format_version=np.int64(2),
             tokenizer_sha256=np.str_(tok_sha), table_sha256=np.str_(h.hexdigest()), n_truncated=np.int64(0),
             n_empty_rows=np.int64(0))


def write_config(path: Path, **model):
    """A run manifest.json with the test's tiny model (dry run 2's config, shrunk)."""
    path.write_text(json.dumps({"config": {"model": {**TINY, **model}}}), encoding="utf-8")
    return path
