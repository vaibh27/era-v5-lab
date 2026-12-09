"""The tokenize stage of the stream pipeline for the top-1M dictionary (KE2, 4 Dec 2026).

One long-lived `supertok_enc serve` process per worker: the tables (1.25 GB RSS) are loaded once and shared by all its threads; documents go in as JSON lines in memory, ids come back as
uint32 arrays with the EOS already appended. No parquet round trip, no temp files. The dictionary is pinned by one sha256 (MANIFEST.json, written by make_dictionary_manifest.py): every
file is hashed at start-up and a worker that sees a different dictionary refuses to run.

    d = Dictionary("/path/to/dict_v5p_top1m")             # verifies every file against MANIFEST.json (about 3 s)
    with UnitTokenizer(d, threads=16) as tk:
        for doc in tk.encode_batch(texts):                # doc.ids (uint32, ends with EOS), doc.n_bytes_nfc, doc.n_bytes_raw
            ...
        ok = tk.roundtrip_ok(doc.ids[:-1], text)           # the rows' bytes equal the NFC text (replaces tokenizers.decode)

Id space (Option B, decided 4 Dec): id = row in dictionary order; 0..131,071 are the frozen p1536 ids (EOS 130,822 and all 356 specials keep their ids), 131,072..1,131,071 the top-1M units,
1,131,072..1,131,083 the 12 forced placeholders. The encoder never emits a special id from text (a literal "<|endoftext|>" in a document is ordinary pieces); the EOS comes from here.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supertok_serve import ServeWorker  # noqa: E402  (the one serve worker)

EOS_ID = 130_822


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def manifest_digest(m: dict) -> str:
    """The dictionary sha: sha256 of the canonical JSON of the manifest without its own `dictionary_sha256` field."""
    body = {k: v for k, v in m.items() if k not in ("dictionary_sha256", "built_with_encoder_sha256")}   # the encoder build is information, not part of the dictionary
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_plain_byte_table(d) -> list:
    """The bytes of every row id from the plain byte table in folder d: byte_table_lengths.u8, byte_table_bytes.bin, byte_table_offsets.u32 and byte_table.sha256 (one `sha256  name` line per file after a `rows N` line).
    Every file is hashed against that list before it is used; a mismatch is a DictionaryError. numpy only, no pickle."""
    d = Path(d); want = {}
    lines = (d / "byte_table.sha256").read_text().splitlines()
    for ln in lines[1:]:
        h, name = ln.split()
        want[name] = h
    for name in ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32"):
        if want.get(name) != sha256_file(d / name):
            raise DictionaryError(f"{d / name}: sha256 differs from byte_table.sha256")
    ln = np.fromfile(d / "byte_table_lengths.u8", np.uint8); off = np.fromfile(d / "byte_table_offsets.u32", "<u4"); data = (d / "byte_table_bytes.bin").read_bytes()
    if len(off) != len(ln) + 1 or int(off[-1]) != len(data):
        raise DictionaryError(f"{d}: the byte table files do not fit each other")
    return [data[off[i]:off[i + 1]] for i in range(len(ln))]


class DictionaryError(RuntimeError):
    pass


class Dictionary:
    """A dictionary directory: MANIFEST.json, tokenizer_p1536.json, tables/ (the encoder tables incl. inv.u32 and units_bytes.pkl). verify=True hashes every file."""

    def __init__(self, root, verify: bool = True, expect_sha: str | None = None, byte_table_dir=None):
        self.root = Path(root)
        self.byte_table_dir = Path(byte_table_dir) if byte_table_dir else None
        mp = self.root / "MANIFEST.json"
        if not mp.is_file():
            raise DictionaryError(f"{mp}: no MANIFEST.json")
        self.manifest = json.loads(mp.read_text())
        self.sha = self.manifest.get("dictionary_sha256")
        if self.sha != manifest_digest(self.manifest):
            raise DictionaryError(f"{mp}: dictionary_sha256 does not match the manifest content")
        if expect_sha and self.sha != expect_sha:
            raise DictionaryError(f"dictionary sha256 {self.sha}, expected {expect_sha}")
        self.version = self.manifest["dictionary_version"]
        self.vocab_size = int(self.manifest["vocab_size"])
        self.eos_id = int(self.manifest["eos_token_id"])
        if verify:
            for rel, info in self.manifest["files"].items():
                p = self.root / rel
                if not p.is_file() or p.stat().st_size != info["bytes"] or sha256_file(p) != info["sha256"]:
                    raise DictionaryError(f"{p}: missing or differs from MANIFEST.json (size or sha256)")
        self.tokenizer_path = self.root / "tokenizer_p1536.json"
        self.tables = self.root / "tables"
        self._rows = None

    @property
    def rows(self) -> list:
        """bytes of every row (id -> bytes), dictionary order. Loaded from the sha-verified units_bytes.pkl (a pickle: only ever load it after the manifest check)."""
        if self._rows is None and self.byte_table_dir is not None:   # the plain byte table (lengths u8 + bytes + offsets u32, package/export_byte_table.py): no pickle; its sha256 are checked against byte_table.sha256 in the same folder
            self._rows = load_plain_byte_table(self.byte_table_dir)
        if self._rows is None:
            with open(self.tables / "units_bytes.pkl", "rb") as f:
                self._rows = pickle.load(f)
            if len(self._rows) != self.vocab_size:
                raise DictionaryError(f"units_bytes.pkl has {len(self._rows)} rows, vocab_size is {self.vocab_size}")
        return self._rows


@dataclass
class Doc:
    ids: np.ndarray      # uint32, ends with the EOS (eos_id) when the tokenizer was started with eos=True
    n_bytes_nfc: int     # UTF-8 bytes of the normalised text the ids stand for (bits per byte uses this)
    n_bytes_raw: int     # UTF-8 bytes of the input text
    rt_ok: bool | None = None   # encoder v2 (rt_check): the rows' bytes of ids[:-1] equal the normalised text; None when the encoder did not check


class EncoderError(RuntimeError):
    """The encoder process could not be started, stopped or understood (the shared worker's error, a RuntimeError as before)."""


STOP_TIMEOUT = 60   # seconds to wait for the encoder to stop at close(); one more value that should be the caller's (G1 review of #1540)


class UnitTokenizer:
    """KE2's tokenize stage on the shared serve worker (supertok_serve.ServeWorker): one subprocess and protocol implementation for every caller.
    What this class adds is the dictionary's: the command from the dictionary, the golden-ID conformance test, Doc, decode and roundtrip_ok."""

    def __init__(self, dictionary: Dictionary, threads: int = 8, binary: str | os.PathLike | None = None, eos: bool = True, log_path: str | None = None,
                 max_batch_bytes: int = 64 << 20, selfcheck: bool = True, rt_check: bool = False, max_doc_bytes: int | None = None):
        self.d = dictionary
        self.rt_check = rt_check   # encoder v2: the Rust process checks the decode round trip itself (needs the v2 binary); roundtrip_ok(..., doc=) then uses its answer
        self.binary = str(binary or os.environ.get("SUPERTOK_ENC") or "supertok_enc")
        self.threads, self.eos, self.max_batch_bytes = threads, eos, max_batch_bytes
        log = log_path or os.path.join(tempfile.gettempdir(), f"supertok_serve_{os.getpid()}.log")
        command = [self.binary, "serve", "unit", str(dictionary.tokenizer_path), str(dictionary.tables), str(threads), str(dictionary.eos_id if eos else -1), "text"]
        self._w = ServeWorker(command + (["check"] if rt_check else []), field="text", eos_id=dictionary.eos_id if eos else None, check=rt_check,
                              error=EncoderError, vocab_size=dictionary.vocab_size, max_batch_bytes=max_batch_bytes, max_doc_bytes=max_doc_bytes, log_path=log)
        self.p, self._log = self._w.proc, self._w._err
        if selfcheck:
            self.selfcheck()

    def selfcheck(self):
        """The encoder conformance test: the ids of golden/golden_in.jsonl (EOS stripped) must hash to golden/golden_ids.sha256. A different encoder build, or tables it cannot read right, stops here."""
        g = self.d.root / "golden"
        if not (g / "golden_ids.sha256").is_file():
            return
        want = (g / "golden_ids.sha256").read_text().split()[0]
        texts = [json.loads(line)["text"] for line in open(g / "golden_in.jsonl", encoding="utf-8") if line.strip()]
        h = hashlib.sha256()
        for dc in self.encode_batch(texts):
            h.update((dc.ids[:-1] if self.eos else dc.ids).astype("<u4").tobytes())
        if h.hexdigest() != want:
            self.close()
            raise DictionaryError(f"{self.binary}: the golden ids hash to {h.hexdigest()[:16]}…, MANIFEST says {want[:16]}…: not a conformant encoder for this dictionary")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:   # an error is already on its way: stop the encoder, do not hide it with another
            self._w.abort()

    def close(self):
        self._w.close(timeout=STOP_TIMEOUT)

    def encode_batch(self, texts: list[str]) -> list[Doc]:
        """Documents in, Docs out, same order. Large inputs are cut into batches of at most max_batch_bytes of text (a document is never split)."""
        return [Doc(e.ids, e.n_bytes_nfc, e.n_bytes_raw, e.round_trip) for e in self._w.encode_batch(texts)]

    # --- the checks tokenizers.decode used to give ---------------------------------------------------------------
    def decode(self, ids) -> bytes:
        rows = self.d.rows
        return b"".join(rows[int(i)] for i in ids)

    def roundtrip_ok(self, ids, text: str, doc: "Doc | None" = None) -> bool:
        """The rows' bytes equal the normalised text (NFC; the encoder also folds chillu, the same normalizer as the p1536 tokenizer.json). Needs `normalize` from the p1536 tokenizer."""
        if doc is not None and doc.rt_ok is not None:   # encoder v2 already compared the rows' bytes with the normalised text, in Rust
            return doc.rt_ok
        return self.decode(ids) == normalize_p1536(self.d, text).encode("utf-8")


_NORM = {}


def normalize_p1536(d: Dictionary, text: str) -> str:
    """The p1536 tokenizer.json normalizer (needs the `tokenizers` package; the same one the Rust encoder reproduces)."""
    n = _NORM.get(d.sha)
    if n is None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(d.tokenizer_path))
        n = tok.normalizer.normalize_str if tok.normalizer is not None else (lambda t: t)
        _NORM[d.sha] = n
    return n(text)
