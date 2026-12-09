"""A small dictionary package, byte table and encoder for the tests of dictionary.py and, later, the writer and the verifier.

The real ones are KE2's (#1510) and are not public yet. This stand-in has the same layout and rules, on any size the test asks for:
  ids 0..255             one byte each
  then n_words           " w0", " w1", ... (a word with its leading space)
  then the EOS row       "<|endoftext|>"
  then the forced rows   the given strings, in order (the real ones are <EMAIL>, ... and the same with a leading space)
  then dup_rows          rows that repeat the bytes of an earlier row (" w1", " w2", ...), as 85,488 rows of the real one do:
                         the encoder writes the LAST id of a repeated row, so a tokenizer.json cannot decode what it writes
and the encoder is fake_supertok_enc.py. Every value (sizes, EOS id, forced strings, threads, field) is the test's.
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
PACKAGE_FILES = ("tokenizer_p1536.json", "tables/atoms.bin", "tables/left.u32", "tables/right.u32", "tables/rowpos.u32", "tables/rules.u32",
                 "tables/inv.u32", "tables/meta.json", "tables/uni.txt", "tables/units_bytes.pkl")  # the files of a package (KE2's layout, #1510)
FAKE_ENCODER = HERE / "fake_supertok_enc.py"
LAUNCHER = (sys.executable,)  # the fake is a Python script: run it with this interpreter, so the tests need no executable bit
SIX = ["<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>"]
FORCED = SIX + [" " + t for t in SIX]


def executable_encoder(folder):
    """A program that runs the fake encoder, for a writer that is a process of its own (a test cannot set dictionary.LAUNCHER there).
    Where a script cannot be a program (Windows) the tests that need it are skipped."""
    path = Path(folder) / "supertok_enc"
    path.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{FAKE_ENCODER}' \"$@\"\n", encoding="utf-8")
    path.chmod(0o755)
    return path


class StandIn:
    def __init__(self, rows, eos_id, forced_start, forced, root, package, byte_table, pin, dictionary_sha256):
        self.rows, self.eos_id, self.forced_start, self.forced = rows, eos_id, forced_start, forced
        self.root, self.package, self.byte_table, self.pin, self.dictionary_sha256 = root, package, byte_table, pin, dictionary_sha256


def make_rows(n_words=20, forced=FORCED, dup_rows=3):
    rows = [bytes([i]) for i in range(256)] + [f" w{k}".encode() for k in range(n_words)]
    eos_id = len(rows)
    rows.append(b"<|endoftext|>")
    forced_start = len(rows)
    rows += [s.encode("utf-8") for s in forced]
    rows += [f" w{k + 1}".encode() for k in range(dup_rows)]  # " w1", " w2", ...: repeated rows, after everything else
    return rows, eos_id, forced_start


def manifest_of(root, files, vocab_size, eos_id, forced):
    from tokenize_stage import manifest_digest
    manifest = {"dictionary_version": "stand-in", "vocab_size": vocab_size, "eos_token_id": eos_id, "forced_placeholders": list(forced),
                "id_space": "stand-in", "sources": {}, "built_with_encoder_sha256": "e" * 64,
                "files": {rel: {"sha256": hashlib.sha256((root / rel).read_bytes()).hexdigest(), "bytes": (root / rel).stat().st_size} for rel in files}}
    manifest["dictionary_sha256"] = manifest_digest(manifest)
    return manifest


def tokenizer_json(rows, eos_id):
    """A real tokenizers file for the package's tokenizer_p1536.json: NFC, <|endoftext|> special at the EOS id, every other id a word."""
    from tokenizers import AddedToken, Tokenizer, models, normalizers
    vocab = {f"t{i}": i for i in range(len(rows))}
    del vocab[f"t{eos_id}"]
    vocab["<|endoftext|>"] = eos_id
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    tok.normalizer = normalizers.NFC()
    tok.add_special_tokens([AddedToken("<|endoftext|>", special=True)])
    return tok.to_str()


def write_package(root, rows, eos_id, forced_start, forced):
    """The package folder: every file of dictionary.PACKAGE_FILES, tables/meta.json, units_bytes.pkl and MANIFEST.json."""
    root = Path(root)
    (root / "tables").mkdir(parents=True, exist_ok=True)
    (root / "tokenizer_p1536.json").write_text(tokenizer_json(rows, eos_id), encoding="utf-8")
    for name in PACKAGE_FILES:
        if name not in ("tokenizer_p1536.json", "tables/meta.json", "tables/units_bytes.pkl"):
            (root / name).write_bytes(hashlib.sha256(name.encode()).digest() * 3)  # content the encoder here never reads
    (root / "tables" / "meta.json").write_text(json.dumps({"V": len(rows), "forced": list(forced), "forced_start": forced_start}), encoding="utf-8")
    (root / "tables" / "units_bytes.pkl").write_bytes(pickle.dumps(rows, protocol=4))
    manifest = manifest_of(root, PACKAGE_FILES, len(rows), eos_id, forced)
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def write_byte_table(folder, rows):
    """The three plain files and byte_table.sha256 (export_byte_table.py's format). Returns the pin: the sha256 of byte_table.sha256."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.zeros(len(rows) + 1, dtype="<u4")
    offsets[1:] = np.cumsum(lengths.astype(np.uint64))
    files = {"byte_table_lengths.u8": lengths.tobytes(), "byte_table_bytes.bin": b"".join(rows), "byte_table_offsets.u32": offsets.tobytes()}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    write_record(folder, len(rows), files)
    return hashlib.sha256((folder / "byte_table.sha256").read_bytes()).hexdigest()


def write_record(folder, rows, files):
    """byte_table.sha256 for the files given (the test may have changed them)."""
    lines = [f"rows {rows}"] + [f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in files.items()]
    (Path(folder) / "byte_table.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256((Path(folder) / "byte_table.sha256").read_bytes()).hexdigest()


def make(root, n_words=20, forced=FORCED, dup_rows=3):
    root = Path(root)
    rows, eos_id, forced_start = make_rows(n_words, forced, dup_rows)
    manifest = write_package(root / "package", rows, eos_id, forced_start, forced)
    pin = write_byte_table(root / "byte_table", rows)
    return StandIn(rows, eos_id, forced_start, list(forced), root, root / "package", root / "byte_table", pin, manifest["dictionary_sha256"])


def add_golden(stand_in, texts):
    """Give the package a golden/ folder (golden_in.jsonl and golden_ids.sha256, as KE2's package has) and seal the manifest again: the sha256 of the
    ids (EOS off, little-endian uint32) the fake encoder writes for the texts. The real golden ids are KE2's, from the real encoder: only they test conformance."""
    import supertok_serve
    command = [*LAUNCHER, str(FAKE_ENCODER), "serve", "unit", str(stand_in.package / "tokenizer_p1536.json"), str(stand_in.package / "tables"), "1", "-1", "text"]
    with supertok_serve.ServeWorker(command, field="text", eos_id=None, check=False) as worker:
        h = hashlib.sha256()
        for e in worker.encode_batch(texts):
            h.update(e.ids.astype("<u4").tobytes())
    (stand_in.package / "golden").mkdir(exist_ok=True)
    (stand_in.package / "golden" / "golden_in.jsonl").write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in enumerate(texts)), encoding="utf-8")
    (stand_in.package / "golden" / "golden_ids.sha256").write_text(h.hexdigest() + "\n", encoding="utf-8")
    files = (*PACKAGE_FILES, "golden/golden_in.jsonl", "golden/golden_ids.sha256")
    manifest = manifest_of(stand_in.package, files, len(stand_in.rows), stand_in.eos_id, stand_in.forced)
    (stand_in.package / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    stand_in.dictionary_sha256 = manifest["dictionary_sha256"]
    return h.hexdigest()
