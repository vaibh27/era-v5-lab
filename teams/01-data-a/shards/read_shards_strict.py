"""Strict shard reader: reads every shard of a folder with numpy (no pipeline code) and exits nonzero on any broken invariant.

  python3 read_shards_strict.py <folder> [--dictionary-sha256 HEX] [--vocab 1287967] [--eos 130822]

A folder with no shard is an error. Per shard (<name>.bin with <name>.idx.npy and <name>.json): magic 20261025, version 2, header token count equal to the
file length, dictionary sha256 in header slots 3 to 10 equal to the pin and to the manifest, every id below the dictionary size (V, not the padded width: ids
V to V+96 exist only as padding of the head), one EOS per document, last token EOS, idx has documents + 1 offsets that start at 0, end at the token count and
rise, payload and index sha256 equal to the manifest. Prints one JSON line per shard and a summary; the exit code is 0 only when every shard passes.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

DICT = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
MAGIC, VERSION, HEADER_INTS = 20261025, 2, 256


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def check_shard(bin_path, dictionary, vocab, eos):
    problems = []
    base = bin_path[: -len(".bin")]
    size = os.path.getsize(bin_path)
    if size < 4 * HEADER_INTS:
        return [f"file shorter than the {4 * HEADER_INTS}-byte header"], {}
    h = np.fromfile(bin_path, dtype="<i4", count=HEADER_INTS)
    magic, version, n = int(h[0]), int(h[1]), int(h[2])
    if magic != MAGIC:
        problems.append(f"magic {magic}, expected {MAGIC}")
    if version != VERSION:
        problems.append(f"version {version}, expected {VERSION}")
    if size != 4 * HEADER_INTS + 4 * n:
        problems.append(f"file length {size} does not match header token count {n}")
        n = max(0, (size - 4 * HEADER_INTS) // 4)
    slot = h[3:11].astype("<i4").tobytes().hex()
    if slot != dictionary:
        problems.append(f"header dictionary sha256 {slot[:12]}, expected {dictionary[:12]}")
    tok = np.memmap(bin_path, dtype="<u4", mode="r", offset=4 * HEADER_INTS, shape=(n,)) if n else np.zeros(0, dtype="<u4")
    mx = int(tok.max()) if n else -1
    if n == 0:
        problems.append("no tokens")
    if mx >= vocab:
        problems.append(f"token id {mx} is not below the dictionary size {vocab}")
    docs = int((tok == eos).sum()) if n else 0
    if n and int(tok[-1]) != eos:
        problems.append("last token is not EOS")
    idx_path = base + ".idx.npy"
    idx_sha = None
    if not os.path.isfile(idx_path):
        problems.append("no .idx.npy")
    else:
        idx = np.load(idx_path, allow_pickle=False)
        idx_sha = sha256(idx_path)
        if idx.ndim != 1 or idx.dtype != np.dtype("<i8"):         # V2-LD-005: signed int64, one-dimensional (no unsigned wrap, no float offsets)
            problems.append(f"idx must be a 1-D signed int64 array, got {idx.dtype} with shape {idx.shape}")
        elif len(idx) != docs + 1:
            problems.append(f"idx has {len(idx)} offsets for {docs} EOS tokens (need docs + 1)")
        elif len(idx) and (int(idx[0]) != 0 or int(idx[-1]) != n or not bool((np.diff(idx) > 0).all())):
            problems.append("idx offsets do not start at 0, end at the token count and rise")
        elif n and not bool((np.asarray(tok[idx[1:] - 1]) == eos).all()):
            # every document ends exactly at its EOS, and with one EOS per document there is none inside a document
            problems.append("a document boundary in idx does not end on EOS (misaligned index or an EOS inside a document)")
    man = base + ".json"
    if not os.path.isfile(man):
        problems.append("no manifest json")
    else:
        m = json.load(open(man))
        if m.get("dictionary_sha256") != dictionary:
            problems.append("manifest dictionary_sha256 differs from the pin")
        if m.get("payload_sha256") != sha256(bin_path):
            problems.append("payload sha256 differs from the manifest")
        if idx_sha is not None and m.get("index_sha256") != idx_sha:
            problems.append("index sha256 differs from the manifest")
        if m.get("token_count") != n:
            problems.append("manifest token_count differs from the file")
    return problems, {"shard": os.path.basename(bin_path), "tokens": n, "docs": docs, "max_id": mx}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--dictionary-sha256", default=DICT)
    ap.add_argument("--vocab", type=int, default=1287967)
    ap.add_argument("--eos", type=int, default=130822)
    a = ap.parse_args(argv)
    bins = sorted(glob.glob(os.path.join(a.folder, "**", "*.bin"), recursive=True))
    if not bins:
        print(json.dumps({"ok": False, "problem": f"no .bin shard under {a.folder}"}))
        return 1
    bad = 0
    total = 0
    for b in bins:
        problems, info = check_shard(b, a.dictionary_sha256, a.vocab, a.eos)
        total += info.get("tokens", 0)
        bad += bool(problems)
        print(json.dumps({**info, "ok": not problems, "problems": problems}))
    print(json.dumps({"ok": not bad, "shards": len(bins), "failed": bad, "tokens": total}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
