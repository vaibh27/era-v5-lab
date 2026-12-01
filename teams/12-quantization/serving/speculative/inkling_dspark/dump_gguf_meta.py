#!/usr/bin/env python3
"""Dump GGUF metadata (scalars and short arrays) as JSON using the gguf-py of a llama.cpp checkout. Long arrays (the
vocabulary, merges) are replaced by their length. --filter keeps only the keys that match a regular expression.
    python dump_gguf_meta.py <gguf> --llama <llama.cpp checkout> [--filter REGEX] [--out FILE]"""
import argparse, json, os, re, sys
ap = argparse.ArgumentParser(); ap.add_argument("gguf"); ap.add_argument("--llama", required=True, help="llama.cpp checkout (its gguf-py is used)")
ap.add_argument("--filter", default=None, help="regular expression; keep matching keys only"); ap.add_argument("--out", default=None)
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.llama, "gguf-py"))
from gguf import GGUFReader
r = GGUFReader(a.gguf); out = {}
for k, f in r.fields.items():
    if a.filter and not re.search(a.filter, k): continue
    try:
        v = f.contents() if hasattr(f, "contents") else None
        if isinstance(v, (list, tuple)) and len(v) > 32: v = f"<array len {len(v)}>"
        out[k] = v
    except Exception as e: out[k] = f"<unreadable {e!r}>"
out["_n_tensors"] = len(r.tensors)
s = json.dumps(out, indent=1, default=str)
if a.out: open(a.out, "w").write(s)
print(s)
