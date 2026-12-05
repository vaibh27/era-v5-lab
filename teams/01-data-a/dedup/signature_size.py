r"""Bytes per document of each kind of signature file, over a signature root (part_signature.py's files).

Reads only the parts' .json records and the file sizes, never the files' contents. It is the measurement behind the scale
plan's size table (r2_scale_plan.md, section 1): run it on any signature root, for example the full sample's on Linux.

    python3 -B teams/01-data-a/dedup/signature_size.py <signature root>

Each part has one file of each kind. A .npy file is a 128-byte header and the array, so the has-url file of a part of n
documents is n + 128 bytes (format part_signature/3, #1390).
"""
import sys
sys.dont_write_bytecode = True

import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from part_signature import SUFFIXES  # noqa: E402

KINDS = SUFFIXES + (".json",)


def sizes(root):
    """{"parts", "documents", "formats", "bytes": {kind: bytes}, "total"} over every part record under root."""
    by_kind, formats, parts, documents = Counter(), Counter(), 0, 0
    for rec_path in sorted(Path(root).rglob("*.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if "documents" not in rec or "format" not in rec:
            continue  # not a part record
        parts, documents = parts + 1, documents + rec["documents"]
        formats[rec["format"]] += 1
        stem = str(rec_path)[:-len(".json")]
        for kind in KINDS:
            f = Path(stem + kind)
            by_kind[kind] += f.stat().st_size if f.exists() else 0
    return {"parts": parts, "documents": documents, "formats": dict(formats),
            "bytes": {k: by_kind[k] for k in KINDS}, "total": sum(by_kind.values())}


def report(s):
    n = s["documents"] or 1
    lines = [f"parts {s['parts']}  documents {s['documents']}  formats {s['formats']}"]
    for kind in KINDS:
        b = s["bytes"][kind]
        lines.append(f"{kind:10s} {b:>14,d} B  {b / n:9.1f} B/doc  {100 * b / (s['total'] or 1):5.1f}%")
    lines.append(f"{'total':10s} {s['total']:>14,d} B  {s['total'] / n:9.1f} B/doc")
    url = s["bytes"][".url.npy"]
    lines.append(f"has-url files: documents + 128 x parts = {s['documents']} + 128 x {s['parts']} = "
                 f"{s['documents'] + 128 * s['parts']} (measured {url})")
    lines.append(f"without them (the format-2 files): {(s['total'] - url) / n:.1f} B/doc; "
                 f"they add {url / n:.2f} B/doc ({100 * url / ((s['total'] - url) or 1):.2f}%)")
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__.strip().split("\n\n")[1].strip(), file=sys.stderr)
        return 2
    print(report(sizes(argv[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
