"""Read-only, for the Data B review of #1463: where each U+200B sits, by the characters on either side, in sample v0's Indic
packs and in range samples of the new IndicCorpV2 packs (pa, ne, as, mai, gom, doi, brx).

Each U+200B gets exactly one context, the first that applies:
  run          next to another U+200B
  doc_start    first character of the document
  doc_end      last character of the document
  space_left   whitespace or a space separator (\\s, \\p{Z}) on its left
  space_right  the same on its right
  same_script  between two characters of the same Indic script block (Devanagari ... Malayalam); after_virama counts
               the ones of these whose left character is a virama
  other        the rest (Latin letters, digits, punctuation, mixed scripts)
Every U+200B after a virama is listed by document id (or file, range and line) and character offset. Counts and positions
only; no document text is printed or written. Downloads are kept in memory and capped.

The IndicCorpV2 ranges are read through range_read.py: each file's size must equal the source list's bytes, and a short
range is asked again. A window inside a line longer than itself is read on until it holds a whole line (listed in meta).
A range still short, a window with no whole line in 16 MiB, or a line that is not UTF-8 stops the run with the file and
the byte offset. Then the script prints FAILED, writes no result and exits 1.

  python3 -I -B zwsp_contexts.py <sample v0 dir> <out.json>
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script's folder off the path
import range_read as rr  # noqa: E402

ZW = "​"
CATS = ["run", "doc_start", "doc_end", "space_left", "space_right", "same_script", "other"]
SPACE = r"^[\s\p{Z}]$"
VIRAMA = r"^[\x{094D}\x{09CD}\x{0A4D}\x{0ACD}\x{0B4D}\x{0BCD}\x{0C4D}\x{0CCD}\x{0D4D}]$"
BLOCKS = [0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00]  # Devanagari ... Malayalam
HUB, REV = "ai4bharat/IndicCorpV2", "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f"  # as in source_list_v1_files.csv
INDICCORP = {  # pack: path; the bytes come from teams/02-data-b/supply/source_list_v1_files.csv
    "ind-pa-indiccorp": "data/pa.txt",
    "ind-ne-indiccorp": "data/ne.txt",
    "ind-as-indiccorp": "data/as.txt",
    "ind-mai-indiccorp": "data/mai.txt",
    "ind-gom-indiccorp": "data/gom.txt",
    "ind-doi-indiccorp": "data/dg.txt",
    "ind-brx-indiccorp": "data/bd.txt",
}
RANGES, RANGE_BYTES, CAP = 8, 2**20, 64 * 2**20


def match(arr, pattern):
    return pc.match_substring_regex(arr, pattern).to_numpy(zero_copy_only=False)


def block_of(chars):
    out = np.zeros(len(chars), dtype=np.int8)
    for i, lo in enumerate(BLOCKS, 1):
        out[match(chars, f"^[\\x{{{lo:04X}}}-\\x{{{lo + 0x7F:04X}}}]$")] = i
    return out


def contexts(texts):
    """Context counts for every U+200B in texts, plus (row, offset) of each one after a virama."""
    total = int(pc.sum(pc.count_substring(texts, ZW)).as_py() or 0)
    counts = dict.fromkeys(["zwsp", "docs", *CATS, "after_virama", "after_virama_any_context"], 0)
    if not total:
        return counts, np.empty(0, np.int64), np.empty(0, np.int64)
    rows = np.flatnonzero(pc.match_substring(texts, ZW).to_numpy(zero_copy_only=False))
    segs = pc.split_pattern(texts.take(pa.array(rows)), ZW)  # n U+200B in a document give n + 1 segments
    flat = pc.list_flatten(segs)
    parent = pc.list_parent_indices(segs).to_numpy()
    offs = segs.offsets.to_numpy()
    seg_len = pc.utf8_length(flat).to_numpy()
    first, last = pc.utf8_slice_codeunits(flat, 0, 1), pc.utf8_slice_codeunits(flat, -1)
    left = np.flatnonzero(parent[:-1] == parent[1:])  # the segment before each U+200B
    right, p = left + 1, parent[left]
    l_empty, r_empty = seg_len[left] == 0, seg_len[right] == 0
    at_start, at_end = left == offs[p], right == offs[p + 1] - 1
    bl, br = block_of(last)[left], block_of(first)[right]
    rules = [
        (l_empty & ~at_start) | (r_empty & ~at_end),
        l_empty & at_start,
        r_empty & at_end,
        match(last, SPACE)[left],
        match(first, SPACE)[right],
        (bl > 0) & (bl == br),
    ]
    cat, done = np.full(len(left), len(CATS) - 1, np.int8), np.zeros(len(left), bool)
    for i, rule in enumerate(rules):  # the first context that applies wins
        cat[rule & ~done] = i
        done |= rule
    virama = match(last, VIRAMA)[left]
    after_virama = (cat == CATS.index("same_script")) & virama
    assert len(left) == total, (len(left), total)
    counts.update({c: int((cat == i).sum()) for i, c in enumerate(CATS)})
    counts.update(zwsp=total, docs=len(rows), after_virama=int(after_virama.sum()),
                  after_virama_any_context=int(virama.sum()))
    cum = np.concatenate([[0], np.cumsum(seg_len + 1)])
    offset = cum[left + 1] - 1 - cum[offs[p]]  # character offset of the U+200B in its document
    return counts, rows[p[after_virama]], offset[after_virama]


def add(total, part):
    for k, v in part.items():
        total[k] = total.get(k, 0) + v


def sample_v0(root, found):
    out = {}
    for pack in sorted(d for d in os.listdir(root) if d.startswith("ind-")):
        acc = {}
        for f in sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet"))):
            for b in pq.ParquetFile(f).iter_batches(columns=["doc_id", "text"], batch_size=50_000):
                counts, rows, offset = contexts(b.column(1))
                add(acc, counts)
                for doc_id, o in zip(b.column(0).take(pa.array(rows)).to_pylist(), offset.tolist()):
                    found.append({"pack": pack, "split_folder": f.split(os.sep)[-2], "doc_id": doc_id, "offset": o})
        out[pack] = acc
    return out


def indiccorp(found, ranges):
    out = {}
    for pack, path in INDICCORP.items():
        f = rr.HubFile(HUB, REV, path)
        size = f.size
        spans = [(0, size - 1)] if size <= RANGES * RANGE_BYTES else \
            [(k * (size // RANGES), k * (size // RANGES) + RANGE_BYTES - 1) for k in range(RANGES)]
        acc = {"bytes_read": 0}
        for k, (start, end) in enumerate(spans):
            lines, raw = rr.window(ranges, f, start, end - start + 1)  # whole lines only; blank lines separate documents
            acc["bytes_read"] += len(raw)
            counts, rows, offset = contexts(lines)
            add(acc, counts)
            acc["lines"] = acc.get("lines", 0) + len(lines)
            for r, o in zip(rows.tolist(), offset.tolist()):
                found.append({"pack": pack, "file": f"{path}@{REV[:8]}", "range": [start, start + len(raw) - 1], "line": r,
                              "offset": o})
        out[pack] = acc
    return out


def main(argv=None, ranges=None):
    argv = sys.argv[1:] if argv is None else argv
    ranges = ranges or rr.Ranges(CAP)
    t0, found = time.monotonic(), []
    try:
        result = {"sample_v0": sample_v0(argv[0], found), "indiccorp_samples": indiccorp(found, ranges),
                  "after_virama": found}
    except rr.ReadError as e:
        print(f"FAILED {e}", file=sys.stderr)
        return 1
    result["meta"] = {"contexts_in_order": CATS, "bytes_downloaded": ranges.fetched, "range_requests": ranges.requests,
                      "range_retries": ranges.retries, "windows_read_on": ranges.read_on,
                      "seconds": round(time.monotonic() - t0, 1)}
    with open(argv[1], "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    for part in ("sample_v0", "indiccorp_samples"):
        for pack, c in result[part].items():
            if c.get("zwsp"):
                print(part, pack, json.dumps({k: c[k] for k in ["zwsp", "docs", *CATS, "after_virama"]}), flush=True)
    print(json.dumps({"after_virama_listed": len(found), **result["meta"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
