"""Read-only count of the characters #1444 found p1536 writes as raw bytes, over tokenizer sample v0.

Per pack: documents, and for each pattern the documents that contain it and its number of matches. Batched pyarrow
compute (RE2) over the text column; no Python loop over rows; no document text is printed or written.

  python3 -I -B count_raw_byte_chars.py <sample v0 dir> <out.json>
"""
import glob
import json
import os
import sys
import time

import pyarrow.compute as pc
import pyarrow.parquet as pq

PATTERNS = {
    "zwsp": r"\x{200B}",                              # zero-width space
    "zwsp_between_letters": r"[\pL\pM]\x{200B}[\pL\pM]",  # deleting it would join two letters
    "zwsp_next_to_space": r"\s\x{200B}|\x{200B}\s",
    "zwsp_edge": r"^\x{200B}|\x{200B}$",
    "nnbsp": r"\x{202F}",                             # narrow no-break space
    "c1": r"[\x{80}-\x{9F}]",                         # C1 controls
    "c1_cp1252_punct": r"[\x{91}-\x{97}]",            # cp1252 ‘ ’ “ ” • – — read as Latin-1
    "bom_zwnbsp": r"\x{FEFF}",
    "soft_hyphen": r"\x{00AD}",
    "word_joiner": r"\x{2060}",
    "zwnj": r"\x{200C}",                              # joiners: counted for reference, never to be touched
    "zwj": r"\x{200D}",
}


def count_file(path, totals):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=["text"], batch_size=50_000):
        text = batch.column(0)
        totals["docs"] += len(text)
        for name, pat in PATTERNS.items():
            n = pc.count_substring_regex(text, pat)
            totals[name] += int(pc.sum(n).as_py() or 0)
            totals[name + "_docs"] += int(pc.sum(pc.greater(n, 0)).as_py() or 0)


def main(root, out):
    t0 = time.monotonic()
    result = {}
    for pack in sorted(os.listdir(root)):
        files = sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet")))
        if not files:
            continue
        totals = {"docs": 0, "files": len(files)}
        for name in PATTERNS:
            totals[name] = 0
            totals[name + "_docs"] = 0
        for f in files:
            count_file(f, totals)
        result[pack] = totals
        print(f"{pack}: {totals['docs']} docs, zwsp {totals['zwsp']}, nnbsp {totals['nnbsp']}, c1 {totals['c1']}", flush=True)
    meta = {"patterns": PATTERNS, "seconds": round(time.monotonic() - t0, 1), "packs": len(result),
            "docs": sum(v["docs"] for v in result.values())}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "packs": result}, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
