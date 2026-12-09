"""Read-only Nepali sample for #1463: U+202F, U+200B and C1 controls in ind-ne-fw2 (two row groups of the Hub Parquet, read
by HTTP range) and ind-ne-indiccorp (eight 1 MiB ranges of IndicCorpV2's ne.txt, cut to whole lines), and how each writes
the danda after a word (with U+202F, a space, a no-break space or nothing). Nothing is saved but the counts; no document
text is printed or written.

The ranges are read through range_read.py: each file's size must equal the source list's bytes, and a short range is
asked again. A window inside a line longer than itself is read on until it holds a whole line (listed in the output).
A range still short, a window with no whole line in 16 MiB, or text that is not UTF-8 stops the run with the file and
the byte offset (or row group). Then the script prints FAILED, writes no result and exits 1.

  python3 -I -B nepali_sample.py <out.json>
"""
import io
import json
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script's folder off the path
import range_read as rr  # noqa: E402

FW2 = ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/npi_Deva/train/000_00000.parquet")
IC = ("ai4bharat/IndicCorpV2", "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f", "data/ne.txt")
RANGES, RANGE_BYTES = 8, 2**20
CAP = 150 * 2**20  # stop before downloading more than this
PATTERNS = {
    "nnbsp": r"\x{202F}",
    "nnbsp_between_letters": r"[\pL\pM]\x{202F}[\pL\pM]",
    "nnbsp_between_digits": r"[\pN]\x{202F}[\pN]",
    "nnbsp_before_punct": r"\x{202F}[\pP]",
    "zwsp": r"\x{200B}",
    "c1": r"[\x{80}-\x{9F}]",
    "zwnj": r"\x{200C}",
    "zwj": r"\x{200D}",
    # how the pack writes the danda after a word: letter + (U+202F | space | no-break space | nothing) + danda
    "danda_after_letter_nnbsp": r"[\pL\pM]\x{202F}\x{0964}",
    "danda_after_letter_space": r"[\pL\pM] \x{0964}",
    "danda_after_letter_nbsp": r"[\pL\pM]\x{00A0}\x{0964}",
    "danda_after_letter_none": r"[\pL\pM]\x{0964}",
}


def counts(arr):
    out = {"docs": len(arr)}
    for k, p in PATTERNS.items():
        n = pc.count_substring_regex(arr, p)
        out[k] = int(pc.sum(n).as_py() or 0)
        out[k + "_docs"] = int(pc.sum(pc.greater(n, 0)).as_py() or 0)
    return out


def fw2(ranges):
    f = rr.HubFile(*FW2)
    pf = pq.ParquetFile(io.BufferedReader(rr.HTTPFile(f, ranges), buffer_size=4 * 2**20))
    n = pf.metadata.num_row_groups
    groups = sorted({0, n // 2})
    texts = pa.concat_arrays([rr.valid_utf8(f, f"row group {g}", pf.read_row_group(g, columns=["text"]).column(0)
                                            .combine_chunks()) for g in groups])
    return {"row_groups_read": groups, "row_groups_in_file": n, "rows_in_file": pf.metadata.num_rows, **counts(texts)}


def indiccorp(ranges):
    f = rr.HubFile(*IC)
    step = f.size // RANGES
    lines = pa.concat_arrays([rr.window(ranges, f, k * step, RANGE_BYTES)[0] for k in range(RANGES)])
    return {"ranges": RANGES, "range_bytes": RANGE_BYTES, **counts(lines)}


def main(argv=None, ranges=None):
    argv = sys.argv[1:] if argv is None else argv
    ranges = ranges or rr.Ranges(CAP)
    t0 = time.monotonic()
    try:
        result = {"ind-ne-fw2": fw2(ranges), "ind-ne-indiccorp": indiccorp(ranges)}
    except rr.ReadError as e:
        print(f"FAILED {e}", file=sys.stderr)
        return 1
    result["meta"] = {"bytes_downloaded": ranges.fetched, "range_requests": ranges.requests,
                      "range_retries": ranges.retries, "windows_read_on": ranges.read_on,
                      "seconds": round(time.monotonic() - t0, 1),
                      "fw2_revision": FW2[1][:8], "indiccorp_revision": IC[1][:8]}
    with open(argv[0], "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
