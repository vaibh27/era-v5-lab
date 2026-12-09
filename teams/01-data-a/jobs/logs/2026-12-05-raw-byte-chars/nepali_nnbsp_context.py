"""Read-only: what follows U+202F in IndicCorpV2's ne.txt (the same eight 1 MiB ranges as nepali_sample.py, cut to whole
lines, read through range_read.py). Prints counts only; no document text is printed or written. A window inside a line
longer than itself is read on until it holds a whole line (listed in the output). A read the counts cannot use (a size
unlike the source list's, a range still short after its retries, a window with no whole line in 16 MiB, text that is
not UTF-8) prints FAILED with the file and the byte offset, and exits 1.

  python3 -I -B nepali_nnbsp_context.py
"""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script's folder off the path
import range_read as rr  # noqa: E402

IC = ("ai4bharat/IndicCorpV2", "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f", "data/ne.txt")
RANGES, RANGE_BYTES, CAP = 8, 2**20, 16 * 2**20
NNBSP = "\u202f"
FOLLOW = ["।", "॥", "?", "!", ",", ".", ":", ";", "”", "'", ")", "-"]


def main(ranges=None):
    ranges = ranges or rr.Ranges(CAP)
    try:
        f = rr.HubFile(*IC)
        step = f.size // RANGES
        arr = pa.concat_arrays([rr.window(ranges, f, k * step, RANGE_BYTES)[0] for k in range(RANGES)])
    except rr.ReadError as e:
        print(f"FAILED {e}", file=sys.stderr)
        return 1
    follow = {}
    for cp in FOLLOW:      # twelve code points, each counted over the whole array
        n = int(pc.sum(pc.count_substring(arr, NNBSP + cp)).as_py() or 0)
        if n:
            follow[f"U+{ord(cp):04X}"] = n
    before_letter = int(pc.sum(pc.count_substring_regex(arr, r"[\pL\pM]\x{202F}")).as_py() or 0)
    print(json.dumps({"docs": len(arr), "nnbsp_followed_by": follow, "letter_then_nnbsp": before_letter}))
    print(json.dumps({"bytes_downloaded": ranges.fetched, "range_requests": ranges.requests,
                      "range_retries": ranges.retries, "windows_read_on": ranges.read_on}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
