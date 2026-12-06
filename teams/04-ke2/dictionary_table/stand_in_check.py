"""build_dictionary_table.py at the final dictionary's full size, on stand-ins, with its time and peak memory (T04, 6 Dec 2026).

    python -B teams/04-ke2/dictionary_table/stand_in_check.py --json teams/04-ke2/dictionary_table/results/stand_in_check.json

Two stand-in packages of the final dictionary's layout (make_stand_in_dictionary.py: 131,072 p1536 rows, 1,000,000 units,
the 12 forced rows of #1510, 156,883 extra rows; 1,287,967 rows), made in a temporary folder that is deleted at the end:
  plain          the p1536 rows as KE2's frozen table has them;
  zero_specials  the 356 special tokens as one zero byte, to show what the report says if the real package writes them so.
Each is built by a child process from both inputs, the plain byte table (in #1510's export format) and the package, with
the stand-in's duplicate_rows.tsv (build_dictionary_table.py checks B1 to B3, P1 to P5, R1, R2 and D1; the sha256 pins are
the stand-in's own, not the final dictionary's), which reports its wall time and its own peak memory (ru_maxrss where the resource module exists, else
the operating system's peak-memory counter for the process). Counts and hashes only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_dictionary_table as bdt  # noqa: E402
import make_stand_in_dictionary as stand_in  # noqa: E402

BUILD_AND_MEASURE = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
import build_dictionary_table as bdt
t = time.perf_counter()
rec = bdt.build(sys.argv[3], dictionary=sys.argv[2], byte_table=sys.argv[2] + "/byte_table", expect_sha256=None,
                expect_table=None, duplicate_rows=sys.argv[2] + "/duplicate_rows.tsv")
seconds = time.perf_counter() - t
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes as wt
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError("GetProcessMemoryInfo failed")
    peak = c.PeakWorkingSetSize
else:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
print(json.dumps({"record": rec, "seconds": round(seconds, 1), "peak_memory_bytes": peak}))
"""


def run_one(name: str, tmp: Path, **kw) -> dict:
    pkg, out = tmp / name, tmp / f"{name}_out"
    t = time.perf_counter()
    m = stand_in.make(pkg, **kw)
    made = round(time.perf_counter() - t, 1)
    r = subprocess.run([sys.executable, "-B", "-c", BUILD_AND_MEASURE, str(HERE), str(pkg), str(out)], capture_output=True,
                       text=True, check=True)
    got = json.loads(r.stdout.strip().splitlines()[-1])
    rec = got["record"]
    f = rec["p1536_rows_against_the_frozen_table"]
    return {
        "stand_in": name, "options": kw, "dictionary_sha256": m["dictionary_sha256"], "seconds_to_make": made,
        "vocab_size": rec["vocab_size"], "head_rows": rec["head_rows"], "layout": rec["layout"], "checks": rec["checks"],
        "p1536_rows_against_the_frozen_table": {k: v for k, v in f.items() if k != "first_differences"},
        "first_differences": f["first_differences"][:3], "shared_rows": rec["shared_rows"],
        "longest_row": max(int(n) for n in rec["row_lengths"]), "table": rec["table"],
        "build": {"seconds": got["seconds"], "peak_memory_bytes": got["peak_memory_bytes"]},
        "layout_is_the_final_dictionarys": rec["layout"] == FINAL_LAYOUT and rec["vocab_size"] == 1_287_967
                                            and rec["head_rows"] == 1_288_064,
    }


FINAL_LAYOUT = {"p1536_rows": [0, 131_071], "unit_rows": [131_072, 1_131_071], "forced_rows": [1_131_072, 1_131_083],
                "extra_rows": [1_131_084, 1_287_966], "extra_row_count": 156_883}  # #1510's README and spec.json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="t04-dict-stand-in-") as tmp:
        runs = [run_one("plain", Path(tmp)), run_one("zero_specials", Path(tmp), zero_specials=True)]
    for r in runs:
        f, e = r["p1536_rows_against_the_frozen_table"], r["shared_rows"]["eos_row"]
        print(f"{r['stand_in']}: {r['vocab_size']:,} rows (head {r['head_rows']:,}), final layout "
              f"{r['layout_is_the_final_dictionarys']}; p1536 rows equal to the frozen table {f['equal']:,}, differ "
              f"{f['differ']} ({f['differ_special']} special); EOS row <|endoftext|> {e['is_endoftext']}, shared with "
              f"{e['other_ids_with_the_same_row']} other ids; table {r['table']['content_sha256'][:12]}; build "
              f"{r['build']['seconds']} s, peak {r['build']['peak_memory_bytes'] / 2**20:.0f} MiB", flush=True)
    ok = (all(r["layout_is_the_final_dictionarys"] for r in runs)
          and runs[0]["p1536_rows_against_the_frozen_table"]["differ"] == 0
          and runs[1]["p1536_rows_against_the_frozen_table"]["differ_special"] == 356)
    out = {"check": "build_dictionary_table.py at the final dictionary's size (1,287,967 rows), on two stand-ins",
           "verdict": "PASS" if ok else "FAIL",
           "code_sha256": {n: bdt.sha256_file(HERE / n) for n in ("build_dictionary_table.py",
                                                                  "make_stand_in_dictionary.py", "stand_in_check.py")},
           "python": sys.version.split()[0], "runs": runs,
           "seconds": round(time.perf_counter() - t0, 1)}
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"verdict {out['verdict']}; {out['seconds']} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
