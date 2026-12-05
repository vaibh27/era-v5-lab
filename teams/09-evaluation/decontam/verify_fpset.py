"""Check a fingerprint set on disk against its pin (G9).

    python teams/09-evaluation/decontam/verify_fpset.py                 # the production set (fpset.PRODUCTION_VERSION)
    python teams/09-evaluation/decontam/verify_fpset.py --version v2    # another shipped set
    python teams/09-evaluation/decontam/verify_fpset.py --set DIR --expect-set-sha256 SHA256

The check reads every file of the set and does not load the hashes, so it is fast and needs little memory.
It checks that the sha256 of SHA256SUMS is the pinned set_sha256, that every file has the sha256 that
SHA256SUMS gives, and that the manifests agree with each other (fpset.verify_set).

Output: one JSON line on stdout with the result and the set totals.
Exit code: 0 when the set passes, 1 when it fails, 2 for a usage error.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fpset  # noqa: E402

FINGERPRINTS = Path(__file__).resolve().parent.parent / "fingerprints"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=sorted(fpset.PINS), default=fpset.PRODUCTION_VERSION,
                    help=f"a shipped set: fingerprints/<version>, pinned by fpset.PINS "
                         f"(default: {fpset.PRODUCTION_VERSION}, the production set)")
    ap.add_argument("--set", type=Path, help="a set folder (default: fingerprints/<version>). It is checked against "
                                             "the pin of --version unless --expect-set-sha256 is given.")
    ap.add_argument("--expect-set-sha256", metavar="SHA256", type=fpset.pin_arg,
                    help="the pin (default: fpset.PINS[<version>])")
    a = ap.parse_args(argv)
    folder = a.set or FINGERPRINTS / a.version
    pin = a.expect_set_sha256 or fpset.PINS[a.version]
    if not (folder / "MANIFEST.json").is_file():
        ap.error(f"{folder}: no MANIFEST.json, not a fingerprint set folder")

    t0 = time.perf_counter()
    try:
        info = fpset.verify_set(folder, expect_sha256=pin)
    except (OSError, ValueError, KeyError) as e:
        print(json.dumps({"result": "FAIL", "set": str(folder), "pinned_set_sha256": pin,
                          "error": f"{type(e).__name__}: {e}"}))
        return 1
    print(json.dumps({"result": "PASS", "set": str(folder), "pinned_set_sha256": pin, **info,
                      "seconds": round(time.perf_counter() - t0, 2)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
