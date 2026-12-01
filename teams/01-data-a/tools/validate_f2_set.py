"""Data A's F2 harm validation for one G9 fingerprint set, with spec_v1/validate/validate_f2.py run unchanged.

  python3 -I teams/01-data-a/tools/validate_f2_set.py --set v3 --set-sha256 <hash> --packs <diagnosis packs> --out <json>

validate_f2.py validates the set that f2_rule.py pins (SET, SET_SHA256). This runs it for another set without editing
any file: it imports f2_rule, sets SET and SET_SHA256 in memory to the set under test, then runs validate_f2.py as it
is, from --tree (default: this repository). f2_rule.fingerprints() still checks the set's SHA256SUMS against the given
hash before anything loads, so a wrong or changed set is refused.

--tree is a folder holding the repository's teams/01-data-a/spec_v1, teams/01-data-a/harmtest,
teams/01-data-a/gold, teams/02-data-b/gold and teams/09-evaluation (decontam and the fingerprint set). It is this
repository unless the set is not on its branch yet (then a copy with the set's teams/09-evaluation in it).

The report is validate_f2.py's. It records the set it loaded (version, set_sha256, normalizer, benchmarks) and the
sha256 of the code it ran. Its f2_sha256 is f2_rule.py's as committed, so the pin used is added as "pin_override".
A report already at --out is deleted first, so a run that stops before writing leaves no report. F2_FINGERPRINTS
(f2_rule's way to load a copy of the set from elsewhere) is cleared, so the set is always --tree's --set folder.
"""
import argparse
import json
import os
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", type=Path, default=REPO, help="the repository, or a copy with the set (default: this repository)")
    ap.add_argument("--set", required=True, help="the set's folder under teams/09-evaluation/fingerprints, e.g. v3")
    ap.add_argument("--set-sha256", required=True, help="the set_sha256 the set must have")
    ap.add_argument("--packs", type=Path, required=True, help="the diagnosis packs, <pack>.parquet")
    ap.add_argument("--out", type=Path, required=True, help="the report (JSON)")
    args = ap.parse_args(argv)
    args.out.unlink(missing_ok=True)  # never relabel an earlier run's report
    os.environ.pop("F2_FINGERPRINTS", None)  # the set is --tree's --set folder, nothing else

    spec = (args.tree / "teams/01-data-a/spec_v1").resolve()
    validator = spec / "validate" / "validate_f2.py"
    sys.path.insert(0, str(spec))
    import f2_rule  # the validator's own "import f2_rule" gets this module

    f2_rule.SET, f2_rule.SET_SHA256 = args.set, args.set_sha256
    sys.argv = [str(validator), "--packs", str(args.packs.resolve()),
                "--gold", str((args.tree / "teams/01-data-a/gold").resolve()),
                "--indic-gold", str((args.tree / "teams/02-data-b/gold").resolve()),
                "--out", str(args.out.resolve())]
    try:
        runpy.run_path(str(validator), run_name="__main__")
        code = 0
    except SystemExit as e:
        code = e.code or 0
    report = json.loads(args.out.read_text(encoding="utf-8"))
    report["pin_override"] = {"SET": args.set, "SET_SHA256": args.set_sha256,
                              "how": "set in memory before validate_f2.py ran; no file was edited"}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: report[k] for k in ("set_version", "set_sha256", "result", "gold_n")}, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
