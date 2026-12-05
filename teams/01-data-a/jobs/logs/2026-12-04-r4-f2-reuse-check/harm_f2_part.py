"""R4: the F2 harm test of spec_v1/validate/validate_f2.py with f2_part.py as the checker.

  python -I -B teams/01-data-a/jobs/logs/2026-12-04-r4-f2-reuse-check/harm_f2_part.py --packs <diagnosis packs> --out <json>

validate_f2.py, harm_test.py and f2_rule.py run unchanged. f2_rule.fingerprints() is replaced in memory by
f2_part.fingerprints(), so every F2 call of the validator (F2 alone, clean then F2, and the hits of each gold doc it
drops) goes through f2_part's Fingerprints: the v3.2 pin, its arrays and its lookup. The report is validate_f2.py's, with a
"checker" field naming f2_part.py and its sha256. F2_FINGERPRINTS is cleared, so the set is the repository's v32 folder.
"""
import sys
sys.dont_write_bytecode = True

import argparse, json, os, runpy
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packs", type=Path, required=True, help="the diagnosis packs, <pack>.parquet")
    ap.add_argument("--out", type=Path, required=True, help="the report (JSON)")
    args = ap.parse_args()
    args.out.unlink(missing_ok=True)  # never relabel an earlier run's report
    os.environ.pop("F2_FINGERPRINTS", None)

    spec = REPO / "teams/01-data-a/spec_v1"
    validator = spec / "validate" / "validate_f2.py"
    sys.path.insert(0, str(spec))
    sys.path.insert(0, str(REPO / "teams/01-data-a/pipeline"))
    import f2_rule  # the validator's own "import f2_rule" gets this module
    import f2_part

    f2_rule.SET, f2_rule.SET_SHA256 = f2_part.SET, f2_part.SET_SHA256
    f2_rule.fingerprints = lambda benchmarks=None: f2_part.fingerprints(benchmarks)
    sys.argv = [str(validator), "--packs", str(args.packs.resolve()),
                "--gold", str((REPO / "teams/01-data-a/gold").resolve()),
                "--indic-gold", str((REPO / "teams/02-data-b/gold").resolve()),
                "--out", str(args.out.resolve())]
    try:
        runpy.run_path(str(validator), run_name="__main__")
        code = 0
    except SystemExit as e:
        code = e.code or 0
    report = json.loads(args.out.read_text(encoding="utf-8"))
    report["checker"] = {"module": "teams/01-data-a/pipeline/f2_part.py",
                         "sha256": f2_part.sha256(Path(f2_part.__file__)),
                         "how": "f2_rule.fingerprints replaced in memory by f2_part.fingerprints; "
                                "validate_f2.py, harm_test.py and f2_rule.py unchanged"}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: report[k] for k in ("set_version", "set_sha256", "result", "gold_n")}, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
