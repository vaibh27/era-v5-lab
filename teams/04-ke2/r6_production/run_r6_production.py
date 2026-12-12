#!/usr/bin/env python3
"""Run #1327's R6 tests, unchanged, on KE2's production-shaped stack (production_stack.py) (T04, 6 Dec 2026).

    python -B teams/04-ke2/r6_production/run_r6_production.py --out <folder> [--paths einsum sdpa]

For each attention path, one pytest process runs teams/05-architecture/tests/test_r6_lattn_reversible.py with
production_stack registered as r6_reference_stack, so the test file's make_stack() builds KE2's stack. The test file is
refused if its sha256 differs from #1327's at 8408b9ca. Every run prints which files are production and which are TEMPORARY
stand-ins (production_stack.py's docstring has the list).

Written to --out: <path>.log (pytest's output, with a header naming the code commit) and r6_production.json (per path: the
sources, the counts, and every test's outcome). The exit code is 0 only if every test passed on every path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
TEST = LAB / "teams/05-architecture/tests/test_r6_lattn_reversible.py"
TEST_SHA256 = "661d5d9e797c499a6d2be6a83bdd9fc820b585f93fea12e3a8e29a00382a7a02"  # #1327 after #1780 (8408b9ca), LF
EXPECTED_TESTS = 41


def sha_of_test_file() -> str:
    return hashlib.sha256(TEST.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


HOME_DIRS = ("Users", "home")  # the folders that hold home directories (drive letter or POSIX root)
HOME_PATH = re.compile(r"[A-Za-z]:[\\/]+" + HOME_DIRS[0] + r"[\\/]+[^\\/\s\"']+|/(?:" + "|".join(HOME_DIRS)
                       + r")/[^/\s\"']+", re.I)


def scrub(text: str) -> str:
    """Local paths out of pytest's output (tracebacks name files): the lab root becomes <lab>, the interpreter's folders
    <python>, longest first and in both slash forms; any other home folder becomes ~."""
    roots = {}
    for path, label in ((LAB, "<lab>"), (Path(sys.prefix), "<python>"), (Path(sys.base_prefix), "<python>")):
        for form in (str(path), str(path.resolve())):
            roots.setdefault(form, label)
    for root in sorted(roots, key=len, reverse=True):
        for form in {root, root.replace("\\", "/"), root.replace("/", "\\")}:
            text = re.sub(re.escape(form), lambda _m, label=roots[root]: label, text, flags=re.I)
    return HOME_PATH.sub("~", text)


def code_commit() -> str:
    head = subprocess.run(["git", "-C", str(LAB), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(LAB), "status", "--porcelain", "--", str(HERE)], capture_output=True,
                           text=True).stdout.strip()
    return (head or "unknown") + (" (with uncommitted or untracked adapter code)" if dirty else "")


class Record:
    """pytest plugin: every test's outcome (a failed setup counts as the test's outcome)."""

    def __init__(self):
        self.outcomes: dict[str, str] = {}

    def pytest_runtest_logreport(self, report):
        name = report.nodeid.split("::", 1)[-1]
        if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
            self.outcomes[name] = report.outcome


def child(out_json: Path) -> int:
    """One pytest run in this process, with the adapter registered as r6_reference_stack."""
    import pytest
    import torch

    sys.path.insert(0, str(HERE))
    import production_stack

    sys.modules["r6_reference_stack"] = production_stack
    print("[R6 on the production-shaped stack, KE2] the test file is #1327's, unchanged (sha256 "
          f"{TEST_SHA256[:8]}); make_stack() is teams/04-ke2/r6_production/production_stack.py")
    for key, value in production_stack.SOURCES.items():
        print(f"  {key}: {value}")
    rec = Record()
    code = pytest.main([str(TEST), "-v", "-s", "--no-header", "--tb=short", "-p", "no:cacheprovider", "--rootdir", str(LAB)],
                       plugins=[rec])
    counts = {k: sum(v == k for v in rec.outcomes.values()) for k in ("passed", "failed", "skipped")}
    out_json.write_text(json.dumps({"pytest_exit_code": int(code), "torch": torch.__version__, "counts": counts,
                                    "sources": production_stack.SOURCES, "outcomes": rec.outcomes}, indent=1) + "\n",
                        encoding="utf-8", newline="\n")
    return int(code)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="folder for the logs and r6_production.json")
    ap.add_argument("--paths", nargs="+", choices=("einsum", "sdpa"), default=["einsum", "sdpa"],
                    help="attention paths of the stand-in use_sdpa (each runs the whole file)")
    ap.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        return child(a.child)
    if a.out is None:
        ap.error("--out is required")
    sha = sha_of_test_file()
    if sha != TEST_SHA256:
        raise SystemExit(f"{TEST.name}: sha256 {sha}; this run is for #1327's file {TEST_SHA256} (8408b9ca)")
    a.out.mkdir(parents=True, exist_ok=True)
    commit = code_commit()
    report = {"check": "#1327's R6 tests (unchanged) on KE2's production-shaped stack, TEMPORARY stand-ins for block, "
                       "rope and gsa (the admin, 6 Dec)",
              "code_commit": commit, "test_file": TEST.relative_to(LAB).as_posix(), "test_file_sha256": TEST_SHA256,
              "python": platform.python_version(), "paths": {}}
    ok = True
    for path in a.paths:
        js = a.out / f"{path}.json"
        env = {**os.environ, "R6_USE_SDPA": "1" if path == "sdpa" else "0", "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--child", str(js)]
        r = subprocess.run(cmd, cwd=LAB, env=env, capture_output=True, text=True)
        header = (f"# code: {commit}\n# command: python -B teams/04-ke2/r6_production/run_r6_production.py --paths {path}"
                  f"\n# attention path: {path}\n# exit code: {r.returncode}\n")
        (a.out / f"{path}.log").write_text(scrub(header + r.stdout + r.stderr), encoding="utf-8", newline="\n")
        res = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else {"counts": {}, "outcomes": {}}
        js.unlink(missing_ok=True)
        res["exit_code"] = r.returncode
        report["paths"][path] = res
        n = sum(res["counts"].values()) if res["counts"] else 0
        good = r.returncode == 0 and res["counts"].get("passed") == EXPECTED_TESTS == n
        ok &= good
        print(f"{path}: {res['counts']} of {n} tests (expected {EXPECTED_TESTS}), exit code {r.returncode}"
              + ("" if good else "  <-- see " + f"{path}.log"))
    (a.out / "r6_production.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
