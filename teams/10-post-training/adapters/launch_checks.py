"""Launcher into the pinned acceptance runner, and the package identity check.

A package does not carry its own copy of run_checks.py: an older copy gave a false PASS on DATA-06 (it unioned provenance fields across manifests). It
carries this launcher, or an exact byte copy of the runner. The launcher resolves teams/10-post-training/adapters/run_checks.py in the source tree
named by --source (or ERA_CODE, or the tree this file sits in), verifies it against --expect-sha256 when given, and runs it with the remaining arguments.

    python3 launch_checks.py --source /path/to/source [--expect-sha256 HEX] [runner arguments ...]
    python3 launch_checks.py --check-package PACKAGE_DIR --source /path/to/source     exit 2 and name every stale executable copy
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

LAUNCHER_MARKER = "LAUNCHER_INTO_PINNED_SOURCE"        # a package copy carrying this line is this launcher, not a runner
RUNNER_REL = Path("teams/10-post-training/adapters/run_checks.py")
GUARDED = ("run_checks.py", "build_table.py", "post_adapters.py")      # executable copies a package must not carry stale
SOURCE_REL = {n: Path("teams/10-post-training/adapters") / n for n in GUARDED}


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runner_path(source) -> Path:
    p = Path(source) / RUNNER_REL
    if not p.is_file():
        raise SystemExit(f"source {source}: {RUNNER_REL} not found; give --source (or ERA_CODE) the root of the pinned source tree")
    return p


def runner_sha256(source) -> str:
    return _sha(runner_path(source))


def load_runner(source, expect_sha256: str | None = None):
    """The source tree's own run_checks module (so its helpers resolve beside it), after its hash is checked when one is expected."""
    p = runner_path(source)
    if expect_sha256 and _sha(p) != expect_sha256:
        raise SystemExit(f"{p}: sha256 {_sha(p)} is not the expected {expect_sha256}: this is not the pinned runner")
    sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location("run_checks", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_checks"] = mod
    spec.loader.exec_module(mod)
    return mod


def check_package(package, source) -> list[dict]:
    """Every executable copy of the guarded scripts under `package` must be byte-identical to the source's or be this launcher. Returns the stale ones."""
    stale = []
    for name in GUARDED:
        src = Path(source) / SOURCE_REL[name]
        if not src.is_file():
            raise SystemExit(f"source {source}: {SOURCE_REL[name]} not found")
        for copy in sorted(Path(package).rglob(name)):
            if copy.read_text(encoding="utf-8", errors="replace").count(LAUNCHER_MARKER) >= 2 and name == "run_checks.py":
                continue
            if _sha(copy) != _sha(src):
                stale.append({"file": str(copy), "package_sha256": _sha(copy), "source_sha256": _sha(src)})
    return stale


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {}
    for flag in ("--source", "--expect-sha256", "--check-package"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 >= len(argv):
                raise SystemExit(f"{flag} needs a value")
            opts[flag] = argv[i + 1]
            del argv[i:i + 2]
    source = opts.get("--source") or os.environ.get("ERA_CODE") or str(Path(__file__).resolve().parents[3])
    if "--check-package" in opts:
        stale = check_package(opts["--check-package"], source)
        print(json.dumps({"stale_copies": stale}, indent=1))
        return 2 if stale else 0
    runner = load_runner(source, opts.get("--expect-sha256"))
    sys.argv = [str(runner_path(source))] + argv
    return runner.main()


# LAUNCHER_INTO_PINNED_SOURCE
if __name__ == "__main__":
    sys.exit(main())
