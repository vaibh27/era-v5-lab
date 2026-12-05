"""Where the production optimizer code comes from: a Team 5 review checkout (KE2_V5_REVIEW_T05 / --review) or the pinned copy in v5_pin/.

The pinned copy is byte-for-byte theschoolofai/era-v5-review-team-05 at the commit in PIN.json. The proof reports which source it used
and whether each file's sha256 matches the pin, so a reviewer can tell a live-checkout run from a pinned run.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = HERE / "v5_pin"
PIN_INFO = json.loads((PIN / "PIN.json").read_text())
PINNED_FILES = tuple(PIN_INFO["files"])
ENV_VAR = "KE2_V5_REVIEW_T05"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_source(review: str | None) -> tuple[Path, str]:
    cand = review or os.environ.get(ENV_VAR)
    if cand:
        return Path(cand).expanduser().resolve(), "review checkout"
    return PIN, "pinned copy (v5_pin)"


def load_optim(root: Path):
    """Import v5.optim.groups and v5.optim.optim from `root`, replacing any v5 package imported earlier.

    Call it once per process and pass the modules down: each call re-imports and yields distinct module and class objects.
    """
    for name in [n for n in sys.modules if n == "v5" or n.startswith("v5.")]:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        groups = importlib.import_module("v5.optim.groups")
        optim = importlib.import_module("v5.optim.optim")
    finally:
        sys.path.remove(str(root))
    return groups, optim


def source_info(root: Path, kind: str) -> dict:
    files = {}
    for rel in PINNED_FILES:
        path = root / rel
        sha = sha256_file(path) if path.exists() else None
        files[rel] = {"sha256": sha, "matches_pin": sha == PIN_INFO["files"][rel]}
    return {
        "source": kind,
        "pin_commit": PIN_INFO["commit"][:7],
        "files": files,
        "matches_pin": all(f["matches_pin"] for f in files.values()),
    }
