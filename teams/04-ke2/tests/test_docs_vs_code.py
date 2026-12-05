"""T4 R2: the KE2 docs agree with the production code (era-v5-review-team-04), CPU.

Needs a checkout of theschoolofai/era-v5-review-team-04: set KE2_V5_REVIEW to its path. Without it the test skips.
    KE2_V5_REVIEW=/path/to/era-v5-review-team-04 python -m pytest teams/04-ke2/tests/test_docs_vs_code.py -q
"""
import importlib.util
import os
from pathlib import Path

import pytest

REVIEW = os.environ.get("KE2_V5_REVIEW")
pytestmark = pytest.mark.skipif(not REVIEW, reason="set KE2_V5_REVIEW to a checkout of era-v5-review-team-04")

CHECKER = Path(__file__).resolve().parents[1] / "docs_vs_code" / "check_docs_vs_code.py"


def _results():
    spec = importlib.util.spec_from_file_location("check_docs_vs_code", CHECKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run(Path(REVIEW).resolve())


def test_every_doc_statement_matches_the_production_code():
    failed = {name: r["detail"] for name, r in _results().items() if not r["pass"]}
    assert not failed, failed
