"""test_every_id.py in a checkout without Team 5's ``week2.model`` (the public repository, #1700).

Team 5's ``harness/week2/model.py`` is held back from the public repository, so ``test_every_id.py`` imports it inside
a try block and, when it is missing, skips the cases that need it (the fp32 codes, the team5 input path, check 5) and
runs the rest (the table check, the bf16 round trips, the team6 input path). This file runs ``test_every_id.py`` in a
child process with ``KE2_EVERY_ID_WITHOUT_TEAM5=1``, which makes the import fail as it would there, and checks that
nothing fails, that the Team 5 cases are skipped with the stated reason, and that the bf16 and team6 cases pass.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVERY_ID = HERE / "test_every_id.py"


def run_without_team5(extra: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ, KE2_EVERY_ID_WITHOUT_TEAM5="1")
    env.pop("KE2_EVERY_ID_FULL", None)
    cmd = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", str(EVERY_ID), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(HERE.parents[2]), check=False)


def test_without_team5_nothing_fails_and_team5_cases_skip():
    r = run_without_team5(["-k", "committed"])
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    tail = out.strip().splitlines()[-1]
    assert "failed" not in tail and "error" not in tail, out  # the pytest summary line, not the warnings above it
    m = re.search(r"(\d+) passed", tail)
    assert m and int(m.group(1)) >= 3, tail  # the table check, the bf16 round trips, the team6 input path
    assert re.search(r"(\d+) skipped", tail), tail
    assert "Team 5's week2.model is not in this checkout" in out, out
    # the bf16 and team6 cases ran: they do not appear among the skips
    skipped_lines = [ln for ln in out.splitlines() if ln.startswith("SKIPPED")]
    assert skipped_lines, out
    for ln in skipped_lines:
        assert "team6" not in ln, ln
    # the ones that need Team 5 are the skips: fp32 round trips, the team5 input path, check 5
    assert any(
        "test_round_trip_structural" in ln or "fp32_codes" in ln or "test_every_id.py:" in ln for ln in skipped_lines
    ), out


def test_with_team5_the_import_is_the_usual_one():
    env = dict(os.environ)
    env.pop("KE2_EVERY_ID_WITHOUT_TEAM5", None)
    code = (
        "import sys; sys.path.insert(0, 'teams/04-ke2/tests'); sys.path.insert(0, 'teams/04-ke2/src');"
        "import conftest, test_every_id as t; print('TEAM5', t.TEAM5)"
    )
    r = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(HERE.parents[2]),
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TEAM5 True" in r.stdout, r.stdout + r.stderr
