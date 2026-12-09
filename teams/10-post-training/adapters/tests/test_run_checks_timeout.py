"""A repo-test subprocess that runs out of time is NOT_RUN ("timed out"), never PASS or FAIL; the limit comes from G10_CHECK_PYTEST_TIMEOUT (default 3600 s)."""
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import run_checks as rc  # noqa: E402


class Slow:
    """A stand-in for subprocess.run that records the timeout it was given and then runs out of it."""
    def __init__(self):
        self.seen = []

    def __call__(self, cmd, **kw):
        self.seen.append(kw.get("timeout"))
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))


def test_the_default_limit_is_an_hour(monkeypatch):
    monkeypatch.delenv("G10_CHECK_PYTEST_TIMEOUT", raising=False)
    slow = Slow()
    monkeypatch.setattr(subprocess, "run", slow)
    st, ev = rc._repo_pytest(["adapters/tests/test_run_checks_timeout.py"])
    assert st == "NOT_RUN" and "timed out" in ev and slow.seen == [3600]


def test_the_environment_variable_sets_the_limit(monkeypatch):
    monkeypatch.setenv("G10_CHECK_PYTEST_TIMEOUT", "7200")
    slow = Slow()
    monkeypatch.setattr(subprocess, "run", slow)
    st, ev = rc._repo_pytest(["x"])
    assert st == "NOT_RUN" and "timed out" in ev and "7200" in ev and slow.seen == [7200]


@pytest.mark.parametrize("bad", ["0", "-5", "abc", "", "1.5e", "nan"])
def test_a_bad_limit_is_not_run_and_names_the_variable(monkeypatch, bad):
    monkeypatch.setenv("G10_CHECK_PYTEST_TIMEOUT", bad)
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))
    st, ev = rc._repo_pytest(["x"])
    assert st == "NOT_RUN" and "G10_CHECK_PYTEST_TIMEOUT" in ev and not called


def test_a_timeout_is_never_a_pass_or_a_fail_in_a_pytest_backed_check(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(subprocess, "run", Slow())
    for cid in ("RL-09", "RL-13", "RL-16", "RL-17", "PACK-02"):
        st, ev = rc.CHECKS[cid]()
        assert st == "NOT_RUN" and "timed out" in ev, (cid, st, ev)


def test_a_finished_run_still_passes_and_a_failing_one_still_fails(tmp_path, monkeypatch):
    monkeypatch.delenv("G10_CHECK_PYTEST_TIMEOUT", raising=False)
    ok, bad = tmp_path / "test_ok.py", tmp_path / "test_bad.py"
    ok.write_text("def test_y():\n    assert True\n")
    bad.write_text("def test_x():\n    assert False\n")
    assert rc._repo_pytest([str(ok)])[0] == "PASS" and rc._repo_pytest([str(bad)])[0] == "FAIL"


def test_the_docker_check_uses_the_same_limit_and_reports_a_timeout_as_not_run(monkeypatch):
    monkeypatch.setattr(rc, "_docker_up", lambda: True)
    slow = Slow()
    monkeypatch.setattr(subprocess, "run", slow)
    monkeypatch.setenv("G10_CHECK_PYTEST_TIMEOUT", "11")
    st, ev = rc.CHECKS["RL-04"]()
    assert st == "NOT_RUN" and "timed out" in ev and slow.seen == [11]
