"""V9-LD-001: a guardian that fails, hangs or cannot be told during the release of a finished stage is not an acknowledgement. The stage then fails and the
worker ends every process of the stage's group and session itself before the group is unregistered. Linux only (the session is enumerated through /proc)."""
import contextlib
import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402

LINUX = sys.platform.startswith("linux")
# the stage forks a child that moves to another process group of the SAME session and writes a heartbeat, then ends (or blocks)
STAGE = """
import json, os, sys, time
from pathlib import Path
meta, beat, hold = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == 'hold'
child = os.fork()
if child == 0:
    os.setpgid(0, 0)
    meta.write_text(json.dumps({"pid": os.getpid(), "pgid": os.getpgrp(), "sid": os.getsid(0)}))
    while True:
        with beat.open("a") as f:
            f.write("x")
        time.sleep(0.025)
while not beat.exists():
    time.sleep(0.01)
time.sleep(30 if hold else 0.25)
"""


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@unittest.skipUnless(LINUX, "needs /proc")
class ReleaseAcknowledgement(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.meta, self.beat = self.tmp / "ids.json", self.tmp / "beat"
        self.guardians = []
        self.src, self.start = sv._GUARDIAN_SRC, sv._start_guardian

        def wrapped(*a, **k):
            g = self.start(*a, **k)
            self.guardians.append(g)
            return g
        sv._start_guardian = wrapped
        self.addCleanup(self.restore)

    def restore(self):
        sv._start_guardian, sv._GUARDIAN_SRC = self.start, self.src
        for g in self.guardians:
            if g.poll() is None:
                g.kill()
            g.wait()
        if self.meta.exists():
            with contextlib.suppress(Exception):
                os.kill(json.loads(self.meta.read_text())["pid"], signal.SIGKILL)

    def run_stage(self, hold=False):
        cmd = [sys.executable, "-c", STAGE, str(self.meta), str(self.beat), "hold" if hold else "exit"]
        rc, err = None, None
        try:
            rc = sv.run_stage_process(cmd, self.tmp / "log", self.tmp, dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), 5, 10, grace=0.05)
        except Exception as e:  # noqa: BLE001
            err = e
        ids = json.loads(self.meta.read_text()) if self.meta.exists() else {}
        b1 = self.beat.stat().st_size if self.beat.exists() else 0
        time.sleep(0.15)
        b2 = self.beat.stat().st_size if self.beat.exists() else 0
        return rc, err, ids, b1, b2

    def assert_child_stopped(self, ids, b1, b2):
        self.assertTrue(ids)
        self.assertFalse(_alive(ids["pid"]), "the same-session child is still alive after the stage returned")
        self.assertEqual(b1, b2, "the child still writes its heartbeat after the stage returned")
        self.assertNotEqual(ids["pgid"], ids["sid"])
        self.assertEqual(sv._LIVE_GROUPS, set())

    def test_guardian_fails_after_reading_the_release_pipe(self):
        sv._GUARDIAN_SRC = self.src.replace("data = sys.stdin.buffer.read()", "data = sys.stdin.buffer.read()\nraise RuntimeError('audit guardian cleanup fault')")
        rc, err, ids, b1, b2 = self.run_stage()
        self.assertIsNone(rc)
        self.assertIsInstance(err, sv.GuardianLost)
        self.assertEqual(self.guardians[0].returncode, 1)
        self.assert_child_stopped(ids, b1, b2)

    def test_guardian_fails_after_ready_before_reading_the_release_pipe(self):
        sv._GUARDIAN_SRC = self.src.replace('sys.stdout.flush()\ndata', "sys.stdout.flush()\nraise RuntimeError('audit guardian fault')\ndata")
        rc, err, ids, b1, b2 = self.run_stage()
        self.assertIsNone(rc)
        self.assertIsInstance(err, sv.GuardianLost)
        self.assert_child_stopped(ids, b1, b2)

    def test_release_timeout_is_not_success_and_ends_the_session(self):
        sv._GUARDIAN_SRC = self.src.replace("data = sys.stdin.buffer.read()", "data = sys.stdin.buffer.read()\ntime.sleep(60)")
        old = sv.GUARDIAN_RELEASE_S
        sv.GUARDIAN_RELEASE_S = 0.5
        self.addCleanup(setattr, sv, "GUARDIAN_RELEASE_S", old)
        rc, err, ids, b1, b2 = self.run_stage()
        self.assertIsNone(rc)
        self.assertIsInstance(err, sv.GuardianLost)
        self.assert_child_stopped(ids, b1, b2)

    def test_the_triggering_exception_is_kept_when_cleanup_also_fails(self):
        sv._GUARDIAN_SRC = self.src.replace("data = sys.stdin.buffer.read()", "data = sys.stdin.buffer.read()\nraise RuntimeError('audit guardian cleanup fault')")
        cmd = [sys.executable, "-c", STAGE, str(self.meta), str(self.beat), "hold"]
        with self.assertRaises(sv.StageTimeout) as cm:
            sv.run_stage_process(cmd, self.tmp / "log", self.tmp, dict(os.environ), 1, 10, grace=0.05)
        self.assertTrue(any("did not acknowledge" in n for n in getattr(cm.exception, "__notes__", [])))
        ids = json.loads(self.meta.read_text())
        time.sleep(0.2)
        self.assertFalse(_alive(ids["pid"]))
        self.assertEqual(sv._LIVE_GROUPS, set())

    def test_normal_completion_is_acknowledged_and_returns_zero(self):
        rc, err, ids, b1, b2 = self.run_stage()
        self.assertEqual((rc, err), (0, None))
        self.assertEqual(self.guardians[0].returncode, 0)
        self.assert_child_stopped(ids, b1, b2)

    def test_startup_failure_still_fails_and_leaves_nothing(self):
        sv._GUARDIAN_SRC = self.src.replace("threading.Thread(target=watch, daemon=True).start()", "raise RuntimeError('audit startup thread fault')")
        rc, err, ids, b1, b2 = self.run_stage()
        self.assertIsNone(rc)
        self.assertIsInstance(err, OSError)
        self.assertEqual(sv._LIVE_GROUPS, set())

    def test_live_stage_guardian_loss_still_fails_and_ends_the_stage(self):
        sv._GUARDIAN_SRC = "import time\nprint('ready',flush=True)\ntime.sleep(.5)\nraise RuntimeError('audit guardian live fault')\n"
        rc, err, ids, b1, b2 = self.run_stage(hold=True)
        self.assertIsInstance(err, sv.GuardianLost)
        self.assert_child_stopped(ids, b1, b2)


if __name__ == "__main__":
    unittest.main()
