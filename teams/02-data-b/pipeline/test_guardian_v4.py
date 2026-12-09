"""V4-LD-001: a descendant that changes its process group (same session) is ended on a normal stage end and on a timeout, not only on worker loss.
Linux only: the guardian enumerates the session through /proc."""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402

LINUX = sys.platform.startswith("linux")
CHILD = """
import os, sys, time, signal
os.setpgid(0, 0)
if sys.argv[2] == 'resist':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1] + '/child.pid', 'w').write(str(os.getpid()))
while True:
    open(sys.argv[1] + '/../child.log', 'a').write('x')   # outside the stage's output folder: the stall watchdog must see no progress
    time.sleep(0.05)
"""
# the stage starts the child (own process group, same session), waits until the child has changed group, then ends (or blocks)
STAGE = """
import os, subprocess, sys, time
out, mode, how, child = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
subprocess.Popen([sys.executable, '-c', child, out, mode])
for _ in range(200):
    try:
        pid = int(open(out + '/child.pid').read())
        if os.getpgid(pid) == pid:
            break
    except (OSError, ValueError, ProcessLookupError):
        pass
    time.sleep(0.05)
if how == 'block':
    time.sleep(600)
"""


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


@unittest.skipUnless(LINUX, "needs /proc")
class SameSessionNewGroup(unittest.TestCase):
    LIMITS = {"stall_s": 1, "min_s": 3600, "grace": 1, "poll": 0.05}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.raw = self.tmp / "raw"
        self.raw.mkdir()
        self.part = {"part": "x--f.txt", "files": []}

    def stages(self, mode, how):
        return [{"name": "s", "cmd": ["{python}", "-I", "-c", STAGE, "{out}", mode, how, CHILD]}]

    def child(self):
        return int((self.tmp / "w" / "00-s" / "child.pid").read_text())

    def check_gone(self):
        pid = self.child()
        end = time.monotonic() + 15
        while time.monotonic() < end and _alive(pid):
            time.sleep(0.1)
        self.assertFalse(_alive(pid), "the descendant of the finished stage is still alive")
        log = self.tmp / "w" / "child.log"
        size = log.stat().st_size
        time.sleep(0.5)
        self.assertEqual(size, log.stat().st_size, "an old process still writes the work folder")

    def tearDown(self):
        try:
            os.kill(self.child(), signal.SIGKILL)
        except (OSError, ValueError):
            pass

    def test_normal_exit(self):
        sv.run_stages(self.part, self.raw, self.tmp / "w", self.stages("plain", "exit"), limits=self.LIMITS)
        self.check_gone()

    def test_normal_exit_with_a_term_resistant_child(self):
        sv.run_stages(self.part, self.raw, self.tmp / "w", self.stages("resist", "exit"), limits=self.LIMITS)
        self.check_gone()

    def test_timeout(self):
        with self.assertRaises(sv.StageTimeout):
            sv.run_stages(self.part, self.raw, self.tmp / "w", self.stages("plain", "block"), limits=self.LIMITS)
        self.check_gone()

    def test_timeout_with_a_term_resistant_child(self):
        with self.assertRaises(sv.StageTimeout):
            sv.run_stages(self.part, self.raw, self.tmp / "w", self.stages("resist", "block"), limits=self.LIMITS)
        self.check_gone()


if __name__ == "__main__":
    unittest.main()
