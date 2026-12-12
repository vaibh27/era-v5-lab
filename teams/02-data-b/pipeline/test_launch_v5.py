"""V5-LD-002: the stage launcher runs no Python callback between fork and exec, so a held import lock cannot block it before the watchdog exists."""
import importlib
import inspect
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402


class Launch(unittest.TestCase):
    def test_no_preexec_fn_is_used_to_start_a_stage(self):
        self.assertNotIn("preexec_fn", inspect.getsource(sv.run_stage_process))
        self.assertFalse(hasattr(sv, "_pdeathsig"))

    def test_the_launcher_is_an_executed_interpreter_on_linux_and_the_plain_command_elsewhere(self):
        cmd = ["echo", "x"]
        got = sv._launch_cmd(cmd)
        if sys.platform.startswith("linux"):
            self.assertEqual(got[:3], [sys.executable, "-I", "-c"])
            self.assertEqual(got[-2:], cmd)
        else:
            self.assertEqual(got, cmd)

    def test_a_held_import_lock_does_not_block_the_launch_and_the_deadline_still_fires(self):
        import ctypes  # noqa: F401  (make sure the module exists; the lock is held by importing it again under its lock)
        lock = importlib._bootstrap._ModuleLockManager("ctypes") if hasattr(importlib._bootstrap, "_ModuleLockManager") else None
        started, release = threading.Event(), threading.Event()

        def hold():
            if lock is None:
                started.set()
                release.wait(5)
                return
            with lock:
                started.set()
                release.wait(5)
        t = threading.Thread(target=hold, daemon=True)
        t.start()
        self.assertTrue(started.wait(2))
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                t0 = time.monotonic()
                with self.assertRaises(sv.StageTimeout):
                    sv.run_stage_process([sys.executable, "-c", "import time; time.sleep(30)"], d / "l.log", d, {}, 0.5, 60, grace=1)
                self.assertLess(time.monotonic() - t0, 8)
        finally:
            release.set()
            t.join(2)

    @unittest.skipUnless(sys.platform.startswith("linux"), "PR_SET_PDEATHSIG is Linux only")
    def test_the_stage_sees_pdeathsig_set_by_the_launcher(self):
        code = "import ctypes,sys; v=ctypes.c_int(); ctypes.CDLL('libc.so.6').prctl(2, ctypes.byref(v)); print(v.value)"
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rc = sv.run_stage_process([sys.executable, "-c", code], d / "l.log", d, {}, 20, 60)
            self.assertEqual(rc, 0)
            self.assertEqual((d / "l.log").read_text().strip(), "15")

    def test_v6_ld002_a_guardian_that_cannot_be_created_ends_the_stage_before_the_error_leaves(self):
        from unittest import mock
        beat_script = ("import time,sys\nwhile True:\n    open(sys.argv[1],'a').write('x')\n    time.sleep(0.05)\n")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out = d / "out"
            out.mkdir()
            beat = d / "beat.txt"
            before = set(sv._LIVE_GROUPS)
            with mock.patch.object(sv, "_start_guardian", side_effect=OSError("injected guardian failure")):
                with self.assertRaises(OSError):
                    sv.run_stage_process([sys.executable, "-c", beat_script, str(beat)], d / "l.log", out, {}, 60, 60, grace=1)
            time.sleep(0.4)
            size = beat.stat().st_size if beat.exists() else 0
            time.sleep(0.6)
            self.assertEqual(beat.stat().st_size if beat.exists() else 0, size, "the stage kept running after the failed guardian")
            self.assertEqual(set(sv._LIVE_GROUPS), before)                      # no group nobody supervises is registered
            (d / "l.log").unlink()                                              # the log is closed: nothing holds it

    @unittest.skipUnless(sys.platform.startswith("linux"), "needs /proc")
    def test_v7_ld001_a_child_in_another_process_group_of_the_same_session_is_ended_too(self):
        from unittest import mock
        child = ("import os,time,sys\nos.setpgid(0,0)\nwhile True:\n    open(sys.argv[1],'a').write('c')\n    time.sleep(0.05)\n")
        parent = ("import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',sys.argv[2],sys.argv[1]])\n"
                  "while True:\n    time.sleep(0.05)\n")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out = d / "out"
            out.mkdir()
            beat = d / "beat.txt"
            def late_failure(*a, **k):
                time.sleep(1.5)          # the stage and its child are running when the guardian fails
                raise OSError("injected guardian failure")
            with mock.patch.object(sv, "_start_guardian", side_effect=late_failure):
                with self.assertRaises(OSError):
                    sv.run_stage_process([sys.executable, "-c", parent, str(beat), child], d / "l.log", out, {}, 60, 60, grace=1)
            time.sleep(0.5)
            size = beat.stat().st_size if beat.exists() else 0
            time.sleep(0.7)
            self.assertGreater(size, 0, "the child never started, the test proves nothing")
            self.assertEqual(beat.stat().st_size, size, "a same-session child in another process group kept running")

    def _same_session_child_stage(self):
        child = ("import os,time,sys\nos.setpgid(0,0)\nwhile True:\n    open(sys.argv[1],'a').write('c')\n    time.sleep(0.05)\n")
        parent = ("import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',sys.argv[2],sys.argv[1]])\n"
                  "while True:\n    time.sleep(0.05)\n")
        return parent, child

    def _run_with_guardian_source(self, src, expect, name):
        from unittest import mock
        parent, child = self._same_session_child_stage()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out = d / "out"
            out.mkdir()
            beat = d / "beat.txt"
            with mock.patch.object(sv, "_GUARDIAN_SRC", src), mock.patch.object(sv, "GUARDIAN_READY_S", 3.0):
                with self.assertRaises(expect, msg=name):
                    sv.run_stage_process([sys.executable, "-c", parent, str(beat), child], d / "l.log", out, {}, 60, 60, grace=1)
            time.sleep(0.5)
            size = beat.stat().st_size if beat.exists() else 0
            time.sleep(0.7)
            self.assertEqual(beat.stat().st_size if beat.exists() else 0, size, f"{name}: a same-session child in another group kept running")

    @unittest.skipUnless(sys.platform.startswith("linux"), "needs /proc")
    def test_v8_ld001_a_guardian_that_exits_at_startup_fails_the_stage_and_stops_every_owned_process(self):
        self._run_with_guardian_source("import sys\nsys.exit(1)\n", OSError, "guardian exits at once")

    @unittest.skipUnless(sys.platform.startswith("linux"), "needs /proc")
    def test_v8_ld001_a_guardian_that_never_says_ready_fails_the_stage(self):
        self._run_with_guardian_source("import time\ntime.sleep(60)\n", OSError, "guardian silent")

    @unittest.skipUnless(sys.platform.startswith("linux"), "needs /proc")
    def test_v8_ld001_a_guardian_that_dies_while_the_stage_is_live_fails_the_stage(self):
        src = "import sys, time\nprint('ready', flush=True)\ntime.sleep(1.2)\nsys.exit(0)\n"
        self._run_with_guardian_source(src, sv.GuardianLost, "guardian dies while live")


if __name__ == "__main__":
    unittest.main()
