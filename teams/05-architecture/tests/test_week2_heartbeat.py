"""Team 7's outside heartbeat in train_week2.py (#1161): beats next to every watchdog.arm(), "final" before the
final save, a no-op without V5_HEARTBEAT_FILE, and the supervisor kills a run whose steps stop."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_week2_model import TEAM

TEAM7 = TEAM.parent / "07-infrastructure"
SCRIPT = "import sys; from test_week2_step_watchdog import run_fixture; run_fixture(sys.argv[1], sys.argv[2])"


def child_env(root, heartbeat=True, team7=True):
    paths = [str(TEAM / "tests")] + ([str(TEAM7)] if team7 else [])
    env = {
        **os.environ, "PYTHONPATH": os.pathsep.join(paths), "OMP_NUM_THREADS": "1", "WATCHDOG_S": "60",
        "RUN_ID": "g5-heartbeat-test", "V5_EVENTS_DIR": str(root / "events"), "V5_RUNS_DIR": str(root / "notes"),
    }
    env.pop("V5_HEARTBEAT_FILE", None)
    env.pop("RANK", None)
    if heartbeat:
        env["V5_HEARTBEAT_FILE"] = str(root / "hb")
    return env


def launch(root, mode, **kw):
    return subprocess.run([sys.executable, "-B", "-c", SCRIPT, str(root), mode], env=child_env(root, **kw),
                          capture_output=True, text=True, timeout=60)


class HeartbeatTests(unittest.TestCase):
    def test_common_heartbeat_imports_in_team5_environment(self):
        sys.path.insert(0, str(TEAM7))
        try:
            from common.heartbeat import beat
        finally:
            sys.path.remove(str(TEAM7))
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"V5_HEARTBEAT_FILE": str(Path(temp) / "hb"),
                                                                   "RANK": "0"}):
            beat()
            self.assertTrue((Path(temp) / "hb.rank0").exists())

    def test_a_beat_beside_every_watchdog_arm(self):
        # Team 7, review of #1161: a site that arms the step watchdog without a beat would be killed as a hang
        lines = (TEAM / "harness" / "train_week2.py").read_text(encoding="utf8").splitlines()
        arms = [i for i, line in enumerate(lines) if "watchdog.arm(" in line]
        self.assertGreaterEqual(len(arms), 3)
        for i in arms:
            self.assertIn("heartbeat()", lines[i + 1], f"line {i + 2}: no heartbeat() after watchdog.arm()")

    def test_beats_then_final_marker(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            result = launch(root, "off")
            self.assertEqual(result.returncode, 0, result.stderr)
            files = sorted(root.glob("hb.rank*"))
            self.assertEqual([f.name for f in files], ["hb.rank0"])
            self.assertEqual(files[0].read_text(), "final")       # the final save is not watched

    def test_no_op_without_the_variable(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            result = launch(root, "off", heartbeat=False, team7=False)   # Team 7 not even importable
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(root.glob("hb*")), [])

    def test_variable_set_without_team7_is_refused(self):
        with TemporaryDirectory() as temp:
            result = launch(Path(temp), "off", team7=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("V5_HEARTBEAT_FILE is set", result.stderr)

    @unittest.skipUnless(os.name == "posix", "POSIX signals")
    def test_supervisor_kills_a_run_whose_steps_stop(self):
        # "batch" sleeps 8 s inside step 2 (no beat): with --heartbeat-s 3 the supervisor SIGKILLs it; hang_n=1
        # holds at the first hang, so the test does not wait for restarts
        sys.path.insert(0, str(TEAM7))
        try:
            from ckpt.supervisor import EXIT_FATAL, Supervisor
        finally:
            sys.path.remove(str(TEAM7))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            env = child_env(root, heartbeat=False)
            with patch.dict(os.environ, env, clear=True):
                sup = Supervisor([sys.executable, "-B", "-c", SCRIPT, str(root), "batch"], backoff_s=0, hang_n=1,
                                 heartbeat_s=3, heartbeat_file=str(root / "hb"))
                self.assertEqual(sup.run(), EXIT_FATAL)
            self.assertEqual(sup.rows[0]["cause"], "heartbeat_stale")
            self.assertTrue(sup.rows[0]["reason"].startswith("hang loop: 1 hang exits in a row"))


if __name__ == "__main__":
    unittest.main()
