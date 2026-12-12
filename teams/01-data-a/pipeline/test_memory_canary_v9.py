"""V9-PA-001: the canary refuses a limit that is not a finite positive number before any fixture runs, and a selected-stage run that wrote nothing or lost
rows fails whatever its exit code and memory peak. These checks do not sample /proc, so they run on any platform."""
import math
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import memory_canary as mc  # noqa: E402


class Arguments(unittest.TestCase):
    def test_a_finite_positive_limit_and_scale_pass(self):
        self.assertIsNone(mc.argument_problem(100.0, 0.05, 5))

    def test_nan_inf_zero_and_negative_limits_are_refused(self):
        for bad in (math.nan, math.inf, -math.inf, 0, -5.0):
            self.assertIn("--limit-mb", mc.argument_problem(bad, 1.0, 5) or "", bad)
        for bad in (math.nan, math.inf, 0, -1.0):
            self.assertIn("--scale", mc.argument_problem(100.0, bad, 5) or "", bad)
        self.assertIn("--min-samples", mc.argument_problem(100.0, 1.0, 0) or "")

    def test_the_command_line_refuses_nan_and_inf_before_any_fixture_runs(self):
        for bad in ("nan", "inf", "-1", "0"):
            r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", bad, "--scale", "0.05"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, (bad, r.stdout, r.stderr))
            self.assertIn("--limit-mb", r.stderr)
            self.assertNotIn("fixtures", r.stdout)       # no raw result: nothing ran


class Output(unittest.TestCase):
    def test_a_stage_that_wrote_nothing_fails(self):
        self.assertIn("no output rows", mc.output_problem(0, 4000))

    def test_a_stage_that_lost_rows_fails_unless_the_drops_are_declared(self):
        self.assertIn("kept 3990", mc.output_problem(3990, 4000))
        self.assertIsNone(mc.output_problem(3990, 4000, declared_drops=10))
        self.assertIn("kept 3980", mc.output_problem(3980, 4000, declared_drops=10))

    def test_a_stage_that_kept_every_row_passes(self):
        self.assertIsNone(mc.output_problem(4000, 4000))

    def test_a_one_row_emitter_does_not_pass_for_a_large_fixture(self):
        self.assertIsNotNone(mc.output_problem(1, 4000))


if __name__ == "__main__":
    unittest.main()
