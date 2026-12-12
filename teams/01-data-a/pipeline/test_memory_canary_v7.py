"""V7-PA-001: the canary runs real PyArrow fixtures through the shared read policy and keeps every row (Linux only: it samples /proc)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


@unittest.skipUnless(sys.platform.startswith("linux"), "samples /proc")
class Canary(unittest.TestCase):
    def test_all_four_fixtures_keep_their_rows_inside_a_generous_limit(self):
        out = HERE / "_canary_test_out.json"
        try:
            r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "3000", "--scale", "0.05", "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            doc = json.loads(out.read_text())
            self.assertEqual([f["fixture"] for f in doc["fixtures"]], ["size_jump", "dictionary", "nested", "oversized"])
            for f in doc["fixtures"]:
                self.assertEqual(f["rows"], f["expected_rows"])
                self.assertGreater(f["peak_tree_rss_mb"], 0)
        finally:
            out.unlink(missing_ok=True)

    def test_a_limit_below_the_measured_peak_fails_the_canary(self):
        r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "1", "--scale", "0.05"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)

    # ---- V8-PA-001 -----------------------------------------------------------------------------------------------
    def test_v8_the_raw_result_carries_the_identities_of_what_was_measured(self):
        out = HERE / "_canary_v8_out.json"
        try:
            r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "3000", "--scale", "0.05", "--out", str(out), "--image-id", "img-test-1"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            doc = json.loads(out.read_text())
            ident = doc["identities"]
            for k in ("code_sha256", "read_policy_sha256", "python", "pyarrow", "dependencies_sha256", "image_id"):
                self.assertTrue(ident[k], k)
            self.assertEqual(ident["image_id"], "img-test-1")
            for f in doc["fixtures"]:
                self.assertEqual(len(f["fixture_sha256"]), 64)
                self.assertTrue(f["measurement_valid"])
                self.assertGreaterEqual(f["samples"], 5)
        finally:
            out.unlink(missing_ok=True)

    def test_v8_a_measurement_that_was_not_observed_is_invalid_and_never_judged_against_the_limit(self):
        r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "3000", "--scale", "0.05", "--min-samples", "100000"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("invalid_measurements", r.stdout)

    def test_v8_the_image_id_can_be_required(self):
        r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "3000", "--scale", "0.05", "--require-image-id"], capture_output=True, text=True,
                           env={k: v for k, v in __import__("os").environ.items() if k != "CANARY_IMAGE_ID"})
        self.assertEqual(r.returncode, 2)

    def test_v8_the_fixtures_also_run_through_the_selected_stages_and_the_kept_rows_are_counted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            stages = Path(d) / "stages.json"
            copier = ("import sys, shutil, pathlib; src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); "
                      "[shutil.copy(f, dst / f.name) for f in src.glob('*.parquet')]")
            stages.write_text(json.dumps([{"name": "copy", "cmd": ["{python}", "-I", "-c", copier, "{in}", "{out}"]}]))
            out = Path(d) / "r.json"
            r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "3000", "--scale", "0.05", "--stages", str(stages), "--out", str(out)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            sel = [f for f in json.loads(out.read_text())["fixtures"] if f.get("path") == "selected-stages"]
            self.assertEqual([f["fixture"] for f in sel], ["size_jump", "dictionary", "nested", "oversized"])
            for f in sel:
                self.assertGreater(f["kept_rows"], 0)
                self.assertEqual(len(f["output_tree_sha256"]), 64)
                self.assertTrue(f["measurement_valid"])


if __name__ == "__main__":
    unittest.main()
