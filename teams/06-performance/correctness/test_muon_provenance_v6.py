"""V6-PF-003: the Muon numerics diagnostic never loses a finished report to missing Git metadata, and can fail before any work when provenance is mandatory."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run_muon_numerics_v6", HERE.parent / "jobs" / "run_muon_numerics.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["run_muon_numerics_v6"] = mod
spec.loader.exec_module(mod)


class Provenance(unittest.TestCase):
    def test_a_source_archive_without_git_gives_unavailable_or_the_bundle_commit_and_never_raises(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self.assertEqual(mod.provenance(root), (None, None, "unavailable"))
            (root / "teams").mkdir()
            (root / "teams" / "BUNDLE_COMMIT").write_text("a" * 40)
            self.assertEqual(mod.provenance(root), ("a" * 40, None, "source-bundle"))

    def test_require_provenance_fails_before_any_work(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "r.json"
            real = mod.provenance
            mod.provenance = lambda root: (None, None, "unavailable")
            try:
                import contextlib, io
                err = io.StringIO()
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
                    mod.main(["--device", "cpu", "--shape", "8x16", "--kind", "classic", "--impl", "loop", "--steps", "1", "--warmup", "0",
                              "--repeats", "1", "--seed", "1", "--out", str(out), "--require-provenance"])
            finally:
                mod.provenance = real
            self.assertIn("no provenance", err.getvalue())                       # it stopped for THIS reason, not for a bad argument
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
