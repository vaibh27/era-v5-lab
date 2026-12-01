"""Run with: python -m unittest discover -s teams/01-data-a/tests/tools -p test_validate_f2_set.py -v

The checks that run before the fingerprint set loads: no set is loaded, so each run takes seconds. The path that
loads a set and writes a report is checked by the timed runs in jobs/logs/2026-12-01-f2-v3-validation/.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / 'teams/01-data-a/tools/validate_f2_set.py'
F2_RULE = REPO / 'teams/01-data-a/spec_v1/f2_rule.py'


def run(*args, old_report=None, env_set=None):
    """Run the script; (process, whether a report is at --out afterwards). old_report is put at --out first.
    env_set is the F2_FINGERPRINTS the process gets (None: not set at all)."""
    env = {k: v for k, v in os.environ.items() if k != 'F2_FINGERPRINTS'}
    if env_set is not None:
        env['F2_FINGERPRINTS'] = env_set
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'report.json'
        if old_report is not None:
            out.write_text(old_report, encoding='utf-8')
        done = subprocess.run([sys.executable, '-I', str(SCRIPT), '--packs', tmp, '--out', str(out), *args],
                              capture_output=True, text=True, timeout=300, env=env)
        return done, out.exists()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RefusedBeforeLoading(unittest.TestCase):
    def test_a_wrong_set_sha256_is_refused_and_no_report_is_written(self):
        done, wrote = run('--set', 'v2', '--set-sha256', '0' * 64)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('not the pinned', done.stderr)
        self.assertFalse(wrote)

    def test_a_missing_set_folder_is_refused(self):
        done, wrote = run('--set', 'no-such-set', '--set-sha256', '0' * 64)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('no fingerprint set', done.stderr)
        self.assertFalse(wrote)

    def test_an_earlier_report_at_out_is_not_left_behind(self):
        done, wrote = run('--set', 'v2', '--set-sha256', '0' * 64, old_report='{"result": "PASS", "gold_n": 1}\n')
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(wrote)

    def test_f2_fingerprints_is_ignored(self):
        # With F2_FINGERPRINTS honoured, f2_rule would look for the set at this missing folder ("no fingerprint set").
        done, wrote = run('--set', 'v2', '--set-sha256', '0' * 64, env_set=str(REPO / 'no-such-folder'))
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('not the pinned', done.stderr)
        self.assertNotIn('no-such-folder', done.stderr)
        self.assertFalse(wrote)

    def test_f2_rule_is_not_edited(self):
        before = sha(F2_RULE)
        run('--set', 'v2', '--set-sha256', '0' * 64)
        self.assertEqual(sha(F2_RULE), before)


if __name__ == '__main__':
    unittest.main()
