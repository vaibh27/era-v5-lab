"""Real G5 trainer recovery contracts with the G7 rollback pointer fix (#1744)."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_week2_attempt as attempts


def crash_worker(root):
    """Terminate after a real update, without the final-save/cleanup path."""
    trainer = attempts.train_week2
    write = trainer.JsonWriter.write

    def write_then_crash(writer, row):
        write(writer, row)
        if row['step'] == 2:
            writer.flush()
            os._exit(91)

    with attempts.AttemptIntegrationTests().trainer(root) as (run, committed), \
         patch.object(trainer.JsonWriter, 'write', write_then_crash):
        run('killed', *committed, '--resume-committed', '--from-step', '1')
    raise AssertionError('The rollback did not reach the crash step')


class RollbackRecoveryTests(unittest.TestCase):
    def prepare_crash(self, root, run, committed):
        first, rows, _ = run('first', *committed, '--checkpoint-at-start', '--stop-after', '1')
        baseline, _, state = run('head', *committed, '--resume-committed')
        store = root / 'store/lineage'
        commits = (store / 'commits.jsonl').read_bytes()
        bootstrap = (
            'import sys; sys.path[:0] = ' + repr(sys.path) + '; '
            'from pathlib import Path; '
            'from test_week2_rollback_recovery import crash_worker; '
            'crash_worker(Path(sys.argv[1]))'
        )
        process = subprocess.run([sys.executable, '-c', bootstrap, str(root)],
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(process.returncode, 91, process.stdout + process.stderr)
        killed = json.loads((root / 'killed/manifest.json').read_text())
        branch = 'rollback-' + killed['attempt']['id']
        self.assertEqual((store / 'commits.jsonl').read_bytes(), commits)
        self.assertFalse((root / 'killed/checkpoint.pt').exists())
        streamed = [json.loads(line) for line in (root / 'killed/metrics.jsonl').read_text().splitlines()]
        self.assertEqual(streamed[-1]['step'], 2)
        self.assertEqual(streamed[-1]['attempt_id'], killed['attempt']['id'])
        latest = json.loads((store / 'latest.json').read_text())
        self.assertEqual(latest['step'], 1)
        self.assertEqual(latest['branch'], branch)
        self.assertEqual(killed['status'], 'DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT')
        return store, latest, branch, first, rows, state

    def corrupt(self, store, path):
        shards = sorted((store / path).glob('*.distcp'))
        self.assertTrue(shards)
        shard = shards[0]
        data = bytearray(shard.read_bytes())
        data[len(data) // 2] ^= 1
        shard.write_bytes(data)

    def test_ordinary_resume_after_precommit_crash_keeps_step_branch_and_lineage(self):
        with TemporaryDirectory() as temp, attempts.AttemptIntegrationTests().trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            store, latest, branch, first, old_rows, baseline = self.prepare_crash(root, run, committed)
            resumed, rows, state = run('resume', *committed, '--resume-committed')
            self.assertEqual(resumed['attempt']['start_step'], 1)
            self.assertEqual(resumed['attempt']['reason'], 'resume')
            self.assertEqual(resumed['attempt']['parent_id'], first['attempt']['id'])
            self.assertEqual(resumed['team7_checkpoint']['branch'], branch)
            self.assertEqual(rows[:len(old_rows)], old_rows)
            self.assertEqual(state['trace'], baseline['trace'])
            self.assertTrue(json.loads((store / 'latest.json').read_text())['path'].startswith(branch + '/'))

    def test_corrupt_rollback_target_falls_back_to_zero_on_destination_branch(self):
        with TemporaryDirectory() as temp, attempts.AttemptIntegrationTests().trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            store, latest, branch, _, _, baseline = self.prepare_crash(root, run, committed)
            self.corrupt(store, latest['path'])
            resumed, _, state = run('fallback', *committed, '--resume-committed')
            self.assertEqual(resumed['attempt']['start_step'], 0)
            self.assertEqual(resumed['team7_checkpoint']['branch'], branch)
            self.assertEqual(state['trace'], baseline['trace'])
            self.assertEqual(resumed['status'], 'DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT')
            self.assertEqual(resumed['rollback_events'][-1]['step'], 1)
            self.assertEqual(resumed['rollback_events'][-1]['from_path'], latest['path'])
            self.assertNotIn('tokens', resumed['rollback_events'][-1])

    def test_precommit_crash_resume_retains_rollback_quality_exclusion(self):
        with TemporaryDirectory() as temp, attempts.AttemptIntegrationTests().trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            self.prepare_crash(root, run, committed)
            resumed, _, state = run('resume-quality', *committed, '--resume-committed')
            self.assertEqual(resumed['status'], 'DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT')
            self.assertTrue(resumed['rollback_events'])
            self.assertTrue(state['rollback_events'])
            with patch.object(sys, 'path', [str(attempts.TEAM.parent / '08-monitoring/metrics_logger'), *sys.path]):
                import g5_adapter
            tags = g5_adapter.attempt_tags(root / 'resume-quality', resumed)
            self.assertEqual(tags['rollback_count'], 1)
            self.assertEqual(tags['rollback_step'], 1)
            self.assertEqual(tags['reason'], 'resume')
            again, _, _ = run('resume-again', *committed, '--resume-committed')
            self.assertEqual(again['rollback_events'], resumed['rollback_events'])
            self.assertEqual(again['status'], 'DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT')
            native, _, _ = run('native-again', '--resume', str(root / 'resume-quality/checkpoint.pt'))
            self.assertEqual(native['rollback_events'], resumed['rollback_events'])
            self.assertEqual(native['status'], 'DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT')

    def test_precommit_crash_resume_keeps_logger_hold_before_writer_open(self):
        with TemporaryDirectory() as temp, attempts.AttemptIntegrationTests().trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            self.prepare_crash(root, run, committed)
            factory = Mock(return_value=Mock())
            with patch.dict(sys.modules, {'g5_recovery_test_logger': SimpleNamespace(make_writer=factory)}):
                with self.assertRaises(SystemExit) as failure:
                    run('resume-logger', *committed, '--resume-committed',
                        '--logger-factory', 'g5_recovery_test_logger:make_writer')
            self.assertEqual(failure.exception.code, 2)
            factory.assert_not_called()

    def test_no_usable_allowed_checkpoint_holds_instead_of_restoring_abandoned_head(self):
        with TemporaryDirectory() as temp, attempts.AttemptIntegrationTests().trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            store, latest, _, _, _, _ = self.prepare_crash(root, run, committed)
            entries = [json.loads(line) for line in (store / 'commits.jsonl').read_text().splitlines()]
            for entry in entries:
                if entry['step'] <= 1:
                    self.corrupt(store, entry['path'])
            with patch.object(attempts.train_week2, 'set_lr_scale') as update, self.assertRaises(SystemExit) as failure:
                run('hold', *committed, '--resume-committed')
            self.assertEqual(failure.exception.code, 78)
            update.assert_not_called()
            self.assertFalse((root / 'hold/checkpoint.pt').exists())
            self.assertFalse((root / 'hold/summary.json').exists())
            self.assertEqual(json.loads((store / 'latest.json').read_text())['path'], latest['path'])


if __name__ == '__main__':
    unittest.main()
