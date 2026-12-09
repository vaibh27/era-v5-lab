"""Recovered rollback facts come from the decision, not a fallback checkpoint."""
import copy
import unittest

from test_week2_model import TEAM
from week2.team7_checkpoints import restored_rollback_events


class RollbackHistoryTests(unittest.TestCase):
    def info(self):
        return {
            'step': 0, 'tokens': 0, 'from_path': 'main/step0', 'branch': 'rollback-id',
            'rollback': {'from_step': 1, 'source_path': 'main/step1', 'branch': 'rollback-id'},
        }

    def test_fallback_preserves_decision_source_and_does_not_guess_tokens(self):
        event, = restored_rollback_events([], self.info())
        self.assertEqual(event, {'step': 1, 'from_path': 'main/step1', 'branch': 'rollback-id',
                                 'replay_guaranteed': False})

    def test_existing_event_is_not_duplicated_or_rewritten(self):
        events = [{'step': 1, 'from_path': 'main/step1', 'branch': 'rollback-id',
                   'tokens': 32, 'replay_guaranteed': False}]
        original = copy.deepcopy(events)
        self.assertEqual(restored_rollback_events(events, self.info()), original)
        self.assertEqual(events, original)

    def test_legacy_committed_lineage_without_pointer_record_is_preserved(self):
        events = [{'step': 1, 'branch': 'rollback-id'}]
        self.assertEqual(restored_rollback_events(events, {'branch': 'rollback-id'}), events)
        self.assertEqual(restored_rollback_events(events, {'branch': 'rollback-id-resharded-w2'}), events)
        self.assertEqual(restored_rollback_events([], {'branch': 'main'}), [])

    def test_missing_or_invalid_record_holds_instead_of_guessing_provenance(self):
        for record in (None, {}, {'from_step': True}, {'source_path': '', 'branch': 'r', 'from_step': 1}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                restored_rollback_events([], {'branch': 'rollback-id', 'rollback': record})
        with self.assertRaises(ValueError):
            restored_rollback_events([{'branch': 'rollback-old'}], {'branch': 'rollback-new'})


if __name__ == '__main__':
    unittest.main()
