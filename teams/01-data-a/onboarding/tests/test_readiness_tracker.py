import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('readiness_tracker', ROOT / 'readiness_tracker.py')
tracker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracker)


class ReadinessBaselineTests(unittest.TestCase):
    def test_no_historical_selection_grants_readiness(self):
        result = tracker.build()
        self.assertEqual(len(result['packs']), 167)
        for pack in result['packs']:
            self.assertIsNone(pack['implementation_revision'])
            for gate in pack['gates'].values():
                self.assertEqual(gate['status'], 'PENDING')
                self.assertEqual(gate['evidence'], [])
            for approval in pack['approvals'].values():
                self.assertEqual(approval['status'], 'PENDING')
                self.assertIsNone(approval['decision_reference'])

    def test_committed_baseline_matches_pinned_input(self):
        import json
        baseline = ROOT / 'results/production-readiness/prd6/readiness-baseline.json'
        self.assertEqual(json.loads(baseline.read_text()), tracker.build())


if __name__ == '__main__':
    unittest.main()
