"""V6-PF-002: mixture goodput numerators cover exactly the clean timed window."""
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from perfkit.mixture_source import MixtureSource  # noqa: E402


class FakeLoader:
    """Hands out [rows, 5, seq] int64 batches; batch i has `scored[i]` scored positions and 2 bytes per scored position."""
    def __init__(self, scored):
        self.scored, self.i = scored, 0
        self.byte_len = list(range(8))
        self.config_sha256 = self.manifest = "x"
        self.byte_table = {"sha256": "y"}

    def _resolve(self):
        return None

    def stage(self, _):
        class S:
            rows, seq_len, from_batch = 1, 8, 0
        return S()

    def next(self):
        b = torch.zeros((1, 5, 8), dtype=torch.int64)
        b[0, 1, :] = -100
        k = self.scored[self.i]
        b[0, 1, :k] = 1
        b[0, 2, :k] = 2
        self.i += 1
        return b


class Window(unittest.TestCase):
    def test_counts_outside_the_clean_window_never_enter_the_numerator(self):
        loader = FakeLoader([8, 8, 2, 4, 4, 8])        # two warmup batches of 8, then clean batches of 2, 4, 4, and one profile batch of 8 after
        src = MixtureSource(None, 1, 8, "cpu", 8, loader=loader)
        for _ in range(2):
            src.next_batch()                            # warmup
        src.begin_window()
        for _ in range(3):
            src.next_batch()                            # the timed clean steps
        w = src.end_window()
        src.next_batch()                                # a profile step after the window
        self.assertEqual(w, {"batches": 3, "scored_tokens": 10, "scored_bytes": 20})
        self.assertAlmostEqual(src.scored_tokens_per_step(), 10 / 3)
        self.assertAlmostEqual(src.scored_bytes_per_step(), 20 / 3)
        self.assertEqual((src.batches, src.scored), (6, 34))   # the lifetime account keeps every batch

    def test_uniform_batches_report_the_same_value_with_or_without_a_window(self):
        a = MixtureSource(None, 1, 8, "cpu", 8, loader=FakeLoader([4] * 5))
        for _ in range(5):
            a.next_batch()
        b = MixtureSource(None, 1, 8, "cpu", 8, loader=FakeLoader([4] * 5))
        b.next_batch()
        b.begin_window()
        for _ in range(4):
            b.next_batch()
        b.end_window()
        self.assertEqual(a.scored_tokens_per_step(), b.scored_tokens_per_step())

    def test_changing_the_warmup_length_does_not_change_the_clean_numerator(self):
        vals = []
        for warm in (1, 3):
            src = MixtureSource(None, 1, 8, "cpu", 8, loader=FakeLoader([8] * warm + [2, 4, 4]))
            for _ in range(warm):
                src.next_batch()
            src.begin_window()
            for _ in range(3):
                src.next_batch()
            src.end_window()
            vals.append(src.scored_tokens_per_step())
        self.assertEqual(vals[0], vals[1])


if __name__ == "__main__":
    unittest.main()
