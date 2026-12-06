"""Lab 6 TST contract. Bag size 4 and fraction 0.25 in these tests are fixtures.

They are not the dense-seed pair. One test passes s=16 and r=0.6 because
Session 20 named that pair; the module still does not store it.
"""

from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM))

from lab6.tst_contract import (  # noqa: E402
    aligned_bags,
    assert_eval_is_next_token,
    evaluation_loss,
    exact_or_sampled,
    next_token_nll,
    one_pass_bag_nll,
    phase_on,
    reference_passes,
    score_resumed,
    training_loss,
)


class PhaseTests(unittest.TestCase):
    def test_dense_seed_fraction_then_normal(self):
        # round(0.6 * 10) = 6, so steps 1..6 are on and step 7 is the normal loss.
        for step in range(1, 7):
            self.assertTrue(phase_on(step, 10, 0.6, "dense_seed"))
        self.assertFalse(phase_on(7, 10, 0.6, "dense_seed"))

    def test_off_after_the_dense_seed(self):
        self.assertFalse(phase_on(1, 100, 0.6, "moe_scale_1"))

    def test_missing_values_are_refused(self):
        with self.assertRaises(ValueError):
            phase_on(1, 100, None, "dense_seed")
        with self.assertRaises(ValueError):
            phase_on(1, 100, 0.6, "")
        with self.assertRaises(ValueError):
            aligned_bags(torch.zeros(1, 8), torch.ones(1, 8), torch.zeros(1, 8, 2), 0)


class AlignmentTests(unittest.TestCase):
    def test_a_bag_that_crosses_a_document_is_dropped(self):
        # Fixture s=4. Five bags. Pair 1's target bag starts the next document.
        tokens = torch.arange(20).reshape(1, 20)
        docs = torch.tensor([[
            1, 1, 1, 1,
            1, 1, 1, 1,
            2, 2, 1, 1,
            2, 2, 2, 2,
            2, 2, 2, 2,
        ]])
        emb = torch.arange(40, dtype=torch.float32).reshape(1, 20, 2)
        hidden, mask, targets = aligned_bags(tokens, docs, emb, 4)
        self.assertEqual(mask.tolist(), [[True, False, False, True]])
        self.assertEqual(targets[0, 0].tolist(), [4, 5, 6, 7])
        self.assertEqual(targets[0, 1].tolist(), [-100, -100, -100, -100])
        self.assertEqual(targets[0, 3].tolist(), [16, 17, 18, 19])
        # Plain mean of the first four positions.
        self.assertTrue(torch.equal(hidden[0, 0], emb[0, :4].mean(0)))

    def test_padding_is_not_a_document(self):
        tokens = torch.arange(12).reshape(1, 12)
        docs = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]])
        emb = torch.zeros(1, 12, 2)
        _, mask, _ = aligned_bags(tokens, docs, emb, 4)
        self.assertEqual(mask.tolist(), [[True, False]])


class LossTests(unittest.TestCase):
    def test_one_pass_matches_s_passes(self):
        torch.manual_seed(4)
        logits = torch.randn(2, 3, 11)
        targets = torch.randint(0, 11, (2, 3, 4))
        targets[0, 1, 2:] = -100
        mask = torch.tensor([[True, True, False], [True, False, True]])
        once = one_pass_bag_nll(logits, targets, mask)
        many, slots = reference_passes(logits, targets, mask)
        self.assertEqual(len(slots), 4)
        self.assertTrue(torch.allclose(once, many))

    def test_exact_loss_and_the_sampled_switch(self):
        logits = torch.zeros(1, 1, 3)
        targets = torch.tensor([[[1, 0, -100]]])
        mask = torch.tensor([[True]])
        exact = exact_or_sampled(logits, targets, mask, exact=True)
        # Uniform 1/3. Two real targets of a zero logit row are each log(3).
        self.assertAlmostEqual(float(exact), (2.0 / 3.0) * torch.log(torch.tensor(3.0)).item(), places=5)
        with self.assertRaises(ValueError):
            exact_or_sampled(logits, targets, mask, exact=False)
        sampled = exact_or_sampled(
            logits, targets, mask, exact=False,
            sampled=lambda h, t, m: one_pass_bag_nll(h, t, m) + 1,
        )
        self.assertAlmostEqual(float(sampled - exact), 1.0, places=5)

    def test_training_switches_and_eval_stays_next_token(self):
        logits = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]])
        targets = torch.tensor([[0, 1]])
        bag_logits = torch.zeros(1, 1, 3)
        bag_targets = torch.tensor([[[0, 1, 2]]])
        bag_mask = torch.tensor([[True]])
        nxt = next_token_nll(logits, targets)
        bag = one_pass_bag_nll(bag_logits, bag_targets, bag_mask)
        self.assertFalse(torch.allclose(nxt, bag))
        on = training_loss(1, 10, 0.6, "dense_seed", nxt, bag)
        off = training_loss(9, 10, 0.6, "dense_seed", nxt, bag)
        self.assertTrue(torch.equal(on, bag))
        self.assertTrue(torch.equal(off, nxt))
        ev = evaluation_loss(logits, targets)
        assert_eval_is_next_token(ev, nxt)
        with self.assertRaises(AssertionError):
            assert_eval_is_next_token(bag, nxt)


class ResumeTests(unittest.TestCase):
    def test_two_ranks_resume_to_the_same_next_loss(self):
        torch.manual_seed(7)
        first = nn.Linear(4, 5)
        second = nn.Linear(4, 5)
        batch = torch.randn(6, 4)
        labels = torch.tensor([0, 1, 2, 3, 4, 1])

        def take_step(model):
            opt = torch.optim.SGD(model.parameters(), lr=0.2)
            loss = F.cross_entropy(model(batch), labels)
            loss.backward()
            opt.step()

        take_step(first)
        saved = {k: v.detach().clone() for k, v in first.state_dict().items()}
        nxt = torch.randn(6, 4)
        nxt_labels = torch.tensor([1, 1, 0, 2, 3, 4])

        def score(model):
            return F.cross_entropy(model(nxt), nxt_labels)

        left = score_resumed(second, saved, score)
        third = nn.Linear(4, 5)
        right = score_resumed(third, saved, score)
        self.assertTrue(torch.allclose(left, right))
        # A rank that took a different step does not match. The check can see a real difference.
        other = nn.Linear(4, 5)
        other.load_state_dict(saved)
        take_step(other)
        self.assertFalse(torch.allclose(score(other), left))


if __name__ == "__main__":
    unittest.main()
