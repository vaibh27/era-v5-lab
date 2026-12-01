"""T4 recipe test switches (#893): output z-loss (run.z_loss_weight) and its mean-z log."""
from pathlib import Path
import sys
import unittest

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
import train_week2  # noqa: E402
from week2.config import load_runtime, validate  # noqa: E402

ARM = TEAM / "configs/arms/dryrun2.yaml"


class Tiny(torch.nn.Module):
    """hidden() and head() like the trainer's model, small enough to check by hand."""

    def __init__(self, vocab=11, width=6):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(vocab, width)
        self.head = torch.nn.Linear(width, vocab)

    def hidden(self, ids, scored):
        return self.emb(ids)


class ZLossTests(unittest.TestCase):
    def batch(self):
        ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        targets = torch.tensor([[2, 3, -100, 5, 6], [7, -100, 9, 10, 1]])
        return ids, targets

    def test_nll_matches_the_plain_loss(self):
        m, (ids, targets) = Tiny(), self.batch()
        nll, _, _ = train_week2.scored_ntp_and_z(m, ids, targets)
        self.assertTrue(torch.allclose(nll, train_week2.scored_ntp_loss(m, ids, targets)))

    def test_packed_rows_pass_their_segments(self):
        """With packed rows (#890) the z-loss path hands the model the same segments as the plain loss."""

        class Seen(Tiny):
            def hidden(self, ids, scored, segments=None):
                self.segments = segments
                return self.emb(ids) * (1.0 if segments is None else 2.0)

        m, (ids, targets) = Seen(), self.batch()
        segments = (torch.ones_like(ids, dtype=torch.int32), torch.arange(5).repeat(2, 1).to(torch.int32))
        nll, _, _ = train_week2.scored_ntp_and_z(m, ids, targets, segments)
        self.assertIs(m.segments, segments)
        self.assertTrue(torch.allclose(nll, train_week2.scored_ntp_loss(m, ids, targets, segments)))

    def test_z_is_logsumexp_over_scored_tokens_only(self):
        m, (ids, targets) = Tiny(), self.batch()
        _, z_sum, z2_sum = train_week2.scored_ntp_and_z(m, ids, targets)
        logits = m.head(m.emb(ids))[targets != -100]
        z = torch.logsumexp(logits, dim=-1)
        self.assertEqual(int((targets != -100).sum()), 8)
        self.assertTrue(torch.allclose(z_sum, z.sum()))
        self.assertTrue(torch.allclose(z2_sum, (z * z).sum()))

    def test_z_grows_when_all_scores_shift_up_and_the_nll_does_not(self):
        # z-loss penalises the common level of the scores, which the softmax (and so the NLL) ignores.
        m, (ids, targets) = Tiny(), self.batch()
        nll0, z0, _ = train_week2.scored_ntp_and_z(m, ids, targets)
        with torch.no_grad():
            m.head.bias += 5.0
        nll1, z1, _ = train_week2.scored_ntp_and_z(m, ids, targets)
        self.assertTrue(torch.allclose(nll0, nll1, atol=1e-5))
        self.assertTrue(torch.allclose(z1 - z0, torch.tensor(5.0 * 8), atol=1e-4))

    def test_the_z_loss_gradient_pulls_the_level_down(self):
        m, (ids, targets) = Tiny(), self.batch()
        _, _, z2 = train_week2.scored_ntp_and_z(m, ids, targets)
        z2.backward()
        # Raising every score raises z, so the gradient on the shared bias level is positive.
        self.assertGreater(float(m.head.bias.grad.sum()), 0.0)


class ConfigTests(unittest.TestCase):
    def test_absent_is_off_and_valid(self):
        c = load_runtime(ARM)
        self.assertNotIn("z_loss_weight", c["run"])
        self.assertEqual(validate(c), [])

    def test_zero_and_positive_are_valid(self):
        for w in (0.0, 1e-4):
            c = load_runtime(ARM)
            c["run"]["z_loss_weight"] = w
            self.assertEqual(validate(c), [])

    def test_bad_values_are_refused(self):
        for w in (-1e-4, "1e-4", None):
            c = load_runtime(ARM)
            c["run"]["z_loss_weight"] = w
            self.assertTrue(any("z-loss" in e for e in validate(c)), w)
        c = load_runtime(ARM)
        c["run"]["z_loss_weight"] = 1e-4
        c["run"]["tst"] = True
        self.assertTrue(any("TST" in e for e in validate(c)))


sys.path.insert(0, str(TEAM / "lab5" / "recipe_and_gates"))
import average_weights  # noqa: E402


class AverageTests(unittest.TestCase):
    def test_floats_are_averaged_and_integers_copied(self):
        rows = torch.tensor([1, 2, 3], dtype=torch.uint8)
        states = [{"w": torch.tensor([0.50, 1.0]), "rows": rows.clone()},
                  {"w": torch.tensor([0.54, 2.0]), "rows": rows.clone()},
                  {"w": torch.tensor([0.46, 3.0]), "rows": rows.clone()}]
        out = average_weights.average(states)
        self.assertTrue(torch.allclose(out["w"], torch.tensor([0.50, 2.0])))
        self.assertTrue(torch.equal(out["rows"], rows))
        self.assertEqual(out["w"].dtype, torch.float32)

    def test_mismatches_are_refused(self):
        a = {"w": torch.zeros(2)}
        for b in ({"v": torch.zeros(2)}, {"w": torch.zeros(3)}, {"w": torch.zeros(2, dtype=torch.float64)}):
            with self.assertRaises(ValueError):
                average_weights.average([a, b])
        with self.assertRaises(ValueError):
            average_weights.average([{"r": torch.tensor([1])}, {"r": torch.tensor([2])}])
        with self.assertRaises(ValueError):
            average_weights.average([])


from week2.model import GQA  # noqa: E402


def attn(**extra):
    m = {"n_embd": 32, "n_head": 4, "n_kv_head": 2, "rope_theta": 10000.0, "n_layer": 1, "norm_eps": 1e-5}
    m.update(extra)
    torch.manual_seed(0)
    return GQA(m)


def tracked(**extra):
    """An attention layer with the screen-only score tracking on."""
    return attn(track_attn_scores=True, **extra)


class QKNormTests(unittest.TestCase):
    def test_off_adds_no_weights_and_records_nothing(self):
        a = attn()
        self.assertFalse(any("norm" in k for k in a.state_dict()))
        a.train()
        a(torch.randn(2, 5, 32))
        self.assertIsNone(a.max_score)

    def test_on_adds_two_norms_per_layer(self):
        keys = sorted(k for k in attn(qk_norm=True).state_dict() if "norm" in k)
        self.assertEqual(keys, ["k_norm.weight", "q_norm.weight"])

    def test_norm_bounds_the_scores_when_queries_grow(self):
        x = torch.randn(2, 5, 32)
        results = {}
        for qk in (False, True):
            a = tracked(qk_norm=qk)
            a.train()
            a(x)
            before = a.max_score
            a.max_score = None
            with torch.no_grad():
                a.q.weight.mul_(100.0)
            a(x)
            results[qk] = (before, a.max_score)
        self.assertGreater(results[False][1], 50 * results[False][0])          # unbounded without the norm
        self.assertAlmostEqual(results[True][1], results[True][0], places=3)    # unchanged with it

    def test_max_score_is_the_step_maximum_and_resets(self):
        a = tracked(qk_norm=False)
        a.train()
        a(torch.randn(1, 5, 32))
        first = a.max_score
        a(10 * torch.randn(1, 5, 32))
        self.assertGreaterEqual(a.max_score, first)
        self.assertFalse(a.eval().training)
        a.max_score = None
        a(torch.randn(1, 5, 32))
        self.assertIsNone(a.max_score)          # evaluation forwards are not recorded

    def test_config_accepts_bools_only(self):
        c = load_runtime(TEAM / "configs/arms/recipe/qk_norm.yaml")
        self.assertIs(c["model"]["qk_norm"], True)
        self.assertEqual(validate(c), [])
        c["model"]["qk_norm"] = "yes"
        self.assertTrue(any("qk_norm" in e for e in validate(c)))

    def test_score_tracking_is_an_explicit_screen_only_switch(self):
        # qk_norm alone no longer turns tracking on (TSAI's review of #893): it syncs the device in every layer
        for qk in (False, True):
            a = attn(qk_norm=qk)
            a.train()
            a(torch.randn(1, 5, 32))
            self.assertIsNone(a.max_score)
        for arm in ("qk_norm", "control_scores"):
            c = load_runtime(TEAM / f"configs/arms/recipe/{arm}.yaml")
            self.assertIs(c["model"]["track_attn_scores"], True)
            self.assertEqual(validate(c), [])
        c["model"]["track_attn_scores"] = "on"
        self.assertTrue(any("track_attn_scores" in e for e in validate(c)))
        self.assertNotIn("track_attn_scores", load_runtime(TEAM / "configs/arms/recipe/control.yaml")["model"])


if __name__ == "__main__":
    unittest.main()
