"""Lab 5 item 11: the needle test's own construction, checked with predictors that need no model."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("needle", TEAM / "lab5/long_context/needle.py")
needle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(needle)

V, KL, VL = 64, 3, 2


def oracle(ids, positions):
    """Looks for the final key earlier in the sequence and copies the value after it; uniform if absent."""
    x = ids[0].tolist()
    tail = KL + VL
    key = x[-tail:-VL]
    out = torch.zeros(len(positions), V)
    found = None
    for s in range(0, len(x) - 2 * tail + 1):
        if x[s:s + KL] == key:
            found = s
            break
    for i, p in enumerate(positions):
        j = p - (len(x) - VL)
        if found is None:
            continue
        out[i, x[found + KL + j]] = 50.0
    return out


def uniform(ids, positions):
    return torch.zeros(len(positions), V)


class NeedleTests(unittest.TestCase):
    def test_episode_layout_and_key_is_unique(self):
        rng = np.random.default_rng(1)
        r = needle.ranges(V)
        for depth in (0.0, 0.5, 1.0):
            ids, pos = needle.episode(200, depth, V, rng, KL, VL)
            self.assertEqual(len(ids), 200)
            self.assertEqual(pos, [198, 199])
            keys = [i for i in range(200 - KL + 1) if all(r["key"][0] <= t < r["key"][1] for t in ids[i:i + KL])]
            self.assertEqual(len(keys), 2)  # the needle and the query, nothing else in the key range
            # the needle holds the same value that is asked for at the end
            s = keys[0]
            self.assertEqual(list(ids[s + KL:s + KL + VL]), list(ids[-VL:]))

    def test_no_needle_has_only_the_query_key(self):
        rng = np.random.default_rng(1)
        r = needle.ranges(V)
        ids, _ = needle.episode(200, 0.5, V, rng, KL, VL, needle=False)
        n = sum(r["key"][0] <= t < r["key"][1] for t in ids[:-(KL + VL)])
        self.assertEqual(n, 0)

    def test_oracle_scores_one_and_collapses_to_chance_without_needle(self):
        res = needle.evaluate(oracle, 64, V, multiples=(1, 4), depths=(0.1, 0.9), episodes=6)
        for c in res["cells"]:
            if c["needle"]:
                self.assertEqual(c["acc"], 1.0)
            else:
                self.assertLess(c["acc"], 0.5)

    def test_uniform_model_sits_at_chance(self):
        res = needle.evaluate(uniform, 64, V, multiples=(1,), depths=(0.5,), episodes=4)
        r = needle.ranges(V)
        n = r["value"][1] - r["value"][0]
        for c in res["cells"]:
            self.assertAlmostEqual(c["nll"], np.log(n), places=5)
        self.assertAlmostEqual(res["chance_acc"], 1 / n)

    def test_seeded_and_short_length_rejected(self):
        a = needle.evaluate(uniform, 64, V, multiples=(1,), depths=(0.5,), episodes=3, seed=5)
        b = needle.evaluate(uniform, 64, V, multiples=(1,), depths=(0.5,), episodes=3, seed=5)
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            needle.episode(10, 0.5, V, np.random.default_rng(0), KL, VL)

    def test_week2_model_adapter_runs_and_aligns_positions(self):
        model, vocab = needle._selftest_model(1234)
        predict = needle.model_predictor(model)
        ids = torch.randint(0, vocab, (1, 24))
        with torch.no_grad():
            got = predict(ids, [22, 23])
            full = model.head(model.hidden(ids, torch.ones_like(ids, dtype=torch.bool)))[0]
        # row i predicts token p from the hidden state at p - 1
        self.assertTrue(torch.allclose(got, full[[21, 22]], atol=1e-5))

    def test_selftest_cli_runs_at_chance_on_random_model(self):
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(needle.main(["--selftest", "--train-len", "32", "--episodes", "2", "--multiples", "1", "2"]), 0)
        self.assertIn("chance accuracy", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
