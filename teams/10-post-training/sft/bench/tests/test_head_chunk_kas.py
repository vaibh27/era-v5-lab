"""V6-PT-002: the chunked SFT head keeps the selected head's call contract. A head with a dropped correction (KAS with tok_dropout > 0 in training)
draws it ONCE per logical forward and hands the same mask to every chunk, so the loss does not depend on the chunk size and the backward recompute
draws nothing; the vocabulary width comes from the head's metadata, so no one-position forward runs to discover it."""
import importlib.util
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]
TEAM5 = HERE.parents[2] / "05-architecture" / "harness"
spec = importlib.util.spec_from_file_location("g10_bench_train_v6", HERE / "train.py")
bench = importlib.util.module_from_spec(spec)
sys.modules["g10_bench_train_v6"] = bench
spec.loader.exec_module(bench)
IGNORE = bench.IGNORE
sys.path.insert(0, str(TEAM5))
try:
    from week2.kas_v2 import FIXTURE, KASCodec, KASHead
    import numpy as np
    HAVE_KAS = True
except Exception:       # the architecture harness is not importable here
    HAVE_KAS = False


class Counting(nn.Module):
    """Wraps a head and records the number of positions of every call; it keeps the head's metadata and its dropped-correction interface."""

    def __init__(self, head):
        super().__init__()
        self.head, self.sizes, self.corrections = head, [], []
        self.out_features = getattr(head, "out_features", None)
        if hasattr(head, "dropped_correction"):
            self.dropped_correction = head.dropped_correction

    def forward(self, h, correction=None):
        self.sizes.append(int(h.size(0)))
        self.corrections.append(correction)
        return self.head(h) if correction is None else self.head(h, correction)


@unittest.skipUnless(HAVE_KAS, "the architecture harness is not importable")
class KASHeadChunking(unittest.TestCase):
    def setUp(self):
        z = np.load(FIXTURE, allow_pickle=False)
        self.rows, self.lengths = torch.from_numpy(z["bytes"].copy()), torch.from_numpy(z["lengths"].copy()).long()
        z.close()
        self.codec = KASCodec()
        self.n, self.d = 11, 32
        g = torch.Generator().manual_seed(3)
        self.h = torch.randn(self.n, self.d, dtype=torch.float64, generator=g)
        self.vocab = len(self.rows)
        self.lbl = torch.randint(0, self.vocab, (self.n,), generator=g)

    def head(self, dropout=0.3, training=True):
        torch.manual_seed(5)
        head = KASHead(self.rows, self.lengths, self.d, self.codec, tok_dropout=dropout).double()
        head.train(training)
        return head

    def budget(self, positions):
        return 4 * self.vocab * positions

    def run_loss(self, head, positions, seed=11):
        h = self.h.clone().requires_grad_(True)
        torch.manual_seed(seed)
        total, cnt = bench.chunked_head_nll(head, h, self.lbl, budget_bytes=self.budget(positions))
        total.backward()
        grads = {n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None}
        return total.detach(), cnt, h.grad.clone(), grads

    def test_the_loss_and_every_gradient_do_not_depend_on_the_chunk_size_with_dropout_on(self):
        ref = self.run_loss(self.head(), self.n)                       # one chunk: the unchunked reference
        for positions in (1, 3, 4, 7):
            got = self.run_loss(self.head(), positions)
            self.assertEqual(got[1], ref[1])
            self.assertTrue(torch.allclose(got[0], ref[0], rtol=1e-10), (positions, got[0], ref[0]))
            self.assertTrue(torch.allclose(got[2], ref[2], rtol=1e-8, atol=1e-12), positions)
            self.assertEqual(sorted(got[3]), sorted(ref[3]))
            for name in ref[3]:
                self.assertTrue(torch.allclose(got[3][name], ref[3][name], rtol=1e-8, atol=1e-12), (positions, name))

    def test_dropout_is_in_effect_and_off_it_equals_the_plain_forward(self):
        on = self.run_loss(self.head(0.3), self.n)[0]
        off = self.run_loss(self.head(0.0), self.n)[0]
        self.assertNotEqual(float(on), float(off))
        plain = self.head(0.0, training=False)
        total, _ = bench.masked_nll_sum(plain(self.h)[None], self.lbl[None])
        self.assertTrue(torch.allclose(self.run_loss(self.head(0.3, training=False), 3)[0], total.detach(), rtol=1e-10))
        self.assertTrue(torch.allclose(self.run_loss(self.head(0.0), 3)[0], total.detach(), rtol=1e-10))

    def test_the_correction_is_drawn_once_and_shared_by_every_chunk_and_the_backward_draws_none(self):
        head = Counting(self.head())
        h = self.h.clone().requires_grad_(True)
        torch.manual_seed(2)
        total, _ = bench.chunked_head_nll(head, h, self.lbl, budget_bytes=self.budget(3))
        after_forward = torch.get_rng_state()
        self.assertEqual(head.sizes, [3, 3, 3, 2])                       # one call per chunk: no width-discovery forward
        self.assertTrue(all(c is head.corrections[0] and c is not None for c in head.corrections))
        total.backward()
        self.assertTrue(torch.equal(torch.get_rng_state(), after_forward))   # the recompute used the passed correction and drew nothing
        self.assertEqual(len(head.sizes), 8)                              # four forward chunks and four recomputed ones
        self.assertEqual(sorted(set(head.sizes[4:])), [2, 3])

    def test_no_width_discovery_forward_when_the_head_states_its_width(self):
        head = Counting(self.head(0.0))
        bench.chunked_head_nll(head, self.h[:1], self.lbl[:1], budget_bytes=self.budget(5))
        self.assertEqual(head.sizes, [1])                                  # the one real call, not a probe plus the real one

    def test_a_head_that_states_no_width_still_works_through_the_probe_and_says_so(self):
        class Silent(nn.Module):
            def __init__(self, v, d):
                super().__init__()
                self.lin = nn.Linear(d, v, bias=False).double()

            def forward(self, h):
                return self.lin(h)
        head = Silent(self.vocab, self.d)
        total, cnt = bench.chunked_head_nll(head, self.h, self.lbl, budget_bytes=self.budget(4))
        self.assertEqual(cnt, self.n)
        self.assertTrue(torch.isfinite(total))


class DenseHeadStaysUnchanged(unittest.TestCase):
    def test_a_head_without_a_correction_is_called_with_the_hidden_only(self):
        seen = []

        class Dense(nn.Module):
            def __init__(self):
                super().__init__()
                self.out_features = 20
                self.lin = nn.Linear(6, 20, bias=False).double()

            def forward(self, h, *rest):
                seen.append(len(rest))
                return self.lin(h)
        h, y = torch.randn(9, 6, dtype=torch.float64), torch.randint(0, 20, (9,))
        bench.chunked_head_nll(Dense(), h, y, budget_bytes=4 * 20 * 4)
        self.assertEqual(set(seen), {0})


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_KAS, "the architecture harness is not importable")
class DropoutOffGradients(KASHeadChunking):
    def test_with_dropout_off_the_loss_and_every_gradient_equal_the_unchunked_ones(self):
        ref = self.run_loss(self.head(0.0), self.n)
        for positions in (1, 4):
            got = self.run_loss(self.head(0.0), positions)
            self.assertTrue(torch.allclose(got[0], ref[0], rtol=1e-10))
            self.assertTrue(torch.allclose(got[2], ref[2], rtol=1e-8, atol=1e-12))
            self.assertEqual(sorted(got[3]), sorted(ref[3]))
            for name in ref[3]:
                self.assertTrue(torch.allclose(got[3][name], ref[3][name], rtol=1e-8, atol=1e-12), (positions, name))


class HeadCanary(unittest.TestCase):
    """V7-PT-002: the final-width canary reports the peak that was measured, the recompute and total head time and the paid target throughput, and
    never presents the chunk's logits as a total-memory bound."""

    def setUp(self):
        torch.manual_seed(0)
        self.head = nn.Linear(8, 50, bias=False).double()
        self.h = torch.randn(37, 8, dtype=torch.float64)
        self.y = torch.randint(0, 50, (37,))
        self.y[::5] = IGNORE

    def test_the_report_has_the_measured_peak_the_times_and_the_throughput(self):
        keep = self.y != IGNORE
        r = bench.head_canary(self.head, self.h[keep], self.y[keep], budget_bytes=4 * 50 * 6)
        self.assertEqual(r["targets"], int(keep.sum()))
        self.assertEqual(r["vocab"], 50)
        self.assertEqual(r["chunk_positions"], 6)
        self.assertEqual(r["chunks"], -(-int(keep.sum()) // 6))
        self.assertEqual(r["chunk_logits_bytes"], 6 * 50 * 4)
        self.assertEqual(r["peak_memory_kind"], "process resident set")                    # no device allocator on this run
        self.assertGreater(r["peak_memory_bytes"], 0)
        for key in ("forward_s", "backward_s", "recompute_forward_s", "head_total_s"):
            self.assertGreater(r[key], 0.0, key)
        self.assertGreater(r["targets_per_second"], 0.0)
        self.assertFalse(r["chunk_logits_bytes_is_a_memory_bound"])
        self.assertIn("not a total-memory bound", r["note"])

    def test_a_non_finite_loss_is_refused_not_reported(self):
        h = self.h.clone()
        h[1, 0] = float("nan")
        keep = self.y != IGNORE
        with self.assertRaises(ValueError):
            bench.head_canary(self.head, h[keep], self.y[keep])

    def test_no_targets_is_refused(self):
        with self.assertRaises(ValueError):
            bench.head_canary(self.head, self.h[:0], self.y[:0])
