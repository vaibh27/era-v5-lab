"""V5-PT-001: the SFT head and loss are bounded per chunk of supervised positions and equal the unchunked loss and gradient."""
import importlib.util
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("g10_bench_train_v5", HERE / "train.py")
bench = importlib.util.module_from_spec(spec)
sys.modules["g10_bench_train_v5"] = bench
spec.loader.exec_module(bench)
IGNORE = bench.IGNORE


class Recorder(nn.Module):
    def __init__(self, d, v):
        super().__init__()
        self.lin = nn.Linear(d, v, bias=False)
        self.sizes = []

    @property
    def weight(self):
        return self.lin.weight

    def forward(self, h):
        self.sizes.append(int(h.size(0)))
        return self.lin(h)


class HeadChunk(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.d, self.v, self.n = 8, 50, 37
        self.head = Recorder(self.d, self.v).double()
        self.h = torch.randn(self.n, self.d, dtype=torch.float64, requires_grad=True)
        self.lbl = torch.randint(0, self.v, (self.n,))
        self.lbl[::5] = IGNORE

    def reference(self):
        h = self.h.detach().clone().requires_grad_(True)
        head = Recorder(self.d, self.v).double()
        head.load_state_dict(self.head.state_dict())
        keep = self.lbl != IGNORE
        total, cnt = bench.masked_nll_sum(head(h[keep])[None], self.lbl[keep][None])
        total.backward()
        return total.detach(), cnt, h.grad.clone(), head.lin.weight.grad.clone()

    def test_value_and_gradient_equal_the_unchunked_sum_and_no_chunk_exceeds_the_budget(self):
        keep = self.lbl != IGNORE
        ref_total, ref_cnt, ref_gh, ref_gw = self.reference()
        budget = 4 * self.v * 3                                   # three positions of float32 logits
        total, cnt = bench.chunked_head_nll(self.head, self.h[keep], self.lbl[keep], budget_bytes=budget)
        total.backward()
        self.assertEqual(cnt, ref_cnt)
        self.assertTrue(torch.allclose(total.detach(), ref_total, rtol=1e-12))
        self.assertTrue(torch.allclose(self.h.grad, ref_gh, rtol=1e-10, atol=1e-12))
        self.assertTrue(torch.allclose(self.head.lin.weight.grad, ref_gw, rtol=1e-10, atol=1e-12))
        self.assertLessEqual(max(self.head.sizes), 3, self.head.sizes)   # the forward AND the recomputation in backward stay within the chunk
        self.assertGreater(len(self.head.sizes), int(keep.sum()) // 3)

    def test_the_chunk_size_follows_the_vocabulary_so_a_final_width_row_is_bounded(self):
        v = 1_287_967
        cap = bench.head_chunk_positions(v)
        self.assertLessEqual(cap * v * 4, bench.HEAD_CHUNK_BYTES)
        self.assertLess(cap, 2047 // 4)                                  # a 2,047-target row is split in many chunks, not one 9.8 GiB buffer
        self.assertGreaterEqual(bench.head_chunk_positions(10 ** 12), 1)

    def test_target_nll_sum_uses_the_chunked_head(self):
        import inspect
        self.assertIn("chunked_head_nll", inspect.getsource(bench.target_nll_sum))

    def test_no_targets_gives_zero(self):
        t, c = bench.chunked_head_nll(self.head, self.h[:0], self.lbl[:0])
        self.assertEqual(c, 0)
        self.assertEqual(float(t.detach()), 0.0)


if __name__ == "__main__":
    unittest.main()
