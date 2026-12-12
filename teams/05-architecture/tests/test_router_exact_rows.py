"""Arm A7x (#892): A7's idle-row mask without the 1e-6 threshold.

moe.gate_over_chosen computes the gates as a softmax over the chosen experts' logits only: the same values as the
softmax renormalised over the chosen, but an expert no token chose is not in the graph, so its router row gets an
exactly-zero gradient. optim.mask_idle_rows "exact" then keeps rows whose gradient is exactly zero (weights and
momentum), as #919 keeps exactly-zero matrices, and updates every other row, however small its gradient.
"""
from pathlib import Path
import sys
import unittest

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.config import load_runtime, validate
from week2.model import MoE
from week2.optim import MUON, Muon, build_optimizer

D, E = 32, 8
ARMS = TEAM / "configs/arms/router_balance"


def moe(gate_over_chosen, gamma=0.001, **extra):
    torch.manual_seed(0)
    cfg = {"n_embd": D, "moe": {"num_experts": E, "top_k": 2, "num_shared": 1, "ffn_hidden": 48, "bias": False,
                                "bias_gamma": gamma, "gate_over_chosen": gate_over_chosen, **extra}}
    return MoE(cfg).train()


def tokens(n=64, seed=0):
    return torch.randn(n, D, generator=torch.Generator().manual_seed(seed)), torch.ones(n, dtype=torch.bool)


def router_grad(m, x, valid, unchosen=None):
    if unchosen is not None:
        with torch.no_grad():
            m.router_bias[unchosen] = -10.0          # probabilities are in [0, 1], so this expert is never chosen
    m.zero_grad()
    target = torch.randn(x.shape, generator=torch.Generator().manual_seed(1))
    (m(x, valid) * target).sum().backward()
    return m.router.weight.grad.clone()


class GateValueTests(unittest.TestCase):
    def test_same_output_with_balancing_without_and_in_the_sampling_window(self):
        x, valid = tokens()
        for gamma, sample, sbias in ((0.001, False, False), (0.0, False, False), (0.001, True, True), (0.001, True, False)):
            outs = []
            for goc in (False, True):
                m = moe(goc, gamma=gamma, route_sample_bias=sbias)
                m.route_sample = sample
                torch.manual_seed(5)                     # the same multinomial draws in the sampling window
                with torch.no_grad():
                    outs.append(m(x, valid))
            torch.testing.assert_close(outs[1], outs[0], rtol=1e-6, atol=1e-6, msg=f"gamma {gamma} sample {sample} {sbias}")

    def test_unchosen_expert_router_row_is_exactly_zero_only_with_the_switch(self):
        x, valid = tokens()
        g_old = router_grad(moe(False), x, valid, unchosen=3)
        g_new = router_grad(moe(True), x, valid, unchosen=3)
        self.assertTrue(torch.equal(g_new[3], torch.zeros_like(g_new[3])))
        self.assertFalse(torch.equal(g_old[3], torch.zeros_like(g_old[3])))   # rounding noise without it
        self.assertLess(g_old[3].norm() / g_old.norm(dim=1).max(), 1e-6)

    def test_every_unchosen_row_is_exactly_zero_in_every_routing_path(self):
        # 3 tokens x top-2 leave at least 2 of the 8 experts unchosen, without forcing anything.
        x, valid = tokens(3, seed=7)
        for gamma, sample, sbias in ((0.0, False, False), (0.001, False, False), (0.001, True, False), (0.001, True, True)):
            m = moe(True, gamma=gamma, route_sample_bias=sbias)
            m.route_sample = sample
            m.expert_load = torch.zeros(E, dtype=torch.long)
            torch.manual_seed(5)
            g = router_grad(m, x, valid)
            idle = (m.expert_load == 0).nonzero().flatten().tolist()
            self.assertGreaterEqual(len(idle), 2)
            for e in range(E):
                self.assertEqual(bool((g[e] == 0).all()), e in idle, f"expert {e}, {gamma} {sample} {sbias}")

    def test_chosen_rows_keep_their_gradient(self):
        x, valid = tokens()
        g_old = router_grad(moe(False), x, valid, unchosen=3)
        g_new = router_grad(moe(True), x, valid, unchosen=3)
        live = torch.ones(E, dtype=torch.bool)
        live[3] = False
        # atol 3e-7, not 1e-7 (29 Nov): the two gate paths round differently; on PyTorch 2.13 CPU, Windows, one of 224
        # entries differed by 1.49e-7 (relative 2e-4 on a small entry). The exactly-zero idle row is checked elsewhere.
        torch.testing.assert_close(g_new[live], g_old[live], rtol=1e-5, atol=3e-7)


class ExactMaskTests(unittest.TestCase):
    def test_zero_rows_are_kept_and_tiny_real_rows_still_update(self):
        p = torch.nn.Parameter(torch.randn(8, 32))
        opt = Muon([p], lr=0.02, **MUON, mask_idle_rows="exact")
        p.grad = torch.randn(8, 32)
        opt.step()
        w, buf = p.detach().clone(), opt.state[p]["buf"].clone()
        g = torch.randn(8, 32)
        g[5] = 0.0                                       # an idle router row: exactly zero with gate_over_chosen
        g[6] = g[6] / g[6].norm() * g.norm(dim=1).max() * 1e-9   # a real row far below A7's 1e-6 threshold
        p.grad = g
        opt.step()
        self.assertTrue(torch.equal(p[5], w[5]))
        self.assertTrue(torch.equal(opt.state[p]["buf"][5], buf[5]))
        self.assertFalse(torch.equal(p[6], w[6]))
        self.assertFalse(torch.equal(opt.state[p]["buf"][6], buf[6]))

    def test_a_row_of_tiny_nonzero_values_is_live(self):
        p = torch.nn.Parameter(torch.randn(8, 32))
        opt = Muon([p], lr=0.02, **MUON, mask_idle_rows="exact")
        g = torch.randn(8, 32)
        g[4] = 1e-30                                     # its fp32 norm underflows to 0; it is still not all zero
        p.grad = g
        opt.step()
        self.assertTrue(bool(opt.state[p]["buf"][4].ne(0).any()))

    def test_the_threshold_mode_freezes_the_tiny_real_row(self):
        # The difference from A7: A7's relative 1e-6 threshold also freezes a real row at 1e-9 of the largest.
        p = torch.nn.Parameter(torch.randn(8, 32))
        opt = Muon([p], lr=0.02, **MUON, mask_idle_rows=True)
        w = p.detach().clone()
        g = torch.randn(8, 32)
        g[6] = g[6] / g[6].norm() * g.norm(dim=1).max() * 1e-9
        p.grad = g
        opt.step()
        self.assertTrue(torch.equal(p[6], w[6]))

    def test_without_zero_rows_it_is_the_plain_update_bit_for_bit(self):
        torch.manual_seed(3)
        w0 = torch.randn(8, 32)
        p, q = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
        a, b = Muon([p], lr=0.02, **MUON, mask_idle_rows="exact"), Muon([q], lr=0.02, **MUON)
        for _ in range(3):
            g = torch.randn(8, 32)
            p.grad, q.grad = g.clone(), g.clone()
            a.step()
            b.step()
        self.assertTrue(torch.equal(p, q))

    def test_live_rows_match_the_reference_with_the_zero_row_removed(self):
        # Review check 1, with momentum: after a step with every row live, row 3 goes idle. The live rows must get
        # exactly the plain update of the matrix without row 3 and with the same momentum, so row 3's stale momentum
        # must not reach Newton-Schulz. Without the mask they differ (checked below).
        torch.manual_seed(2)
        keep = [i for i in range(8) if i != 3]
        for mode in ("exact", True, False):
            p = torch.nn.Parameter(torch.randn(8, 32, generator=torch.Generator().manual_seed(11)))
            opt = Muon([p], lr=0.02, **MUON, mask_idle_rows=mode)
            p.grad = torch.randn(8, 32, generator=torch.Generator().manual_seed(12))
            opt.step()
            w1, buf = p.detach().clone(), opt.state[p]["buf"].clone()
            g = torch.randn(8, 32, generator=torch.Generator().manual_seed(13))
            g[3] = 0.0
            p.grad = g.clone()
            opt.step()
            q = torch.nn.Parameter(w1[keep].clone())
            ref = Muon([q], lr=0.02, **MUON)
            ref.state[q]["buf"] = buf[keep].clone()
            q.grad = g[keep].clone()
            ref.step()
            if mode:
                self.assertTrue(torch.equal(p[keep], q), mode)
                self.assertTrue(torch.equal(p[3], w1[3]), mode)
            else:
                self.assertFalse(torch.allclose(p[keep], q, atol=1e-5))


class EndToEndTests(unittest.TestCase):
    def step_pair(self, goc, mode, skip):
        """Step 1 with every expert in use, step 2 with expert 3 unchosen: (router row 3, expert 3's gate) changed?"""
        m = moe(goc)
        mats = [p for p in m.parameters() if p.ndim == 2]
        opt = Muon(mats, lr=0.02, **MUON, skip_zero_grad=skip, mask_idle_rows=mode)
        x, valid = tokens(256)
        router_grad(m, x, valid)
        opt.step()
        row, gate = m.router.weight[3].detach().clone(), m.experts[3].gate.weight.detach().clone()
        router_grad(m, x, valid, unchosen=3)
        opt.step()
        return (not torch.equal(m.router.weight[3], row), not torch.equal(m.experts[3].gate.weight, gate))

    def test_idle_expert_and_its_router_row_stay_put_only_with_a7x(self):
        # Since #919 merged (9fc2fb0d), main's Muon skips every all-zero gradient, so main keeps the idle expert's
        # matrices and the A6 switch changes nothing. The idle expert's router row still moves without A7x.
        self.assertEqual(self.step_pair(False, False, False), (True, False))       # main: the router row moves
        self.assertEqual(self.step_pair(False, False, True), (True, False))        # A6: the same as main
        self.assertEqual(self.step_pair(True, "exact", True), (False, False))      # A7x: neither moves


class RouterOnlyTests(unittest.TestCase):
    """build_optimizer gives A7x's row mask to the MoE routers only; every other matrix keeps the plain update."""

    OPT = {"name": "muon", "lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0, "muon_lr": 0.02,
           "skip_zero_grad": True, "mask_idle_rows": "exact"}

    def model(self):
        torch.manual_seed(0)
        block = torch.nn.Module()
        block.moe = moe(True)
        block.extra = torch.nn.Linear(D, D, bias=False)   # a matrix that is not a router
        net = torch.nn.Module()
        net.blocks = torch.nn.ModuleList([block])          # Muon takes blocks.* matrices on this branch
        net.gain = torch.nn.Parameter(torch.ones(D))       # AdamW's 1D group
        net.moe, net.extra = block.moe, block.extra        # short names for the tests (same modules)
        return net

    def test_only_the_router_is_row_masked(self):
        net = self.model()
        muon = dict(build_optimizer(net, self.OPT).named)["muon"]
        self.assertEqual(muon._row_mask_ids, {id(net.moe.router.weight)})
        a7 = dict(build_optimizer(net, {**self.OPT, "mask_idle_rows": True}).named)["muon"]
        self.assertIsNone(a7._row_mask_ids)              # A7 itself is unchanged: every matrix

    def test_a_zero_row_elsewhere_still_takes_the_plain_update(self):
        net = self.model()
        muon = dict(build_optimizer(net, self.OPT).named)["muon"]
        for q in net.parameters():
            q.grad = torch.randn_like(q)
        muon.step()                                      # momentum everywhere
        w = net.extra.weight.detach().clone()
        r = net.moe.router.weight.detach().clone()
        for q in net.parameters():
            q.grad = torch.randn_like(q)
        net.extra.weight.grad[2] = 0.0                   # not a router: no row mask
        net.moe.router.weight.grad[3] = 0.0              # router: row 3 kept
        muon.step()
        self.assertFalse(torch.equal(net.extra.weight[2], w[2]))
        self.assertTrue(torch.equal(net.moe.router.weight[3], r[3]))
        self.assertFalse(torch.equal(net.moe.router.weight[0], r[0]))

    def test_other_matrices_get_exactly_the_plain_update(self):
        torch.manual_seed(4)
        nets = [self.model(), self.model()]
        opts = [dict(build_optimizer(nets[0], self.OPT).named)["muon"],
                dict(build_optimizer(nets[1], {**self.OPT, "mask_idle_rows": False}).named)["muon"]]
        for _ in range(2):
            grads = {n: torch.randn_like(q) for n, q in nets[0].named_parameters()}
            for net, opt in zip(nets, opts):
                for n, q in net.named_parameters():
                    q.grad = grads[n].clone()
                opt.step()
        for (n, a), (_, b) in zip(nets[0].named_parameters(), nets[1].named_parameters()):
            if a.ndim == 2:
                self.assertTrue(torch.equal(a, b), n)


class ConfigTests(unittest.TestCase):
    def test_exact_is_accepted_and_checked(self):
        c = load_runtime(ARMS / "guard_row_mask_exact.yaml")
        self.assertEqual(validate(c), [])
        c["optim"]["mask_idle_rows"] = "yes"
        self.assertTrue(any("mask_idle_rows" in e for e in validate(c)))
        c = load_runtime(ARMS / "guard_row_mask_exact.yaml")
        c["model"]["moe"]["gate_over_chosen"] = False
        self.assertTrue(any("gate_over_chosen" in e for e in validate(c)))
        c["model"]["moe"]["gate_over_chosen"] = "yes"
        self.assertTrue(any("gate_over_chosen must be true or false" in e for e in validate(c)))
        c = load_runtime(ARMS / "guard_row_mask_exact.yaml")
        c["optim"]["skip_zero_grad"] = False
        self.assertTrue(any("needs optim.skip_zero_grad" in e for e in validate(c)))
        c = load_runtime(ARMS / "guard_row_mask_exact.yaml")
        c["optim"]["router_on_muon"] = False
        self.assertTrue(any("needs the router on Muon" in e for e in validate(c)))

    def test_a7x_is_a7_with_exactly_the_two_switches(self):
        for new, old in (("guard_row_mask_exact", "guard_row_mask"),
                         ("sample_window_bias_guard_mask_exact", "sample_window_bias_guard_mask")):
            a, b = load_runtime(ARMS / f"{new}.yaml"), load_runtime(ARMS / f"{old}.yaml")
            self.assertEqual(validate(a), [], new)
            self.assertEqual(a["optim"]["mask_idle_rows"], "exact")
            self.assertTrue(a["model"]["moe"]["gate_over_chosen"])
            a["optim"]["mask_idle_rows"] = True
            del a["model"]["moe"]["gate_over_chosen"]
            a.pop("intended", None)
            b.pop("intended", None)
            self.assertEqual(a["model"], b["model"], new)
            self.assertEqual(a["optim"], b["optim"], new)
            self.assertEqual(a["run"], b["run"], new)

    def test_default_is_off(self):
        self.assertFalse(moe(False).gate_over_chosen)
        torch.manual_seed(0)
        m = MoE({"n_embd": D, "moe": {"num_experts": E, "top_k": 2, "num_shared": 1, "ffn_hidden": 48,
                                      "bias": False, "bias_gamma": 0.001}})
        self.assertFalse(m.gate_over_chosen)


if __name__ == "__main__":
    unittest.main()
