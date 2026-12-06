"""T05 R3 on the production MoE: era-v5-review-team-12 v5/model/moe.py (298fc84), CPU.

TSAI (on #1291, 4 Dec 01:58): retarget the router tests to production moe.py (sigmoid scores, top-8, the bias updated
once per optimizer step). These tests do that. They build the production MoERouter / MoEFFN with production's expert
count and top-k (96 experts, top-8) at a small width so they run on a CPU; one test builds the full default sizes
(d_model 4096, expert hidden 1024, shared hidden 2048) on the meta device, names and shapes only. The widths in SMALL are
test values, not production; the tests hold for any width, and every run prints the values it used.

moe.py is loaded from $V5_REVIEW12, else ../era-v5-review-team-12 beside the lab clone, else tests/r3_pin/moe.py (a copy
of 298fc84). Every source is hash-checked against MOE_SHA256 (LF line endings), so a changed moe.py is refused, not
silently tested. The optimizer-group test needs era-v5-review-team-05 (v5/optim/groups.py): $V5_REVIEW, else
../era-v5-review-05; it skips without it.

    python -m pytest teams/05-architecture/tests/test_r3_production_moe.py -v -s
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import unittest

import torch

TEAM = Path(__file__).resolve().parents[1]
BESIDE = TEAM.parents[2]                                   # the folder that holds the lab clone
MOE_SHA256 = "e9d4a890638fd893d250cd337afebee5d639aba10883e8c3127cfca896b8cf2e"   # v5/model/moe.py at 298fc84, LF


def _load_moe():
    """production moe.py, from the first source that exists; refused if its sha256 is not MOE_SHA256."""
    candidates = [Path(os.environ["V5_REVIEW12"]) / "v5/model/moe.py"] if os.environ.get("V5_REVIEW12") else []
    candidates += [BESIDE / "era-v5-review-team-12/v5/model/moe.py", TEAM / "tests/r3_pin/moe.py"]
    path = next(p for p in candidates if p.exists())
    sha = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if sha != MOE_SHA256:
        raise RuntimeError(f"{path}: sha256 {sha}, the tests were written for {MOE_SHA256} (298fc84)")
    spec = importlib.util.spec_from_file_location("production_moe", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["production_moe"] = mod                    # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod, path


moe, MOE_PATH = _load_moe()
SMALL = dict(d_model=64, d_hidden=32, d_shared_hidden=64)  # production's 96 experts and top-8; a CPU width
E, K = moe.MoEConfig().num_experts, moe.MoEConfig().top_k
GAMMA = moe.MoEConfig().bias_update_rate
B, T = 2, 64
print(f"\n[R3 production] moe.py from {MOE_PATH} (sha256 {MOE_SHA256[:8]}); {E} experts, top-{K}, gamma {GAMMA}; width {SMALL}")


def cfg(**kw):
    return moe.MoEConfig(**{**SMALL, **kw})


def ffn(seed=0, **kw):
    torch.manual_seed(seed)
    return moe.MoEFFN(cfg(**kw)).train()


def router(seed=0, **kw):
    torch.manual_seed(seed)
    return moe.MoERouter(cfg(**kw)).train()


def x_in(seed=1, b=B, t=T, d=SMALL["d_model"]):
    return torch.randn(b, t, d, generator=torch.Generator().manual_seed(seed))


def scores_of(r, x):
    return torch.sigmoid(x.float() @ r.gate.weight.float().T)


class RouteTests(unittest.TestCase):
    def test_bias_changes_the_choice_not_the_gates(self):
        r, x = router(), x_in()
        with torch.no_grad():
            r.logit_bias[3] = 10.0                         # above any sigmoid gap: expert 3 is chosen for every token
            idx, w, _ = r(x)
        self.assertTrue((idx == 3).any(-1).all())
        s = scores_of(r, x).gather(-1, idx)                # the gates are the UNBIASED scores, normalised over the chosen 8
        self.assertTrue(torch.allclose(w, s / s.sum(-1, keepdim=True), atol=1e-7))
        self.assertTrue(torch.allclose(w.sum(-1), torch.ones(B, T)))

    def test_zero_bias_is_plain_top_k_on_sigmoid_scores(self):
        r, x = router(), x_in()
        with torch.no_grad():
            idx, _, _ = r(x)
        self.assertTrue(torch.equal(idx, scores_of(r, x).topk(K, -1).indices))

    def test_bias_is_a_persistent_buffer_with_no_gradient(self):
        m = ffn()
        self.assertIn("router.logit_bias", dict(m.named_buffers()))
        self.assertIn("router.logit_bias", m.state_dict())     # saved in checkpoints
        self.assertNotIn("router.logit_bias", dict(m.named_parameters()))
        y, _ = m(x_in())
        y.pow(2).mean().backward()
        self.assertIsNone(m.router.logit_bias.grad)
        self.assertGreater(m.router.gate.weight.grad.abs().sum().item(), 0)

    def test_bias_and_counts_keep_their_precision_under_bf16(self):
        """model.to(bf16) leaves the bias fp32 and the counts fp64, so a 0.001 step is not rounded away (production's M1)."""
        r = router().to(torch.bfloat16)
        self.assertEqual(r.gate.weight.dtype, torch.bfloat16)
        self.assertEqual(r.logit_bias.dtype, torch.float32)
        self.assertEqual((r._acc_load.dtype, r._acc_assign.dtype), (torch.float64, torch.float64))
        with torch.no_grad():
            r.logit_bias.fill_(1.0)
            r(x_in().to(torch.bfloat16))
            r.update_balance()
        moved = (r.logit_bias - 1.0).abs()
        self.assertTrue(torch.allclose(moved, torch.full_like(moved, GAMMA), atol=1e-6))  # in bf16, 1 + 0.001 == 1


class BiasUpdateTests(unittest.TestCase):
    def test_each_bias_moves_by_exactly_gamma_toward_balance(self):
        r = router()
        with torch.no_grad():
            r(x_in())
            frac = (r._acc_load / r._acc_assign).float()
            r.update_balance()
        want = GAMMA * torch.sign(1.0 / E - frac)          # +gamma below the fair share, -gamma above it
        self.assertTrue(torch.equal(r.logit_bias, torch.zeros(E) + want))
        self.assertTrue((r.logit_bias != 0).all())        # 128 tokens x 8 over 96 experts: no share is exactly 1/96

    def test_an_expert_with_no_tokens_moves_up(self):
        r = router()
        with torch.no_grad():
            r.logit_bias[5] = -10.0                        # never chosen
            r(x_in())
            self.assertEqual(r._acc_load[5].item(), 0.0)
            r.update_balance()
        self.assertEqual(r.logit_bias[5].item(), (torch.tensor(-10.0) + GAMMA).item())

    def test_gamma_zero_moves_nothing(self):
        r = router(bias_update_rate=0.0)
        with torch.no_grad():
            r(x_in())
            r.update_balance()
        self.assertTrue(torch.equal(r.logit_bias, torch.zeros(E)))

    def test_counts_real_tokens_only_but_routes_every_token(self):
        r, x = router(), x_in()
        keep = torch.ones(B, T, dtype=torch.bool)
        keep[:, -10:] = False                              # padding at the end of each row
        with torch.no_grad():
            idx, w, _ = r(x, keep)
        self.assertEqual(idx.shape, (B, T, K))             # padding is still routed ...
        self.assertEqual(r._acc_assign.item(), (B * (T - 10)) * K)    # ... but not counted
        self.assertEqual(r._acc_load.sum().item(), (B * (T - 10)) * K)

    def test_padding_does_not_change_the_balance_loss(self):
        r, x = router(), x_in()
        keep = torch.ones(B, T, dtype=torch.bool)
        keep[:, -10:] = False
        x2 = x.clone()
        x2[:, -10:] = torch.randn(B, 10, SMALL["d_model"]) * 5   # different padding content
        with torch.no_grad():
            _, _, a1 = r(x, keep)
            _, _, a2 = r(x2, keep)
        self.assertEqual(a1.item(), a2.item())

    def test_counts_add_over_accumulation_and_reset_after_the_step(self):
        r, x = router(), x_in()
        with torch.no_grad():
            r(x)
            r(x_in(seed=2))                                # two micro-batches of one optimizer step
        self.assertEqual(r._acc_assign.item(), 2 * B * T * K)
        before = r.logit_bias.clone()
        r.update_balance()
        self.assertEqual((r._acc_load.sum().item(), r._acc_assign.item()), (0.0, 0.0))
        after = r.logit_bias.clone()
        r.update_balance()                                 # nothing counted since: the bias stays
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(torch.equal(r.logit_bias, after))

    def test_eval_mode_counts_nothing_and_has_no_balance_loss(self):
        r = router().eval()
        with torch.no_grad():
            _, _, aux = r(x_in())
        self.assertEqual(r._acc_assign.item(), 0.0)
        self.assertEqual(aux.item(), 0.0)

    def test_a_reversible_recompute_is_not_counted_twice(self):
        """recompute_context(): the reversible stack (R6) runs a block's forward again in backward; it must not count again."""
        r, x = router(), x_in()
        with torch.no_grad():
            r(x)
            once = r._acc_load.clone()
            with moe.recompute_context():
                r(x)
        self.assertTrue(torch.equal(r._acc_load, once))
        self.assertEqual(r._acc_assign.item(), B * T * K)

    def test_the_balancer_evens_out_a_skewed_router(self):
        r = router(bias_update_rate=0.01)                  # a larger step so 60 CPU steps show the trend; the rule is the same
        with torch.no_grad():
            r.gate.weight[0] += 0.5 * r.gate.weight.norm(dim=1).mean() * r.gate.weight[0].sign()   # favour expert 0
        x = x_in(t=256)
        share = []
        for _ in range(60):
            with torch.no_grad():
                r(x)
            share.append(r.update_balance().max().item())  # the busiest expert's share of the assignments
        print(f"\n[R3 production] busiest-expert share: step 1 {share[0]:.3f}, step 60 {share[-1]:.3f} (even = {1 / E:.4f})")
        self.assertLess(share[-1], share[0] / 2)


class BalanceLossTests(unittest.TestCase):
    def test_balance_loss_has_weight_1e_4_in_training(self):
        r = router()
        _, _, aux = r(x_in())
        self.assertEqual(r.cfg.balance_loss_weight, 1e-4)
        self.assertTrue(torch.allclose(aux, 1e-4 * r.last_metrics["balance_loss"]))
        self.assertGreater(aux.item(), 0)

    def test_balance_loss_gradient_reaches_the_router_through_the_output(self):
        """_AddAuxLoss: the loss is never added by the trainer; its gradient is injected when y's backward runs."""
        m = ffn()
        y, aux = m(x_in())
        self.assertFalse(aux.requires_grad)                 # returned for logging only
        (y * 0).sum().backward()                            # no gradient from y itself
        self.assertGreater(m.router.gate.weight.grad.abs().sum().item(), 0)
        self.assertEqual(m.W_gate.grad.abs().sum().item(), 0)


class MoEFFNTests(unittest.TestCase):
    def test_forward_and_backward(self):
        m, x = ffn(), x_in()
        y, _ = m(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        y.pow(2).mean().backward()
        with torch.no_grad():
            used = set(m.router(x)[0].unique().tolist())
        for e in range(E):
            for name in ("W_gate", "W_up", "W_down"):
                g = getattr(m, name).grad[e].abs().sum().item()
                if e in used:
                    self.assertGreater(g, 0, f"expert {e} was chosen but {name} got no gradient")
                else:                                       # exactly zero: the optimizer's idle-expert guard skips it
                    self.assertEqual(g, 0, f"expert {e} was not chosen but {name} got a gradient")
        for name in ("shared_gate", "shared_up", "shared_down"):
            self.assertGreater(getattr(m, name).weight.grad.abs().sum().item(), 0)

    def test_grouped_and_loop_dispatch_agree(self):
        """dispatch="grouped" (the default since 30 Nov) gives the per-expert loop's numbers."""
        x = x_in()
        a, b = ffn(dispatch="grouped").eval(), ffn(dispatch="torch").eval()
        with torch.no_grad():
            ya, yb = a(x)[0], b(x)[0]
        self.assertTrue(torch.allclose(ya, yb, atol=1e-6, rtol=1e-5))

    def test_production_sizes_build(self):
        """The default MoEConfig (d_model 4096, 96 experts, top-8, hidden 1024, shared 2048), on the meta device: no memory."""
        c = moe.MoEConfig()
        with torch.device("meta"):
            m = moe.MoEFFN(c)
        shapes = {n: tuple(p.shape) for n, p in m.named_parameters()}
        self.assertEqual((c.num_experts, c.top_k, c.bias_update_rate, c.balance_loss_weight), (96, 8, 1e-3, 1e-4))
        self.assertEqual(shapes["router.gate.weight"], (96, 4096))
        self.assertEqual(shapes["W_gate"], (96, 4096, 1024))
        self.assertEqual(shapes["W_up"], (96, 4096, 1024))
        self.assertEqual(shapes["W_down"], (96, 1024, 4096))
        self.assertEqual(shapes["shared_gate.weight"], (2048, 4096))
        self.assertEqual(shapes["shared_down.weight"], (4096, 2048))
        self.assertEqual(tuple(m.router.logit_bias.shape), (96,))
        n = sum(p.numel() for p in m.parameters())
        print(f"\n[R3 production] one MoE layer at the default sizes: {n:,} parameters")


class OptimizerGroupTests(unittest.TestCase):
    """router_on_muon (TSAI's question on #1291): production puts the router gate on AdamW (D11), the experts on Muon."""

    def setUp(self):
        review = Path(os.environ.get("V5_REVIEW", BESIDE / "era-v5-review-05"))
        if not (review / "v5/optim/groups.py").exists():
            self.skipTest(f"era-v5-review-team-05 not found at {review} (set V5_REVIEW)")
        if str(review) not in sys.path:
            sys.path.insert(0, str(review))

    def test_groups_classify_the_production_moe(self):
        from v5.optim.groups import classify
        m = ffn()
        got = {n: classify("blocks.0.ffn." + n, p) for n, p in m.named_parameters()}
        self.assertEqual(got["router.gate.weight"], "adamw_gates")
        for name in ("W_gate", "W_up", "W_down"):
            self.assertEqual(got[name], "muon_experts")
        for name in ("shared_gate.weight", "shared_up.weight", "shared_down.weight"):
            self.assertEqual(got[name], "muon")
        self.assertNotIn("router.logit_bias", got)          # a buffer: in no group, never stepped by an optimizer
        print(f"\n[R3 production] groups: {got}")


if __name__ == "__main__":
    unittest.main()
