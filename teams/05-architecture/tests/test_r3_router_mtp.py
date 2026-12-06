"""T05 R3: the MTP tests (and config_v1 reading), CPU, on the lab module production/router_mtp.py.

4 Dec: the router and MoE tests moved to tests/test_r3_production_moe.py, which runs them on production moe.py
(era-v5-review-team-12, TSAI's review of #1291). The MTP tests stay here until production mtp.py can run: it imports
v5.model.block and v5.model.rope, which are not released yet. Then they move too and router_mtp.py goes.

WHAT THIS TEST COVERS
  * teams/05-architecture/production/router_mtp.py: MTPHead, mtp_targets, mtp_loss, total_loss, R3Config.
  * era-v5-review-team-05 v5/sched/lr.py mtp_weight: called directly by router_mtp (MTP_WEIGHT_SOURCE). The review repo
    is found at $V5_REVIEW, else beside the lab clone (../era-v5-review-05); that test skips without it.
  * harness/train_week2.py MTP loss: the same t+2 labels and the same loss formula.

The tests read configs/config_v1.yaml for what it fixes (16 experts, 1 shared, top-2, bias_gamma 0.001, vocab 131,072).
model.d_model, model.d_ff and data.seq_len are empty in config_v1: they are run-time values (TSAI's rule, G5, 6 Dec:
every stage value is a variable; TSAI passes the real values at run time). They come from R3_D_MODEL, R3_D_FF and
R3_SEQ_LEN (test fallback: dry run 2's T2 test shape, 384 / 768 / 256, NOT production). If the config holds them, the
tests read them from there and refuse a different value. Every run prints the values it used.

    python -m pytest teams/05-architecture/tests/test_r3_router_mtp.py -v -s
    R3_D_MODEL=... R3_D_FF=... R3_SEQ_LEN=... python -m pytest teams/05-architecture/tests/test_r3_router_mtp.py -v -s
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "production"))
sys.path.insert(0, str(TEAM / "harness"))
import router_mtp  # noqa: E402
from router_mtp import IGNORE, MTPHead, R3Config, mtp_loss, mtp_targets, mtp_weight, total_loss  # noqa: E402

CONFIG = TEAM / "configs/config_v1.yaml"
REVIEW = Path(os.environ.get("V5_REVIEW", TEAM.parents[2] / "era-v5-review-05"))


def _env(name, default):
    value = os.environ.get(name)
    return int(value) if value else default


def _config_values():
    import yaml
    return {r["key"]: r.get("value") for r in yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["settings"]}


CONF = _config_values()


def load_cfg():
    """config_v1 values; the empty sizes from the environment, else the T2 test shape only while the config is empty."""
    conf = CONF
    pick = lambda key, env, default: None if conf.get(key) is not None else _env(env, default)  # noqa: E731
    return R3Config.load(CONFIG, d_model=pick("model.d_model", "R3_D_MODEL", 384),
                         d_ff=pick("model.d_ff", "R3_D_FF", 768), seq_len=pick("data.seq_len", "R3_SEQ_LEN", 256))


CFG = load_cfg()
TOKENS = min(CFG.seq_len, 256)  # tokens per CPU forward; the full seq_len x vocab logits would not fit a CPU test
print(f"\n[R3] config: {CFG.describe()}; tokens per test forward: {TOKENS}; mtp_weight from {router_mtp.MTP_WEIGHT_SOURCE}")


class ConfigTests(unittest.TestCase):
    def test_fixed_values_come_from_config_v1(self):
        self.assertEqual((CFG.n_expert, CFG.n_shared, CFG.top_k), (16, 1, 2))
        self.assertEqual(CFG.bias_gamma, 0.001)
        self.assertEqual(CFG.vocab_size, int(CONF["tokenizer.vocab_size"]))   # whatever config_v1 says
        for key in ("moe.n_expert", "moe.n_shared", "moe.top_k", "moe.bias_gamma", "tokenizer.vocab_size"):
            self.assertEqual(CFG.sources[key], "config")

    def test_an_empty_size_must_be_passed_in(self):
        text = CONFIG.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text(text, encoding="utf-8")
            import yaml
            if all(r.get("value") is not None for r in yaml.safe_load(text)["settings"] if r["key"] == "model.d_model"):
                self.skipTest("model.d_model is set in config_v1")
            with self.assertRaises(ValueError):
                R3Config.load(p, d_ff=8, seq_len=8)

    def test_a_set_size_refuses_a_different_argument(self):
        import yaml
        doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        for r in doc["settings"]:
            if r["key"] in ("model.d_model", "model.d_ff", "data.seq_len"):
                r["value"] = 64
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text(yaml.safe_dump(doc), encoding="utf-8")
            self.assertEqual(R3Config.load(p).d_model, 64)
            self.assertEqual(R3Config.load(p).sources["model.d_model"], "config")
            with self.assertRaises(ValueError):
                R3Config.load(p, d_model=128)


class ProductionInterfaceTests(unittest.TestCase):
    """Checked against the review repo (era-v5-review-team-05): the MTP weight schedule."""

    def setUp(self):
        if not (REVIEW / "v5/optim/groups.py").exists():
            self.skipTest(f"review repo not found at {REVIEW} (set V5_REVIEW)")
        if str(REVIEW) not in sys.path:
            sys.path.insert(0, str(REVIEW))

    def test_mtp_weight_is_the_review_repos(self):
        self.assertEqual(router_mtp.MTP_WEIGHT_SOURCE, "review repo v5/sched/lr.py")
        for total in (10, 1221):
            for step in range(1, total + 1):
                self.assertEqual(mtp_weight(step, total, 0.1), router_mtp._local_mtp_weight(step, total, 0.1))


class MTPTests(unittest.TestCase):
    def test_targets_are_the_token_after_next(self):
        y = torch.tensor([[11, 12, 13, 14]])
        self.assertEqual(mtp_targets(y).tolist(), [[12, 13, 14, IGNORE]])

    def test_targets_stop_at_a_document_boundary(self):
        y = torch.tensor([[11, 12, 13, 14]])
        seg = torch.tensor([[0, 0, 1, 1]])
        self.assertEqual(mtp_targets(y, seg).tolist(), [[12, IGNORE, 14, IGNORE]])

    def test_head_at_the_config_vocab_builds_once_learns_and_gives_a_finite_loss(self):
        torch.manual_seed(0)
        head = MTPHead(CFG)
        self.assertEqual(tuple(head.proj.weight.shape), (CFG.vocab_size, CFG.d_model))
        self.assertEqual(len(list(head.parameters())), 1)
        h = torch.randn(1, TOKENS, CFG.d_model, requires_grad=True)
        y = torch.randint(0, CFG.vocab_size, (1, TOKENS))
        loss = mtp_loss(head(h), y)
        self.assertTrue(torch.isfinite(loss))
        # an untrained head is near uniform: loss close to ln(vocab)
        self.assertLess(abs(loss.item() - torch.log(torch.tensor(float(CFG.vocab_size))).item()), 1.0)
        loss.backward()
        self.assertGreater(head.proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(h.grad.abs().sum().item(), 0)
        print(f"\n[R3] loss_mtp at init {loss.item():.4f} (ln vocab {torch.log(torch.tensor(float(CFG.vocab_size))).item():.4f})")

    def test_loss_is_the_trainers_formula(self):
        """train_week2.py: token_nll(mtp_logits, targets).sum() / count of positions with a t+2 label."""
        torch.manual_seed(0)
        logits = torch.randn(2, 9, 50)
        y = torch.randint(0, 50, (2, 9))
        y[1, 6:] = IGNORE  # padding at the end of row 2
        t = mtp_targets(y)
        nll = F.cross_entropy(logits.reshape(-1, 50), t.reshape(-1), ignore_index=IGNORE, reduction="sum")
        count = int((y[:, 1:] != IGNORE).sum())
        self.assertTrue(torch.allclose(mtp_loss(logits, y), nll / count))

    def test_weight_switches_where_the_wsd_decay_starts(self):
        for total, decay in ((1221, 0.1), (1000, 0.2), (10, 0.2)):
            start = total - round(decay * total)
            self.assertEqual(mtp_weight(1, total, decay), 0.3)
            self.assertEqual(mtp_weight(start, total, decay), 0.3)
            self.assertEqual(mtp_weight(start + 1, total, decay), 0.1)
            self.assertEqual(mtp_weight(total, total, decay), 0.1)
        with self.assertRaises(ValueError):
            mtp_weight(0, 10)

    def test_total_loss(self):
        ntp, mtp = torch.tensor(2.0), torch.tensor(3.0)
        self.assertTrue(torch.equal(total_loss(ntp, mtp, 0.3), ntp + 0.3 * mtp))
        self.assertIs(total_loss(ntp, mtp, 0.0), ntp)
        self.assertIs(total_loss(ntp, None, 0.3), ntp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
