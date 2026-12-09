"""T05 R3 on the production MTP: era-v5-review-team-12 v5/model/mtp.py (298fc84), CPU.

Production MTP (DECIDED 27 Nov in its docstring) is ONE dense block, shared by 3 depths: depth j reads the previous
depth's hidden state and the embedding of x_{t+j}, and its output predicts x_{t+1+j} (t+2, t+3, t+4). Config v1 and the
lab module (production/router_mtp.py) have one t+2 head instead; which one a run uses is a run-time value.

mtp.py imports three files no review repo has yet (v5/model/block.py, rope.py, gsa.py; not released yet).
Until they exist, tests/r3_pin/standins.py stands in for them (interface only) and every run prints so. When the real
files are found beside mtp.py they are used instead and the stand-ins are ignored: rerun, nothing else changes.

mtp.py is loaded from $V5_REVIEW12, else ../era-v5-review-team-12 beside the lab clone, else tests/r3_pin/mtp.py (a copy
of 298fc84), and is refused if its sha256 differs from MTP_SHA256 (LF). The group test loads era-v5-review-team-05
v5/optim/groups.py by path ($V5_REVIEW, else ../era-v5-review-05) and skips without it.

    python -m pytest teams/05-architecture/tests/test_r3_production_mtp.py -v -s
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
BESIDE = TEAM.parents[2]
PIN = TEAM / "tests" / "r3_pin"
MTP_SHA256 = "dff59bbae0c0d226f22247e92259e294b7a08622afc86a1f9b422f30a0ed2234"   # v5/model/mtp.py at 298fc84, LF
NEEDED = ("block", "rope", "gsa")                                                  # imported by mtp.py, not yet released


def _file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Leaves:
    """Puts the given sys.modules entries in place and, on exit, restores exactly those names (nothing else)."""
    def __init__(self, leaves):
        self.leaves, self.saved = leaves, None

    def __enter__(self):
        self.saved = {n: sys.modules.get(n) for n in self.leaves}
        sys.modules.update(self.leaves)
        return self

    def __exit__(self, *exc):
        for n, old in self.saved.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old


def _load_mtp():
    """production mtp.py with its imports: the real files where they exist, else the stand-ins.
    Returns (module, path, stand-ins used, leaves): leaves maps each "v5.model.x" name mtp.py imports to the module it got."""
    roots = [Path(os.environ["V5_REVIEW12"])] if os.environ.get("V5_REVIEW12") else []
    roots += [BESIDE / "era-v5-review-team-12"]
    root = next((r for r in roots if (r / "v5/model/mtp.py").exists()), None)
    path = root / "v5/model/mtp.py" if root else PIN / "mtp.py"
    sha = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if sha != MTP_SHA256:
        raise RuntimeError(f"{path}: sha256 {sha}, the tests were written for {MTP_SHA256} (298fc84)")
    model_dir = path.parent
    missing = [n for n in NEEDED if not (model_dir / f"{n}.py").exists()]
    names = [f"v5.model.{n}" for n in ("norms",) + NEEDED]
    if not missing:                                     # the release is here: import the real package
        sys.path.insert(0, str(model_dir.parents[1]))
        import importlib
        mod = importlib.import_module("v5.model.mtp")
        return mod, path, [], {n: sys.modules[n] for n in names}
    # Stand-in mode. Only the leaf names are registered (an import of "v5.model.x" finds them in sys.modules), so no
    # fake "v5" package hides a real one (the group tests import era-v5-review-team-05's v5 package). They are
    # registered only while mtp.py loads and while this file's tests run (setUpModule), never left behind.
    standins = _file_module("r3_standins", PIN / "standins.py")
    norms_path = model_dir / "norms.py" if (model_dir / "norms.py").exists() else PIN / "norms.py"
    norms = _file_module("r3_norms", norms_path)
    leaves = {n: sys.modules.get(n, norms if n.endswith(".norms") else standins) for n in names}
    with _Leaves(leaves):
        mod = _file_module("production_mtp", path)
    return mod, path, missing, leaves


mtp, MTP_PATH, STANDINS, LEAVES = _load_mtp()
GSA = LEAVES["v5.model.gsa"]
_LEAVES = _Leaves(LEAVES)


def setUpModule():
    """mtp.py imports v5.model.gsa inside forward(), so the leaves must be in sys.modules while the tests run. Another
    file may remove them after collection (teams/04-ke2/expert_growth/source.py load_optim() deletes every v5 and
    v5.* entry), so they are put back here, from the modules mtp.py was loaded with, and removed again after."""
    _LEAVES.__enter__()


def tearDownModule():
    _LEAVES.__exit__(None, None, None)


SMALL = dict(n_heads=4, n_kv_heads=2, head_dim=16, window=8, d_ffn=96)
D, B, T, DEPTHS = 64, 2, 24, 3
print(f"\n[R3 production MTP] mtp.py from {MTP_PATH} (sha256 {MTP_SHA256[:8]}); "
      + (f"STAND-INS for {', '.join(STANDINS)} (not yet released)" if STANDINS else "all real production files"))


def model(seed=0, depths=DEPTHS, **kw):
    torch.manual_seed(seed)
    return mtp.MTP(D, n_depths=depths, **{**SMALL, **kw}).eval()


def inputs(seed=1, t=T):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, t, D, generator=g), torch.randn(B, t + DEPTHS, D, generator=g)


def run(m, h, emb, **kw):
    with torch.no_grad():
        return m(h, emb, **kw)


class DepthTests(unittest.TestCase):
    def test_three_depths_one_shared_block(self):
        """3 outputs of [B, T, d]; one block's parameters whatever the depth count (shared, not one per depth)."""
        m = model()
        outs = run(m, *inputs())
        self.assertEqual([tuple(o.shape) for o in outs], [(B, T, D)] * DEPTHS)
        n = lambda mm: sum(p.numel() for p in mm.parameters())
        self.assertEqual(n(model(depths=1)), n(model(depths=3)))
        self.assertEqual({k.split(".")[0] for k, _ in m.named_parameters()}, {"block"})

    def test_depth_j_is_the_block_on_depth_j_minus_1_and_the_embedding_of_x_t_plus_j(self):
        """outs[j-1] == block(outs[j-2], emb[:, j:j+T]), exactly, starting from the main model's hidden state."""
        m = model(); h, emb = inputs()
        outs = run(m, h, emb)
        prev = h
        with torch.no_grad():
            for j in range(1, DEPTHS + 1):
                prev = m.block(prev, emb[:, j:j + T])
                self.assertTrue(torch.equal(outs[j - 1], prev), f"depth {j}")

    def test_embeddings_must_cover_t_plus_depths(self):
        m = model(); h, emb = inputs()
        with self.assertRaises(ValueError):
            m(h, emb[:, :T + DEPTHS - 1])

    def test_an_embedding_reaches_depth_j_only_from_position_p_minus_j(self):
        """Changing the embedding of token p: depth j's outputs before position p - j are unchanged, at p - j they change."""
        m = model(); h, emb = inputs(); p = 15
        base = run(m, h, emb)
        emb2 = emb.clone(); emb2[:, p] += 1.0
        new = run(m, h, emb2)
        for j in range(1, DEPTHS + 1):
            self.assertTrue(torch.equal(base[j - 1][:, :p - j], new[j - 1][:, :p - j]), f"depth {j} saw the future")
            self.assertFalse(torch.equal(base[j - 1][:, p - j], new[j - 1][:, p - j]), f"depth {j} ignored x_(t+{j})")


class MaskTests(unittest.TestCase):
    def test_causal_and_sliding_window(self):
        """A change at hidden position s: nothing before s moves; depth 1 is unchanged from s + window on (attention looks back window - 1)."""
        m = model(); h, emb = inputs(); s, W = 4, SMALL["window"]
        base = run(m, h, emb)
        h2 = h.clone(); h2[:, s] += 1.0
        new = run(m, h2, emb)
        for j in range(DEPTHS):
            self.assertTrue(torch.equal(base[j][:, :s], new[j][:, :s]))
        self.assertFalse(torch.equal(base[0][:, s + W - 1], new[0][:, s + W - 1]))
        self.assertTrue(torch.equal(base[0][:, s + W:], new[0][:, s + W:]))

    def test_attention_stays_inside_its_document(self):
        """Two documents in one row: a change in document A's hidden states does not reach document B at any depth."""
        m = model(); h, emb = inputs(); cut = 10
        doc = torch.zeros(B, T, dtype=torch.long); doc[:, cut:] = 1
        base = run(m, h, emb, doc_ids=doc)
        h2 = h.clone(); h2[:, :cut] += 1.0
        new = run(m, h2, emb, doc_ids=doc)
        for j in range(DEPTHS):
            self.assertTrue(torch.equal(base[j][:, cut:], new[j][:, cut:]), f"depth {j + 1}")

    def test_the_embedding_input_does_cross_a_document_boundary(self):
        """Depth j at t reads emb[t + j] even when t + j is in the next document. The block cannot stop that: the trainer
        must drop those depth-j targets (as the lab's mtp_targets does for t+2). Pinned here so the trainer owner sees it."""
        m = model(); h, emb = inputs(); cut = 10
        doc = torch.zeros(B, T, dtype=torch.long); doc[:, cut:] = 1
        base = run(m, h, emb, doc_ids=doc)
        emb2 = emb.clone(); emb2[:, cut] += 1.0              # first token of document B
        new = run(m, h, emb2, doc_ids=doc)
        self.assertFalse(torch.equal(base[0][:, cut - 1], new[0][:, cut - 1]))   # last position of A, depth 1

    def test_padding_keys_are_ignored(self):
        """attention_mask False: that key is never attended, so changing it moves no other position."""
        m = model(); h, emb = inputs(); pad = 6
        keep = torch.ones(B, T, dtype=torch.bool); keep[:, pad] = False
        base = run(m, h, emb, attention_mask=keep)
        h2 = h.clone(); h2[:, pad] += 1.0
        new = run(m, h2, emb, attention_mask=keep)
        others = [i for i in range(T) if i != pad]
        self.assertTrue(torch.equal(base[0][:, others], new[0][:, others]))

    def test_sdpa_and_einsum_paths_agree(self):
        """SlidingWindowGQA has two attention paths (SDPA, and an einsum fallback); same outputs with doc and padding masks."""
        m = model(); h, emb = inputs()
        doc = torch.zeros(B, T, dtype=torch.long); doc[:, 13:] = 1
        keep = torch.ones(B, T, dtype=torch.bool); keep[:, 3] = False
        old = GSA.use_sdpa
        try:
            GSA.use_sdpa = lambda x: False; a = run(m, h, emb, attention_mask=keep, doc_ids=doc)
            GSA.use_sdpa = lambda x: True;  b = run(m, h, emb, attention_mask=keep, doc_ids=doc)
        finally:
            GSA.use_sdpa = old
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)


class TrainTests(unittest.TestCase):
    def test_every_parameter_gets_a_finite_gradient(self):
        m = model().train(); h, emb = inputs()
        h.requires_grad_(True)
        sum(o.square().mean() for o in m(h, emb)).backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name)
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_zero_init_output_switch(self):
        """out_proj_std = 0 (the X24 arm) zero-inits the attention output projection: attention adds nothing at init."""
        m = model(out_proj_std=0.0)
        self.assertEqual(m.block.attn.o_proj.weight.abs().sum().item(), 0.0)

    def test_production_sizes_build(self):
        """The defaults at d_model 4096 on the meta device: the [h ; emb] projection 2d -> d, 32 q heads and 8 kv heads of 128,
        window 4096, FFN 2048: about 0.10B, as the docstring says (the FFN count is the stand-in's until block.py is released)."""
        with torch.device("meta"):
            m = mtp.MTP(4096)
        b = m.block
        self.assertEqual(tuple(b.proj.weight.shape), (4096, 8192))
        self.assertEqual([tuple(getattr(b.attn, n).weight.shape) for n in ("q_proj", "k_proj", "v_proj", "o_proj")],
                         [(4096, 4096), (1024, 4096), (1024, 4096), (4096, 4096)])
        self.assertEqual((b.attn.window, m.n_depths), (4096, 3))
        total = sum(p.numel() for p in m.parameters())
        print(f"\n[R3 production MTP] default sizes: {total:,} parameters "
              f"(proj {b.proj.weight.numel():,}; attention {sum(p.numel() for p in b.attn.parameters()):,}; "
              f"FFN {sum(p.numel() for p in b.ffn.parameters()):,}{' (stand-in)' if STANDINS else ''})")
        self.assertTrue(0.09e9 < total < 0.11e9)


class GroupTests(unittest.TestCase):
    def test_mtp_matrices_on_muon_norm_gains_on_adamw(self):
        """The docstring: matrices Muon, RMSNorm gains AdamW. Checked with groups.py classify() on mtp.* names."""
        roots = [Path(os.environ["V5_REVIEW"])] if os.environ.get("V5_REVIEW") else []
        roots += [BESIDE / "era-v5-review-05"]
        path = next((r / "v5/optim/groups.py" for r in roots if (r / "v5/optim/groups.py").exists()), None)
        if path is None:
            self.skipTest("era-v5-review-team-05 (v5/optim/groups.py) not found")
        classify = _file_module("r3_groups", path).classify
        got = {}
        for name, p in model().named_parameters():
            got.setdefault(classify("mtp." + name, p), []).append(name)
        print(f"\n[R3 production MTP] groups: { {k: len(v) for k, v in got.items()} }")
        self.assertEqual(set(got), {"muon", "adamw_nodecay"})
        self.assertTrue(all(p.ndim == 2 for n, p in model().named_parameters() if n in got["muon"]))
        self.assertTrue(all("norm" in n for n in got["adamw_nodecay"]))


if __name__ == "__main__":
    unittest.main()
