"""KE2's adapter for #1327's R6 tests: the midpoint stack with a production-shaped block (T04, 6 Dec 2026).

The admin, Team 4 channel, 6 Dec: "For #1327's tests on the production stack: the production block, rope and gsa files are
not released yet. Keep the stand-ins marked temporary, as Team 5 does in #1291." TSAI's #1327 merge note: KE2 runs the same
tests on the production stack.

#1327's tests (teams/05-architecture/tests/test_r6_lattn_reversible.py) reach the stack only through make_stack() and
MidpointStack.forward (the ADAPTER note in r6_reference_stack.py). This module has the same names and signatures
(StackConfig, make_stack, current_stack). run_r6_production.py registers it as r6_reference_stack before the test file
imports it, so the test file runs unchanged (its sha256 is checked).

What is production here and what is not:
  production  v5/model/lattn.py  (era-v5-review-team-04 402885f, sha256 7d32fb36): loaded by the test file itself, unchanged.
  production  v5/model/norms.py  RMSNorm (sha256 b4a0ee3d, the same file in review-team-04 402885f and review-team-12
              298fc84): the block's two norms.
  production  v5/model/mtp.py    SlidingWindowGQA (review-team-12 298fc84, sha256 dff59bba; Team 5's pin from #1291): the
              block's attention. It is the only production attention that is public; the main stack's own attention file
              (gsa.py) is not released.
  TEMPORARY   v5/model/block.py SwiGLUMLP, v5/model/rope.py RotaryEmbedding, v5/model/gsa.py use_sdpa: Team 5's stand-ins
              (teams/05-architecture/tests/r3_pin/standins.py, #1291), interface only, until the release. When the real
              files are found beside mtp.py they are used instead, as #1291 does, and the run says so.
  TEMPORARY   the midpoint machinery (MidpointBlock.forward and forward_stored, MidpointStack): Team 5's
              r6_reference_stack.py (#1327), written to the interface TSAI named. The production MidpointBlock is not public.
  KE2's choice, flagged until the production block is public:
              the block is pre-norm attention then SwiGLU: block(x) = x + a + m, a = attn(norm1(x)), m = ffn(norm2(x + a)).
              Its force is f(x) = block(x) - x = a + m, and a delta is f(p_cur): #1327's definition, and lattn.py's
              (delta_j = block_j(x_j) - x_j). What a delta is in the 4-stream mHC stack is still TSAI's to say.
              Dropout (cfg.dropout) is applied to a and m, for gate 7's RNG test.
              Attention shape from the width: 4 query heads and 2 kv heads (2 and 1 below width 32), head_dim = width /
              heads, window 3 tokens (the tests use 4 and 16 tokens, so the window is crossed in both).

float64: lattn.py, norms.py and mtp.py compute some steps in fp32 by design (.float()). For gate 2 the test file builds a
float64 lattn by raising those casts to float64 (counted). A float64 stack here does the same for norms.py (2 casts) and
mtp.py (3 casts), so gate 2's finite differences measure the backward, not fp32 rounding. Other dtypes use the files as
they are.

Attention path: mtp.py asks gsa.use_sdpa(x) which path to take. With the stand-in, R6_USE_SDPA=1 in the environment selects
F.scaled_dot_product_attention; otherwise the einsum path runs. With the real gsa.py its own rule decides.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent  # teams/04-ke2/r6_production
LAB = HERE.parents[2]
BESIDE = LAB.parent
T05 = LAB / "teams/05-architecture/tests"
SHA256 = {  # LF endings
    "r6_reference_stack.py": "d6ca644782e6a0d3e5c0a74499bac3356345f49bf2c5a03f34bf70d67a7a431f",  # #1327 after #1780 (8408b9ca)
    "standins.py": "512fbc3e92414068675cd167f5518f7f8e484f26896e138bcd0f682d5c824ede",  # #1291, 609ec46f
    "norms.py": "b4a0ee3d178aace7f902edb522557d2faa29ec43669fb2372be182d570ba82f6",
    "mtp.py": "dff59bbae0c0d226f22247e92259e294b7a08622afc86a1f9b422f30a0ed2234",  # review-team-12 298fc84
}
FP32_CASTS = {"norms.py": 2, "mtp.py": 3}
NEEDED = ("block", "rope", "gsa")
WINDOW = 3


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _checked(path: Path) -> Path:
    sha = _sha(path)
    if sha != SHA256[path.name]:
        raise RuntimeError(f"{path.name}: sha256 {sha}, this adapter was written for {SHA256[path.name]}")
    return path


def _module(name: str, path: Path, float64: bool = False):
    """Load a file as a module; float64=True raises its counted fp32 casts to float64 (as the test file does for lattn)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their annotations through sys.modules
    if float64:
        src = path.read_text(encoding="utf-8")
        if src.count(".float()") != FP32_CASTS[path.name]:
            raise RuntimeError(f"{path.name}: {src.count('.float()')} fp32 casts, expected {FP32_CASTS[path.name]}")
        exec(compile(src.replace(".float()", ".double()"), f"{path} [float64 build]", "exec"), mod.__dict__)
    else:
        spec.loader.exec_module(mod)
    return mod


def _first(paths):
    return next((p for p in paths if p.is_file()), None)


def _load():
    """The production files and the stand-ins, each hash-checked; returns the parts and a record of where each came from."""
    reference = _module("t05_r6_reference_stack", _checked(T05 / "r6_reference_stack.py"))
    review12 = [Path(os.environ["V5_REVIEW12"])] if os.environ.get("V5_REVIEW12") else []
    mtp_path = _checked(_first([r / "v5/model/mtp.py" for r in [*review12, BESIDE / "era-v5-review-team-12"]]
                               + [T05 / "r3_pin/mtp.py"]))
    review04 = [Path(os.environ["V5_REVIEW04"])] if os.environ.get("V5_REVIEW04") else []
    norms_path = _checked(_first([r / "v5/model/norms.py" for r in [*review04, BESIDE / "era-v5-review-team-04"]]
                                 + [mtp_path.parent / "norms.py", T05 / "r3_pin/norms.py"]))
    model_dir = mtp_path.parent
    missing = [n for n in NEEDED if not (model_dir / f"{n}.py").is_file()]
    norms32 = _module("r6p_norms", norms_path)
    sys.modules.setdefault("v5.model.norms", norms32)
    if missing:  # stand-in mode: only the leaf names are registered, so no fake v5 package hides a real one (#1291)
        standins = _module("r6p_standins", _checked(T05 / "r3_pin/standins.py"))
        leaves = {n: standins for n in NEEDED}
        standins.USE_SDPA[0] = os.environ.get("R6_USE_SDPA") == "1"
    else:  # the release is here: the real leaves, loaded by path (not exercised yet: no release to test against)
        sys.path.insert(0, str(model_dir.parents[1]))
        leaves = {}
        for n in NEEDED:
            leaves[n] = _module(f"r6p_{n}", model_dir / f"{n}.py")
            sys.modules.setdefault(f"v5.model.{n}", leaves[n])
    for n in NEEDED:
        sys.modules.setdefault(f"v5.model.{n}", leaves[n])
    parts = {
        torch.float32: (_module("r6p_mtp", mtp_path), norms32),
        torch.float64: (_module("r6p_mtp_float64", mtp_path, float64=True), _module("r6p_norms_float64", norms_path, float64=True)),
    }
    record = {
        "midpoint machinery": f"TEMPORARY: Team 5's r6_reference_stack.py (#1327), sha256 {SHA256['r6_reference_stack.py'][:8]}",
        "attention": f"production SlidingWindowGQA, {_label(mtp_path)} (sha256 {SHA256['mtp.py'][:8]})",
        "norms": f"production RMSNorm, {_label(norms_path)} (sha256 {SHA256['norms.py'][:8]})",
        "block.py SwiGLUMLP, rope.py RotaryEmbedding, gsa.py use_sdpa":
            ("TEMPORARY stand-ins: teams/05-architecture/tests/r3_pin/standins.py (#1291), sha256 "
             f"{SHA256['standins.py'][:8]}; missing from the release: {', '.join(f'{n}.py' for n in missing)}") if missing
            else f"real files beside mtp.py ({_label(model_dir)})",
        "attention path": (("F.scaled_dot_product_attention" if leaves["gsa"].USE_SDPA[0] else "einsum")
                           + " (stand-in use_sdpa; R6_USE_SDPA=1 selects SDPA)") if missing else "the real gsa.use_sdpa decides",
        "block layout": "KE2's choice: pre-norm attention then SwiGLU, f(x) = block(x) - x; delta = f(p_cur) (#1327)",
    }
    return reference, leaves, parts, record, missing


def _label(path: Path) -> str:
    """Where a file came from, without a local path."""
    path = path.resolve()
    for root in (LAB, BESIDE):
        if root in path.parents:
            return path.relative_to(root).as_posix() + (" (lab)" if root == LAB else " (clone beside the lab)")
    return f"$V5_REVIEW*/{path.parent.name}/{path.name}"


REFERENCE, LEAVES, PARTS, SOURCES, STANDINS_USED = _load()
StackConfig = REFERENCE.StackConfig
MidpointBlock = REFERENCE.MidpointBlock
MidpointStack = REFERENCE.MidpointStack
current_stack = REFERENCE.current_stack


def attention_shape(d: int) -> tuple[int, int, int]:
    """(query heads, kv heads, head_dim) for width d."""
    h = 4 if d >= 32 else 2
    if d % h:
        raise ValueError(f"width {d} does not split into {h} heads")
    return h, h // 2, d // h


class Block(nn.Module):
    """Production-shaped block (KE2's choice, flagged): block(x) = x + a + m; the force f(x) = a + m."""

    def __init__(self, d: int, hidden: int, dropout: float = 0.0, dtype=torch.float32):
        super().__init__()
        mtp, norms = PARTS[torch.float64 if dtype == torch.float64 else torch.float32]
        h, hk, hd = attention_shape(d)
        self.p = dropout
        self.attn_norm, self.ffn_norm = norms.RMSNorm(d), norms.RMSNorm(d)
        self.attn = mtp.SlidingWindowGQA(d, n_heads=h, n_kv_heads=hk, head_dim=hd, window=WINDOW)
        self.ffn = LEAVES["block"].SwiGLUMLP(d, hidden)

    def _drop(self, t):
        return F.dropout(t, self.p, training=self.training) if self.p > 0 else t

    def force(self, x):
        a = self._drop(self.attn(self.attn_norm(x)))
        m = self._drop(self.ffn(self.ffn_norm(x + a)))
        return a + m


def make_stack(cfg, lattn_cls, dtype=torch.float32, seed: int = 0):
    """ADAPTER (#1327): the one place that builds the stack under test, here with the production-shaped block."""
    torch.manual_seed(seed)
    blocks = nn.ModuleList(Block(cfg.d_model, cfg.hidden, cfg.dropout, dtype) for _ in range(cfg.n_layers)).to(dtype)
    return MidpointStack(blocks, cfg, lattn_cls)
