"""T05 R6 reference: a midpoint stack with layer attention, written to the interface TSAI named on #1327 (4 Dec).

TSAI (review of #1327, 4 Dec 22:50 IST): the production MidpointBlock and stack are not public; write the tests against
the interface (MidpointBlock.forward and MidpointBlock.forward_stored with deltas, config field lattn_midpoint) so that
KE2 runs them on the production stack. TSAI (#1327, 4 Dec 01:58): the production stack blends with a = 0.5, saves
p_prev and p_cur per layer (no inversion), and had no layer-attention hook.

So this file is a stand-in for the production stack with that shape (the public LightningLM MidpointFunction, plus deltas):
    p_next = a * p_prev + (1 - a) * p_cur + 2h * g(p_cur)
    g(p_cur) = f(p_cur) + alpha * rn(mix(p_cur, deltas))        layer attention (production lattn.py), when on
    delta    = f(p_cur)                                          this block's own change, before layer attention
  * MidpointBlock.forward(p_prev, p_cur, deltas)        -> (p_next, delta)   memory-saving: keeps p_prev, p_cur and the
        deltas it reads; f and layer attention are recomputed in the backward, with the forward's RNG and autocast state.
  * MidpointBlock.forward_stored(p_prev, p_cur, deltas) -> (p_next, delta)   ordinary autograd, every activation kept.
  * MidpointStack(blocks, cfg).forward(x, stored=False) runs either mode; cfg.lattn_midpoint switches layer attention.
Each block's delta is passed to every later block, so a block's delta is kept only if a later block reads it: L - 1
extra tensors for L blocks (the last delta has no reader).

ADAPTER: the tests reach the stack only through make_stack() and MidpointStack.forward. To run them on the production
stack, KE2 points those two at it (same signatures); the tests stay as they are. What a delta is in the 4-stream mHC
stack is KE2's decision (LATTN_INTERFACE.md, "Not in this file"); here it is f(p_cur).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StackConfig:
    n_layers: int
    d_model: int = 64
    hidden: int = 128
    step_size: float = 0.25          # h (test value)
    a: float = 0.5                   # blend (TSAI: production uses 0.5)
    lattn_midpoint: bool = True      # layer attention in the midpoint stack
    lattn_heads: int = 1             # 0 = off, as lattn_midpoint = False
    per_slice_norm: bool = False
    dropout: float = 0.0             # inside f, to test the RNG state of the recompute (gate 7)


class Block(nn.Module):
    """A pre-norm SwiGLU force f (Team 6: f must be pre-norm), with optional dropout."""

    def __init__(self, d: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.p = dropout
        self.norm = nn.RMSNorm(d)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def force(self, x):
        z = self.norm(x)
        h = F.silu(self.gate(z)) * self.up(z)
        if self.p > 0:
            h = F.dropout(h, self.p, training=self.training)
        return self.down(h)


def _update(blk, lattn, p_cur, deltas):
    """(g, delta): g = f(p_cur) + layer attention over the earlier deltas; delta = f(p_cur)."""
    delta = blk.force(p_cur)
    g = lattn(delta, p_cur, list(deltas)) if lattn is not None else delta
    return g, delta


def _autocast_state():
    return torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu")


class _MidpointFn(torch.autograd.Function):
    """One block, memory-saving: keeps p_prev, p_cur and the deltas read; recomputes g and delta in the backward."""

    @staticmethod
    def forward(ctx, p_prev, p_cur, mb, n_read, *deltas):
        ctx.mb = mb
        ctx.rng = torch.get_rng_state() if mb.preserve_rng else None
        ctx.autocast = _autocast_state() if mb.preserve_autocast else (False, torch.bfloat16)
        with torch.no_grad():
            g, delta = _update(mb.block, mb.lattn, p_cur, deltas[:n_read])
            p_next = mb.a * p_prev + (1.0 - mb.a) * p_cur + mb.two_h * g
        if mb.trace is not None:
            mb.trace.setdefault("fwd_g", {})[mb.index] = g.clone()
        ctx.save_for_backward(p_prev, p_cur, *deltas[:n_read])
        return p_next, delta

    @staticmethod
    def backward(ctx, g_next, g_delta):
        mb = ctx.mb
        p_prev, p_cur, *deltas = ctx.saved_tensors
        with torch.random.fork_rng(devices=[]):
            if ctx.rng is not None:
                torch.set_rng_state(ctx.rng)
            on, dt = ctx.autocast
            with torch.enable_grad(), torch.autocast("cpu", dtype=dt, enabled=on):
                c = p_cur.detach().requires_grad_(True)
                ds = [d.detach().requires_grad_(True) for d in deltas]
                g, delta = _update(mb.block, mb.lattn, c, ds)
                outs, grads = [g], [(mb.two_h * g_next).to(g.dtype)]
                if g_delta is not None:
                    outs.append(delta)
                    grads.append(g_delta.to(delta.dtype))
                torch.autograd.backward(outs, grads)
        if mb.trace is not None:
            mb.trace.setdefault("bwd_g", {})[mb.index] = g.detach().clone()
        g_cur = (1.0 - mb.a) * g_next + (c.grad if c.grad is not None else torch.zeros_like(c))
        g_ds = [d.grad for d in ds]
        return (mb.a * g_next, g_cur, None, None, *g_ds)


class MidpointBlock(nn.Module):
    """The interface TSAI named: forward (memory-saving) and forward_stored (ordinary autograd), both with deltas."""

    def __init__(self, block: nn.Module, step_size: float, a: float, lattn: nn.Module | None, index: int = 0):
        super().__init__()
        self.block, self.lattn, self.index = block, lattn, index
        self.two_h, self.a = 2.0 * step_size, float(a)
        self.preserve_rng, self.preserve_autocast, self.trace = True, True, None

    def forward(self, p_prev, p_cur, deltas=()):
        deltas = list(deltas) if self.lattn is not None else []
        return _MidpointFn.apply(p_prev, p_cur, self, len(deltas), *deltas)

    def forward_stored(self, p_prev, p_cur, deltas=()):
        deltas = list(deltas) if self.lattn is not None else []
        g, delta = _update(self.block, self.lattn, p_cur, deltas)
        return self.a * p_prev + (1.0 - self.a) * p_cur + self.two_h * g, delta


class MidpointStack(nn.Module):
    def __init__(self, blocks: nn.ModuleList, cfg: StackConfig, lattn_cls=None):
        super().__init__()
        self.cfg = cfg
        on = cfg.lattn_midpoint and cfg.lattn_heads > 0
        self.lattn = lattn_cls(cfg.n_layers, cfg.lattn_heads, cfg.per_slice_norm) if on else None
        self.blocks = blocks
        self.layers = [MidpointBlock(b, cfg.step_size, cfg.a, self.lattn, i) for i, b in enumerate(blocks)]

    def forward(self, x, stored: bool = False, grad_paths=None, upto=None):
        """Run the stack (p_prev = p_cur = x at the start). grad_paths: if a set of (reader k, delta j) pairs, the
        delta j that layer k reads carries gradient only for those pairs (values unchanged): gate 8. upto: stop after
        that layer and return its output."""
        p_prev, p_cur, deltas = x, x, []
        for k, mb in enumerate(self.layers):
            ds = deltas if grad_paths is None else [d if (k, j) in grad_paths else d.detach() for j, d in enumerate(deltas)]
            p_next, delta = (mb.forward_stored if stored else mb.forward)(p_prev, p_cur, ds)
            p_prev, p_cur = p_cur, p_next
            if self.lattn is not None and k < len(self.layers) - 1:
                deltas.append(delta)            # read by later blocks; the last delta has no reader
            if upto is not None and k == upto:
                break
        return p_cur

    def set_trace(self, trace):
        for mb in self.layers:
            mb.trace = trace

    def set_recompute_state(self, rng: bool = True, autocast: bool = True):
        for mb in self.layers:
            mb.preserve_rng, mb.preserve_autocast = rng, autocast


def make_stack(cfg: StackConfig, lattn_cls, dtype=torch.float32, seed: int = 0) -> MidpointStack:
    """ADAPTER: the one place that builds the stack under test."""
    torch.manual_seed(seed)
    blocks = nn.ModuleList(Block(cfg.d_model, cfg.hidden, cfg.dropout) for _ in range(cfg.n_layers)).to(dtype)
    return MidpointStack(blocks, cfg, lattn_cls)


def current_stack(x, blocks, step_size, a):
    """The midpoint stack as it is today (no layer attention, no deltas): the reference for gate 3."""
    p_prev, p_cur, two_h = x, x, 2.0 * step_size
    for blk in blocks:
        p_prev, p_cur = p_cur, a * p_prev + (1.0 - a) * p_cur + two_h * blk.force(p_cur)
    return p_cur
