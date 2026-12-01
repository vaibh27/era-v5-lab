"""KAS v2 head alone, forward + backward with cross-entropy: time, peak memory, exactness, determinism (TSAI 1 Dec task).

TSAI's shape: one head, N = 8,192 tokens, V = 131,072 (p1536 table), d in {768, 4096}, fwd + bwd, median of 20.
Every arm runs on the same GPU, the same seeded parameters, hidden states and targets, so the table compares arms by
ratio to the dense floor on that GPU (dense_cached, the "dense V x d head with the same CE" row), not by raw ms against
numbers from another GPU.

Arms (lab code, unchanged):
  gather        today's KASHead (models/kas_v2.py) + GPT's checkpointed chunked CE (models/gpt.py _chunked_ce)
  fold_cached   Team 4's fold (#1069/#1070, kas_fold.fold_kas_head) + Team 6's cached-gradient CE (models/linear_ce.py)
  fold_chunked  Team 4's chunked_fold_ce (#1130, kas_v2_speed/fold_variants.py): the vocabulary folded --fold-chunk rows
                at a time into a running logsumexp, each chunk rebuilt in the backward, so no full [V, d] W_fold and no
                [N, V] logits are held at once; fp32 throughout (autocast off), uncapped like fold_cached
  fold_liger    the fold + the vendored official Liger fused linear CE (kernels/triton_liger.py)
  fold_cce      the fold + the vendored official Apple Cut Cross-Entropy (kernels/triton_cce.py)
  dense_cached  a dense [V, d] head with the cached-gradient CE (the floor); its weight is the fold of the same head,
  dense_liger   so its loss and dh compare with the KAS reference too
  dense_cce
  gather_cap    today's head + the softcapped CE (torch), the gather baseline with the fused kernel's maths
  kas_v10, ...  a fused KAS head + softcapped CE (kernels/kas_head/<version>.py), registered only when that package
                exists
  fold_mtp3_shared   main head + 3 MTP heads (V4: one output head for NTP and every MTP depth): the fold built ONCE
                     per forward through Team 4's FoldedKASHead.shared_fold() (#1130, the production API) and reused
                     by the 4 cached-gradient CE calls (mtp_table_share=Y, K3)
  fold_mtp3_perhead  the same 4 CE calls, the fold built once per call (4 builds; mtp_table_share=N)
  dense_mtp3         the dense head with the same 4 CE calls: the floor for the two MTP arms
  kas_v10_mtp3_shared   the fused kernel (kernels/kas_head/v10.py kas_head_ce_multi) on the same 4 (h, y): ONE
                        cell-table build and one kernel pass for all four heads (softcapped; "fold builds" counts
                        table builds)
  kas_v10_mtp3_perhead  the same 4 heads, one fused call each (4 table builds)
  The MTP arms run only when asked (--mtp, or by name in --arms). Their loss is the plain sum of the 4 mean CEs (V4 weights MTP by 0.3; the weights do not change the cost).
  Each depth has its own seeded hidden states and targets; dh_rel is the main head's. Their "x dense" is against
  dense_mtp3, and their exactness against the fp32 gather head summed over the same 4 (h, y) pairs.
New arms register in ARMS (one builder each).

Exactness: the reference is the fp32 gather head with plain chunked CE, no autocast (TSAI: "of the fp32 head"); arms
with the softcap (--softcap, default 15 as V4's EXP_SOFTCAP) compare with the softcapped reference.
  ce_diff     |loss - loss_ref|
  grad_rel    max over the head parameters of max|g - g_ref| / max|g_ref|   (KAS arms only)
  dh_rel      the same for dL/dh                                          (every arm)
  det         two identical fwd + bwd give bit-equal loss and gradients
Gates (TSAI, bf16): loss 1e-4, grads 3e-2 rel.

Timing: CUDA events around forward and backward, one sync per iteration, median of --iters after --warmup.
Peak: torch.cuda.max_memory_allocated over one fwd + bwd, absolute (inputs + parameters + work), and the part above
what was allocated before the forward ("extra").
Profile (--profile): torch.profiler top CUDA kernels for one fwd + bwd per arm, written to the log: where the time goes.

Vocabulary dropout is off (tok_dropout = 0) so every arm sees the same logits; check_fold.py covers the mask paths.

  cd teams/06-performance
  PYTHONPATH=. python jobs/bench_kas_head.py --widths 768,4096 --runs 2 --profile --out results/kas_head/a100.json
  PYTHONPATH=. python jobs/bench_kas_head.py --widths 768,4096 --runs 2 --arms dense_cached,fold_cached --mtp \
      --out results/kas_head/a100_mtp.json                                  # K3: fold shared by main + 3 MTP heads
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import traceback
from contextlib import contextmanager
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

HERE = Path(__file__).resolve()
PERF = HERE.parents[1]                   # teams/06-performance
TEAMS = HERE.parents[2]
for p in (PERF, TEAMS / "04-ke2/handoff/kas_v2_fold", TEAMS / "04-ke2/handoff/kas_v2_speed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models.kas_v2 import KASCodec, KASHead, load_kas_table   # noqa: E402
from models.linear_ce import linear_cross_entropy_fused       # noqa: E402
from perfkit.timer import stats                               # noqa: E402
import kas_fold as _kas_fold                                  # noqa: E402
from kas_fold import fold_kas_head, folded_class              # noqa: E402
from fold_variants import chunked_fold_ce                     # noqa: E402

try:                       # fused-kernel arms (kas_v10, ...) only when kernels/kas_head is present
    from kernels import kas_head                              # noqa: E402
    KAS_VERSIONS = kas_head.VERSIONS
except ImportError:
    kas_head, KAS_VERSIONS = None, ()

HEAD_PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")
IGNORE_INDEX = -100
# TSAI's posted numbers (their GPU), for the ratio column only. (d768 ms, d4096 ms, d4096 peak GiB)
TSAI = {
    "gather": (628, 683, 1.84),
    "fold_cached": (144, 552, 10.1),
    "dense_cached": (126, 458, 5.9),
    "tsai_fused_bf16": (79, 100, 1.43),
}


# ------------------------------------------------------------------------------ setup

class Ctx:
    """One width: the KAS head, hidden states, targets, and a lazily built dense weight (the fold, detached)."""

    def __init__(self, rows, lengths, d, n, seed, device):
        g = torch.Generator().manual_seed(seed)
        self.d, self.n, self.device = d, n, device
        codec = KASCodec().to(device)
        self.head = KASHead(rows, lengths, d, codec).to(device).train()
        self.head.tok_dropout = 0.0
        with torch.no_grad():
            V = self.head.out_features
            self.head.W_out.copy_(torch.randn(d, 2048, generator=g) * 2048 ** -0.5)
            self.head.beta.copy_(1.0 + 0.1 * torch.randn(33, generator=g))
            self.head.unigram.copy_(0.1 * torch.randn(V, generator=g))
            self.head.tok_u.copy_(torch.randn(V, 64, generator=g) * 0.02)
            self.head.tok_c.copy_(torch.randn(64, d, generator=g) * d ** -0.5)
        self.h = (torch.randn(n, d, generator=g)).to(device).requires_grad_(True)
        self.y = torch.randint(0, self.head.out_features, (n,), generator=g).to(device)
        self._dense = None
        self._mtp = None
        self.seed = seed

    def mtp(self, depths):
        """[(h, y)] for the MTP heads (depth 1..depths): own seeded hidden states and targets, built once."""
        if self._mtp is None or len(self._mtp) != depths:
            g = torch.Generator().manual_seed(self.seed + 1)
            self._mtp = [(torch.randn(self.n, self.d, generator=g).to(self.device).requires_grad_(True),
                          torch.randint(0, self.head.out_features, (self.n,), generator=g).to(self.device))
                         for _ in range(depths)]
        return self._mtp

    def dense(self):
        if self._dense is None:
            with torch.no_grad():
                W, b = fold_kas_head(self.head)
            self._dense = (torch.nn.Parameter(W.detach().clone()), torch.nn.Parameter(b.detach().clone()))
        return self._dense


def chunked_ce(logits_fn, h, y, chunks):
    """GPT._chunked_ce: checkpointed position chunks, sum CE, divide by the non-ignored count."""
    def piece(hc, yc):
        return F.cross_entropy(logits_fn(hc), yc, reduction="sum", ignore_index=IGNORE_INDEX)
    total = sum(torch.utils.checkpoint.checkpoint(piece, hc, yc, use_reentrant=False)
                for hc, yc in zip(h.chunk(chunks), y.chunk(chunks)))
    return total / (y != IGNORE_INDEX).sum().clamp_min(1)


def softcap_fn(z, cap):
    return z if not cap else cap * torch.tanh(z / cap)


def reference_ce(head, h, y, *, softcap, chunks=8):
    """The fp32 gather head (KASHead.forward, autocast off) + softcap + mean CE, in checkpointed position chunks."""
    def logits(hc):
        with torch.autocast(device_type=hc.device.type, enabled=False):
            return softcap_fn(head(hc.float()).contiguous().float(), softcap)
    return chunked_ce(logits, h.reshape(-1, head.in_features), y.reshape(-1), chunks)


def _fold_fp32(head):
    """The fold as folded_class runs it: autocast off, fp32 W_fold."""
    with torch.autocast(device_type="cuda", enabled=False):
        return fold_kas_head(head)


def _bf16_pair(x, W):
    return x.to(torch.bfloat16), W.to(torch.bfloat16)


# ------------------------------------------------------------------------------ arms
# builder(ctx, args) -> (loss_fn(h, y) -> scalar loss, {name: parameter}, autocast: bool)

def arm_gather(ctx, args):
    head = ctx.head
    fn = lambda h, y: chunked_ce(lambda hc: head(hc.float()).contiguous().float(), h, y, args.ce_chunks)  # noqa: E731
    return fn, {k: getattr(head, k) for k in HEAD_PARAMS}, True


def arm_fold_cached(ctx, args):
    head = ctx.head

    def fn(h, y):
        W, b = _fold_fp32(head)
        return linear_cross_entropy_fused(h, W, y, bias=b, chunks=args.ce_chunks, ignore_index=IGNORE_INDEX)
    return fn, {k: getattr(head, k) for k in HEAD_PARAMS}, True


def arm_fold_chunked(ctx, args):
    """Team 4's chunked fold + CE (#1130): exact, no [V, d] fold or [N, V] logits at once; fp32 (autocast off)."""
    head = ctx.head
    fn = lambda h, y: chunked_fold_ce(head, h.float(), y, chunk=args.fold_chunk,  # noqa: E731
                                      ignore_index=IGNORE_INDEX)
    return fn, {k: getattr(head, k) for k in HEAD_PARAMS}, False


def _official(name):
    if name == "liger":
        from kernels.triton_liger import linear_cross_entropy_liger as f
    else:
        from kernels.triton_cce import linear_cross_entropy_cce as f
    return f


def _arm_fold_official(name):
    def build(ctx, args):
        head, ce = ctx.head, _official(name)

        def fn(h, y):
            W, b = _fold_fp32(head)
            x, Wb = _bf16_pair(h, W)
            return ce(x, Wb, y, bias=b, ignore_index=IGNORE_INDEX)
        return fn, {k: getattr(head, k) for k in HEAD_PARAMS}, False
    return build


def arm_dense_cached(ctx, args):
    W, b = ctx.dense()
    fn = lambda h, y: linear_cross_entropy_fused(h, W, y, bias=b, chunks=args.ce_chunks,  # noqa: E731
                                                 ignore_index=IGNORE_INDEX)
    return fn, {"W": W, "b": b}, True


def _arm_dense_official(name):
    def build(ctx, args):
        (W, b), ce = ctx.dense(), _official(name)

        def fn(h, y):
            x, Wb = _bf16_pair(h, W)
            return ce(x, Wb, y, bias=b, ignore_index=IGNORE_INDEX)
        return fn, {"W": W, "b": b}, False
    return build


def arm_gather_cap(ctx, args):
    """Today's head with the softcap CE (torch): the gather baseline on the fused kernel's maths."""
    head, cap = ctx.head, args.softcap
    fn = lambda h, y: chunked_ce(  # noqa: E731
        lambda hc: softcap_fn(head(hc.float()).contiguous().float(), cap), h, y, args.ce_chunks)
    return fn, {k: getattr(head, k) for k in HEAD_PARAMS}, True


_KAS_OPTS = {"bn": "block_n", "bv": "block_v", "bu": "block_u", "wf": "warps_fwd", "wb": "warps_bwd",
             "cn": "chunk_n", "sg": "seg", "bk": "block_k", "bc": "block_c", "wc": "warps_cell"}


def _kas_overrides(tags):
    """'+'-separated variant tags of a kas arm set an int Config field (_KAS_OPTS: bn64 -> block_n=64, wb4 ->
    warps_bwd=4, ...); any other tag sets that boolean Config field True. e.g. kas_v10+bn64, kas_v10+cn512."""
    out = {}
    for t in tags:
        key = next((k for k in _KAS_OPTS if t.startswith(k) and t[len(k):].isdigit()), None)
        if key:
            out[_KAS_OPTS[key]] = int(t[len(key):])
        else:
            out[t] = True
    return out


def _arm_kas(version, tags=()):
    """Fused KAS head + softcapped CE, kernels/kas_head/<version>.py, with optional Config overrides."""
    def build(ctx, args):
        mod = kas_head.get(version)
        cfg = mod.Config(softcap=args.softcap, **_kas_overrides(tags))
        fn = lambda h, y: mod.kas_head_ce(ctx.head, h, y, cfg=cfg)  # noqa: E731
        return fn, {k: getattr(ctx.head, k) for k in HEAD_PARAMS}, False
    return build


MTP_DEPTHS = 3                     # V4: main head + 3 MTP heads


class HeadLosses:
    """Each head's loss of an MTP arm's forward, recorded only while .on (exactness), never in the timed loop."""
    def __init__(self):
        self.on, self.vals = False, []

    def add(self, loss):
        if self.on:
            self.vals.append(float(loss))
        return loss


class FoldCount:
    """Counts fold builds; the MTP arms report builds per forward (1 shared, 4 per head)."""
    def __init__(self):
        self.n = 0

    def __call__(self, head):
        self.n += 1
        return _fold_fp32(head)


@contextmanager
def _count_kas_fold(counter):
    """Count kas_fold.fold_kas_head calls (the builds FoldedKASHead.shared_fold() makes) into counter.n."""
    orig = _kas_fold.fold_kas_head

    def counting(*a, **k):
        counter.n += 1
        return orig(*a, **k)
    _kas_fold.fold_kas_head = counting
    try:
        yield
    finally:
        _kas_fold.fold_kas_head = orig


def folded_view(head):
    """The same head, sharing its Parameter objects, as Team 4's FoldedKASHead (#1130), so .shared_fold() is there."""
    view = copy.copy(head)
    view.__class__ = folded_class(type(head))
    return view


def _arm_fold_mtp(shared):
    def build(ctx, args):
        head, fold, mtp, parts = ctx.head, FoldCount(), ctx.mtp(MTP_DEPTHS), HeadLosses()
        view = folded_view(head)

        def fn(h, y):
            pairs = [(h, y)] + mtp
            if shared:          # one fold per forward via the production API; every head's fold() reuses it
                with _count_kas_fold(fold):
                    block = view.shared_fold()
                    with torch.autocast(device_type=h.device.type, enabled=False):   # fp32 W_fold, as _fold_fp32
                        block.__enter__()
                    try:
                        total = 0
                        for hk, yk in pairs:
                            W, b = view.fold()
                            total = total + parts.add(linear_cross_entropy_fused(
                                hk, W, yk, bias=b, chunks=args.ce_chunks, ignore_index=IGNORE_INDEX))
                    finally:
                        block.__exit__(None, None, None)
                return total
            total = 0
            for hk, yk in pairs:
                W, b = fold(head)
                total = total + parts.add(linear_cross_entropy_fused(hk, W, yk, bias=b, chunks=args.ce_chunks,
                                                                     ignore_index=IGNORE_INDEX))
            return total
        fn.fold_count, fn.head_losses = fold, parts
        return fn, {k: getattr(head, k) for k in HEAD_PARAMS}, True
    return build


class TableCount:
    """Counts the fused kernel's cell-table builds (Q from W_out + the S^T GEMM) per forward."""
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1


def _arm_kas_mtp(shared, version="v10", tags=()):
    """Fused KAS kernel on main + 3 MTP heads: one table build and one kernel pass for all four (shared), or one
    per head (perhead, 4 builds). Loss = plain sum of the 4 mean CEs, as the fold MTP arms."""
    def build(ctx, args):
        mod, head, mtp, count = kas_head.get(version), ctx.head, ctx.mtp(MTP_DEPTHS), TableCount()
        cfg, parts = mod.Config(softcap=args.softcap, **_kas_overrides(tags)), HeadLosses()

        def fn(h, y):
            pairs = [(h, y, 1.0)] + [(hk, yk, 1.0) for hk, yk in mtp]
            if shared:
                return mod.kas_head_ce_multi(head, pairs, cfg=cfg, on_table_build=count,
                                             head_losses=parts.vals if parts.on else None)
            return sum(parts.add(mod.kas_head_ce_multi(head, [p], cfg=cfg, on_table_build=count)) for p in pairs)
        fn.fold_count, fn.head_losses = count, parts
        return fn, {k: getattr(head, k) for k in HEAD_PARAMS}, False
    return build


def arm_dense_mtp3(ctx, args):
    (W, b), mtp, parts = ctx.dense(), ctx.mtp(MTP_DEPTHS), HeadLosses()

    def fn(h, y):
        return sum(parts.add(linear_cross_entropy_fused(hk, W, yk, bias=b, chunks=args.ce_chunks,
                                                        ignore_index=IGNORE_INDEX)) for hk, yk in [(h, y)] + mtp)
    fn.head_losses = parts
    return fn, {"W": W, "b": b}, True


def reference_mtp(ctx, args, cap):
    """The fp32 gather reference summed over the main head and the MTP heads' (h, y) pairs, with each head's loss.
    Tensors on the CPU."""
    head, mtp, parts = ctx.head, ctx.mtp(MTP_DEPTHS), HeadLosses()
    parts.on = True
    fn = lambda h, y: sum(parts.add(reference_ce(head, hk, yk, softcap=cap, chunks=args.ce_chunks))  # noqa: E731
                          for hk, yk in [(h, y)] + mtp)
    return to_host((*fwd_bwd(ctx, fn, {k: getattr(head, k) for k in HEAD_PARAMS}, autocast=False), parts.vals))


def fold_builds(ctx, fn, params, autocast):
    """Fold builds in one forward + backward of an MTP arm."""
    fn.fold_count.n = 0
    fwd_bwd(ctx, fn, params, autocast)
    return fn.fold_count.n


ARMS = {
    "gather": arm_gather,
    "fold_cached": arm_fold_cached,
    "fold_chunked": arm_fold_chunked,
    "fold_liger": _arm_fold_official("liger"),
    "fold_cce": _arm_fold_official("cce"),
    "dense_cached": arm_dense_cached,
    "dense_liger": _arm_dense_official("liger"),
    "dense_cce": _arm_dense_official("cce"),
    "gather_cap": arm_gather_cap,
    **{f"kas_{v}": _arm_kas(v) for v in KAS_VERSIONS},
    "fold_mtp3_shared": _arm_fold_mtp(shared=True),
    "fold_mtp3_perhead": _arm_fold_mtp(shared=False),
    "dense_mtp3": arm_dense_mtp3,
    **{f"kas_{v}_mtp3_{kind}": _arm_kas_mtp(kind == "shared", v) for v in KAS_VERSIONS
       if hasattr(kas_head.get(v), "kas_head_ce_multi") for kind in ("shared", "perhead")},
}
# arms whose parameters are the KAS head's (grad_rel per parameter) and arms with the softcapped CE (their reference
# is the softcapped fp32 gather head; the others compare with the uncapped one)
KAS_ARMS = {"gather", "fold_cached", "fold_chunked", "fold_liger", "fold_cce", "gather_cap", "fold_mtp3_shared",
            "fold_mtp3_perhead"} | {f"kas_{v}" for v in KAS_VERSIONS}
KAS_MTP_ARMS = {a for a in ARMS if a.startswith("kas_") and "_mtp3_" in a}   # fused kernel, main + 3 MTP heads
KAS_ARMS |= KAS_MTP_ARMS
MTP_ARMS = {"fold_mtp3_shared", "fold_mtp3_perhead", "dense_mtp3"} | KAS_MTP_ARMS   # loss over main + MTP heads
MTP_SHARE = {"fold_mtp3_shared": "Y", "fold_mtp3_perhead": "N",      # "fold builds" = table builds for kas
             **{a: "Y" if a.endswith("_shared") else "N" for a in KAS_MTP_ARMS}}
CAP_ARMS = {"gather_cap"} | {f"kas_{v}" for v in KAS_VERSIONS} | KAS_MTP_ARMS


# ------------------------------------------------------------------------------ measurement

def _zero(ctx, params):
    ctx.h.grad = None
    for hk, _ in (ctx._mtp or ()):
        hk.grad = None
    for p in params.values():
        p.grad = None


def fwd_bwd(ctx, fn, params, autocast):
    _zero(ctx, params)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        loss = fn(ctx.h, ctx.y)
    loss.backward()
    return loss.detach().float(), ctx.h.grad.detach().clone(), {
        k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in params.items()}


def to_host(ref):
    """A reference's tensors on the CPU: kept for the whole run, they would otherwise sit in GPU memory under every
    arm's peak (one dL/dh [N, d] fp32 plus the head's gradients per reference, about 0.19 GiB at d 4096)."""
    loss, dh, grads, *rest = ref
    return (loss.cpu(), dh.cpu(), {k: (g.cpu() if g is not None else None) for k, g in grads.items()}, *rest)


def reference(ctx, args, cap):
    """fp32 gather head, (softcapped) plain chunked CE, autocast off (reference_ce above). Tensors on the CPU."""
    head = ctx.head
    fn = lambda h, y: reference_ce(head, h, y, softcap=cap, chunks=args.ce_chunks)  # noqa: E731
    return to_host(fwd_bwd(ctx, fn, {k: getattr(head, k) for k in HEAD_PARAMS}, autocast=False))


def rel(a, b):
    b = b.to(a.device)                    # references are kept on the CPU (to_host)
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30))


def _nonzero(t):
    return t is not None and bool((t != 0).any())


def exactness(ctx, name, fn, params, autocast, ref):
    parts = getattr(fn, "head_losses", None)
    if parts is not None:
        parts.on, parts.vals[:] = True, []
    loss1, dh1, g1 = fwd_bwd(ctx, fn, params, autocast)
    if parts is not None:
        parts.on = False
    # Rule 6 gradient coverage: after one fwd + bwd every trainable parameter of the arm and every head's dL/dh has a
    # non-zero gradient (a term dropped from the loss or detached shows as a missing gradient)
    missing = [k for k, g in g1.items() if not _nonzero(g)] + ([] if _nonzero(dh1) else ["h"])
    missing += [f"h_mtp{i + 1}" for i, (hk, _) in enumerate(ctx._mtp or ()) if name in MTP_ARMS
                and not _nonzero(hk.grad)]
    loss2, dh2, g2 = fwd_bwd(ctx, fn, params, autocast)
    det = bool(torch.equal(loss1, loss2) and torch.equal(dh1, dh2)
               and all((g1[k] is None and g2[k] is None) or torch.equal(g1[k], g2[k]) for k in g1))
    out = {"ce_diff": abs(float(loss1) - float(ref[0])), "dh_rel": rel(dh1, ref[1]), "det": det, "loss": float(loss1),
           "grad_cov": not missing, "grad_cov_missing": missing}
    if parts is not None and len(ref) > 3 and len(parts.vals) == len(ref[3]):
        out["head_ce_diff"] = [abs(a - b) for a, b in zip(parts.vals, ref[3])]     # TSAI: each head within 1e-4
    if name in KAS_ARMS:
        per = {k: rel(g1[k], ref[2][k]) for k in HEAD_PARAMS}
        out["grad_rel"] = max(per.values())
        out["grad_rel_per_param"] = per
    return out


def timing(ctx, fn, params, autocast, iters, warmup):
    fwd, bwd, tot = [], [], []
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + iters):
        _zero(ctx, params)
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e0.record()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            loss = fn(ctx.h, ctx.y)
        e1.record()
        loss.backward()
        e2.record()
        torch.cuda.synchronize()
        if i >= warmup:
            fwd.append(e0.elapsed_time(e1))
            bwd.append(e1.elapsed_time(e2))
            tot.append(e0.elapsed_time(e2))
    peak = torch.cuda.max_memory_allocated()
    _zero(ctx, params)
    return {"fwd_ms": stats(fwd)["median"], "bwd_ms": stats(bwd)["median"], "ms": stats(tot)["median"],
            "ms_stats": stats(tot), "peak_GiB": peak / 2**30, "extra_GiB": (peak - base) / 2**30}


def profile(ctx, fn, params, autocast, rows=15):
    from torch.profiler import ProfilerActivity, profile as prof
    fwd_bwd(ctx, fn, params, autocast)       # warm
    torch.cuda.synchronize()
    with prof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fwd_bwd(ctx, fn, params, autocast)
        torch.cuda.synchronize()
    return p.key_averages().table(sort_by="self_cuda_time_total", row_limit=rows)


# ------------------------------------------------------------------------------ report

def env():
    def git(*a):     # no .git on a remote copy (Modal): the launcher passes KAS_GIT_SHA / KAS_GIT_DIRTY
        try:
            return subprocess.check_output(["git", *a], cwd=PERF, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            if a[0] == "rev-parse":
                return os.environ.get("KAS_GIT_SHA", "unknown")
            return os.environ.get("KAS_GIT_DIRTY", "")
    try:
        import triton
        tv = triton.__version__
    except Exception:
        tv = None
    return {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda, "triton": tv,
            "python": platform.python_version(), "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--", ".")), "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def arm_dtype(arm):
    """The maths each arm does (Team 4's referee, #1139); every one accumulates in fp32."""
    base = arm.split("+")[0]
    if base in ("gather", "gather_cap"):
        return "fp32"
    if base.startswith("kas_"):
        return "bf16 in (fused)"
    if base.endswith(("_liger", "_cce")):
        return "bf16 in (arm)"
    return "bf16 autocast"


def markdown(rows, e, args):
    floor = {}                         # (d, MTP arm or not) -> median ms of its dense floor
    for r in rows:
        if r["arm"] in ("dense_cached", "dense_mtp3") and "ms" in r:
            floor.setdefault((r["d"], r["arm"] == "dense_mtp3"), []).append(r["ms"])
    floor = {k: sorted(v)[len(v) // 2] for k, v in floor.items()}
    out = [f"GPU {e['gpu']}, torch {e['torch']}, triton {e['triton']}, CUDA {e['cuda']}, commit {e['git_sha'][:8]}"
           f"{' (dirty)' if e['git_dirty'] else ''}. N {args.tokens}, V 131,072, median of {args.iters}, "
           f"{args.runs} runs. Gates: CE diff <= 1e-4, grad rel <= 3e-2.", "",
           "| impl | dtype | cap | d | run | fwd ms | bwd ms | fwd+bwd ms | x dense | TSAI x dense | peak GiB "
           "| extra GiB | max CE diff | per-head CE diff | grad rel | dh rel | grad cov | det | mtp_table_share "
           "| fold builds |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            out.append(f"| {r['arm']} | {arm_dtype(r['arm'])} | {r.get('softcap') or '-'} | {r['d']} | {r['run']} "
                       f"| error: {r['error'][:80]} |||||||||||||||")
            continue
        fk = (r["d"], r["arm"] in MTP_ARMS)
        ratio = r["ms"] / floor[fk] if fk in floor else None
        # TSAI's ratios are single-head: no TSAI x dense on the 4-head MTP rows
        t = None if r["arm"] in MTP_ARMS else TSAI.get("tsai_fused_bf16" if r["arm"].startswith("kas_") else r["arm"])
        td = TSAI["dense_cached"][0 if r["d"] == 768 else 1] if r["d"] in (768, 4096) else None
        tr = (t[0 if r["d"] == 768 else 1] / td) if (t and td) else None
        heads = " / ".join(f"{x:.1e}" for x in r["head_ce_diff"]) if r.get("head_ce_diff") else "-"
        cov = ("Y" if r["grad_cov"] else "N: " + ",".join(r["grad_cov_missing"])) if "grad_cov" in r else "-"
        out.append(f"| {r['arm']} | {arm_dtype(r['arm'])} | {r.get('softcap') or '-'} | {r['d']} | {r['run']} "
                   f"| {r['fwd_ms']:.1f} | {r['bwd_ms']:.1f} | {r['ms']:.1f} "
                   f"| {fmt(ratio, '.3f')} | {fmt(tr, '.3f')} | {r['peak_GiB']:.2f} | {r['extra_GiB']:.2f} "
                   f"| {fmt(r.get('ce_diff'), '.1e')} | {heads} | {fmt(r.get('grad_rel'), '.1e')} "
                   f"| {fmt(r.get('dh_rel'), '.1e')} | {cov} | {'Y' if r.get('det') else 'N' if 'det' in r else '-'} "
                   f"| {MTP_SHARE.get(r['arm'], '-')} | {r.get('fold_builds', '-')} |")
    out += ["", "TSAI target (their GPU): fused bf16 = 0.627x dense at d 768 (79/126), 0.218x at d 4096 (100/458), "
            "peak 1.43 GiB at d 4096. Beat these ratios."]
    if any(r["arm"] in MTP_ARMS for r in rows):
        out += ["", f"MTP arms: main + {MTP_DEPTHS} MTP heads, loss = sum of the 4 mean CEs; their x dense is against "
                "dense_mtp3 and their CE diff / grad rel against the fp32 gather head over the same 4 (h, y) pairs. "
                "Per-head CE diff: main, MTP 1, 2, 3, each against its own fp32 head loss (TSAI: each within 1e-4, "
                "and the sum).", "", "grad cov (Rule 6): after one fwd + bwd, every trainable parameter of the arm "
                "and every head's dL/dh has a non-zero gradient (N lists the missing ones)."]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--widths", default="768,4096")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--arms", default=",".join(a for a in ARMS if a not in MTP_ARMS),
                    help="default: every arm except the MTP ones; add them with "
                         "--arms fold_mtp3_shared,fold_mtp3_perhead,dense_mtp3 (or --mtp)")
    ap.add_argument("--mtp", action="store_true", help="also run the three MTP arms (K3, mtp_table_share)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--ce-chunks", type=int, default=8)
    ap.add_argument("--fold-chunk", type=int, default=4096,
                    help="fold_chunked: vocabulary rows folded per chunk (Team 4's default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--softcap", type=float, default=15.0,
                    help="softcap of the gather_cap and kas_* arms (V4 EXP_SOFTCAP default 15); 0 = none")
    ap.add_argument("--no-exact", action="store_true", help="skip the reference and exactness columns")
    ap.add_argument("--profile", action="store_true", help="top CUDA kernels per arm into the log")
    ap.add_argument("--out", type=Path, default=None, help="JSON report; .md and .log written beside it")
    args = ap.parse_args()
    args.softcap = args.softcap or None
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required")
    arms = [a for a in args.arms.split(",") if a]
    if args.mtp:
        arms += [a for a in ARMS if a in MTP_ARMS and a not in arms]
    for a in arms:                          # kas variants: kas_v10+bn64 (see _kas_overrides)
        base, *tags = a.split("+")
        if tags and base in KAS_MTP_ARMS:                 # kas_v10_mtp3_shared+cn2048
            ARMS[a] = _arm_kas_mtp(base.endswith("_shared"), base[len("kas_"):].split("_mtp3_")[0], tags)
            KAS_ARMS.add(a)
            CAP_ARMS.add(a)
            MTP_ARMS.add(a)
            MTP_SHARE[a] = MTP_SHARE[base]
        elif tags and base in ARMS and base.startswith("kas_"):
            ARMS[a] = _arm_kas(base[len("kas_"):], tags)
            KAS_ARMS.add(a)
            CAP_ARMS.add(a)
    unknown = set(arms) - set(ARMS)
    if unknown:
        sys.exit(f"unknown arms {sorted(unknown)}; known {list(ARMS)}")

    e = env()
    log = [json.dumps(e)]
    print(log[0], flush=True)
    rows_t, lengths = load_kas_table(131072)
    results = []
    for d in (int(w) for w in args.widths.split(",")):
        ctx = Ctx(rows_t, lengths, d, args.tokens, args.seed, "cuda")
        refs = {}
        if not args.no_exact:
            for cap, mtp in {(args.softcap if a in CAP_ARMS else None, a in MTP_ARMS) for a in arms}:
                refs[cap, mtp] = (reference_mtp if mtp else reference)(ctx, args, cap)
                log.append(f"d={d} reference (softcap {cap}{', main + 3 MTP heads' if mtp else ''}) "
                           f"loss {float(refs[cap, mtp][0]):.6f}")
            ctx._mtp = None            # MTP inputs only while an MTP arm runs (rebuilt from the seed), so the other
                                       # arms' absolute peak is unchanged
        for run in range(1, args.runs + 1):
            for name in arms:
                cap = args.softcap if name in CAP_ARMS else None
                row = {"arm": name, "d": d, "run": run, "softcap": cap}
                fn = params = None
                try:
                    fn, params, autocast = ARMS[name](ctx, args)
                    if refs and run == 1:
                        row.update(exactness(ctx, name, fn, params, autocast, refs[cap, name in MTP_ARMS]))
                    if name in MTP_SHARE and run == 1:
                        row["fold_builds"] = fold_builds(ctx, fn, params, autocast)
                    row.update(timing(ctx, fn, params, autocast, args.iters, args.warmup))
                    if args.profile and run == 1:
                        log += [f"==== profile {name} d={d}", profile(ctx, fn, params, autocast)]
                except Exception as exc:                     # an arm that cannot run is a row, not a crash
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    log.append(f"==== error {name} d={d}\n{traceback.format_exc()}")
                    print(log[-1], flush=True)
                # free the arm before the next one, so each arm's absolute peak holds only its own memory
                if params:
                    _zero(ctx, params)
                del fn, params
                if name.startswith("dense"):
                    ctx._dense = None
                if name in MTP_ARMS:
                    ctx._mtp = None
                gc.collect()
                torch.cuda.empty_cache()
                results.append(row)
                msg = json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()
                                  if k not in ("ms_stats", "grad_rel_per_param")})
                print(msg, flush=True)
                log.append(msg)
        # carry exactness from run 1 to run 2 rows for the table
        first = {(r["arm"], r["d"]): r for r in results if r["run"] == 1 and r["d"] == d}
        for r in results:
            if r["d"] == d and r["run"] > 1 and "error" not in r:
                for k in ("ce_diff", "grad_rel", "dh_rel", "det", "fold_builds", "grad_cov", "grad_cov_missing",
                          "head_ce_diff"):
                    if k in first.get((r["arm"], d), {}):
                        r[k] = first[(r["arm"], d)][k]
        del ctx
        torch.cuda.empty_cache()

    md = markdown(results, e, args)
    print("\n" + md)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"env": e, "args": vars(args) | {"out": str(args.out)}, "rows": results},
                                       indent=1, default=str))
        args.out.with_suffix(".md").write_text(md + "\n")
        args.out.with_suffix(".log").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
