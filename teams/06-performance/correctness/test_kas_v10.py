"""Fused KAS head v10 (kernels/kas_head/v10.py) against the fp32 gather head + softcapped CE (CUDA + Triton only).

Small synthetic byte table (V = 1000, so the last vocab tile is partial), N = 200 (the last token tile is partial),
some ignored targets:
  exact maths   fp32 cell table and IEEE dots: loss 1e-5, every gradient 1e-4 (relative to its largest entry)
  bf16          the speed path: loss 5e-3, gradients 3e-2 (TSAI's gradient tolerance; N is small, so the loss is looser
                than TSAI's 1e-4 at N = 8192)
with and without softcap 15, in train mode with the row dropout mask passed in, with other tile and chunk shapes
(several token chunks, split cells, several cell blocks per tile), bit-exact reruns, and main + 3 MTP heads in one
pass (one table build).
"""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA needed", allow_module_level=True)

from kernels.kas_head import v10                                # noqa: E402
from kernels.kas_head._common import reference_ce               # noqa: E402
from models.kas_v2 import KASCodec, KASHead                     # noqa: E402

PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")
V, D, N = 1000, 64, 200
SHAPES = [{}, {"chunk_n": 64, "seg": 8, "block_c": 32}, {"block_u": 16, "block_n": 64, "block_v": 64},
          {"chunk_n": 64, "block_n": 32, "seg": 2}]


def _head(seed=0):
    torch.manual_seed(seed)                      # KASHead draws W_out and tok_c from the global RNG
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, 13, (V,), generator=g)
    rows = torch.randint(0, 256, (V, 12), generator=g, dtype=torch.int64).to(torch.uint8)
    head = KASHead(rows, lengths, D, KASCodec().cuda()).cuda()
    with torch.no_grad():
        head.beta.copy_(1.0 + 0.1 * torch.randn(33, generator=g))
        head.unigram.copy_(0.5 * torch.randn(V, generator=g))
        head.tok_u.copy_(0.3 * torch.randn(V, 64, generator=g))
    return head


def _inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(N, D, generator=g).cuda()
    y = torch.randint(0, V, (N,), generator=g)
    y[::7] = -100
    return h, y.cuda()


def _grads(head, h, loss):
    h.grad = None
    head.zero_grad(set_to_none=True)
    loss.backward()
    return float(loss), {"h": h.grad.clone(), **{k: getattr(head, k).grad.clone() for k in PARAMS}}


def _rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30))


def _tol(precision):
    return (1e-5, 1e-4) if precision == "fp32" else (5e-3, 3e-2)


def _dtype(precision):
    return torch.float32 if precision == "fp32" else torch.bfloat16


@pytest.mark.parametrize("softcap", [15.0, None])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_matches_reference(softcap, precision):
    head = _head().eval()
    h, y = _inputs()
    h.requires_grad_(True)
    ref_loss, ref = _grads(head, h, reference_ce(head, h, y, softcap=softcap))
    cfg = v10.Config(softcap=softcap, cell_dtype=_dtype(precision))
    loss, got = _grads(head, h, v10.kas_head_ce(head, h, y, cfg=cfg))
    tol_loss, tol_grad = _tol(precision)
    assert abs(loss - ref_loss) <= tol_loss, (loss, ref_loss)
    for k in ref:
        assert _rel(got[k], ref[k]) <= tol_grad, (k, _rel(got[k], ref[k]))


@pytest.mark.parametrize("opts", SHAPES[1:])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_tile_and_chunk_shapes_match_reference(opts, precision):
    """Several token chunks (the last one partial), cells split into many items, several cell blocks per tile."""
    head = _head().eval()
    h, y = _inputs()
    h.requires_grad_(True)
    ref_loss, ref = _grads(head, h, reference_ce(head, h, y, softcap=15.0))
    cfg = v10.Config(softcap=15.0, cell_dtype=_dtype(precision), **opts)
    loss, got = _grads(head, h, v10.kas_head_ce(head, h, y, cfg=cfg))
    tol_loss, tol_grad = _tol(precision)
    assert abs(loss - ref_loss) <= tol_loss, (loss, ref_loss)
    for k in ref:
        assert _rel(got[k], ref[k]) <= tol_grad, (k, _rel(got[k], ref[k]))


def test_dropout_mask_passed_in():
    """Train mode with a fixed keep mask: the kernel's u must be tok_u * keep / 0.95, as the fold applies it."""
    head = _head().train()
    keep = torch.rand(V, generator=torch.Generator().manual_seed(5)) < 0.95
    h, y = _inputs()
    ref = _head().eval()                         # eval-mode head whose tok_u is the masked one
    with torch.no_grad():
        ref.tok_u.copy_(head.tok_u * keep.cuda().reshape(-1, 1).float() / 0.95)
    ref_loss = reference_ce(ref, h, y, softcap=15.0)
    ref_loss.backward()
    loss = v10.kas_head_ce(head, h, y, keep=keep.cuda(), cfg=v10.Config(softcap=15.0, cell_dtype=torch.float32))
    loss.backward()
    assert abs(float(loss) - float(ref_loss)) <= 1e-5, (float(loss), float(ref_loss))
    # the backward through the mask: d/dtok_u = keep / 0.95 * d/du (dropped rows exactly 0, kept rows as the reference)
    k = keep.cuda()
    assert torch.equal(head.tok_u.grad[~k], torch.zeros_like(head.tok_u.grad[~k]))
    expect = ref.tok_u.grad * k.reshape(-1, 1).float() / 0.95
    assert _rel(head.tok_u.grad, expect) <= 1e-4, _rel(head.tok_u.grad, expect)


@pytest.mark.parametrize("opts", SHAPES)
def test_backward_is_bit_exact_run_to_run(opts):
    """No atomics: three identical backward passes give bit-equal gradients (bf16 speed path)."""
    head = _head().eval()
    h, y = _inputs()
    h.requires_grad_(True)
    runs = [_grads(head, h, v10.kas_head_ce(head, h, y, cfg=v10.Config(softcap=15.0, **opts))) for _ in range(3)]
    for loss, g in runs[1:]:
        assert loss == runs[0][0]
        for k in g:
            assert torch.equal(g[k], runs[0][1][k]), k


def _mtp_inputs():
    hs, ys = [], []
    for k in range(4):
        h, y = _inputs(seed=10 + k)
        if k == 2:
            y[::3] = -100
        hs.append(h.requires_grad_(True))
        ys.append(y)
    return hs, ys, [1.0, 0.3, 0.3, 0.3]


def _mtp_grads(head, hs, loss):
    for h in hs:
        h.grad = None
    head.zero_grad(set_to_none=True)
    loss.backward()
    out = {k: getattr(head, k).grad.clone() for k in PARAMS}
    out.update({f"h{k}": h.grad.clone() for k, h in enumerate(hs)})
    return float(loss), out


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_multi_head_one_table_build(precision):
    """Main + 3 MTP heads (weights 1, 0.3, 0.3, 0.3; ignored targets in one depth) in one pass: one table build.
    fp32: loss and every gradient (head and each h) equal the weighted sum of four single-head calls (1e-5
    relative: stacked against separate GEMMs sum in another order). bf16: the gates against the fp32 reference
    summed over the same pairs."""
    head = _head().eval()
    hs, ys, wts = _mtp_inputs()
    cfg = v10.Config(softcap=15.0, cell_dtype=_dtype(precision))
    builds = []
    loss_m, g_m = _mtp_grads(head, hs, v10.kas_head_ce_multi(head, list(zip(hs, ys, wts)), cfg=cfg,
                                                             on_table_build=lambda: builds.append(1)))
    assert len(builds) == 1
    if precision == "fp32":
        loss_s, g_s = _mtp_grads(head, hs, sum(w * v10.kas_head_ce(head, h, y, cfg=cfg)
                                               for h, y, w in zip(hs, ys, wts)))
        tol_l, tol_g = 1e-5, 1e-5
    else:
        loss_s, g_s = _mtp_grads(head, hs, sum(w * reference_ce(head, h, y, softcap=15.0)
                                               for h, y, w in zip(hs, ys, wts)))
        tol_l, tol_g = 5e-3, 3e-2
    assert abs(loss_m - loss_s) <= tol_l * max(1.0, abs(loss_s)), (loss_m, loss_s)
    for k in g_s:
        assert _rel(g_m[k], g_s[k]) <= tol_g, (k, _rel(g_m[k], g_s[k]))


def test_multi_head_is_bit_exact_run_to_run():
    head = _head().eval()
    hs, ys, wts = _mtp_inputs()
    runs = [_mtp_grads(head, hs, v10.kas_head_ce_multi(head, list(zip(hs, ys, wts)), cfg=v10.Config(softcap=15.0)))
            for _ in range(3)]
    for loss, g in runs[1:]:
        assert loss == runs[0][0]
        for k in g:
            assert torch.equal(g[k], runs[0][1][k]), k


def test_metadata_cached_on_the_head_not_by_id():
    """vocab_meta and the tables built from it are cached on the head itself, so a new head (even one that reuses a
    freed head's id) never sees another head's metadata."""
    from kernels.kas_head._common import vocab_meta
    a = _head(seed=0)
    m = vocab_meta(a)
    assert vocab_meta(a) is m and m in a._kas_meta_cache.values()
    v10.tile_cells(m, 32)
    assert ("tile_cells", 32) in m.cache
    b = _head(seed=3)                            # another byte table
    mb = vocab_meta(b)
    assert mb is not m and not torch.equal(mb.lengths, m.lengths)
    del a, m
    c = _head(seed=4)
    assert not hasattr(c, "_kas_meta_cache") or not c._kas_meta_cache


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_large_softcap_uses_online_max(precision):
    """cap > MAX_SHIFT_CAP (40): the forward switches to online (max, sum of exp), still exact."""
    assert v10.MAX_SHIFT_CAP == 40.0
    head = _head().eval()
    h, y = _inputs()
    h.requires_grad_(True)
    ref_loss, ref = _grads(head, h, reference_ce(head, h, y, softcap=50.0))
    cfg = v10.Config(softcap=50.0, cell_dtype=_dtype(precision))
    loss, got = _grads(head, h, v10.kas_head_ce(head, h, y, cfg=cfg))
    tol_loss, tol_grad = _tol(precision)
    assert abs(loss - ref_loss) <= tol_loss, (loss, ref_loss)
    for k in ref:
        assert _rel(got[k], ref[k]) <= tol_grad, (k, _rel(got[k], ref[k]))


def _missing_grads(head, hs):
    """Rule 6: the trainable head parameters and hidden states whose gradient is None or all zero."""
    out = [name for name, p in head.named_parameters() if p.requires_grad
           and (p.grad is None or not bool((p.grad != 0).any()))]
    return out + [f"h{k}" for k, h in enumerate(hs) if h.grad is None or not bool((h.grad != 0).any())]


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("path", ["bf16 fixed shift (fast path)", "bf16 online max (cap 50)", "fp32 exact path"])
def test_rule6_gradient_coverage(path, multi):
    """Rule 6: after one forward + backward, every trainable head parameter and every head's h has a non-zero
    gradient, for v10 and for the reference (reference_ce), on the fast path (bf16, fixed-shift softmax) and off it
    (online max at cap 50; the fp32 exact path); single head, and main + 3 MTP heads in one pass. Train mode, so the
    row dropout path is live. The missing lists (expected empty) are printed (pytest -s)."""
    cap = 50.0 if "cap 50" in path else 15.0
    cfg = v10.Config(softcap=cap, cell_dtype=torch.float32 if "fp32" in path else torch.bfloat16)
    if multi:
        hs, ys, wts = _mtp_inputs()
    else:
        h, y = _inputs()
        hs, ys, wts = [h.requires_grad_(True)], [y], [1.0]
    missing = {}
    for impl in ("v10", "reference_ce"):
        head = _head().train()
        torch.manual_seed(7)                    # the same row dropout draw for both
        for h in hs:
            h.grad = None
        if impl == "v10":
            loss = v10.kas_head_ce_multi(head, list(zip(hs, ys, wts)), cfg=cfg)
        else:
            loss = sum(w * reference_ce(head, h, y, softcap=cap) for h, y, w in zip(hs, ys, wts))
        loss.backward()
        assert sorted(n for n, p in head.named_parameters() if p.requires_grad) == sorted(PARAMS)
        missing[impl] = _missing_grads(head, hs)
    print(f"\nRule 6 [{path}, {'main + 3 MTP' if multi else 'single head'}]: {', '.join(PARAMS)} + {len(hs)} h; "
          f"missing v10 {missing['v10']}, reference_ce {missing['reference_ce']}")
    assert missing == {"v10": [], "reference_ce": []}, missing
