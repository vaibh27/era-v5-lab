"""jobs/bench_kas_head.py on Team 4's post-#1130 fold (CPU): fold_chunked (chunked_fold_ce) gives fold_cached's loss and
gradients and passes the gates; fold_mtp3_shared goes through FoldedKASHead.shared_fold(), builds one fold per forward,
puts its gradients on the head's own parameters and leaves nothing on the module. The script itself needs CUDA; these
functions do not."""
import importlib.util
import types
from pathlib import Path

import pytest
import torch

PERF = Path(__file__).resolve().parents[1]
ARGS = types.SimpleNamespace(ce_chunks=4, softcap=None, fold_chunk=4096)


@pytest.fixture(scope="module")
def B():
    spec = importlib.util.spec_from_file_location("bench_kas_head", PERF / "jobs" / "bench_kas_head.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ctx(B):
    rows, lengths = B.load_kas_table(131072)
    return B.Ctx(rows, lengths, d=16, n=48, seed=0, device="cpu")


def _grads(B, ctx, name):
    fn, params, autocast = B.ARMS[name](ctx, ARGS)
    loss = float(B.fwd_bwd(ctx, fn, params, autocast)[0])
    grads = {k: p.grad.detach().clone() for k, p in params.items()}
    dh = ctx.h.grad.detach().clone()
    B._zero(ctx, params)
    return loss, grads, dh


def test_bench_uses_the_post_1130_fold(B):
    assert hasattr(B.folded_class(B.KASHead), "shared_fold")
    assert B.chunked_fold_ce.__module__ == "fold_variants"


@pytest.mark.parametrize("chunk", [4096, 5000])          # 5000: the last chunk is partial (131,072 = 26 x 5000 + 1,072)
def test_fold_chunked_matches_fold_cached(B, ctx, chunk):
    ARGS.fold_chunk = chunk
    try:
        l_c, g_c, dh_c = _grads(B, ctx, "fold_cached")
        l_k, g_k, dh_k = _grads(B, ctx, "fold_chunked")
    finally:
        ARGS.fold_chunk = 4096
    assert l_k == pytest.approx(l_c, rel=1e-6)
    assert torch.allclose(dh_k, dh_c, rtol=1e-4, atol=1e-7)
    for k in g_c:
        assert torch.allclose(g_k[k], g_c[k], rtol=1e-4, atol=1e-7), k


def test_fold_chunked_passes_the_gates(B, ctx):
    fn, params, autocast = B.ARMS["fold_chunked"](ctx, ARGS)
    ref = B.reference(ctx, ARGS, None)
    ex = B.exactness(ctx, "fold_chunked", fn, params, autocast, ref)
    assert ex["ce_diff"] <= 1e-4 and ex["dh_rel"] <= 3e-2 and ex["grad_rel"] <= 3e-2 and ex["det"]


def test_mtp_shared_goes_through_shared_fold(B, ctx):
    fn, params, autocast = B.ARMS["fold_mtp3_shared"](ctx, ARGS)
    assert B.fold_builds(ctx, fn, params, autocast) == 1
    head = ctx.head
    assert all(params[k] is getattr(head, k) for k in params)        # the view shares the head's Parameter objects
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in params.values())
    assert B._kas_fold.fold_kas_head is B.fold_kas_head               # the build counter is unpatched afterwards
    view = B.folded_view(head)
    assert "_shared_fold" not in view.__dict__ and "_shared_fold" not in head.__dict__
    B._zero(ctx, params)


def test_mtp_shared_equals_perhead(B, ctx):
    l_s, g_s, dh_s = _grads(B, ctx, "fold_mtp3_shared")
    l_p, g_p, dh_p = _grads(B, ctx, "fold_mtp3_perhead")
    assert l_s == pytest.approx(l_p, rel=1e-6)
    assert B.rel(dh_s, dh_p) <= 1e-5
    # shared: the 4 heads' dW_fold are summed before one backward through the fold; per head: 4 backwards are summed.
    # Same maths, different fp32 summation order (measured max 3.5e-6 rel on W_out), so compare as the bench does.
    for k in g_s:
        assert B.rel(g_s[k], g_p[k]) <= 1e-5, k
