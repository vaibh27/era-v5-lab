"""kernels/kas_head/stream.py (K2 + K3): the streamed KAS head + softcapped CE against the head's own forward and a plain
CE, in fp32 on CPU: loss and every head and input gradient; one table build for the main head + 3 MTP heads; equal to
the sum of the four single-head losses; ignored labels; the vocabulary-dropout mask passed in; bit-equal on a rerun."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

PERF = Path(__file__).resolve().parents[1]
for p in (PERF, PERF.parent / "04-ke2/handoff/kas_v2_fold"):
    sys.path.insert(0, str(p))
from kernels.kas_head import stream  # noqa: E402
from kas_fold import fold_kas_head  # noqa: E402
from models.kas_v2 import KASCodec, KASHead, load_kas_table  # noqa: E402

PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")
D, N = 16, 40


@pytest.fixture(scope="module")
def head():
    torch.manual_seed(0)
    rows, lengths = load_kas_table(131072)
    hd = KASHead(rows, lengths, D, KASCodec())
    with torch.no_grad():                      # non-trivial beta and unigram so their gradients are checked
        hd.beta.uniform_(0.5, 1.5)
        hd.unigram.normal_(0, 0.5)
    return hd


def reference(head, items, cap, keep=None):
    total = 0
    for h, y, wt in items:
        if keep is not None:                   # Team 4's fold with the same mask (#1069)
            W, b = fold_kas_head(head, keep)
            z = h @ W.t() + b
        else:
            z = head(h)
        if cap:
            z = cap * torch.tanh(z / cap)
        total = total + wt * F.cross_entropy(z, y, ignore_index=-100)
    return total


def grads(loss, head, hs):
    names = [*PARAMS]
    ts = [getattr(head, k) for k in names] + list(hs)
    return torch.autograd.grad(loss, ts)


def inputs(seed, n=N, depths=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(n, D, generator=g).requires_grad_(True), torch.randint(0, 131072, (n,), generator=g), w)
            for w in [1.0] + [0.3] * (depths - 1)]


def close(a, b):
    """max|g - g_ref| / max|g_ref| (the bench's grad_rel) per tensor; fp32 summation order gives ~3e-6 here."""
    for x, r in zip(a, b):
        rel = float((x - r).abs().max() / r.abs().max())
        assert rel <= 1e-5, rel


@pytest.mark.parametrize("cap", [15.0, None])
def test_single_head_matches_reference(head, cap):
    head.eval()
    items = inputs(1)
    cfg = stream.Config(softcap=cap, compute_dtype=torch.float32, vocab_chunk=10000)   # uneven last chunk
    loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg)
    ref = reference(head, items, cap)
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    close(grads(loss, head, [items[0][0]]), grads(ref, head, [items[0][0]]))


def test_main_plus_three_mtp_heads_share_one_table_build(head):
    head.eval()
    items = inputs(2, depths=4)
    items[2][1][:5] = -100                     # ignored labels in one MTP depth
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=32768)
    before = stream.TABLE_BUILDS
    loss = stream.kas_head_ce_multi(head, items, cfg)
    assert stream.TABLE_BUILDS - before == 1
    single = sum(wt * float(stream.kas_head_ce(head, h, y, cfg)) for h, y, wt in items)
    assert float(loss.detach()) == pytest.approx(single, rel=1e-6)
    ref = reference(head, items, 15.0)
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    hs = [h for h, _, _ in items]
    close(grads(loss, head, hs), grads(ref, head, hs))


def test_dropout_mask_passed_in_matches_the_head(head):
    head.train()
    items = inputs(3)
    keep = torch.rand(131072, 1, generator=torch.Generator().manual_seed(7)) >= head.tok_dropout
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=65536)
    loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg, keep=keep)
    ref = reference(head, items, 15.0, keep=keep)
    head.eval()
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    close(grads(loss, head, [items[0][0]]), grads(ref, head, [items[0][0]]))


def test_rerun_is_bit_equal(head):
    head.eval()
    items = inputs(4)
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=20000)
    out = []
    for _ in range(2):
        loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg)
        out.append([loss.detach()] + list(grads(loss, head, [items[0][0]])))
    assert all(torch.equal(a, b) for a, b in zip(*out))


def test_gradient_coverage_every_head_parameter(head):
    """Lab rule 6: after one forward + backward every trainable head parameter has a non-zero gradient, streamed or
    not (the reference path is the head's own forward); the two lists are equal (empty)."""
    head.eval()
    items = inputs(5)
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32)
    missing = {}
    for name, loss in (("stream", stream.kas_head_ce(head, items[0][0], items[0][1], cfg)),
                       ("reference", reference(head, items, 15.0))):
        g = torch.autograd.grad(loss, [p for p in head.parameters() if p.requires_grad], allow_unused=True)
        names = [n for n, p in head.named_parameters() if p.requires_grad]
        missing[name] = [n for n, x in zip(names, g) if x is None or not bool(x.abs().sum())]
    assert missing == {"stream": [], "reference": []}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled bf16 path runs on CUDA")
def test_compiled_bf16_on_cuda_meets_tsai_gates():
    """The bench path (bf16 GEMMs, torch.compile tails) against the fp32 eager stream: loss 1e-4, grads 3e-2 rel."""
    torch.manual_seed(0)
    rows, lengths = load_kas_table(131072)
    hd = KASHead(rows, lengths, 256, KASCodec()).cuda().eval()
    codec = hd.codec.cuda()
    object.__setattr__(hd, "codec", codec)
    g = torch.Generator().manual_seed(9)
    h = torch.randn(1024, 256, generator=g).cuda().requires_grad_(True)
    y = torch.randint(0, 131072, (1024,), generator=g).cuda()
    out = {}
    for name, cfg in (("bf16", stream.Config()), ("fp32", stream.Config(compute_dtype=torch.float32, compiled=False))):
        loss = stream.kas_head_ce(hd, h, y, cfg)
        out[name] = [loss.detach()] + list(torch.autograd.grad(loss, [getattr(hd, k) for k in PARAMS] + [h]))
    assert abs(float(out["bf16"][0] - out["fp32"][0])) <= 1e-4
    for a, r in zip(out["bf16"][1:], out["fp32"][1:]):
        assert float((a - r).abs().max() / r.abs().max()) <= 3e-2
