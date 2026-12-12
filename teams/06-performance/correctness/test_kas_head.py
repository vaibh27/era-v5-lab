"""model.head_mode = "kas_v2" (models/kas_v2.py): Team 6's copy of Team 5's KAS V2 head, wired into GPT.

Parity: the copy gives the same logits and gradients as teams/05-architecture/harness/week2/kas_v2.py for the same
weights, and initialize_prior gives the same head.unigram. GPT: default head_mode stays dense; kas_v2 returns
contiguous fp32 [B, T, V] logits, gradients reach every KAS parameter, chunked CE equals the plain loss, and the
config refuses settings the head cannot serve (tied weight, padded vocab, a fused CE other than the folded `fused`,
which correctness/test_kas_fold.py covers).
keep (KASHead.forward(hidden, keep=None), OK'd by Team 5 in G5): both paths. No mask passed = Team 5's behaviour
(the same draw, logits and gradients); a passed mask ([V] or [V, 1], bool or 0/1) gives the same logits and gradients
as the self-drawn one from the same RNG state, draws nothing, is shared across calls, is ignored in eval, and matches
the folded head (models/kas_fold.py) under the same mask.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from models.config import ModelConfig
from models.gpt import GPT
from models.kas_v2 import KASCodec, KASHead, initialize_prior, load_kas_table
from models.reversible import ReversibleOnePassStack, ReversibleStack, plain_forward

TEAM5 = Path(__file__).resolve().parents[2] / "05-architecture"
VOCAB = 512
SMALL = dict(vocab_size=VOCAB, block_size=16, n_layer=2, n_head=4, n_embd=64, attn_impl="eager",
             head_mode="kas_v2", kas_prior=False)
HEAD_PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")


def team5():
    """Team 5's original module (teams/05-architecture/harness/week2/kas_v2.py), imported read-only."""
    if str(TEAM5) not in sys.path:
        sys.path.insert(0, str(TEAM5))
    return importlib.import_module("harness.week2.kas_v2")


def random_table(vocab=VOCAB):
    """Random bytes with lengths 1..8, like real BPE tokens."""
    g = torch.Generator().manual_seed(0)
    return (torch.randint(0, 256, (vocab, 32), generator=g, dtype=torch.uint8),
            torch.randint(1, 9, (vocab,), generator=g))


def small_gpt(**over):
    torch.manual_seed(0)
    return GPT(ModelConfig(**{**SMALL, **over}), head_bytes=random_table())


@pytest.mark.parametrize("training", [False, True])
def test_copy_matches_team5_head(training):
    ref_mod = team5()
    rows, lengths = random_table()
    ours = KASHead(rows, lengths, 64, KASCodec()).train(training)
    ref = ref_mod.KASHead(rows, lengths, 64, ref_mod.KASCodec()).train(training)
    ref.load_state_dict(ours.state_dict())
    x = torch.randn(3, 5, 64)
    torch.manual_seed(7)
    a = ours(x)
    torch.manual_seed(7)                     # same row-dropout mask in training mode
    b = ref(x)
    assert torch.equal(a, b)
    grad = torch.randn_like(a)
    a.backward(grad)
    b.backward(grad)
    for name in HEAD_PARAMS:
        assert torch.equal(getattr(ours, name).grad, getattr(ref, name).grad), name


def test_prior_matches_team5_on_the_real_table():
    ref_mod = team5()
    rows, lengths = load_kas_table(131072)
    assert rows.shape == (131072, 32) and int(lengths.min()) >= 1 and int(lengths.max()) <= 32
    ours = KASHead(rows, lengths, 8, KASCodec())
    ref = ref_mod.KASHead(rows, lengths, 8, ref_mod.KASCodec())
    ident = initialize_prior(ours, {})
    ref_ident = ref_mod.initialize_prior(ref, {})
    assert ident == ref_ident
    assert torch.equal(ours.unigram, ref.unigram)
    assert ours.unigram.abs().sum() > 0 and abs(float(ours.unigram.detach().double().mean())) < 1e-5


def test_default_head_is_dense():
    cfg = ModelConfig(**{**SMALL, "head_mode": "dense"})
    assert ModelConfig().head_mode == "dense"
    assert isinstance(GPT(cfg).head, torch.nn.Linear)


def test_gpt_kas_logits_and_grads():
    model = small_gpt().train()
    idx = torch.randint(0, VOCAB, (2, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 16, VOCAB) and logits.dtype == torch.float32 and logits.is_contiguous()
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    loss.backward()
    for name in HEAD_PARAMS:
        g = getattr(model.head, name).grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    assert model.kas_codec.G.dtype == torch.float64          # the codec is a submodule: it moves with .to()


def test_chunked_ce_matches_plain_loss():
    idx = torch.randint(0, VOCAB, (2, 16))
    plain = small_gpt(ce_impl="torch").eval()
    chunked = small_gpt(ce_impl="chunked", ce_chunks=4).eval()
    chunked.load_state_dict(plain.state_dict())
    _, a = plain(idx, idx)
    _, b = chunked(idx, idx)
    torch.testing.assert_close(a, b)
    ref = F.cross_entropy(plain.head(plain.ln_f(plain.blocks[1](plain.blocks[0](plain.embed(idx))))).reshape(-1, VOCAB),
                          idx.reshape(-1))
    torch.testing.assert_close(a, ref)


def test_kas_active_head_params():
    """KAS head = d x 2048 + 64 x d + V x 64; dense = V x d. tok_u is V x 64 at any width, so KAS is smaller only
    when d > ~66: at d=64 it is larger, at d=256 about 3.8x smaller."""
    for width, smaller in ((64, False), (256, True)):
        over = dict(vocab_size=131072, n_embd=width, n_layer=1)
        dense = GPT(ModelConfig(**{**SMALL, **over, "head_mode": "dense", "tie_embeddings": False}))
        kas = GPT(ModelConfig(**{**SMALL, **over}), head_bytes=random_table(131072))
        head = 131072 * 64 + width * 2048 + 64 * width
        assert kas.param_counts()[1] - dense.param_counts()[1] == head - 131072 * width
        assert (kas.param_counts()[1] < dense.param_counts()[1]) is smaller


@pytest.mark.parametrize("bad", [dict(tie_embeddings=True), dict(vocab_pad_multiple=128), dict(ce_impl="triton_liger"),
                                 dict(head_mode="kas")])
def test_config_refuses(bad):
    with pytest.raises(AssertionError):
        ModelConfig(**{**SMALL, **bad})


def test_chunked_ce_train_mode_recompute_reuses_each_chunks_mask():
    """In training mode tok_u row dropout is drawn once per head call, so ce_impl=chunked draws one mask per chunk
    (Team 5's correction_row_dropout: "the caller owns invocation timing"). The checkpointed backward recomputes each
    chunk; it must reuse that chunk's mask, i.e. give the same gradients as the same chunks computed without
    checkpointing from the same RNG state."""
    idx = torch.randint(0, VOCAB, (2, 16))
    model = small_gpt(ce_impl="chunked", ce_chunks=4).train()

    torch.manual_seed(11)
    _, loss = model(idx, idx)
    loss.backward()
    ckpt = {n: p.grad.clone() for n, p in model.named_parameters()}

    model.zero_grad(set_to_none=True)
    torch.manual_seed(11)
    x = model.ln_f(model.blocks[1](model.blocks[0](model.embed(idx)))).reshape(32, -1)
    y = idx.reshape(32)
    total = sum(F.cross_entropy(model.head(xc), yc, reduction="sum") for xc, yc in zip(x.chunk(4), y.chunk(4)))
    ref = total / 32
    ref.backward()
    torch.testing.assert_close(loss, ref)
    for n, p in model.named_parameters():
        torch.testing.assert_close(ckpt[n], p.grad, msg=n)


def test_config_accepts_kas_head_with_reversible_stack():
    """Issue #856: ModelConfig accepts head_mode=kas_v2 with reversible=True for both two_pass and one_pass."""
    for impl in ("two_pass", "one_pass"):
        cfg = ModelConfig(**{**SMALL, "reversible": True, "rev_impl": impl})
        assert cfg.head_mode == "kas_v2" and cfg.reversible and cfg.rev_impl == impl


def test_reversible_stack_with_kas_head_trains():
    """Issue #856: kas_v2 + reversible=True trains directly through ModelConfig; the KAS head sits after ln_f so
    every parameter, head included, gets a finite non-zero gradient."""
    idx = torch.randint(0, VOCAB, (2, 16))
    for impl in ("two_pass", "one_pass"):
        cfg = ModelConfig(**{**SMALL, "reversible": True, "rev_impl": impl})
        torch.manual_seed(0)
        model = GPT(cfg, head_bytes=random_table()).train()
        assert model.cfg.reversible
        _, loss = model(idx, idx)
        loss.backward()
        for n, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, (impl, n)


@pytest.mark.parametrize("impl", ["two_pass", "one_pass"])
def test_reversible_kas_stack_matches_plain_logits_loss_and_gradients(impl):
    """Issue #856: reversible + kas_v2 parity against plain_forward through ModelConfig(reversible=True).

    CPU float32 check. The input, logits, loss, input gradient, and every parameter gradient
    use rtol=1e-5, atol=1e-7. An explicit shared KAS keep mask avoids RNG/order differences.
    """
    torch.manual_seed(41)
    reference = small_gpt().train()
    reversible = small_gpt(reversible=True, rev_impl=impl).train()
    assert reversible.cfg.reversible
    reversible.load_state_dict(reference.state_dict())

    idx = torch.randint(0, VOCAB, (2, 7), generator=torch.Generator().manual_seed(42))
    targets = torch.randint(0, VOCAB, (2, 7), generator=torch.Generator().manual_seed(43))
    keep = torch.rand((VOCAB, 1), generator=torch.Generator().manual_seed(44)) >= 0.05
    x_ref = reference.embed(idx)
    x_rev = reversible.embed(idx)
    x_ref.retain_grad()
    x_rev.retain_grad()

    y_ref = plain_forward(x_ref, reference.blocks)
    stack = ReversibleOnePassStack if impl == "one_pass" else ReversibleStack
    y_rev = stack.apply(x_rev, reversible.blocks)
    logits_ref = reference.head(reference.ln_f(y_ref), keep=keep)
    logits_rev = reversible.head(reversible.ln_f(y_rev), keep=keep)
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, VOCAB), targets.reshape(-1))
    loss_rev = F.cross_entropy(logits_rev.reshape(-1, VOCAB), targets.reshape(-1))

    rtol, atol = 1e-5, 1e-7
    torch.testing.assert_close(logits_rev, logits_ref, rtol=rtol, atol=atol, msg=f"{impl} logits")
    torch.testing.assert_close(loss_rev, loss_ref, rtol=rtol, atol=atol, msg=f"{impl} loss")
    loss_ref.backward()
    loss_rev.backward()

    assert x_ref.grad is not None and x_rev.grad is not None
    assert torch.isfinite(x_ref.grad).all() and torch.isfinite(x_rev.grad).all()
    torch.testing.assert_close(x_rev.grad, x_ref.grad, rtol=rtol, atol=atol, msg=f"{impl} stack input gradient")

    ref_params = dict(reference.named_parameters())
    rev_params = dict(reversible.named_parameters())
    assert ref_params.keys() == rev_params.keys()
    for name, ref_param in ref_params.items():
        rev_param = rev_params[name]
        assert ref_param.grad is not None, f"plain path missing gradient: {name}"
        assert rev_param.grad is not None, f"{impl} path missing gradient: {name}"
        assert torch.isfinite(ref_param.grad).all(), f"plain path non-finite gradient: {name}"
        assert torch.isfinite(rev_param.grad).all(), f"{impl} path non-finite gradient: {name}"
        torch.testing.assert_close(rev_param.grad, ref_param.grad, rtol=rtol, atol=atol,
                                   msg=f"{impl} parameter gradient: {name}")


def drawn_mask(seed, vocab=VOCAB, p=0.05):
    """The mask correction_row_dropout draws after torch.manual_seed(seed): one torch.rand of shape [V, 1]."""
    torch.manual_seed(seed)
    return torch.rand((vocab, 1)) < 1.0 - p


def head_and_ref():
    """Our head with a non-zero unigram, and Team 5's head with the same weights (the no-keep reference)."""
    rows, lengths = random_table()
    torch.manual_seed(0)
    ours = KASHead(rows, lengths, 64, KASCodec()).train()
    with torch.no_grad():
        ours.unigram.normal_()
    ref_mod = team5()
    ref = ref_mod.KASHead(rows, lengths, 64, ref_mod.KASCodec()).train()
    ref.load_state_dict(ours.state_dict())
    return ours, ref


def logits_and_grads(head, x, grad, seed, **kw):
    head.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    out = head(x, **kw)
    rng_after = torch.get_rng_state()
    out.backward(grad)
    return out.detach(), {n: getattr(head, n).grad.clone() for n in HEAD_PARAMS}, rng_after


def test_keep_none_path_is_team5_behaviour():
    """Path 1 (no mask passed): the head draws its own mask exactly as Team 5's head, from the same RNG state."""
    ours, ref = head_and_ref()
    x, grad = torch.randn(3, 5, 64), torch.randn(3, 5, VOCAB)
    for kw in ({}, {"keep": None}):
        a, ga, rng_a = logits_and_grads(ours, x, grad, 7, **kw)
        b, gb, rng_b = logits_and_grads(ref, x, grad, 7)
        assert torch.equal(a, b)
        assert torch.equal(rng_a, rng_b)                     # one draw, the same draw
        for n in HEAD_PARAMS:
            assert torch.equal(ga[n], gb[n]), n


@pytest.mark.parametrize("form", ["bool_v1", "bool_v", "float_v1", "float_v"])
def test_passed_keep_matches_self_drawn_mask_and_draws_nothing(form):
    """Path 2 (mask passed): the passed mask gives the same logits and gradients as the mask the head draws itself
    from the same RNG state, accepts [V] or [V, 1] as bool or 0/1, and consumes no RNG."""
    ours, ref = head_and_ref()
    x, grad = torch.randn(3, 5, 64), torch.randn(3, 5, VOCAB)
    mask = drawn_mask(7)
    assert 0 < int((~mask).sum()) < VOCAB                     # the mask drops some rows, not all
    keep = {"bool_v1": mask, "bool_v": mask[:, 0], "float_v1": mask.float(), "float_v": mask[:, 0].float()}[form]

    a, ga, _ = logits_and_grads(ref, x, grad, 7)                 # Team 5's head draws the mask itself
    torch.manual_seed(123)
    before = torch.get_rng_state()
    b, gb, after = logits_and_grads(ours, x, grad, 123, keep=keep)
    assert torch.equal(before, after)                            # nothing drawn
    torch.testing.assert_close(b, a, rtol=0, atol=1e-6)
    for n in HEAD_PARAMS:
        torch.testing.assert_close(gb[n], ga[n], rtol=0, atol=1e-6, msg=n)


def test_passed_keep_is_shared_across_calls():
    """The reason for keep: one mask per step, reused by every head call (each CE chunk, NTP and MTP)."""
    ours, _ = head_and_ref()
    keep = drawn_mask(3)
    x = torch.randn(4, 64)
    torch.manual_seed(0)
    whole = ours(x, keep=keep)
    parts = torch.cat([ours(xc, keep=keep) for xc in x.chunk(2)])
    torch.testing.assert_close(parts, whole)
    torch.manual_seed(0)
    a = ours(x[:2])
    b = ours(x[:2])                                              # without keep each call draws a new mask
    assert not torch.equal(a, b)


def test_keep_ignored_in_eval_and_without_dropout():
    ours, _ = head_and_ref()
    x = torch.randn(3, 64)
    zeros = torch.zeros(VOCAB, dtype=torch.bool)                 # would drop every row if it were used
    ours.eval()
    torch.testing.assert_close(ours(x, keep=zeros), ours(x))
    ours.train()
    ours.tok_dropout = 0.0
    torch.testing.assert_close(ours(x, keep=zeros), ours(x))


def test_passed_keep_matches_the_folded_head():
    """The same mask through this head and through the fold (models/kas_fold.py, #1069) gives the same logits."""
    from models.kas_fold import fold_kas_head
    ours, _ = head_and_ref()
    ours.double()
    x = torch.randn(6, 64, dtype=torch.float64)
    keep = drawn_mask(5)
    W, b = fold_kas_head(ours, keep)
    torch.testing.assert_close(ours(x, keep=keep), F.linear(x, W, b))
