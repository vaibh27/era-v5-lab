"""The folded KAS v2 head (models/kas_fold.py, Team 4's #1069) in Team 6's stack: Lab 5 design task 1(c).

- the copy is byte-identical to teams/04-ke2/handoff/kas_v2_fold/kas_fold.py below its provenance paragraph;
- GPT (models/gpt.py), head_mode=kas_v2: ce_impl=fused folds the head and gives the chunked loss and gradients
  (eval, no dropout; Team 6's test_ce tolerances 1e-5 loss / 1e-4 gradients); in training it draws one dropout mask
  per forward where chunked draws one per chunk; every KAS parameter gets a gradient (lab rule 6);
- V4KAS (models/v4_kas.py) loss arms chunked | chunked_one_mask | fold_chunked | fold_fused agree in eval mode
  (NTP + 0.3 MTP); chunked_one_mask and the fold arms draw one mask per step shared by NTP and MTP, and in training
  chunked_one_mask gives the fold arms' loss and gradients from the same RNG state (the same mask); the config refuses
  these arms without the KAS head; the phase marks the runner uses put every head-backward mark before the first
  body gradient (the head's share of the step is then head forward + head backward).
The V4KAS head-loss tests run the head and loss only (no V4 body), so they run on CPU without the V4 checkout.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

import models.kas_v2 as kas_v2
from models import v4_kas
from models.config import ModelConfig
from models.gpt import GPT
from models.kas_v2 import KASCodec, KASHead

TEAM4 = Path(__file__).resolve().parents[2] / "04-ke2" / "handoff" / "kas_v2_fold" / "kas_fold.py"
OURS = Path(__file__).resolve().parents[1] / "models" / "kas_fold.py"
VOCAB, D = 512, 64
SMALL = dict(vocab_size=VOCAB, block_size=16, n_layer=2, n_head=4, n_embd=D, attn_impl="eager",
             head_mode="kas_v2", kas_prior=False, ce_chunks=4)
HEAD_PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")


def random_table(vocab=VOCAB, seed=0):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, 9, (vocab,), generator=g)
    rows = torch.randint(0, 256, (vocab, 32), generator=g, dtype=torch.uint8)
    return rows, lengths


class MaskCounter:
    """Counts the distinct dropout masks correction_row_dropout draws (training, p > 0), through models.kas_v2's module
    attribute, which both KASHead.forward and kas_fold's _row_dropout look up at call time. Distinct, not calls:
    checkpoint recomputes each chunk in backward and restores the RNG state, so it redraws the same mask."""

    def __init__(self, monkeypatch):
        self.masks, real = set(), kas_v2.correction_row_dropout

        def counted(tok_u, *, probability, training, generator=None):
            out = real(tok_u, probability=probability, training=training, generator=generator)
            if training and probability > 0:
                self.masks.add(out.detach()[:, 0].ne(0).cpu().numpy().tobytes())
            return out
        monkeypatch.setattr(kas_v2, "correction_row_dropout", counted)
        real_keep = v4_kas.V4KAS.draw_keep

        def counted_keep(model):                 # arm chunked_one_mask draws its mask here, not in the head
            keep = real_keep(model)
            if keep is not None:
                self.masks.add(keep[:, 0].cpu().numpy().tobytes())
            return keep
        monkeypatch.setattr(v4_kas.V4KAS, "draw_keep", counted_keep)

    @property
    def n(self):
        return len(self.masks)

    def reset(self):
        self.masks.clear()


def test_copy_is_byte_identical_to_team4():
    if not TEAM4.is_file():
        pytest.skip("Team 4's kas_fold.py not in this checkout")
    ours, theirs = OURS.read_text(), TEAM4.read_text()
    marker = "The KAS v2 head folded into one [V, d] weight"
    assert theirs.startswith('"""' + marker)
    assert ours.startswith('"""') and ours[ours.index(marker):] == theirs[3:]


# ---- GPT (small model), ce_impl=fused on the folded head ----

def gpt_pair():
    torch.manual_seed(0)
    a = GPT(ModelConfig(**{**SMALL, "ce_impl": "chunked"}), head_bytes=random_table())
    b = GPT(ModelConfig(**{**SMALL, "ce_impl": "fused"}), head_bytes=random_table())
    b.load_state_dict(a.state_dict())
    return a, b


def loss_and_grads(model, idx, tgt):
    model.zero_grad(set_to_none=True)
    _, loss = model(idx, tgt)
    loss.backward()
    return loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_gpt_fused_matches_chunked_in_eval():
    a, b = gpt_pair()
    a.eval(), b.eval()
    g = torch.Generator().manual_seed(1)
    idx = torch.randint(0, VOCAB, (2, 16), generator=g)
    tgt = torch.randint(0, VOCAB, (2, 16), generator=g)
    la, ga = loss_and_grads(a, idx, tgt)
    lb, gb = loss_and_grads(b, idx, tgt)
    torch.testing.assert_close(lb, la, atol=1e-5, rtol=1e-5)
    assert set(ga) == set(gb)
    for n in ga:
        torch.testing.assert_close(gb[n], ga[n], atol=1e-4, rtol=1e-4, msg=n)


def test_gpt_fused_draws_one_mask_per_forward_and_covers_kas_params(monkeypatch):
    counter = MaskCounter(monkeypatch)
    _, b = gpt_pair()
    a, _ = gpt_pair()
    idx = torch.randint(0, VOCAB, (2, 16))
    for model, expected in ((a, SMALL["ce_chunks"]), (b, 1)):
        model.train()
        counter.reset()
        _, grads = loss_and_grads(model, idx, idx.roll(-1, 1))
        assert counter.n == expected, (model.cfg.ce_impl, counter.n)
        for name in HEAD_PARAMS:          # lab rule 6: every KAS parameter gets a nonzero gradient
            assert f"head.{name}" in grads and grads[f"head.{name}"].ne(0).any(), (model.cfg.ce_impl, name)


def test_gpt_config_allows_fused_and_refuses_other_fused_for_kas():
    ModelConfig(**{**SMALL, "ce_impl": "fused"})
    for bad in ("triton_liger", "triton_cce", "fused_triton"):
        with pytest.raises(AssertionError):
            ModelConfig(**{**SMALL, "ce_impl": bad})


# ---- V4KAS loss arms (head + loss only; no V4 body) ----

def v4_head_only(ce_impl, head):
    m = v4_kas.V4KAS.__new__(v4_kas.V4KAS)
    nn.Module.__init__(m)
    m.head_mode, m.ce_chunks, m.vocab_size, m.ce_impl = "kas_v2", 4, VOCAB, ce_impl
    m.record_fold_time, m.fold_events = False, None
    m.head = head
    return m


@pytest.fixture
def v4_arms():
    torch.manual_seed(0)
    base = KASHead(*random_table(), D, KASCodec())
    arms = {}
    for impl in v4_kas.CE_IMPLS:
        h = KASHead(*random_table(), D, KASCodec())
        h.load_state_dict(base.state_dict())
        arms[impl] = v4_head_only(impl, h)
    g = torch.Generator().manual_seed(2)
    hs = [torch.randn(2, 16, D, generator=g).to(torch.bfloat16) for _ in range(2)]
    ys = [torch.randint(0, VOCAB, (2, 16), generator=g) for _ in range(2)]
    ys[1][0, :3] = v4_kas.IGNORE_INDEX          # ignored targets are left out of the mean
    return arms, hs, ys


def run_arm(m, hs, ys):
    h = [x.clone().requires_grad_(True) for x in hs]
    m.zero_grad(set_to_none=True)
    loss, parts = m.head_loss(h[0], ys[0], h[1], ys[1])
    loss.backward()
    grads = {n: p.grad.clone() for n, p in m.head.named_parameters()}
    grads.update(h_ntp=h[0].grad.float(), h_mtp=h[1].grad.float())
    return loss.detach(), parts, grads


def test_v4_arms_agree_in_eval(v4_arms):
    arms, hs, ys = v4_arms
    ref_loss, ref_parts, ref_grads = run_arm(arms["chunked"].eval(), hs, ys)
    for impl in ("chunked_one_mask", "fold_chunked", "fold_fused"):
        loss, parts, grads = run_arm(arms[impl].eval(), hs, ys)
        torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5, msg=impl)
        torch.testing.assert_close(parts["loss_mtp"], ref_parts["loss_mtp"], atol=1e-5, rtol=1e-5, msg=impl)
        for n in ref_grads:
            torch.testing.assert_close(grads[n], ref_grads[n], atol=1e-4, rtol=1e-4, msg=f"{impl} {n}")


def test_v4_fold_arms_draw_one_mask_per_step(v4_arms, monkeypatch):
    arms, hs, ys = v4_arms
    counter = MaskCounter(monkeypatch)
    for impl, m in arms.items():
        m.train()
        counter.reset()
        _, _, grads = run_arm(m, hs, ys)
        assert counter.n == m.masks_per_step(mtp=True), (impl, counter.n)
        for name in HEAD_PARAMS:          # lab rule 6 on the head, each arm
            assert grads[name].ne(0).any(), (impl, name)
    assert arms["chunked"].masks_per_step() == 8 and arms["fold_fused"].masks_per_step() == 1
    assert arms["chunked_one_mask"].masks_per_step() == 1


def test_v4_one_mask_arm_matches_fold_arms_in_training(v4_arms, monkeypatch):
    """A1 (chunked_one_mask) changes only the mask count: from the same RNG state it draws the mask the fold draws,
    passes it to every chunk and to MTP, and gives the fold arms' loss and gradients; the head draws nothing itself."""
    arms, hs, ys = v4_arms
    drawn_by_head = []
    real = kas_v2.correction_row_dropout
    monkeypatch.setattr(kas_v2, "correction_row_dropout",
                        lambda *a, **k: drawn_by_head.append(k["training"]) or real(*a, **k))
    torch.manual_seed(5)
    ref_loss, ref_parts, ref_grads = run_arm(arms["chunked_one_mask"].train(), hs, ys)
    assert not any(drawn_by_head), "chunked_one_mask must pass its mask, not let the head draw"
    torch.manual_seed(6)
    other, _, _ = run_arm(arms["chunked"].train(), hs, ys)
    assert not torch.equal(other, ref_loss)                  # dropout is on: the masks matter
    for impl in ("fold_chunked", "fold_fused"):
        torch.manual_seed(5)
        loss, parts, grads = run_arm(arms[impl].train(), hs, ys)
        torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5, msg=impl)
        torch.testing.assert_close(parts["loss_mtp"], ref_parts["loss_mtp"], atol=1e-5, rtol=1e-5, msg=impl)
        for n in ref_grads:
            torch.testing.assert_close(grads[n], ref_grads[n], atol=1e-4, rtol=1e-4, msg=f"{impl} {n}")


@pytest.mark.parametrize("ce_impl", ["chunked_one_mask", "fold_chunked", "fold_fused"])
def test_v4_fold_arm_needs_kas_head(ce_impl):
    with pytest.raises(ValueError, match="needs head='kas_v2'"):
        v4_kas.V4KAS(head="dense", ce_impl=ce_impl)


def test_v4_unknown_ce_impl_is_refused():
    with pytest.raises(ValueError, match="not in"):
        v4_kas.V4KAS(ce_impl="fused")


# ---- phase timing (jobs/run_v4_baseline_1b.py head_phase): the head's backward ends before the body's starts ----

class TinyBody(nn.Module):
    """Stands in for V4's body: (h_ntp, h_mtp, aux) from ids, with parameters whose gradients come after the head's."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.mtp = nn.Linear(D, D)

    def forward(self, x, **_):
        h = self.emb(x)
        return h, self.mtp(h), None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="phase marks are CUDA events")
@pytest.mark.parametrize("ce_impl", v4_kas.CE_IMPLS)
def test_phase_marks_split_head_and_body_backward(ce_impl):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    codec = KASCodec().to(dev)                   # V4KAS holds the codec as kas_codec; the head only refers to it
    m = v4_head_only(ce_impl, KASHead(*random_table(), D, codec)).to(dev).train()
    m.body, m.phase_marks, m.record_phases, m.profile_labels = TinyBody().to(dev), None, False, False
    m.enable_phase_marks()                       # marks body gradients too (head_first)
    ids = torch.randint(0, VOCAB, (2, 18), device=dev)
    opt = torch.optim.SGD(m.parameters(), lr=0.0)
    _, loss, _ = m(ids)
    m.mark("bwd_start")
    loss.backward()
    m.mark("bwd_end")
    opt.step()
    m.mark("step_end")
    torch.cuda.synchronize()
    names = [n for n, _ in m.phase_marks]
    first_body = names.index("body_grad")
    assert "head_bwd" in names and all(n != "head_bwd" for n in names[first_body:]), names
    t = m.phase_times()
    assert t["head_first"]
    assert t["head_fwd"] > 0 and t["head_bwd"] > 0 and t["body_bwd"] >= 0
    assert abs(sum(v for k, v in t.items() if k not in ("step", "head_first")) - t["step"]) < 1e-3
