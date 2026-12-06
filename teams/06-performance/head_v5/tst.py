"""TST (token superposition, arXiv 2605.06546) model-side pieces for the V5 lab model.  [head_v5/tst.py]  New file (4 Dec 2026, KE2).
bag_loss: the multi-hot cross-entropy of section 3.2, Eq. 3: per bag position ONE logit vector z, the s targets of the next bag each get a CE against it, the s CEs are averaged with UNIFORM weight 1/s
(the log|y| term has no gradient and is dropped). Padding targets are -100 (ignored; the mean of each slot is over its valid rows, as the paper's Listing 3 does with cross_entropy), and bags
with bag_mask False (no real input or no real target) are ignored. single_pass=True (default): ONE log-sum-exp pass for the s slots (fused_kas_bag_ce); single_pass=False is the reference, s calls of the head's softcapped CE sharing one cell-table
build (fused_kas_ce_multi), i.e. s log-sum-exp passes. The two are equal (tests/gates/test_tst_single_pass.py)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from head_v5.head_ce import fused_kas_ce_multi, fused_kas_bag_ce, IGNORE_INDEX


def bag_loss(head, h: torch.Tensor, bag_targets: torch.Tensor, bag_mask: torch.Tensor, softcap: float = 15.0, single_pass: bool = True) -> torch.Tensor:
    """h [B, Lb, d] hidden states at the bag positions; bag_targets [B, Lb, s] (-100 = padding); bag_mask [B, Lb] bool. Returns the scalar bag loss."""
    B, Lb, s = bag_targets.shape
    if h.shape[:2] != (B, Lb) or bag_mask.shape != (B, Lb):
        raise ValueError("h, bag_targets and bag_mask must agree on [B, Lb]")
    hf = h.reshape(B * Lb, -1)
    tg = torch.where(bag_mask[..., None], bag_targets, torch.full_like(bag_targets, IGNORE_INDEX)).reshape(B * Lb, s)
    if single_pass:                       # one vocabulary sweep for all s slots (they share the position's lse)
        return fused_kas_bag_ce(head, hf, tg.contiguous(), softcap)
    w = 1.0 / s
    return fused_kas_ce_multi(head, [(hf, tg[:, i].contiguous(), w) for i in range(s)], softcap)    # the reference: s passes


def bag_loss_sampled(head, rows, lens, h: torch.Tensor, bag_targets: torch.Tensor, bag_mask: torch.Tensor, q_probs: torch.Tensor, m: int, generator=None, softcap: float = 15.0,
                     target_correct: bool = True, sparse: bool = False) -> torch.Tensor:
    """The same Eq. 3 on the SAMPLED head (production head: top-1M, sampled softmax, M = 32,768). ONE candidate sample per step is drawn and shared by the s target slots (as the MTP heads share it),
    each slot is a sampled CE against the same hidden state (own target correction), weights 1/s. Reference value for the exact head: bag_loss. rows/lens: the byte table (None: the head's own)."""
    from head_v5.head_sampled import sampled_ce_multi
    B, Lb, s = bag_targets.shape
    if h.shape[:2] != (B, Lb) or bag_mask.shape != (B, Lb):
        raise ValueError("h, bag_targets and bag_mask must agree on [B, Lb]")
    hf = h.reshape(B * Lb, -1)
    tg = torch.where(bag_mask[..., None], bag_targets, torch.full_like(bag_targets, IGNORE_INDEX)).reshape(B * Lb, s)
    return sampled_ce_multi(head, rows, lens, [(hf, tg[:, i].contiguous(), 1.0 / s) for i in range(s)], q_probs, m, generator, softcap, target_correct, sparse)


@dataclass
class BagInputs:
    """One TST batch as the model takes it (tensors on the model's device). raw_ids / raw_doc_ids [B, T] are the loader's row (the KE-gram history comes from it); the rest are the bag fields of
    the loader batch. bag_tokens [B, Lb, s], bag_len [B, Lb], bag_targets [B, Lb, s], bag_mask [B, Lb], bag_doc [B, Lb], bag_pos [B, Lb, s]."""
    bag_tokens: torch.Tensor
    bag_len: torch.Tensor
    bag_targets: torch.Tensor
    bag_mask: torch.Tensor
    bag_doc: torch.Tensor
    bag_pos: torch.Tensor
    raw_ids: torch.Tensor
    raw_doc_ids: torch.Tensor

    @classmethod
    def from_batch(cls, b, device="cpu"):
        t = lambda a, dt=None: torch.as_tensor(a, device=device).to(dt) if dt is not None else torch.as_tensor(a, device=device)
        return cls(t(b.bag_tokens, torch.long), t(b.bag_len, torch.int32), t(b.bag_targets, torch.long), t(b.bag_mask, torch.bool), t(b.bag_doc, torch.long),
                   t(b.bag_pos, torch.long), t(b.tokens, torch.long), t(b.doc_ids, torch.long))
