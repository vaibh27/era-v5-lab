"""Team 6's copy of Team 4's folded KAS v2 head, for the Lab 5 1(c) loss/head rows. Source: theschoolofai/era-v5-lab
teams/04-ke2/handoff/kas_v2_fold/kas_fold.py at 8c74fdf1 (#1130, after #1069; Yasir Reshi, Swati Bansal). Only this
paragraph is added; the code below is byte-identical to the source (correctness/test_kas_fold.py checks it). Team 4's
check covers that file against models/kas_v2.py, so models/kas_v2.py stays unchanged.

The KAS v2 head folded into one [V, d] weight and a [V] bias, once per forward (Lab 5 design task 5, #856).

Team 6's KASHead (teams/06-performance/models/kas_v2.py, a copy of Team 5's #717 head) computes, for N hidden states,

    logits = beta[L] * <M_pos, (h W_out).reshape(64, 32)> + unigram + (h tok_c^T) (tok_u * keep / 0.95)^T

through byte scores [N, 32, 256] and an embedding_bag that gathers sum(L) x N values (sum(L) is about 1.03M on p1536).
Every term is linear in h, so the head is a linear layer whose weight depends only on the parameters and the mask:

    Q[p * 256 + b]  = sum_c G[b, c] W_out[:, c * 32 + p]                                  [8192, d]
    W_fold[v]       = beta[L_v] / sqrt(L_v) * sum_{p < L_v} Q[p * 256 + b_vp]  +  (tok_u[v] keep_v / 0.95) tok_c
    logits          = h W_fold^T + unigram

fold_kas_head() builds W_fold with one embedding_bag over the head's own byte indices and weights, which gathers
sum(L) x d values, once per forward, and it draws the vocabulary-dropout mask once. Any linear cross-entropy then runs on
the KAS head as on a dense head with a bias, including Team 6's fused ones (models/linear_ce.py), and every position and
CE chunk of that forward shares one mask. The fold gathers fewer values than the head when N > d.

folded_class(KASHead) returns a subclass with the same parameters, buffers and state_dict, whose forward() folds. The
maths is the public #765 contract (teams/04-ke2/fixtures/kas_v2/README.md); check_fold.py checks it.

One fold per step (TSAI, 30 Nov: "fold once per forward and reuse W_fold for every MTP depth"): inside
``with head.shared_fold() as (weight, bias):`` every forward() and fold() of that head reuses one W_fold and one
dropout mask, so the main head and the MTP heads of a step gather sum(L) x d values once instead of once per head call.
Autograd sums the uses, so the gradients equal those of separate folds with the same mask. Nothing stays on the module
after the block: state_dict, the strict round trip (B3) and the optimizer-step rule (S1) are unchanged.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

CODE_CHANNELS, CODE_POSITIONS, BYTES = 64, 32, 256


def _row_dropout(head):
    """The KASHead module's own correction_row_dropout, so the fold draws its mask exactly as the head does."""
    for cls in type(head).__mro__:
        fn = getattr(sys.modules.get(cls.__module__), "correction_row_dropout", None)
        if fn is not None:
            return fn
    raise TypeError(
        f"{type(head).__name__}: no correction_row_dropout in the module of any base class"
    )


def fold_kas_head(
    head: nn.Module, keep: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """(weight [V, d], bias [V]) of a KASHead, with head(h) == h @ weight.T + bias under the same mask.

    keep: an optional [V] or [V, 1] mask (bool or 0/1) to use in training instead of drawing one. Without it, training
    draws one mask with the head module's correction_row_dropout (one torch.rand of shape [V, 1]); eval draws none.
    """
    W_out = head.W_out
    d, dtype = head.in_features, W_out.dtype
    G = head.codec.G.to(dtype)
    Q = torch.einsum("dcp,bc->pbd", W_out.view(d, CODE_CHANNELS, CODE_POSITIONS), G)
    # beta[L_v] / sqrt(L_v) per byte of token v: beta enters as an embedding_bag weight, so no [V, d] copy is saved for
    # its gradient and no separate [V, d] pass scales the rows. The product is formed in float64 (the head keeps scales
    # in float64), so beta's gradient, a sum over all sum(L) bytes, accumulates in float64 too; then cast once.
    beta = head.beta.to(torch.float64)[head.lengths.repeat_interleave(head.lengths)]
    per_byte = (head.scales.to(torch.float64) * beta).to(dtype)
    byte_weight = F.embedding_bag(
        head.indices,
        Q.reshape(CODE_POSITIONS * BYTES, d),
        head.offsets,
        mode="sum",
        per_sample_weights=per_byte,
        include_last_offset=True,
    )
    if keep is None:
        tok_u = _row_dropout(head)(
            head.tok_u, probability=head.tok_dropout, training=head.training
        )
    elif head.training and head.tok_dropout > 0:
        tok_u = (
            head.tok_u
            * keep.reshape(-1, 1).to(head.tok_u.dtype)
            / (1.0 - head.tok_dropout)
        )
    else:
        tok_u = head.tok_u
    return torch.addmm(byte_weight, tok_u, head.tok_c), head.unigram


_CLASSES: dict[type, type] = {}


def folded_class(base: type) -> type:
    """A subclass of the KASHead class ``base`` whose forward() is h @ W_fold^T + unigram, folded once per call."""
    if base not in _CLASSES:

        class FoldedKASHead(base):
            def fold(self, keep=None):
                shared = self.__dict__.get("_shared_fold")
                if shared is None:
                    return fold_kas_head(self, keep)
                weight, bias, training, shared_keep = shared
                if self.training != training:
                    raise RuntimeError(
                        "shared_fold: train/eval changed inside the block; the fold was built for the other mode"
                    )
                if keep is not None:
                    k = keep.reshape(-1).to(torch.bool)
                    if shared_keep is None or k.shape != shared_keep.shape or not torch.equal(k, shared_keep):
                        raise RuntimeError(
                            "shared_fold: a different keep mask was passed inside the block; one step, one mask"
                        )
                return weight, bias

            @contextmanager
            def shared_fold(self, keep=None):
                """Fold once; every forward() and fold() inside reuses W_fold and the mask (main head + MTP heads).

                Yields (weight, bias) for a fused linear cross-entropy. Does not nest. Leaves nothing on the module."""
                if "_shared_fold" in self.__dict__:
                    raise RuntimeError("shared_fold blocks do not nest")
                weight, bias = fold_kas_head(self, keep)
                shared_keep = None if keep is None else keep.reshape(-1).to(torch.bool)
                self.__dict__["_shared_fold"] = (weight, bias, self.training, shared_keep)
                try:
                    yield weight, bias
                finally:
                    del self.__dict__["_shared_fold"]

            def forward(self, hidden, keep=None):
                shape = hidden.shape[:-1]
                with torch.autocast(device_type=hidden.device.type, enabled=False):
                    weight, bias = self.fold(keep)
                    h = hidden.reshape(-1, self.in_features).to(weight.dtype)
                    logits = F.linear(h, weight, bias)
                return logits.reshape(*shape, self.out_features)

        _CLASSES[base] = FoldedKASHead
    return _CLASSES[base]
