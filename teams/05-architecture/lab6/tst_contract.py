"""Lab 6 TST contract for the production trainer.

Session 20 names the dense-seed pair s=16 and r=0.6. This module does not
store those numbers and does not read a config. The caller passes the bag
size and the fraction. data.seq_len is not set here.

A bag is s tokens. Bag j predicts bag j+1. The input of a bag is the plain
mean of its embeddings. The loss is one log-softmax, then the uniform mean
of the s target losses. A bag is scored only when the input bag and the
target bag sit inside one document. Document id 0 is padding, matching the
packed-row format, and is not a document.

TST runs only while stage is "dense_seed", on steps 1 .. round(fraction * total).
After that, training uses the normal next-token loss. Evaluation always uses
the normal next-token loss, including during the TST phase.

The sampled head is a switch. exact=True is the production loss. exact=False
requires a scorer the caller supplies. This module does not draw a sample.
"""

from __future__ import annotations

import torch


def _bag_size(s):
    if isinstance(s, bool) or not isinstance(s, int) or s < 1:
        raise ValueError("TST bag size must be an integer >= 1; there is no default")
    return s


def _fraction(fraction):
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("TST fraction must be a number in (0, 1); there is no default")
    fraction = float(fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError("TST fraction must be in (0, 1); there is no default")
    return fraction


def phase_on(step, total, fraction, stage):
    """True only on the dense seed, for the first fraction of the steps."""
    fraction = _fraction(fraction)
    if not isinstance(stage, str) or not stage:
        raise ValueError("TST stage is required; there is no default")
    if isinstance(step, bool) or isinstance(total, bool):
        raise ValueError("step and total must be integers")
    if not isinstance(step, int) or not isinstance(total, int) or step < 1 or total < 1:
        raise ValueError("step and total must be integers >= 1")
    if stage != "dense_seed":
        return False
    return step <= round(fraction * total)


def aligned_bags(token_ids, doc_ids, embeddings, s):
    """Mean-pool each input bag that does not cross a document boundary.

    token_ids and doc_ids are [B, T]. embeddings is [B, T, D].
    Returns hidden [B, Lb, D], mask [B, Lb], targets [B, Lb, s].
    Lb is the number of complete input bags that still have a following bag.
    targets are -100 where mask is false.
    """
    s = _bag_size(s)
    if token_ids.ndim != 2 or doc_ids.shape != token_ids.shape:
        raise ValueError("token_ids and doc_ids must both be [B, T]")
    if embeddings.ndim != 3 or embeddings.shape[:2] != token_ids.shape:
        raise ValueError("embeddings must be [B, T, D] for the same rows")
    batch, length, _ = embeddings.shape
    bags = length // s
    if bags < 2:
        hidden = embeddings.new_zeros(batch, 0, embeddings.shape[-1])
        mask = token_ids.new_zeros(batch, 0, dtype=torch.bool)
        targets = token_ids.new_full((batch, 0, s), -100)
        return hidden, mask, targets
    ids = token_ids[:, : bags * s].reshape(batch, bags, s)
    docs = doc_ids[:, : bags * s].reshape(batch, bags, s)
    span = torch.cat((docs[:, :-1, :], docs[:, 1:, :]), dim=-1)
    same = (span == span[:, :, :1]).all(dim=-1)
    not_pad = (span != 0).all(dim=-1)
    mask = same & not_pad
    pooled = embeddings[:, : bags * s].float().reshape(batch, bags, s, -1).mean(2)
    hidden = pooled[:, :-1, :].to(dtype=embeddings.dtype)
    targets = ids[:, 1:, :].masked_fill(~mask.unsqueeze(-1), -100)
    return hidden, mask, targets


def one_pass_bag_nll(logits, targets, mask):
    """Uniform bag loss from a single log-softmax.

    logits is [B, Lb, V], targets is [B, Lb, s], mask is [B, Lb].
    Each target slot has weight 1/s. A -100 target adds nothing. Masked bags
    are left out of the mean.
    """
    if logits.ndim != 3 or targets.ndim != 3 or mask.shape != logits.shape[:2]:
        raise ValueError("logits [B, Lb, V], targets [B, Lb, s], mask [B, Lb]")
    if targets.shape[-1] < 1 or targets.shape[:2] != logits.shape[:2]:
        raise ValueError("targets must be [B, Lb, s] with s >= 1")
    logp = torch.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, targets.clamp_min(0))
    nll = nll.masked_fill(targets == -100, 0.0)
    per_bag = nll.sum(-1) / targets.shape[-1]
    if not bool(mask.any()):
        raise ValueError("no valid TST bag")
    return per_bag[mask].mean()


def reference_passes(logits, targets, mask):
    """The same loss as s separate log-softmax calls. Tests use this."""
    total = logits.new_zeros(logits.shape[:2], dtype=torch.float32)
    log_slots = []
    for slot in range(targets.shape[-1]):
        logp = torch.log_softmax(logits.float(), dim=-1)
        log_slots.append(logp)
        chosen = -logp.gather(-1, targets[:, :, slot].clamp_min(0).unsqueeze(-1)).squeeze(-1)
        chosen = chosen.masked_fill(targets[:, :, slot] == -100, 0.0)
        total = total + chosen
    per_bag = total / targets.shape[-1]
    return per_bag[mask].mean(), log_slots


def next_token_nll(logits, targets):
    """Mean next-token loss. targets uses -100 for positions that do not score."""
    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError("logits [B, T, V] and targets [B, T]")
    logp = torch.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    valid = targets != -100
    if not bool(valid.any()):
        raise ValueError("no scored token")
    return nll[valid].mean()


def training_loss(step, total, fraction, stage, next_token_value, bag_value):
    """Bag loss on the dense-seed TST phase, next-token loss after it."""
    if phase_on(step, total, fraction, stage):
        return bag_value
    return next_token_value


def evaluation_loss(logits, targets):
    """Evaluation is the normal next-token loss on every step, including TST."""
    return next_token_nll(logits, targets)


def assert_eval_is_next_token(eval_value, next_token_value):
    if not torch.allclose(eval_value, next_token_value):
        raise AssertionError("evaluation loss must be the normal next-token loss")


def exact_or_sampled(logits, targets, mask, *, exact=True, sampled=None):
    """Production uses the exact bag loss. The sampled switch needs a scorer."""
    if exact:
        if sampled is not None:
            raise ValueError("the exact loss does not take a sampled scorer")
        return one_pass_bag_nll(logits, targets, mask)
    if sampled is None:
        raise ValueError("the sampled switch needs a scorer; this module does not draw a sample")
    return sampled(logits, targets, mask)


def score_resumed(model, state, score):
    """Load one saved state and score. Two calls with one state must match."""
    model.load_state_dict(state)
    return score(model)
