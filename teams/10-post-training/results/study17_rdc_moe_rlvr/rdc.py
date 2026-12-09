"""Vectorized response-level router drift and the matched drop controls."""
import torch


def route_drift(rollout, policy, mask, experts):
    """Layer-mean TV for [layer, response, completion token, expert slot]."""
    layers, rows, _, top_k = rollout.shape
    selected = mask.unsqueeze(-1).expand(-1, -1, top_k).flatten(1).int()
    counts = selected.new_zeros((2, layers, rows, experts))
    index = torch.stack((rollout.flatten(2), policy.flatten(2))).long()
    counts.scatter_add_(-1, index, selected.expand(2, layers, -1, -1))
    # Both distributions have the same denominator. Subtract exact integer counts first.
    difference = (counts[0] - counts[1]).abs().sum(dim=-1).float()
    return difference.mean(dim=0) / (2 * top_k * mask.sum(-1).clamp_min(1))


def selection(lengths, drift, random_seed=None):
    """Drop within <= median and > median buckets, or globally for a sparse split."""
    if not lengths.numel():
        return torch.zeros_like(lengths, dtype=torch.bool), ()
    upper = lengths > lengths.median()
    if min(int(upper.sum()), int((~upper).sum())) < 2:
        upper = torch.zeros_like(upper)
    if random_seed is None:
        ranking = drift
    else:
        generator = torch.Generator().manual_seed(random_seed)
        ranking = torch.randperm(lengths.numel(), generator=generator).to(lengths.device)
    keep = torch.ones_like(upper)
    bucket_counts = []
    for bucket in (~upper, upper):
        rows = bucket.nonzero().flatten()
        size = rows.numel()
        if size:
            drop = min((size + 4) // 5, size - 1)
            order = ranking[rows].argsort(descending=True, stable=True)
            keep[rows[order[:drop]]] = False
            bucket_counts.append((size, drop))
    return keep, tuple(bucket_counts)


def selected_tokens(mask, keep):
    return mask & keep[:, None]


def token_loss(lp, old, adv, valid, tis, denominator):
    """A microbatch's contribution to the retained-token-normalized DR-GRPO loss."""
    ratio = torch.where(valid, lp - old, 0.0).exp()
    clipped = ratio.clamp(0.8, 1.2)
    raw = ratio * adv[:, None]
    bounded = clipped * adv[:, None]
    loss = -torch.where(valid, torch.minimum(raw, bounded) * tis, 0.0).sum() / denominator
    return loss, ((raw > bounded) & valid).sum()
