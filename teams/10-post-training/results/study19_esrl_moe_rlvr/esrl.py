"""Rollout-only ESRL selection and completion-token routing telemetry."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Exploration:
    anchors: int
    candidates: int
    sigma_max: float = 0.4
    sigma_min: float = 0.0


ANCHORED = Exploration(2, 8)
NO_ANCHOR = Exploration(0, 10)


def probabilities_and_entropy(logits):
    p = logits.float().softmax(-1)
    entropy = -(p * p.clamp_min(1e-12).log()).sum(-1, keepdim=True) / math.log(p.shape[-1])
    return p, entropy.clamp(0, 1)


def esrl_select(logits, top_k, norm_topk_prob, config, *, generator=None, noise=None):
    """Algorithm 1 with externally supplied noise permitted for exact parity tests."""
    logits = logits.float()
    p, entropy = probabilities_and_entropy(logits)
    sigma = config.sigma_min + (config.sigma_max - config.sigma_min) * (1.0 - entropy)
    order = logits.argsort(dim=-1, descending=True)
    anchors = order[:, :config.anchors]
    pool = order[:, config.anchors:config.anchors + config.candidates]
    pool_logits = logits.gather(-1, pool)
    if noise is None:
        noise = torch.randn(pool.shape, device=logits.device, dtype=logits.dtype, generator=generator)
    positions = (pool_logits + sigma * noise).topk(top_k - config.anchors, dim=-1).indices
    ids = torch.cat((anchors, pool.gather(-1, positions)), dim=-1)
    weights = p.gather(-1, ids)
    if norm_topk_prob:
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    return ids, weights, entropy, sigma


class RoutingTelemetry:
    """Write decode observations on-device. Mask prompt/post-EOS positions at the end."""

    def __init__(self, routers, batch, horizon, seed, arm_index, config):
        self.routers = routers
        self.batch = batch
        self.config = config
        self.experts = routers[0].num_experts
        self.positions = [-1] * len(routers)  # The first forward is prefill.
        self.metrics = routers[0].weight.new_empty((len(routers), horizon, 3, batch), dtype=torch.float32)
        self.generators = []
        if config is not None:
            for layer, router in enumerate(routers):
                if not 0 <= config.anchors < router.top_k <= config.anchors + config.candidates <= router.num_experts:
                    raise ValueError("ESRL configuration does not fit the router")
                layer_seed = seed + 100_000 * (arm_index + 1) + 1_000 * layer
                self.generators.append(torch.Generator(device=router.weight.device).manual_seed(layer_seed))

    def install(self, stack):
        for layer, router in enumerate(self.routers):
            stack.callback(router.register_forward_hook(self.hook(layer)).remove)

    def hook(self, layer):
        def record(router, _inputs, output):
            logits, native_weights, native_ids = output
            position = self.positions[layer]
            self.positions[layer] += 1
            if self.config is not None:
                ids, weights, entropy, sigma = esrl_select(
                    logits, router.top_k, router.norm_topk_prob, self.config,
                    generator=self.generators[layer],
                )
                if position >= 0:
                    intersect = (ids[:, :, None] == native_ids[:, None, :]).any(-1).sum(-1)
                    metrics = self.metrics[layer, position]
                    metrics[0].copy_(intersect / (2 * router.top_k - intersect))
                    metrics[1].copy_(entropy.squeeze(-1))
                    metrics[2].copy_(sigma.squeeze(-1))
                return logits, weights.to(native_weights.dtype), ids.to(native_ids.dtype)
            if position >= 0:
                _, entropy = probabilities_and_entropy(logits)
                metrics = self.metrics[layer, position]
                metrics[0].fill_(1)
                metrics[1].copy_(entropy.squeeze(-1))
                metrics[2].zero_()
            return None

        return record

    def summarize(self, completion_routes, mask):
        from s8_capture import expert_load

        horizon = mask.shape[1]
        if any(position != horizon for position in self.positions):
            raise RuntimeError("missing completion-token observations")
        valid = mask.T[None, :, None, :]
        denom = (mask.sum() * len(self.routers)).clamp_min(1)
        means = torch.where(valid, self.metrics[:, :horizon], 0).sum((0, 1, 3), dtype=torch.float64) / denom
        loads = expert_load(completion_routes, mask, self.experts).double()
        cv = (loads.std(-1, correction=0) / loads.mean(-1).clamp_min(1e-12)).mean()
        values = torch.cat((means, cv.view(1))).tolist()
        return dict(zip(("route_jaccard_vs_det", "route_entropy_mean", "sigma_mean", "expert_load_cv"),
                        values, strict=True))
