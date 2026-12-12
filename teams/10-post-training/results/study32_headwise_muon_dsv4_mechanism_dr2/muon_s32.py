"""Study 32: deepseek_v4 pinning NS, Headwise-Partitioned Muon, and Base Self-Replay mechanism diagnostics."""
from __future__ import annotations

import math
import torch

# 8 fast Keller-Jordan steps + 2 singular-value pinning steps (2.0, -1.5, 0.5).
DEEPSEEK_V4_COEFFS: tuple[tuple[float, float, float], ...] = (
    ((3.4445, -4.7750, 2.0315),) * 8 + ((2.0, -1.5, 0.5),) * 2
)


def zeropower_coeffs_batched(G: torch.Tensor, coeffs: tuple[tuple[float, float, float], ...], eps: float = 1e-7) -> torch.Tensor:
    """Batched Newton-Schulz orthogonalization with arbitrary (a, b, c) polynomial schedule."""
    if G.ndim != 3:
        raise ValueError(f"Expected 3D [B, M, N] tensor, got shape={tuple(G.shape)}")
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for a, b, c in coeffs:
        A = torch.bmm(X, X.transpose(-2, -1))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X


def zeropower_headwise_batched(
    G: torch.Tensor,
    n_heads: int,
    split_dim: int,
    ns_fn,
) -> torch.Tensor:
    """Per-head block-diagonal Newton-Schulz orthogonalization.

    Splits each [M, N] matrix in batch [B, M, N] along `split_dim` (0 for q/k/v, 1 for o) into
    `n_heads` head blocks, orthogonalizes every head independently via `ns_fn`, and reassembles.
    """
    if G.ndim != 3:
        raise ValueError(f"Expected 3D [B, M, N], got shape={tuple(G.shape)}")
    B, M, N = G.shape
    if split_dim == 0:
        if M % n_heads != 0:
            raise ValueError(f"M={M} not divisible by n_heads={n_heads}")
        d = M // n_heads
        blocks = G.reshape(B * n_heads, d, N)
        out = ns_fn(blocks)
        return out.reshape(B, M, N)
    if split_dim == 1:
        if N % n_heads != 0:
            raise ValueError(f"N={N} not divisible by n_heads={n_heads}")
        d = N // n_heads
        blocks = G.reshape(B, M, n_heads, d).permute(0, 2, 1, 3).reshape(B * n_heads, M, d)
        out = ns_fn(blocks)
        return out.reshape(B, n_heads, M, d).permute(0, 2, 1, 3).reshape(B, M, N)
    raise ValueError(f"split_dim must be 0 or 1, got {split_dim}")


def attn_head_partition(name: str, n_head: int = 8, n_kv_head: int = 2) -> tuple[int, int] | None:
    """Return (n_heads, split_dim) for Team 5 G5 attention projections, or None for non-attention."""
    if ".attn.q." in name:
        return (n_head, 0)
    if ".attn.k." in name or ".attn.v." in name:
        return (n_kv_head, 0)
    if ".attn.o." in name:
        return (n_head, 1)
    return None


def make_study32_muon(native_module):
    """Subclass native.Muon supporting deepseek_v4 pinning NS and per-group headwise partitioning."""

    class Study32Muon(native_module.Muon):
        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                lr = float(group["lr"])
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                wd = float(group["weight_decay"])
                skip_zero = bool(group.get("skip_zero_grad", True))
                ns_schedule = str(group.get("ns_schedule", "keller"))
                head_part = group.get("head_partition", None)

                present = [p for p in group["params"] if p.grad is not None]
                if not present:
                    continue
                if skip_zero:
                    if present[0].grad.device.type == "cuda":
                        norms = torch._foreach_norm([p.grad for p in present], 1.0)
                        keep = torch.stack(norms).ne(0).tolist()
                        active = [p for p, ok in zip(present, keep) if ok]
                    else:
                        active = [p for p in present if int(torch.count_nonzero(p.grad)) != 0]
                else:
                    active = present
                if not active:
                    continue

                if ns_schedule == "deepseek_v4":
                    ns_fn = lambda G: zeropower_coeffs_batched(G, DEEPSEEK_V4_COEFFS)
                elif ns_schedule == "keller":
                    ns_fn = lambda G, k=ns_steps: native_module.zeropower_batched(G, k)
                else:
                    raise ValueError(f"Unknown ns_schedule={ns_schedule}")

                by_shape: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
                for p in active:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad)
                    by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)

                for (shape, dtype), ps in by_shape.items():
                    bufs = [self.state[p]["buf"] for p in ps]
                    grads = [p.grad for p in ps]
                    torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                    gs = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs
                    stacked = torch.stack(gs)
                    if head_part is not None:
                        n_h, s_dim = head_part
                        U = zeropower_headwise_batched(stacked, n_h, s_dim, ns_fn)
                    else:
                        U = ns_fn(stacked)
                    scale = math.sqrt(max(1.0, shape[-2] / shape[-1]))
                    if wd != 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    torch._foreach_add_(ps, [u.to(dtype) for u in U.unbind(0)], alpha=-lr * scale)
            return loss

    return Study32Muon


def compute_mechanism_diagnostics(
    deltas_0pct: dict[str, torch.Tensor],
    deltas_replay: dict[str, torch.Tensor],
    base_grad_samples: list[dict[str, torch.Tensor]],
) -> dict:
    """Measure global/routed/shared cosine alignment and empirical base-Fisher directional overlap."""
    common = sorted(set(deltas_0pct) & set(deltas_replay))
    if not common:
        raise ValueError("no overlapping weight matrices")

    def _scope_stats(keys: list[str]) -> dict:
        dot = n0_sq = nr_sq = diff_sq = 0.0
        per_mat_cos: list[float] = []
        for k in keys:
            a = deltas_0pct[k].float()
            b = deltas_replay[k].float()
            ab = float((a * b).sum().item())
            a2 = float((a * a).sum().item())
            b2 = float((b * b).sum().item())
            d2 = float(((b - a) ** 2).sum().item())
            dot += ab
            n0_sq += a2
            nr_sq += b2
            diff_sq += d2
            if a2 > 0.0 and b2 > 0.0:
                per_mat_cos.append(ab / math.sqrt(a2 * b2))
        cos_global = dot / max(math.sqrt(n0_sq * nr_sq), 1e-30)
        rel_diff = math.sqrt(diff_sq) / max(math.sqrt(n0_sq), 1e-30)
        return {
            "matrices": len(keys),
            "norm_0pct": round(math.sqrt(n0_sq), 4),
            "norm_replay": round(math.sqrt(nr_sq), 4),
            "norm_ratio": round(math.sqrt(nr_sq) / max(math.sqrt(n0_sq), 1e-30), 4),
            "cosine_global": round(cos_global, 6),
            "cosine_mean_per_matrix": round(sum(per_mat_cos) / max(len(per_mat_cos), 1), 6),
            "cosine_min_per_matrix": round(min(per_mat_cos), 6) if per_mat_cos else 0.0,
            "rel_l2_diff": round(rel_diff, 6),
        }

    routed_keys = [k for k in common if ".moe.experts." in k]
    shared_keys = [k for k in common if ".moe.shared." in k]

    def _fisher_stats(deltas: dict[str, torch.Tensor]) -> dict:
        energies: list[float] = []
        norm_aligns: list[float] = []
        first_order: list[float] = []
        dw_sq = sum(float((deltas[k].float() ** 2).sum().item()) for k in common)
        for gmap in base_grad_samples:
            ip = 0.0
            g_sq = 0.0
            for k in common:
                g = gmap.get(k)
                if g is None:
                    continue
                gf = g.float()
                ip += float((gf * deltas[k].float()).sum().item())
                g_sq += float((gf * gf).sum().item())
            first_order.append(ip)
            energies.append(ip * ip)
            norm_aligns.append((ip * ip) / max(g_sq * dw_sq, 1e-30))
        m = max(len(energies), 1)
        return {
            "n_probe_batches": len(energies),
            "mean_first_order_dot": round(sum(first_order) / m, 6),
            "mean_fisher_energy": round(sum(energies) / m, 6),
            "mean_norm_fisher_align": round(sum(norm_aligns) / m, 8),
        }

    f0 = _fisher_stats(deltas_0pct)
    fr = _fisher_stats(deltas_replay)
    fisher_ratio = fr["mean_fisher_energy"] / max(f0["mean_fisher_energy"], 1e-30)

    return {
        "alignment_all": _scope_stats(common),
        "alignment_routed": _scope_stats(routed_keys) if routed_keys else {},
        "alignment_shared": _scope_stats(shared_keys) if shared_keys else {},
        "fisher_0pct": f0,
        "fisher_replay": fr,
        "fisher_energy_ratio_replay_over_0pct": round(fisher_ratio, 6),
    }
