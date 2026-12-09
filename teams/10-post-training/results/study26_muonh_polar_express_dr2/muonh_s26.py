"""Zero-extra-state hyperball sphere-projected Muon (MuonH) and 5-step Polar Express Newton-Schulz."""
from __future__ import annotations

import re
import torch

_NORM_FLOOR = 1e-12
_EXPERT_BANK_RE = re.compile(r"^((?:.*\.)?blocks\.\d+\.moe\.experts)\.\d+\.(gate|up|down)(?:\.weight)?$")

# Prime-RL Polar Express 5-step quintic schedule (safety=1.01)
POLAR_EXPRESS_5 = tuple(
    (a / 1.01, b / 1.01**3, c / 1.01**5)
    for a, b, c in (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    )
)


def expert_bank_key(name: str) -> str | None:
    """Group routed experts by (layer, projection) bank, e.g. 'blocks.0.moe.experts:gate'."""
    m = _EXPERT_BANK_RE.match(name)
    return f"{m.group(1)}:{m.group(2)}" if m else None


def zeropower_polar_express_batched(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step Polar Express orthogonalization for a stack G[n, rows, cols] of 2D matrices."""
    dtype = torch.bfloat16 if (not G.is_cuda or torch.cuda.is_bf16_supported()) else torch.float32
    X = G.to(dtype)
    transpose = X.size(1) > 0 and X.size(1) > X.size(2)
    if transpose:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] * 1.01 + eps)
    for a, b, c in POLAR_EXPRESS_5:
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.transpose(1, 2) if transpose else X


def hyperball_update_tensor(param_f32: torch.Tensor, update_f32: torch.Tensor, lr: float, axes: tuple[int, ...]) -> torch.Tensor:
    """Marin cancellation-free FP32 sphere-projected step (||W + delta||_F == ||W||_F along `axes`)."""
    param_norm_sq = (param_f32 * param_f32).sum(dim=axes, keepdim=True)
    param_norm = param_norm_sq.sqrt()
    update_norm = (update_f32 * update_f32).sum(dim=axes, keepdim=True).sqrt()
    # Zero update_f32 yields zero raw_step and zero scale_minus_one.
    raw_step = lr * update_f32 * param_norm / update_norm.clamp(min=_NORM_FLOOR)
    new_param = param_f32 - raw_step
    norm_sq_change = -(raw_step * (new_param + param_f32)).sum(dim=axes, keepdim=True)
    new_norm_sq = (new_param * new_param).sum(dim=axes, keepdim=True)
    floored_norm_sq = param_norm_sq.clamp(min=_NORM_FLOOR * _NORM_FLOOR)
    relative_change = norm_sq_change / floored_norm_sq
    large_shrink = relative_change < -0.5
    norm_sq_ratio = torch.where(large_shrink, new_norm_sq / floored_norm_sq, 1.0 + relative_change)
    ratio_change = torch.where(large_shrink, norm_sq_ratio - 1.0, relative_change)
    norm_sq_ratio = norm_sq_ratio.clamp(min=_NORM_FLOOR * _NORM_FLOOR)
    scale_minus_one = -ratio_change / (norm_sq_ratio.sqrt() + norm_sq_ratio)
    return new_param * scale_minus_one - raw_step


def make_study26_muon(native, *, mode: str = "standard", ns_schedule: str = "keller"):
    """Return a Muon subclass supporting zero-extra-state Polar Express NS5 and Marin MuonH (per_matrix / all_experts).

    `mode`: 'standard' | 'muonh_per_matrix' | 'muonh_all_experts'
    `ns_schedule`: 'keller' | 'polar_express'
    """
    if mode not in {"standard", "muonh_per_matrix", "muonh_all_experts"}:
        raise ValueError(f"unknown mode: {mode}")
    if ns_schedule not in {"keller", "polar_express"}:
        raise ValueError(f"unknown ns_schedule: {ns_schedule}")

    class Study26Muon(native.Muon):
        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                skip_zero = bool(group.get("skip_zero_grad", True))
                group_mode = group.get("muon_mode", mode)
                group_ns = group.get("ns_schedule", ns_schedule)
                lr = float(group["lr"])
                wd = float(group["weight_decay"])
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])

                # Identify active params (batched zero-grad guard)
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

                # Compute NS orthogonalized direction U for each active parameter, batched by shape
                u_by_id: dict[int, torch.Tensor] = {}
                by_shape: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
                for p in active:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad)
                    by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
                for (shape, _), ps in by_shape.items():
                    bufs = [self.state[p]["buf"] for p in ps]
                    grads = [p.grad for p in ps]
                    torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                    gs = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs
                    stack_g = torch.stack(gs)
                    if group_ns == "polar_express":
                        U = zeropower_polar_express_batched(stack_g)
                    else:
                        U = native.zeropower_batched(stack_g, ns_steps)
                    if group_mode == "standard":
                        if wd:
                            torch._foreach_mul_(ps, 1.0 - lr * wd)
                        alpha = -lr * (max(1.0, shape[0] / shape[1]) ** 0.5)
                        torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)
                    elif group_mode == "muonh_per_matrix":
                        W_f32 = torch.stack([p.float() for p in ps])
                        delta = hyperball_update_tensor(W_f32, U.float(), lr, axes=(1, 2))
                        torch._foreach_add_(ps, [d.to(p.dtype) for d, p in zip(delta.unbind(0), ps)])
                    else:
                        for p, u in zip(ps, U.unbind(0)):
                            u_by_id[id(p)] = u.float()

                if group_mode == "muonh_all_experts":
                    banks_idx: list[list[int]] | None = group.get("expert_banks_idx")
                    if not banks_idx:
                        raise RuntimeError("muonh_all_experts requires expert_banks_idx on the param group")
                    g_params = group["params"]
                    for idxs in banks_idx:
                        bank_params = [g_params[i] for i in idxs]
                        if not any(id(p) in u_by_id for p in bank_params):
                            continue
                        W_bank = torch.stack([p.float() for p in bank_params])
                        U_bank = torch.stack([
                            u_by_id[id(p)] if id(p) in u_by_id else torch.zeros_like(p, dtype=torch.float32)
                            for p in bank_params
                        ])
                        delta_bank = hyperball_update_tensor(W_bank, U_bank, lr, axes=(0, 1, 2))
                        torch._foreach_add_(bank_params, [d.to(p.dtype) for d, p in zip(delta_bank.unbind(0), bank_params)])
            return loss

    return Study26Muon


def sphere_drift_stats(initial_norms: dict[str, float], weights: dict[str, torch.Tensor], *,
                       all_experts_banks: dict[str, list[str]] | None = None) -> dict[str, float]:
    """Compute FP64 max/mean relative Frobenius norm drift against step-0 initial weights."""
    mat_drifts = []
    for name, w in weights.items():
        n0 = initial_norms[name]
        n1 = float(w.detach().double().norm().item())
        mat_drifts.append(abs(n1 - n0) / max(n0, _NORM_FLOOR))
    res = {
        "max_rel_matrix_norm_drift": max(mat_drifts) if mat_drifts else 0.0,
        "mean_rel_matrix_norm_drift": sum(mat_drifts) / len(mat_drifts) if mat_drifts else 0.0,
    }
    if all_experts_banks:
        bank_drifts = []
        for bank_key, names in all_experts_banks.items():
            n0 = float(sum(initial_norms[n] ** 2 for n in names) ** 0.5)
            n1 = float(sum(float(weights[n].detach().double().pow(2).sum().item()) for n in names) ** 0.5)
            bank_drifts.append(abs(n1 - n0) / max(n0, _NORM_FLOOR))
        res["max_rel_bank_norm_drift"] = max(bank_drifts) if bank_drifts else 0.0
        res["mean_rel_bank_norm_drift"] = sum(bank_drifts) / len(bank_drifts) if bank_drifts else 0.0
    return res
