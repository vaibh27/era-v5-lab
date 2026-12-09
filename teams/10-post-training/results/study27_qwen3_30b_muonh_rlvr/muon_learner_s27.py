"""Muon-only and Marin MuonH (Hyperball sphere-projected) RLVR learner for 30.5B Qwen3-MoE."""
from __future__ import annotations

import hashlib
import math
import torch

import hybrid_optim as ho
from moe_adapters import classify_param

_NORM_FLOOR = 1e-12


def hyperball_update_tensor(param_f32: torch.Tensor, update_f32: torch.Tensor, lr: float) -> torch.Tensor:
    """Marin cancellation-free FP32 per-matrix sphere projection (||W + delta||_F == ||W||_F)."""
    axes = (1, 2)
    param_norm_sq = (param_f32 * param_f32).sum(dim=axes, keepdim=True)
    param_norm = param_norm_sq.sqrt()
    update_norm = (update_f32 * update_f32).sum(dim=axes, keepdim=True).sqrt()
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


class MuonHOptimizer(ho.Muon):
    """Zero-extra-state Marin MuonH (Hyperball sphere-projected Muon)."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            skip_zero = bool(group.get("skip_zero_grad", True))
            lr = float(group["lr"])
            mom = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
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
            by_shape: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
            for p in active:
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for _, ps in by_shape.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                gs = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs
                U = ho.zeropower_batched(torch.stack(gs), ns_steps).float()
                W_f32 = torch.stack([p.float() for p in ps])
                delta = hyperball_update_tensor(W_f32, U, lr)
                torch._foreach_add_(ps, [d.to(p.dtype) for d, p in zip(delta.unbind(0), ps)])
        return loss


@torch.no_grad()
def fast_frozen_digest(named_tensors: list[tuple[str, torch.Tensor]]) -> str:
    """Fast device-friendly deterministic cryptographic digest over large frozen expert tensors."""
    h = hashlib.sha256()
    for name, t in sorted(named_tensors, key=lambda kv: kv[0]):
        flat = t.detach().contiguous().view(torch.int16).view(-1)
        n = flat.numel()
        s1 = int(flat.sum(dtype=torch.int64).item())
        s2 = int((flat.to(torch.int64) * flat.to(torch.int64)).sum(dtype=torch.int64).item())
        stride = max(1, n // 4096)
        sample = flat[::stride].cpu().numpy().tobytes()
        h.update(f"{name}:{tuple(t.shape)}:{s1}:{s2}:".encode("utf-8"))
        h.update(sample)
    return h.hexdigest()


class MuonLearner30B:
    """FP32 master weights optimized strictly with Muon or Marin MuonH (zero AdamW states)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.all_named: list[tuple[str, str, torch.nn.Parameter]] = []
        self.routed_named: list[tuple[str, torch.nn.Parameter]] = []

        for name, param in model.named_parameters():
            kind = classify_param(name, param)
            if kind == "routed":
                self.routed_named.append((name, param))
            selectable = kind == "gate" or (
                kind == "attention" and name.endswith(("q_proj.weight", "v_proj.weight"))
            )
            if selectable:
                if param.ndim != 2:
                    raise ValueError(f"Expected 2D matrix for Muon RLVR learner, got {name} shape={tuple(param.shape)}")
                self.all_named.append((name, kind, param))
            else:
                param.requires_grad_(False)

        self.initial = {name: p.detach().clone() for name, _, p in self.all_named}
        self.initial_norms = {name: float(p.detach().double().norm().item()) for name, _, p in self.all_named}
        self.routed_digest_before = fast_frozen_digest(self.routed_named)

        self.active_names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        self.masters: list[torch.nn.Parameter] = []
        self.optimizer: ho.Muon | None = None
        self.muon_lr: float = 0.0
        self.use_muonh: bool = False
        self.zero_grad_skipped_total: int = 0
        self.configure(muon_lr=1e-5, use_muonh=False)

    @torch.no_grad()
    def configure(self, *, muon_lr: float, use_muonh: bool = False, muon_wd: float = 0.0, ns_steps: int = 5) -> dict:
        self.muon_lr = float(muon_lr)
        self.use_muonh = bool(use_muonh)
        self.zero_grad_skipped_total = 0
        self.active_names = []
        self.params = []
        self.masters = []

        for name, _, p in self.all_named:
            p.copy_(self.initial[name])
            p.grad = None
            p.requires_grad_(True)
            self.active_names.append(name)
            self.params.append(p)
            self.masters.append(torch.nn.Parameter(self.initial[name].float().clone()))

        opt_cls = MuonHOptimizer if self.use_muonh else ho.Muon
        self.optimizer = opt_cls(
            self.masters,
            lr=self.muon_lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=int(ns_steps),
            weight_decay=0.0 if self.use_muonh else float(muon_wd),
            skip_zero_grad=True,
        )
        return self.routing_summary()

    def reset(self) -> None:
        self.configure(muon_lr=self.muon_lr, use_muonh=self.use_muonh)

    def routing_summary(self) -> dict:
        return {
            "optimizer": "muonh_only" if self.use_muonh else "muon_only",
            "use_muonh": self.use_muonh,
            "muon_lr": self.muon_lr,
            "muon_matrices": len(self.masters),
            "muon_params": sum(m.numel() for m in self.masters),
            "adamw_matrices": 0,
            "adamw_params": 0,
            "routed_tensors_frozen": len(self.routed_named),
            "skip_zero_grad": True,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": int(self.optimizer.param_groups[0]["ns_steps"]),
            "weight_decay": float(self.optimizer.param_groups[0]["weight_decay"]),
        }

    @torch.no_grad()
    def update(self) -> tuple[float, int]:
        for param, master in zip(self.params, self.masters, strict=True):
            master.grad = None if param.grad is None else param.grad.float()
            param.grad = None
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.masters, 1.0, error_if_nonfinite=True).item())
        grads = [m.grad for m in self.masters if m.grad is not None]
        skipped = sum(1 for m in self.masters if m.grad is None)
        if grads:
            if grads[0].device.type == "cuda":
                norms = torch._foreach_norm(grads, 1.0)
                skipped += int(torch.stack(norms).eq(0).sum().item())
            else:
                skipped += sum(1 for g in grads if int(torch.count_nonzero(g)) == 0)
        self.zero_grad_skipped_total += skipped
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for param, master in zip(self.params, self.masters, strict=True):
            param.copy_(master)
        return grad_norm, skipped

    @torch.no_grad()
    def displacement_and_freeze_report(self) -> dict:
        sq_total = 0.0
        rms_vals, spec_vals, srank_vals, norm_drifts = [], [], [], []
        nonzero = 0
        for name, master in zip(self.active_names, self.masters, strict=True):
            delta = (master.detach() - self.initial[name].float()).double()
            fro_sq = float((delta * delta).sum().item())
            sq_total += fro_sq
            if fro_sq > 0.0:
                nonzero += 1
            rms_vals.append(math.sqrt(fro_sq / delta.numel()))
            svals = torch.linalg.svdvals(delta)
            s1 = float(svals[0].item()) if svals.numel() else 0.0
            spec_vals.append(s1)
            srank_vals.append(fro_sq / (s1 * s1) if s1 > 0.0 else 0.0)
            n0 = self.initial_norms[name]
            n1 = float(master.detach().double().norm().item())
            norm_drifts.append(abs(n1 - n0) / max(n0, _NORM_FLOOR))

        routed_after = fast_frozen_digest(self.routed_named)
        max_drift = max(norm_drifts) if norm_drifts else 0.0
        sphere_ok = (not self.use_muonh) or (max_drift <= 1e-4)
        return {
            "delta_frobenius_total": math.sqrt(sq_total),
            "delta_rms_mean": sum(rms_vals) / len(rms_vals) if rms_vals else 0.0,
            "delta_spectral_norm_mean": sum(spec_vals) / len(spec_vals) if spec_vals else 0.0,
            "delta_stable_rank_mean": sum(srank_vals) / len(srank_vals) if srank_vals else 0.0,
            "nonzero_delta_matrices": nonzero,
            "zero_grad_skipped_total": int(self.zero_grad_skipped_total),
            "max_rel_matrix_norm_drift": max_drift,
            "mean_rel_matrix_norm_drift": sum(norm_drifts) / len(norm_drifts) if norm_drifts else 0.0,
            "sphere_gate_pass": sphere_ok,
            "frozen_routed_digest": {
                "before": self.routed_digest_before,
                "after": routed_after,
                "pass": routed_after == self.routed_digest_before,
            },
        }

    def save(self, path) -> None:
        pending = path.with_suffix(".pending")
        torch.save(
            {
                "masters": [m.detach().cpu() for m in self.masters],
                "optimizer": self.optimizer.state_dict(),
                "zero_grad_skipped_total": self.zero_grad_skipped_total,
            },
            pending,
        )
        pending.replace(path)

    @torch.no_grad()
    def load(self, path) -> None:
        state = torch.load(path, weights_only=True, map_location=self.masters[0].device)
        for param, master, value in zip(self.params, self.masters, state["masters"], strict=True):
            master.copy_(value)
            param.copy_(value)
            param.grad = master.grad = None
        self.optimizer.load_state_dict(state["optimizer"])
        self.zero_grad_skipped_total = int(state.get("zero_grad_skipped_total", 0))
