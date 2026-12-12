"""Study 31: Muon-only and Step-Matched Marin MuonH (Hyperball sphere-projected) RLVR learner for Qwen1.5-MoE."""
from __future__ import annotations

import hashlib
import math
import torch

import hybrid_optim as ho

_NORM_FLOOR = 1e-12


def tensor_group_sha256(named_tensors: list[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, t in sorted(named_tensors, key=lambda kv: kv[0]):
        h.update(name.encode("utf-8") + b"\0")
        arr = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h.update(arr)
    return h.hexdigest()


def step_matched_hyperball_delta(param_f32: torch.Tensor, update_f32: torch.Tensor, lr: float) -> torch.Tensor:
    """Marin cancellation-free FP32 Frobenius sphere projection with EXACT standard-Muon raw step magnitude.

    Standard Muon applies raw_step = lr * sqrt(max(1, rows/cols)) * U.
    Applying Marin's exact cancellation-free projection back to radius ||W||_F guarantees:
      1. Identical tangent/raw step norm per matrix as standard Muon at the same `lr` (zero LR confound).
      2. Exact Frobenius norm preservation: ||W + delta||_F == ||W||_F to FP32 precision (~1e-7).
    """
    rows, cols = param_f32.shape[-2], param_f32.shape[-1]
    scale = math.sqrt(max(1.0, rows / cols))
    raw_step = (lr * scale) * update_f32
    axes = (1, 2)
    param_norm_sq = (param_f32 * param_f32).sum(dim=axes, keepdim=True)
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


class StepMatchedMuonH(ho.Muon):
    """Zero-extra-state Marin MuonH with exact standard-Muon raw step size per matrix."""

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
                delta = step_matched_hyperball_delta(W_f32, U, lr)
                torch._foreach_add_(ps, [d.to(p.dtype) for d, p in zip(delta.unbind(0), ps)])
        return loss


class MuonLearner31:
    """FP32 master weights optimized strictly with Muon or StepMatchedMuonH (zero AdamW states)."""

    def __init__(self, model: torch.nn.Module):
        from moe_adapters import classify_param
        self.model = model
        self.all_named: list[tuple[str, str, torch.nn.Parameter]] = []
        self.routed_named: list[tuple[str, torch.nn.Parameter]] = []
        self.shared_named: list[tuple[str, torch.nn.Parameter]] = []

        for name, param in model.named_parameters():
            kind = classify_param(name, param)
            if kind == "routed":
                self.routed_named.append((name, param))
            if kind == "shared":
                self.shared_named.append((name, param))
            selectable = kind in ("gate", "shared", "shared_gate") or (
                kind == "attention" and name.endswith(("q_proj.weight", "v_proj.weight"))
            )
            if selectable:
                if param.ndim != 2:
                    raise ValueError(f"Expected 2D matrix for Muon RLVR learner, got {name} shape={tuple(param.shape)}")
                self.all_named.append((name, kind, param))
            else:
                param.requires_grad_(False)

        self.initial = {name: p.detach().clone() for name, _, p in self.all_named}
        self.initial_norms = {name: float(p.detach().float().norm().item()) for name, _, p in self.all_named}
        self.routed_sha_before = tensor_group_sha256(self.routed_named)
        self.shared_sha_before = tensor_group_sha256(self.shared_named)

        self.active_names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        self.masters: list[torch.nn.Parameter] = []
        self.optimizer: ho.Muon | None = None
        self.muon_lr: float = 0.0
        self.freeze_shared: bool = True
        self.optimizer_mode: str = "muon"
        self.zero_grad_skipped_total: int = 0
        self.configure(muon_lr=3e-4, freeze_shared=True, optimizer_mode="muon")

    @torch.no_grad()
    def configure(
        self,
        *,
        muon_lr: float,
        freeze_shared: bool = True,
        optimizer_mode: str = "muon",
        muon_wd: float = 0.0,
        ns_steps: int = 5,
    ) -> dict:
        if optimizer_mode not in ("muon", "muonh_matched"):
            raise ValueError(f"Unknown optimizer_mode={optimizer_mode}")
        self.muon_lr = float(muon_lr)
        self.freeze_shared = bool(freeze_shared)
        self.optimizer_mode = optimizer_mode
        self.zero_grad_skipped_total = 0
        self.active_names = []
        self.params = []
        self.masters = []

        for name, kind, p in self.all_named:
            p.copy_(self.initial[name])
            p.grad = None
            is_active = not (self.freeze_shared and kind == "shared")
            p.requires_grad_(is_active)
            if is_active:
                self.active_names.append(name)
                self.params.append(p)
                self.masters.append(torch.nn.Parameter(self.initial[name].float().clone()))

        opt_cls = StepMatchedMuonH if optimizer_mode == "muonh_matched" else ho.Muon
        self.optimizer = opt_cls(
            self.masters,
            lr=self.muon_lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=int(ns_steps),
            weight_decay=float(muon_wd) if optimizer_mode == "muon" else 0.0,
            skip_zero_grad=True,
        )
        return self.routing_summary()

    def routing_summary(self) -> dict:
        active_set = set(self.active_names)
        shared_active = sum(1 for n, k, _ in self.all_named if k == "shared" and n in active_set)
        return {
            "optimizer": self.optimizer_mode,
            "muon_lr": self.muon_lr,
            "freeze_shared": self.freeze_shared,
            "muon_matrices": len(self.masters),
            "muon_params": sum(m.numel() for m in self.masters),
            "adamw_matrices": 0,
            "adamw_params": 0,
            "shared_matrices_trainable": shared_active,
            "shared_matrices_frozen": len(self.shared_named) - shared_active,
            "routed_matrices_frozen": len(self.routed_named),
            "skip_zero_grad": True,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": int(self.optimizer.param_groups[0]["ns_steps"]),
            "weight_decay": float(self.optimizer.param_groups[0]["weight_decay"]),
        }

    @torch.no_grad()
    def update(self) -> tuple[float, int]:
        for param, master in zip(self.params, self.masters, strict=True):
            if param.grad is None:
                master.grad = None
            else:
                master.grad = param.grad.float()
                param.grad = None
        present = [m for m in self.masters if m.grad is not None]
        if present:
            if present[0].grad.device.type == "cuda":
                norms = torch._foreach_norm([m.grad for m in present], 1.0)
                skipped = sum(1 for ok in torch.stack(norms).ne(0).tolist() if not ok)
            else:
                skipped = sum(1 for m in present if int(torch.count_nonzero(m.grad)) == 0)
        else:
            skipped = 0
        self.zero_grad_skipped_total += skipped
        norm = torch.nn.utils.clip_grad_norm_(self.masters, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for param, master in zip(self.params, self.masters, strict=True):
            param.copy_(master)
        return float(norm), skipped

    @torch.no_grad()
    def displacement_and_freeze_report(self) -> dict:
        routed_after = tensor_group_sha256(self.routed_named)
        shared_after = tensor_group_sha256(self.shared_named)
        frob_sq = 0.0
        rms_vals: list[float] = []
        spec_vals: list[float] = []
        srank_vals: list[float] = []
        sphere_drifts: list[float] = []
        nonzero_mats = 0
        for name, master in zip(self.active_names, self.masters, strict=True):
            init_f32 = self.initial[name].float()
            cur_f32 = master.detach().float()
            n0 = self.initial_norms[name]
            n1 = float(cur_f32.norm().item())
            sphere_drifts.append(abs(n1 - n0) / max(n0, _NORM_FLOOR))
            delta = cur_f32 - init_f32
            d_frob_sq = float(delta.pow(2).sum().item())
            frob_sq += d_frob_sq
            rms_vals.append(math.sqrt(d_frob_sq / max(delta.numel(), 1)))
            if d_frob_sq > 0.0:
                nonzero_mats += 1
                svals = torch.linalg.svdvals(delta)
                smax = float(svals[0].item())
                spec_vals.append(smax)
                srank_vals.append(d_frob_sq / max(smax * smax, 1e-30))
        return {
            "delta_frobenius_total": math.sqrt(frob_sq),
            "delta_rms_mean": sum(rms_vals) / max(len(rms_vals), 1),
            "delta_spectral_norm_mean": sum(spec_vals) / max(len(spec_vals), 1) if spec_vals else 0.0,
            "delta_stable_rank_mean": sum(srank_vals) / max(len(srank_vals), 1) if srank_vals else 0.0,
            "max_rel_sphere_drift": max(sphere_drifts) if sphere_drifts else 0.0,
            "mean_rel_sphere_drift": sum(sphere_drifts) / max(len(sphere_drifts), 1),
            "nonzero_delta_matrices": nonzero_mats,
            "zero_grad_skipped_total": int(self.zero_grad_skipped_total),
            "frozen_routed_sha256": {
                "before": self.routed_sha_before,
                "after": routed_after,
                "pass": routed_after == self.routed_sha_before,
            },
            "frozen_shared_sha256": {
                "before": self.shared_sha_before,
                "after": shared_after,
                "expected_frozen": self.freeze_shared,
                "pass": (shared_after == self.shared_sha_before) if self.freeze_shared else True,
            },
        }
