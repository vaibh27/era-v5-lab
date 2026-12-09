"""Muon-only RLVR learner with shared-expert freeze control, SHA-256 freeze gates, and spectral telemetry."""
from __future__ import annotations

import hashlib
import math
import torch

import hybrid_optim as ho
from moe_adapters import classify_param


def tensor_group_sha256(named_tensors: list[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, t in sorted(named_tensors, key=lambda kv: kv[0]):
        h.update(name.encode("utf-8") + b"\0")
        arr = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h.update(arr)
    return h.hexdigest()


class MuonLearner:
    """FP32 master weights optimized strictly with Muon (zero AdamW states), syncing to BF16 model weights."""

    def __init__(self, model: torch.nn.Module):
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
        self.routed_sha_before = tensor_group_sha256(self.routed_named)
        self.shared_sha_before = tensor_group_sha256(self.shared_named)

        self.active_names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        self.masters: list[torch.nn.Parameter] = []
        self.optimizer: ho.Muon | None = None
        self.muon_lr: float = 0.0
        self.freeze_shared: bool = False
        self.zero_grad_skipped_total: int = 0
        self.configure(muon_lr=1e-5, freeze_shared=False)

    @torch.no_grad()
    def configure(self, *, muon_lr: float, freeze_shared: bool = False, muon_wd: float = 0.0, ns_steps: int = 5) -> dict:
        """Reset all selectable weights to initial values and build a fresh Muon optimizer for the arm."""
        self.muon_lr = float(muon_lr)
        self.freeze_shared = bool(freeze_shared)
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

        self.optimizer = ho.Muon(
            self.masters,
            lr=self.muon_lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=int(ns_steps),
            weight_decay=float(muon_wd),
            skip_zero_grad=True,
        )
        return self.routing_summary()

    def reset(self) -> None:
        self.configure(muon_lr=self.muon_lr, freeze_shared=self.freeze_shared)

    def routing_summary(self) -> dict:
        active_set = set(self.active_names)
        shared_active = sum(1 for n, k, _ in self.all_named if k == "shared" and n in active_set)
        return {
            "optimizer": "muon_only",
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
        active = ho._active_muon_params(present, skip_zero=True)
        skipped = len(present) - len(active)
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
        nonzero_mats = 0
        for name, master in zip(self.active_names, self.masters, strict=True):
            delta = (master.detach() - self.initial[name].float()).float()
            d_frob_sq = float(delta.pow(2).sum().item())
            frob_sq += d_frob_sq
            rms = math.sqrt(d_frob_sq / max(delta.numel(), 1))
            rms_vals.append(rms)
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

    def save(self, path) -> None:
        pending = path.with_suffix(".pending")
        torch.save(
            {
                "muon_lr": self.muon_lr,
                "freeze_shared": self.freeze_shared,
                "active_names": list(self.active_names),
                "masters": [p.detach() for p in self.masters],
                "optimizer": self.optimizer.state_dict(),
                "zero_grad_skipped_total": int(self.zero_grad_skipped_total),
            },
            pending,
        )
        pending.replace(path)

    @torch.no_grad()
    def load(self, path) -> None:
        state = torch.load(path, weights_only=True, map_location=self.all_named[0][2].device)
        self.configure(muon_lr=float(state["muon_lr"]), freeze_shared=bool(state["freeze_shared"]))
        if list(state["active_names"]) != self.active_names:
            raise ValueError("checkpoint active_names mismatch")
        for param, master, value in zip(self.params, self.masters, state["masters"], strict=True):
            master.copy_(value)
            param.copy_(master)
            param.grad = master.grad = None
        self.optimizer.load_state_dict(state["optimizer"])
        self.zero_grad_skipped_total = int(state.get("zero_grad_skipped_total", 0))
