"""Muon-only, Per-Partition DeltaNet QKV, and Marin MuonH RLVR learner for 35.95B Qwen3.6-35B-A3B (3:1 DeltaNet + FullAttn + 256E + Shared Expert)."""
from __future__ import annotations

import hashlib
import math
import torch

import hybrid_optim as ho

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


def classify_qwen36_param(name: str, param: torch.Tensor) -> str:
    """Classify Qwen3_5MoeForConditionalGeneration / Qwen3_5MoeForCausalLM parameters."""
    if ".visual." in name or name.startswith("visual.") or name.startswith("model.visual."):
        return "vision"
    if name.endswith(("embed_tokens.weight", "lm_head.weight")):
        return "embed_head"
    if param.ndim < 2:
        return "norm_or_1d"
    if name.endswith(".mlp.gate.weight"):
        return "gate"
    if name.endswith(".mlp.shared_expert_gate.weight"):
        return "shared_gate"
    if ".mlp.shared_expert." in name:
        return "shared"
    if ".mlp.experts." in name:
        return "routed"
    if ".linear_attn." in name:
        return "linear_attn"
    if ".self_attn." in name:
        return "self_attn"
    return "other"


def _orthogonalize_partitioned(
    gs: list[torch.Tensor],
    ps: list[torch.Tensor],
    partitions: tuple[int, ...] | None,
    *,
    ns_steps: int,
    lr: float,
    use_muonh: bool,
    weight_decay: float,
) -> None:
    """Apply batched Newton-Schulz (and Muon or MuonH update) respecting optional dim-0 partitions.

    When `partitions` is provided (e.g. `(key_dim, key_dim, value_dim)` for fused DeltaNet `in_proj_qkv`),
    each logical slice is orthogonalized and (for MuonH) sphere-projected independently at zero extra state,
    matching Prime-RL v0.12.0 `matrix_partitions` and Yushun Zhang's block-Hessian theorem (arXiv:2608.16760).
    """
    if not partitions or len(partitions) <= 1:
        U = ho.zeropower_batched(torch.stack(gs), ns_steps).float()
        if use_muonh:
            W_f32 = torch.stack([p.float() for p in ps])
            delta = hyperball_update_tensor(W_f32, U, lr)
            torch._foreach_add_(ps, [d.to(p.dtype) for d, p in zip(delta.unbind(0), ps)])
        else:
            if weight_decay:
                torch._foreach_mul_(ps, 1.0 - lr * weight_decay)
            shape = ps[0].shape
            alpha = -lr * (max(1.0, shape[0] / shape[1]) ** 0.5)
            torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)
        return

    if sum(partitions) != ps[0].shape[0]:
        raise ValueError(f"Partition sum {sum(partitions)} != rows {ps[0].shape[0]}")

    offsets = []
    cur = 0
    for rows in partitions:
        offsets.append((cur, rows))
        cur += rows

    if (not use_muonh) and weight_decay:
        torch._foreach_mul_(ps, 1.0 - lr * weight_decay)

    for start, rows in offsets:
        g_slice = torch.stack([g.narrow(0, start, rows) for g in gs])
        U = ho.zeropower_batched(g_slice, ns_steps).float()
        p_slices = [p.narrow(0, start, rows) for p in ps]
        if use_muonh:
            W_f32 = torch.stack([s.float() for s in p_slices])
            delta = hyperball_update_tensor(W_f32, U, lr)
            for s, d in zip(p_slices, delta.unbind(0), strict=True):
                s.add_(d.to(s.dtype))
        else:
            alpha = -lr * (max(1.0, rows / ps[0].shape[1]) ** 0.5)
            for s, u in zip(p_slices, U.unbind(0), strict=True):
                s.add_(u.to(s.dtype), alpha=alpha)


class PartitionedMuonOptimizer(ho.Muon):
    """Zero-extra-state Muon / Marin MuonH optimizer with optional per-parameter dim-0 matrix partitions."""

    def __init__(
        self,
        params,
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        skip_zero_grad: bool = True,
        use_muonh: bool = False,
        param_partitions: dict[int, tuple[int, ...]] | None = None,
    ):
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=0.0 if use_muonh else weight_decay,
            skip_zero_grad=skip_zero_grad,
        )
        self.use_muonh = bool(use_muonh)
        self.param_partitions = dict(param_partitions or {})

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
            wd = 0.0 if self.use_muonh else float(group["weight_decay"])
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
            by_key: dict[tuple[tuple[int, ...], torch.dtype, tuple[int, ...] | None], list[torch.Tensor]] = {}
            for p in active:
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                parts = self.param_partitions.get(id(p))
                by_key.setdefault((tuple(p.shape), p.dtype, parts), []).append(p)
            for (_, _, parts), ps in by_key.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                gs = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs
                _orthogonalize_partitioned(
                    gs, ps, parts, ns_steps=ns_steps, lr=lr, use_muonh=self.use_muonh, weight_decay=wd
                )
        return loss


@torch.no_grad()
def fast_frozen_digest(named_tensors: list[tuple[str, torch.Tensor]]) -> str:
    """Fast deterministic cryptographic digest over large frozen tensors (e.g. 60 GB routed experts)."""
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


def decoder_layers(model: torch.nn.Module):
    """Return decoder layers for Qwen3_5MoeForConditionalGeneration or Qwen3_5MoeForCausalLM."""
    inner = model.model
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model.layers
    if hasattr(inner, "layers"):
        return inner.layers
    raise TypeError(f"Unsupported model layout: {type(model).__name__}")


def infer_qkv_partitions(model: torch.nn.Module) -> dict[str, tuple[int, int, int]]:
    """Infer exact `(key_dim, key_dim, value_dim)` row partitions for every DeltaNet `in_proj_qkv.weight`."""
    partitions: dict[str, tuple[int, int, int]] = {}
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "in_proj_qkv") and hasattr(mod, "key_dim") and hasattr(mod, "value_dim"):
            w_name = f"{mod_name}.in_proj_qkv.weight" if mod_name else "in_proj_qkv.weight"
            kdim = int(mod.key_dim)
            vdim = int(mod.value_dim)
            if mod.in_proj_qkv.weight.shape[0] != 2 * kdim + vdim:
                raise ValueError(
                    f"Unexpected in_proj_qkv rows for {w_name}: {mod.in_proj_qkv.weight.shape[0]} vs {2*kdim+vdim}"
                )
            partitions[w_name] = (kdim, kdim, vdim)
    return partitions


class MuonLearner36B:
    """100% Muon-only (zero AdamW) FP32-master learner for Qwen3.6-35B-A3B (3:1 DeltaNet + FullAttn + 256E + Shared)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.qkv_partitions_by_name = infer_qkv_partitions(model)
        self.core_named: list[tuple[str, str, torch.nn.Parameter]] = []
        self.shared_named: list[tuple[str, str, torch.nn.Parameter]] = []
        self.routed_named: list[tuple[str, torch.nn.Parameter]] = []

        for name, param in model.named_parameters():
            kind = classify_qwen36_param(name, param)
            if kind == "routed":
                self.routed_named.append((name, param))
                param.requires_grad_(False)
                continue
            if kind == "shared" and name.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
                if param.ndim != 2:
                    raise ValueError(f"Expected 2D shared weight {name}")
                self.shared_named.append((name, kind, param))
                param.requires_grad_(False)
                continue
            is_core = (
                kind == "gate"
                or (kind == "linear_attn" and name.endswith(("in_proj_qkv.weight", "out_proj.weight")))
                or (kind == "self_attn" and name.endswith(("q_proj.weight", "v_proj.weight")))
            )
            if is_core:
                if param.ndim != 2:
                    raise ValueError(f"Expected 2D core matrix {name} shape={tuple(param.shape)}")
                self.core_named.append((name, kind, param))
            else:
                param.requires_grad_(False)

        self.all_selectable = [*self.core_named, *self.shared_named]
        self.initial = {name: p.detach().clone() for name, _, p in self.all_selectable}
        self.initial_norms = {name: float(p.detach().double().norm().item()) for name, _, p in self.all_selectable}
        self.initial_part_norms: dict[str, tuple[float, ...]] = {}
        for name, _, p in self.core_named:
            if name in self.qkv_partitions_by_name:
                parts = self.qkv_partitions_by_name[name]
                cur, vals = 0, []
                for rows in parts:
                    vals.append(float(p.detach().narrow(0, cur, rows).double().norm().item()))
                    cur += rows
                self.initial_part_norms[name] = tuple(vals)

        self.routed_digest_before = fast_frozen_digest(self.routed_named)
        self.shared_digest_before = fast_frozen_digest([(n, p) for n, _, p in self.shared_named])

        self.active_names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        self.masters: list[torch.nn.Parameter] = []
        self.optimizer: PartitionedMuonOptimizer | None = None
        self.muon_lr: float = 0.0
        self.use_muonh: bool = False
        self.freeze_shared: bool = True
        self.partition_qkv: bool = False
        self.zero_grad_skipped_total: int = 0
        self.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=False)

    @torch.no_grad()
    def configure(
        self,
        *,
        muon_lr: float,
        use_muonh: bool = False,
        freeze_shared: bool = True,
        partition_qkv: bool = False,
        muon_wd: float = 0.0,
        ns_steps: int = 5,
    ) -> dict:
        self.muon_lr = float(muon_lr)
        self.use_muonh = bool(use_muonh)
        self.freeze_shared = bool(freeze_shared)
        self.partition_qkv = bool(partition_qkv)
        self.zero_grad_skipped_total = 0
        self.active_names = []
        self.params = []
        self.masters = []
        part_map: dict[int, tuple[int, ...]] = {}

        # Restore ALL selectable weights cleanly before enabling the chosen subset
        for name, _, p in self.all_selectable:
            p.copy_(self.initial[name])
            p.grad = None
            p.requires_grad_(False)

        chosen = self.core_named if self.freeze_shared else self.all_selectable
        for name, _, p in chosen:
            p.requires_grad_(True)
            master = torch.nn.Parameter(self.initial[name].float().clone())
            self.active_names.append(name)
            self.params.append(p)
            self.masters.append(master)
            if self.partition_qkv and name in self.qkv_partitions_by_name:
                part_map[id(master)] = self.qkv_partitions_by_name[name]

        self.optimizer = PartitionedMuonOptimizer(
            self.masters,
            lr=self.muon_lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=int(ns_steps),
            weight_decay=0.0 if self.use_muonh else float(muon_wd),
            skip_zero_grad=True,
            use_muonh=self.use_muonh,
            param_partitions=part_map,
        )
        return self.routing_summary()

    def reset(self) -> None:
        self.configure(
            muon_lr=self.muon_lr,
            use_muonh=self.use_muonh,
            freeze_shared=self.freeze_shared,
            partition_qkv=self.partition_qkv,
        )

    def routing_summary(self) -> dict:
        return {
            "optimizer": "muonh_partitioned_only" if (self.use_muonh and self.partition_qkv) else ("muonh_only" if self.use_muonh else "muon_only"),
            "use_muonh": self.use_muonh,
            "freeze_shared": self.freeze_shared,
            "partition_qkv": self.partition_qkv,
            "partitioned_qkv_matrices": len(self.optimizer.param_partitions) if self.optimizer else 0,
            "muon_lr": self.muon_lr,
            "muon_matrices": len(self.masters),
            "muon_params": sum(m.numel() for m in self.masters),
            "shared_matrices_frozen": len(self.shared_named) if self.freeze_shared else 0,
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
            if self.partition_qkv and name in self.qkv_partitions_by_name:
                parts = self.qkv_partitions_by_name[name]
                init_p = self.initial_part_norms[name]
                cur = 0
                for rows, n0 in zip(parts, init_p, strict=True):
                    n1 = float(master.detach().narrow(0, cur, rows).double().norm().item())
                    norm_drifts.append(abs(n1 - n0) / max(n0, _NORM_FLOOR))
                    cur += rows
            else:
                n0 = self.initial_norms[name]
                n1 = float(master.detach().double().norm().item())
                norm_drifts.append(abs(n1 - n0) / max(n0, _NORM_FLOOR))

        routed_after = fast_frozen_digest(self.routed_named)
        shared_after = fast_frozen_digest([(n, p) for n, _, p in self.shared_named])
        max_drift = max(norm_drifts) if norm_drifts else 0.0
        sphere_ok = (not self.use_muonh) or (max_drift <= 1e-4)
        shared_freeze_ok = (not self.freeze_shared) or (shared_after == self.shared_digest_before)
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
            "frozen_shared_digest": {
                "before": self.shared_digest_before,
                "after": shared_after,
                "enforced": self.freeze_shared,
                "pass": shared_freeze_ok,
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
